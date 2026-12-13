import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional, Set, Tuple

from dataclasses import replace

from tqdm import tqdm

from agent import CriticalAgent, GeneratorAgent, MemorySummaryAgent
from config import Config
from utils import load_graph, log_step


GENERATOR_STEPS = ["ideas", "generate"]
MAX_REFINE_ROUNDS = 3


def _load_request_text(requirement_dir: Path, name: str, fallback: str = "") -> str:
    path = requirement_dir / name
    if not path.exists():
        return fallback
    return path.read_text(encoding="utf-8").strip()


def _memory_path(generator_dir: Path) -> Path:
    return generator_dir / "memory.json"


def _load_memory(memory_path: Path) -> Dict[str, Dict[str, List[str]]]:
    if not memory_path.exists():
        return {}
    with open(memory_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _save_memory(memory_path: Path, memory) -> None:
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    with open(memory_path, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=2, ensure_ascii=False)



def _extract_notes_from_references(knowledge_unit: str, graph) -> List[Dict[str, str]]:
    if not hasattr(graph, "nodes"):
        return []

    if knowledge_unit in graph.nodes:
        node_attrs = graph.nodes.get(knowledge_unit, {})
        node_notes = node_attrs.get("notes", [])
        return node_notes if isinstance(node_notes, list) else []

    matched: List[Dict[str, str]] = []
    for _, attrs in graph.nodes(data=True):
        if not isinstance(attrs, dict):
            continue
        if attrs.get("node_type") != "Subtopic":
            continue
        if attrs.get("name") != knowledge_unit:
            continue
        notes = attrs.get("notes", [])
        if isinstance(notes, list):
            matched.extend(notes)
    return matched


def _build_source_summary(knowledge_list: List[str], graph) -> str:
    excerpt_content = ""

    for knowledge in knowledge_list:
        if not knowledge:
            continue
        refs = _extract_notes_from_references(knowledge, graph)
        for index, ref in enumerate(refs):
            excerpt_content += f"【{knowledge}】reference content{index + 1}：\n{ref.get('Excerpt', '')}\n"

    return excerpt_content


def load_histroy(memory: Dict[str, Dict[str, List[str]]], knowledge_list: List[str]) -> str:
    knowledge_points = [k for k in knowledge_list if k]
    if not knowledge_points:
        return "{}"

    history_idea = ''
    for knowledge_point in knowledge_points:
        if knowledge_point in memory.keys():
            history_idea += '''Regarding [{knowledge_point}], it has already been examined: +\n{history_json}+\n'''.format(knowledge_point=knowledge_point, history_json=json.dumps(memory[knowledge_point], ensure_ascii=False,indent=2))

    return history_idea if history_idea else "null"


def _summarize_memory_list(
    memory_summary_agent: MemorySummaryAgent,
    items: List[str],
    field_name: str,
    file_name: str,
    process_dir: str,
) -> List[str]:
    if len(items) <= 3:
        return items
    return memory_summary_agent.summarize_items(
        items,
        field_name=field_name,
        file_name=file_name,
        process_dir=process_dir,
    )


def _build_component_map(prepared_items: List[Tuple[int, Dict]]) -> List[List[Tuple[int, Dict]]]:
    parent: Dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    def union(left: str, right: str) -> None:
        if not left or not right or left == right:
            return
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    def _extract_node_ids(item: Dict) -> List[str]:
        """Extract all node IDs from an item, preferring source_ids list."""
        source_ids = item.get("source_ids")
        if isinstance(source_ids, list) and source_ids:
            return [str(sid) for sid in source_ids if sid]
        # backward compat: old pair format — prefer graph IDs, fallback to display names
        result = []
        source_id = str(item.get("source_id", "") or item.get("knowledge1", "") or "")
        related_id = str(item.get("related_id", "") or item.get("knowledge2", "") or "")
        if source_id:
            result.append(source_id)
        if related_id and related_id != source_id:
            result.append(related_id)
        return result

    for _, item in prepared_items:
        node_ids = _extract_node_ids(item)
        for nid in node_ids:
            parent.setdefault(nid, nid)
        for idx in range(1, len(node_ids)):
            union(node_ids[0], node_ids[idx])

    components_by_root: Dict[str, List[Tuple[int, Dict]]] = defaultdict(list)
    for original_index, item in prepared_items:
        node_ids = _extract_node_ids(item)
        anchor = node_ids[0] if node_ids else ""
        if not anchor:
            continue
        root = find(anchor)
        components_by_root[root].append((original_index, item))

    components = [sorted(items, key=lambda x: x[0]) for items in components_by_root.values() if items]
    components.sort(key=lambda items: items[0][0])

    if not components and prepared_items:
        components.append(sorted(prepared_items, key=lambda x: x[0]))

    return components


def _merge_memory_dicts(
    base: Dict[str, Dict[str, List[str]]],
    incoming: Dict[str, Dict[str, List[str]]],
) -> Dict[str, Dict[str, List[str]]]:
    for knowledge_point, payload in incoming.items():
        if knowledge_point not in base:
            base[knowledge_point] = {
                "HistoryScene": list(payload.get("HistoryScene", []) or []),
                "HistoryFocus": list(payload.get("HistoryFocus", []) or []),
                "Question Type Distribution": dict(payload.get("Question Type Distribution", {}) or {}),
            }
            continue

        base_payload = base[knowledge_point]
        base_payload.setdefault("HistoryScene", [])
        base_payload.setdefault("HistoryFocus", [])
        base_payload.setdefault("Question Type Distribution", {})

        base_payload["HistoryScene"].extend(list(payload.get("HistoryScene", []) or []))
        base_payload["HistoryFocus"].extend(list(payload.get("HistoryFocus", []) or []))

        for q_type, count in dict(payload.get("Question Type Distribution", {}) or {}).items():
            try:
                base_payload["Question Type Distribution"][q_type] = int(
                    base_payload["Question Type Distribution"].get(q_type, 0)
                ) + int(count)
            except (TypeError, ValueError):
                base_payload["Question Type Distribution"][q_type] = int(
                    base_payload["Question Type Distribution"].get(q_type, 0)
                ) + 1

    return base


def _clone_memory(memory: Dict[str, Dict[str, List[str]]]) -> Dict[str, Dict[str, List[str]]]:
    return deepcopy(memory)


def _memory_size(memory: Dict[str, Dict[str, List[str]]]) -> int:
    total = 0
    for payload in memory.values():
        total += len(payload.get("HistoryScene", []) or [])
        total += len(payload.get("HistoryFocus", []) or [])
        total += len(dict(payload.get("Question Type Distribution", {}) or {}))
    return total


def _is_similar_pair(left: Tuple[int, Dict], right: Tuple[int, Dict]) -> bool:
    left_item = left[1]
    right_item = right[1]
    left_refs = set(left_item.get("knowledge_list", []))
    right_refs = set(right_item.get("knowledge_list", []))
    left_refs.discard("")
    right_refs.discard("")
    return bool(left_refs.intersection(right_refs))


def _split_three_clusters(
    remaining_items: List[Tuple[int, Dict]],
    target_batch_size: int,
    overlap_ratio: float,
) -> Tuple[List[Tuple[int, Dict]], List[Tuple[int, Dict]], List[Tuple[int, Dict]]]:
    if len(remaining_items) < 3:
        return remaining_items, [], []

    ordered_items = sorted(remaining_items, key=lambda x: x[0])
    total = len(ordered_items)
    half = max(1, total // 2)
    a: List[Tuple[int, Dict]] = ordered_items[:half]
    b: List[Tuple[int, Dict]] = ordered_items[half:]
    c: List[Tuple[int, Dict]] = []

    if total <= target_batch_size:
        return [], [], ordered_items

    overlap_limit = max(1, int(total * overlap_ratio))
    if overlap_limit >= total:
        return [], [], ordered_items

    if len(a) < 2 or len(b) < 2:
        return [], [], ordered_items

    bridge_cut = min(len(a), len(b), overlap_limit)
    if bridge_cut > 0:
        bridge_start = max(0, len(a) - bridge_cut // 2)
        bridge_end = min(len(a), bridge_start + bridge_cut)
        c = a[bridge_start:bridge_end]
        a = a[:bridge_start] + a[bridge_end:]

    if len(a) > len(b) * 2 or len(b) > len(a) * 2:
        mid = total // 3
        a = ordered_items[:mid]
        b = ordered_items[mid: 2 * mid]
        c = ordered_items[2 * mid:]

    return a, b, c


def _commit_component_memory(
    global_memory: Dict[str, Dict[str, List[str]]],
    component_memory: Dict[str, Dict[str, List[str]]],
    memory_summary_agent: MemorySummaryAgent,
    file_name: str,
    process_dir: str,
) -> Dict[str, Dict[str, List[str]]]:
    _merge_memory_dicts(global_memory, component_memory)
    for knowledge_point, payload in global_memory.items():
        payload["HistoryScene"] = _summarize_memory_list(
            memory_summary_agent,
            list(payload.get("HistoryScene", []) or []),
            field_name=f"{knowledge_point}.HistoryScene",
            file_name=file_name,
            process_dir=process_dir,
        )
        payload["HistoryFocus"] = _summarize_memory_list(
            memory_summary_agent,
            list(payload.get("HistoryFocus", []) or []),
            field_name=f"{knowledge_point}.HistoryFocus",
            file_name=file_name,
            process_dir=process_dir,
        )
        q_types = [f"{k}: {v}" for k, v in dict(payload.get("Question Type Distribution", {}) or {}).items()]
        if len(q_types) > 10:
            summarized_q_types = memory_summary_agent.summarize_items(
                q_types,
                field_name=f"{knowledge_point}.Question Type Distribution",
                file_name=file_name,
                process_dir=process_dir,
            )
            payload["Question Type Distribution"] = {}
            for item in summarized_q_types:
                if ":" not in item:
                    continue
                key, value = item.split(":", 1)
                try:
                    payload["Question Type Distribution"][key.strip()] = int(float(value.strip()))
                except ValueError:
                    payload["Question Type Distribution"][key.strip()] = 1
    return global_memory


def _partition_components_three_way(
    components: List[List[Tuple[int, Dict]]],
    overlap_ratio: float,
) -> Tuple[List[Tuple[int, Dict]], List[Tuple[int, Dict]], List[Tuple[int, Dict]]]:
    if len(components) < 3:
        flattened = [item for component in components for item in component]
        return flattened, [], []

    ordered_components = sorted(components, key=len, reverse=True)
    total_items = sum(len(component) for component in ordered_components)
    overlap_target = max(1, int(total_items * overlap_ratio))

    cluster_c: List[Tuple[int, Dict]] = []
    while ordered_components and len(cluster_c) < overlap_target and len(ordered_components) > 2:
        cluster_c.extend(ordered_components.pop())

    cluster_a: List[Tuple[int, Dict]] = []
    cluster_b: List[Tuple[int, Dict]] = []
    for component in ordered_components:
        if len(cluster_a) <= len(cluster_b):
            cluster_a.extend(component)
        else:
            cluster_b.extend(component)

    return cluster_a, cluster_b, cluster_c


def _build_ideas_for_component(
    file_name: str,
    config: Config,
    component_items: List[Tuple[int, Dict]],
    generate_request: str,
    teacher_instruction: str,
    component_index: int,
    initial_memory: Optional[Dict[str, Dict[str, List[str]]]] = None,
    max_items: Optional[int] = None,
) -> Tuple[List[Dict], Dict[str, Dict[str, List[str]]], int, List[Tuple[int, Dict]]]:
    def _log(step: str, status: str, details: Optional[Dict] = None) -> None:
        log_step(
            file_name,
            step,
            status,
            details,
            process_dir=config.process_dir,
            verbose=config.verbose,
        )

    def _pair_nodes(item: Dict) -> Set[str]:
        knowledge_list = item.get("knowledge_list", [])
        if isinstance(knowledge_list, list):
            nodes = {str(k or "") for k in knowledge_list}
        else:
            nodes = {str(item.get("knowledge1", "") or ""), str(item.get("knowledge2", "") or "")}
        nodes.discard("")
        return nodes

    def _build_batches(items: List[Tuple[int, Dict]]) -> List[List[Tuple[int, Dict]]]:
        remaining = sorted(items, key=lambda x: x[0])
        batches: List[List[Tuple[int, Dict]]] = []

        while remaining:
            node_degree: Dict[str, int] = defaultdict(int)
            for _, item in remaining:
                for node in _pair_nodes(item):
                    node_degree[node] += 1

            ordered_remaining = sorted(
                remaining,
                key=lambda x: (
                    -sum(node_degree.get(node, 0) for node in _pair_nodes(x[1])),
                    x[0],
                ),
            )

            batch: List[Tuple[int, Dict]] = []
            used_nodes: Set[str] = set()
            next_remaining: List[Tuple[int, Dict]] = []
            for original_index, item in ordered_remaining:
                nodes = _pair_nodes(item)
                if nodes and nodes.isdisjoint(used_nodes):
                    batch.append((original_index, item))
                    used_nodes.update(nodes)
                else:
                    next_remaining.append((original_index, item))

            if not batch:
                batch.append(remaining[0])
                next_remaining = remaining[1:]

            batches.append(sorted(batch, key=lambda x: x[0]))
            remaining = sorted(next_remaining, key=lambda x: x[0])

        return batches

    generator = GeneratorAgent(config.generator_agent_config)
    memory_summary_config = replace(config.generator_agent_config, temperature=0.3)
    memory_summary_agent = MemorySummaryAgent(memory_summary_config)

    grouped_ideas_output: List[Dict] = []
    memory: Dict[str, Dict[str, List[str]]] = _clone_memory(initial_memory or {})
    num_idea_items = 0
    idea_id = 0
    processed_items = 0
    remaining_items: List[Tuple[int, Dict]] = []

    usable_items: List[Tuple[int, Dict]] = []
    for original_index, item in component_items:
        if max_items is not None and processed_items >= max_items:
            remaining_items.append((original_index, item))
            continue
        processed_items += 1
        usable_items.append((original_index, item))

    batches = _build_batches(usable_items)
    batch_sizes = [len(batch) for batch in batches]
    batch_workers = [min(max(1, size), 8) for size in batch_sizes]
    print(
        f"[idea_generation] component_{component_index} batch report: total_batches={len(batches)}, "
        f"batch_sizes={batch_sizes}, batch_workers={batch_workers}, max_workers_cap=8"
    )

    for batch_index, batch in enumerate(tqdm(batches, desc=f"Component {component_index} | idea batches")):
        batch_memory = _clone_memory(memory)
        batch_results: List[Tuple[int, Dict]] = []

        max_workers = min(max(1, len(batch)), 8)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            print(
                f"[idea_generation] component_{component_index} batch_{batch_index + 1}/{len(batches)} "
                f"running with concurrency={max_workers}, batch_size={len(batch)}"
            )
            futures = {
                executor.submit(
                    generator.generate_idea,
                    knowledge_list=list(item.get("knowledge_list", [])),
                    reference_material=str(item["reference_material"]),
                    history_idea=load_histroy(batch_memory, list(item.get("knowledge_list", []))) if config.memory else '',
                    teacher_instruction=teacher_instruction,
                    generate_request=generate_request,
                    file_name=file_name,
                    process_dir=config.process_dir,
                ): (original_index, item)
                for original_index, item in batch
            }

            for future in as_completed(futures):
                original_index, item = futures[future]
                item_knowledge_list = list(item.get("knowledge_list", []))
                knowledge_label = "_".join(item_knowledge_list) if item_knowledge_list else "unknown"
                try:
                    idea = future.result()
                except Exception as e:
                    _log(
                        f"component_{component_index}_[{knowledge_label}]_ideas",
                        "error",
                        {"error": str(e), "attempts": 3},
                    )
                    continue

                if idea is None:
                    _log(
                        f"component_{component_index}_[{knowledge_label}]_ideas",
                        "error",
                        {"error": "idea generation failed", "attempts": 3},
                    )
                    continue

                batch_results.append((original_index, {**idea, "knowledge_list": item_knowledge_list, "reference_material": item["reference_material"], "original_index": original_index}))

        batch_results.sort(key=lambda x: x[0])
        for original_index, normalized_idea in batch_results:
            idea_id += 1
            normalized_idea["idea_id"] = idea_id
            grouped_ideas_output.append(normalized_idea)
            memory = _update_memory(
                memory,
                normalized_idea,
                memory_summary_agent,
                file_name,
                config.process_dir,
            )
            num_idea_items += 1

    return grouped_ideas_output, memory, num_idea_items, remaining_items


def _update_memory(
    memory: Dict[str, Dict[str, List[str]]],
    idea: Dict[str, str],
    memory_summary_agent: MemorySummaryAgent,
    file_name: str,
    process_dir: str,
) -> Dict[str, Dict[str, List[str]]]:
    knowledge_list = idea.get("knowledge_list", [])
    if not isinstance(knowledge_list, list):
        knowledge1 = (idea.get("knowledge1", "") or "")
        knowledge2 = (idea.get("knowledge2", "") or "")
        knowledge_points = [k for k in [knowledge1, knowledge2] if k]
    else:
        knowledge_points = [k for k in knowledge_list if k]
    for i in range(len(knowledge_points)):
        knowledge_point = knowledge_points[i]

        scene = (idea.get("Scene", "") or "").strip()
        focus = (idea.get(f"Knowledge {i + 1} Exam Focus", "") or "").strip()

        if knowledge_point not in memory.keys():
            memory[knowledge_point] = {"HistoryScene": [], "HistoryFocus": [], 'Question Type Distribution': {}}
        if scene:
            memory[knowledge_point]['HistoryScene'].append(scene)
            memory[knowledge_point]['HistoryScene'] = _summarize_memory_list(
                memory_summary_agent,
                memory[knowledge_point]['HistoryScene'],
                field_name=f"{knowledge_point}.HistoryScene",
                file_name=file_name,
                process_dir=process_dir,
            )
        if focus:
            memory[knowledge_point]['HistoryFocus'].append(focus)
            memory[knowledge_point]['HistoryFocus'] = _summarize_memory_list(
                memory_summary_agent,
                memory[knowledge_point]['HistoryFocus'],
                field_name=f"{knowledge_point}.HistoryFocus",
                file_name=file_name,
                process_dir=process_dir,
            )
    return memory

def  _save_ideas_cache(ideas_path, grouped_ideas_output):
    ideas_path.parent.mkdir(parents=True, exist_ok=True)
    
    if ideas_path.exists():
        with open(ideas_path, "r", encoding="utf-8") as f:
            existing_ideas = json.load(f)
        if isinstance(existing_ideas, list):
            grouped_ideas_output = existing_ideas + grouped_ideas_output

    with open(ideas_path, "w", encoding="utf-8") as f:
        json.dump(grouped_ideas_output, f, indent=2, ensure_ascii=False)


def _build_ideas_cache(
    file_name: str,
    config: Config,
    prepared_items: List[Tuple[int, Dict]],
    ideas_path: Path,
    memory_path: Path,
    generate_request: str,
    teacher_instruction: str = ""
) -> Path:
    def _log(step: str, status: str, details: Optional[Dict] = None) -> None:
        log_step(
            file_name,
            step,
            status,
            details,
            process_dir=config.process_dir,
            verbose=config.verbose,
        )

    if Path(ideas_path).exists():
        Path(ideas_path).unlink()

    components = _build_component_map(prepared_items)
    if not components:
        _save_memory(memory_path, {})
        _save_ideas_cache(ideas_path, [])
        _log(
            "group_ideas_generation",
            "success",
            {
                "ideas_path": str(ideas_path),
                "memory_path": str(memory_path),
                "num_idea_items": 0,
                "num_components": 0,
            },
        )
        return ideas_path

    max_workers = min(max(1, len(components)), 8)
    all_ideas: List[Dict] = []
    merged_memory: Dict[str, Dict[str, List[str]]] = {}
    num_idea_items = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _build_ideas_for_component,
                file_name,
                config,
                component_items,
                generate_request,
                teacher_instruction,
                component_index,
            ): component_index
            for component_index, component_items in enumerate(components)
        }

        for future in tqdm(as_completed(futures), total=len(futures), desc="Generating ideas"):
            component_ideas, component_memory, component_count_items, _ = future.result()
            all_ideas.extend(component_ideas)
            merged_memory = _merge_memory_dicts(merged_memory, component_memory)
            num_idea_items += component_count_items

    all_ideas.sort(key=lambda x: int(x.get("original_index", 0) or 0))
    _save_ideas_cache(ideas_path, all_ideas)
    _save_memory(memory_path, merged_memory)

    _log(
        "group_ideas_generation",
        "success",
        {
            "ideas_path": str(ideas_path),
            "memory_path": str(memory_path),
            "num_idea_items": num_idea_items,
            "num_components": len(components),
        },
    )
    return ideas_path
def _run_tripartition_ideas_generation(
    file_name: str,
    config: Config,
    prepared_items: List[Tuple[int, Dict]],
    ideas_path: Path,
    memory_path: Path,
    generate_request: str,
    teacher_instruction: str,
) -> Path:
    def _log(step: str, status: str, details: Optional[Dict] = None) -> None:
        log_step(
            file_name,
            step,
            status,
            details,
            process_dir=config.process_dir,
            verbose=config.verbose,
        )

    components = _build_component_map(prepared_items)
    if not components:
        _save_memory(memory_path, {})
        _save_ideas_cache(ideas_path, [])
        return ideas_path

    global_memory: Dict[str, Dict[str, List[str]]] = _load_memory(memory_path)
    memory_summary_agent = MemorySummaryAgent(replace(config.generator_agent_config, temperature=0.3))
    all_ideas: List[Dict] = []
    remaining_components = components
    min_remaining = max(1, int(config.memory_tripartition_min_remaining))

    while remaining_components:
        flattened_remaining = [item for component in remaining_components for item in component]
        if len(flattened_remaining) <= min_remaining:
            for component_index, component_items in enumerate(remaining_components):
                component_ideas, component_memory, component_count_items, _ = _build_ideas_for_component(
                    file_name,
                    config,
                    component_items,
                    generate_request,
                    teacher_instruction,
                    component_index,
                    initial_memory=global_memory,
                )
                all_ideas.extend(component_ideas)
                global_memory = _commit_component_memory(
                    global_memory,
                    component_memory,
                    memory_summary_agent,
                    file_name,
                    config.process_dir,
                )
            break

        cluster_a, cluster_b, cluster_c = _partition_components_three_way(
            remaining_components,
            config.memory_tripartition_overlap_ratio,
        )
        if not cluster_a or not cluster_b:
            for component_index, component_items in enumerate(remaining_components):
                component_ideas, component_memory, _, _ = _build_ideas_for_component(
                    file_name,
                    config,
                    component_items,
                    generate_request,
                    teacher_instruction,
                    component_index,
                    initial_memory=global_memory,
                )
                all_ideas.extend(component_ideas)
                global_memory = _commit_component_memory(
                    global_memory,
                    component_memory,
                    memory_summary_agent,
                    file_name,
                    config.process_dir,
                )
            break

        next_round_inputs = [cluster_a, cluster_b]
        if cluster_c:
            next_round_inputs.append(cluster_c)

        round_results = []
        with ThreadPoolExecutor(max_workers=min(config.memory_tripartition_max_workers, 2)) as executor:
            futures = []
            for round_index, cluster in enumerate(next_round_inputs[:2]):
                futures.append(
                    executor.submit(
                        _build_ideas_for_component,
                        file_name,
                        config,
                        cluster,
                        generate_request,
                        teacher_instruction,
                        round_index,
                        _clone_memory(global_memory),
                    )
                )
            for future in as_completed(futures):
                round_results.append(future.result())

        round_results.sort(key=lambda item: item[2], reverse=True)
        for component_ideas, component_memory, _, _ in round_results:
            all_ideas.extend(component_ideas)
            global_memory = _commit_component_memory(
                global_memory,
                component_memory,
                memory_summary_agent,
                file_name,
                config.process_dir,
            )

        next_remaining = []
        for cluster in [cluster_b, cluster_c]:
            next_remaining.extend(cluster)
        remaining_components = _build_component_map(next_remaining)
        if len([item for component in remaining_components for item in component]) <= min_remaining:
            for component_index, component_items in enumerate(remaining_components):
                component_ideas, component_memory, _, _ = _build_ideas_for_component(
                    file_name,
                    config,
                    component_items,
                    generate_request,
                    teacher_instruction,
                    component_index,
                    initial_memory=global_memory,
                )
                all_ideas.extend(component_ideas)
                global_memory = _commit_component_memory(
                    global_memory,
                    component_memory,
                    memory_summary_agent,
                    file_name,
                    config.process_dir,
                )
            break

    all_ideas.sort(key=lambda x: int(x.get("original_index", 0) or 0))
    _save_ideas_cache(ideas_path, all_ideas)
    _save_memory(memory_path, global_memory)
    _log(
        "group_ideas_generation",
        "success",
        {
            "ideas_path": str(ideas_path),
            "memory_path": str(memory_path),
            "num_idea_items": len(all_ideas),
            "tripartition_enabled": True,
        },
    )
    return ideas_path


def _normalize_critique_result(result) -> Dict[str, object]:
    if not isinstance(result, dict):
        return {"is_valid": False, "suggestion": ""}
    raw_is_valid = result.get("is_valid", result.get("is valid", result.get("valid", result.get("is_correct", result.get("is correct", False)))))
    if isinstance(raw_is_valid, bool):
        is_valid = raw_is_valid
    else:
        is_valid = str(raw_is_valid).strip().lower() in {"true", "1", "yes", "y"}
    suggestion = result.get("suggestion", result.get("advice", ""))
    if suggestion is None:
        suggestion = ""
    suggestion = str(suggestion).strip()
    if not is_valid and not suggestion:
        print(f"[critique] WARNING: is_valid=false but suggestion is empty — possible model parsing issue. Raw keys: {sorted(result.keys()) if isinstance(result, dict) else 'N/A'}")
    return {"is_valid": is_valid, "suggestion": suggestion}


def _compose_qa_payload(qa_pair: str, knowledge_list: List[str]) -> str:
    parts = [qa_pair]
    for i, k in enumerate(knowledge_list):
        parts.append(f"--knowledge_{i + 1}--\n{k}")
    return "\n".join(parts)


def _generate_qa_from_ideas_cache(
    file_name: str,
    config: Config,
    generator: GeneratorAgent,
    ideas_path: Path,
    output_dir: Path,
    critical_agent: CriticalAgent,
    teacher_instruction,
) -> int:
    def _log(step: str, status: str, details: Optional[Dict] = None) -> None:
        log_step(
            file_name,
            step,
            status,
            details,
            process_dir=config.process_dir,
            verbose=config.verbose,
        )

    with open(ideas_path, "r", encoding="utf-8") as f:
        grouped_ideas = json.load(f)

    if not isinstance(grouped_ideas, list):
        raise ValueError("question_ideas.json must be a JSON list")

    if config.resume:
        remaining_ideas = []
        skipped_count = 0
        for idea_index, idea_item in enumerate(grouped_ideas):
            output_index = int(idea_item.get("original_index", idea_index))
            qa_file = output_dir / f"{output_index}.txt"
            if qa_file.exists():
                skipped_count += 1
            else:
                remaining_ideas.append(idea_item)
        if skipped_count > 0:
            print(
                f"[resume] Skipped {skipped_count} already-generated questions, "
                f"{len(remaining_ideas)} remaining to generate."
            )
        grouped_ideas = remaining_ideas
        if not grouped_ideas:
            print("[resume] All questions already generated. Nothing to do.")
            return 0

    critique_records: List[Dict[str, object]] = []
    critique_lock = Lock()

    def _generate_single_qa(idea_index: int, idea_item: Dict, teacher_instruction) -> bool:
        knowledge_list = list(idea_item.get("knowledge_list", []))
        reference_material = str(idea_item.get("reference_material", "") or "")
        q_idea = str(idea_item.get("Question Generation Idea", "") or "")
        output_index = int(idea_item.get("original_index", idea_index))

        try:
            qa_pair = generator.question_generation(
                knowledge_list=knowledge_list,
                question_generation_idea=q_idea,
                reference_material=reference_material,
                file_name=file_name,
                process_dir=config.process_dir,
            )

            final_qa = qa_pair
            all_suggestions: List[str] = []
            if config.critique:
                current_qa = qa_pair
                for refine_round in range(MAX_REFINE_ROUNDS):
                    critique_input = _compose_qa_payload(current_qa, knowledge_list)
                    critique_result = _normalize_critique_result(
                        critical_agent.critique_qa(
                            critique_input,
                            knowledge_list=knowledge_list,
                            teacher_instruction=teacher_instruction,
                            file_name=file_name,
                            process_dir=config.process_dir,
                        )
                    )
                    if critique_result["is_valid"]:
                        final_qa = current_qa
                        break

                    suggestion = str(critique_result["suggestion"] or "").strip()
                    if not suggestion:
                        final_qa = current_qa
                        break

                    all_suggestions.append(suggestion)
                    revised_qa = generator.revise_question_generation(
                        question_generation_idea=q_idea,
                        reference_material=reference_material,
                        original_qa=current_qa,
                        critique_advice=suggestion,
                        knowledge_list=knowledge_list,
                        file_name=file_name,
                        process_dir=config.process_dir,
                    )
                    if revised_qa:
                        current_qa = revised_qa
                        final_qa = revised_qa
                    else:
                        final_qa = current_qa
                        break

                if all_suggestions:
                    critique_entry = {
                        "output_file": f"{output_index}.txt",
                        "question_id": output_index,
                        "idea_id": int(idea_item.get("idea_id", idea_index) or idea_index),
                        "knowledge_list": knowledge_list,
                        "question_generation_idea": q_idea,
                        "question_generation": qa_pair,
                        "final_qa": final_qa,
                        "refine_rounds": len(all_suggestions),
                        "suggestions": all_suggestions,
                    }
                    with critique_lock:
                        critique_records.append(critique_entry)

                _log(
                    f"generate_i{idea_index}_critique",
                    "success",
                    {
                        "refine_rounds": len(all_suggestions),
                        "had_suggestions": len(all_suggestions) > 0,
                    },
                )

            qa_file = output_dir / f"{output_index}.txt"
            with open(qa_file, "w", encoding="utf-8") as f:
                f.write(_compose_qa_payload(final_qa, knowledge_list))

            _log(f"generate_i{idea_index}", "success")
            return True
        except Exception as e:
            _log(f"generate_i{idea_index}", "error", {"error": str(e)})
            return False

    generated_count = 0
    max_workers = min(10, len(grouped_ideas)) or 1
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_generate_single_qa, idea_index,idea_item,teacher_instruction): idea_index
            for idea_index, idea_item in enumerate(grouped_ideas)
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Generating questions"):
            if future.result():
                generated_count += 1

    if config.critique:
        critique_dir = Path(config.process_dir) / "critique"
        critique_dir.mkdir(parents=True, exist_ok=True)
        critique_path = critique_dir / "critique.json"
        critique_records.sort(key=lambda x: int(x.get("question_id", 0) or 0))
        with open(critique_path, "w", encoding="utf-8") as f:
            json.dump(critique_records, f, indent=2, ensure_ascii=False)

    return generated_count


def run_generator_system(
    file_name: str,
    config: Config,
    selected_steps: Optional[Set[str]] = None,
) -> Optional[Path]:
    """
    System 3: Generator - Generate final Q&A pairs from grouped knowledge pairs.
    """
    process_file_dir = Path(config.process_dir)
    graph_path = process_file_dir / "graph" / "graph.json"
    pairs_path = process_file_dir / "propose" / "knowledge_pair.json"
    requirement_dir = process_file_dir / "requirement"

    generator_dir = process_file_dir / "generator"
    ideas_path = generator_dir / "question_ideas.json"
    memory_path = _memory_path(generator_dir)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def _log(step: str, status: str, details: Optional[Dict] = None) -> None:
        log_step(
            file_name,
            step,
            status,
            details,
            process_dir=config.process_dir,
            verbose=config.verbose,
        )

    steps = selected_steps or set(GENERATOR_STEPS)
    run_ideas = "ideas" in steps
    run_generate = "generate" in steps

    generation_requirement = _load_request_text(requirement_dir, "generation.txt")
    teacher_instruction = Path(config.request_file).read_text(encoding="utf-8").strip()
    _log("generator_system", "started", {"steps": sorted(list(steps)), "requirement_dir": str(requirement_dir)})

    try:
        generator = GeneratorAgent(config.generator_agent_config)
        critical_agent = CriticalAgent(config.generator_agent_config)

        if run_ideas:
            if not pairs_path.exists():
                raise FileNotFoundError(
                    "Knowledge pairs not found. Run step 'propose' first or provide process/{file}/propose/knowledge_pair.json"
                )
            if not graph_path.exists():
                raise FileNotFoundError(
                    "Graph not found. Run step 'evaluate' first or provide process/{file}/graph/graph.json"
                )

            with open(pairs_path, "r", encoding="utf-8") as f:
                raw_pairs = json.load(f)
            if not isinstance(raw_pairs, list):
                raise ValueError("knowledge_pair.json must be a JSON list")

            graph = load_graph(graph_path)
            prepared_items: List = []
            for original_index, pair in enumerate(raw_pairs):
                if not isinstance(pair, dict):
                    continue
                # Prefer new knowledge_list format, fall back to old knowledge/related_knowledge
                raw_knowledge_list = pair.get("knowledge_list")
                if isinstance(raw_knowledge_list, list) and raw_knowledge_list:
                    knowledge_list = [str(k) for k in raw_knowledge_list if k]
                    deduped = []
                    for k in knowledge_list:
                        if k not in deduped:
                            deduped.append(k)
                    knowledge_list = deduped
                else:
                    # backward compat: old pair format
                    knowledge1 = str(pair.get("knowledge", "") or "")
                    knowledge2 = str(pair.get("related_knowledge", "") or "")
                    if knowledge2 == knowledge1:
                        knowledge2 = ""
                    knowledge_list = [k for k in [knowledge1, knowledge2] if k]
                if not knowledge_list:
                    continue
                # Prefer new source_ids, fall back to old source_id/related_id
                raw_source_ids = pair.get("source_ids")
                if isinstance(raw_source_ids, list) and raw_source_ids:
                    source_ids = [str(sid) for sid in raw_source_ids if sid]
                else:
                    source_ids = [
                        str(pair.get("source_id", "") or pair.get("knowledge", "") or ""),
                        str(pair.get("related_id", "") or pair.get("related_knowledge", "") or ""),
                    ]
                    source_ids = [sid for sid in source_ids if sid]
                prepared_items.append(
                    (
                        original_index,
                        {
                            "knowledge_list": knowledge_list,
                            "source_ids": source_ids,
                            "reference_material": _build_source_summary(knowledge_list, graph),
                        },
                    )
                )

            _log(
                "load_pairs",
                "success",
                {
                    "pairs_path": str(pairs_path),
                    "num_pairs_raw": len(raw_pairs),
                    "num_pairs_grouped": len(prepared_items),
                    "requirement_dir": str(requirement_dir),
                    "has_generation_requirement": bool(generation_requirement),
                    "memory_path": str(memory_path),
                    "tripartition_enabled": bool(config.memory_tripartition_enabled),
                },
            )

            if config.memory_tripartition_enabled:
                _run_tripartition_ideas_generation(
                    file_name,
                    config,
                    prepared_items,
                    ideas_path,
                    memory_path,
                    generation_requirement,
                    teacher_instruction,
                )
            else:
                _build_ideas_cache(
                    file_name,
                    config,
                    prepared_items,
                    ideas_path,
                    memory_path,
                    generation_requirement,
                    teacher_instruction,
                )

        if run_generate:
            if not ideas_path.exists():
                raise FileNotFoundError(
                    "Question ideas cache not found. Run step 'ideas' first or provide process/{file}/generator/question_ideas.json"
                )

            graph = load_graph(graph_path)
            generated_count = _generate_qa_from_ideas_cache(
                file_name=file_name,
                config=config,
                generator=generator,
                ideas_path=ideas_path,
                output_dir=output_dir,
                critical_agent=critical_agent,
                teacher_instruction = teacher_instruction,
            )

            _log(
                "generator_system",
                "completed",
                {
                    "generated_count": generated_count,
                    "ideas_path": str(ideas_path),
                    "output_dir": str(output_dir),
                    "memory_path": str(memory_path),
                },
            )
            return output_dir

        _log("generator_system", "completed", {"ideas_path": str(ideas_path), "output_dir": str(output_dir), "memory_path": str(memory_path)})
        return ideas_path if ideas_path.exists() else output_dir

    except Exception as e:
        _log("generator_system", "error", {"error": str(e)})
        return None
