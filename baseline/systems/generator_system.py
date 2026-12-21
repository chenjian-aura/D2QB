import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from tqdm import tqdm

from agent import GeneratorAgent
from config import Config
from utils import load_graph, log_step


GENERATOR_STEPS = ["ideas", "generate"]


def _chunk_items(items: List[Tuple[int, Dict]], size: int) -> List[List[Tuple[int, Dict]]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _save_generator_errors(process_dir: str, file_name: str, errors: Dict) -> None:
    error_path = Path(process_dir) / file_name / "generator" / "errors.json"
    error_path.parent.mkdir(parents=True, exist_ok=True)
    with open(error_path, "w", encoding="utf-8") as f:
        json.dump(errors, f, indent=2, ensure_ascii=False)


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


def _build_source_summary(knowledge1: str, knowledge2: str, graph) -> str:
    excerpt_content = ""

    for knowledge in [knowledge1, knowledge2]:
        if not knowledge:
            continue
        refs = _extract_notes_from_references(knowledge, graph)
        for index, ref in enumerate(refs):
            excerpt_content += f"【{knowledge}】reference content{index + 1}：\n{ref.get('Excerpt', '')}\n"

    return excerpt_content


def _build_source_summary_from_list(knowledge_list: List[str], graph) -> str:
    """Build source summary from a variable-length list of knowledge points."""
    excerpt_content = ""

    for knowledge in knowledge_list:
        if not knowledge:
            continue
        refs = _extract_notes_from_references(knowledge, graph)
        for index, ref in enumerate(refs):
            excerpt_content += f"【{knowledge}】reference content{index + 1}：\n{ref.get('Excerpt', '')}\n"

    return excerpt_content


def _build_ideas_for_batch(
    file_name: str,
    config: Config,
    generator: GeneratorAgent,
    batch_items: List[Tuple[int, Dict]],
    teacher_instruction: str,
    reference_graph,
) -> Tuple[List[Dict], List[Dict]]:
    enriched: List[Dict] = []
    errors: List[Dict] = []

    for original_index, item in batch_items:
        try:
            knowledge = str(item.get("knowledge", "") or "")
            related_knowledge = str(item.get("related_knowledge", "") or "")
            knowledge_points_list = [kp for kp in [knowledge, related_knowledge] if kp]
            question_total = int(item.get("question_number", item.get("question_num", 1)) or 1)

            reference_material = _build_source_summary(knowledge, related_knowledge, reference_graph)
            for _ in range(max(1, question_total)):
                idea = generator.generate_idea(
                    knowledge_points_list=knowledge_points_list,
                    provided_knowledge_materials=reference_material,
                    teacher_instruction=teacher_instruction,
                    file_name=file_name,
                    process_dir=config.process_dir,
                )
                if isinstance(idea, dict):
                    enriched.append({
                        **idea,
                        "knowledge": knowledge,
                        "related_knowledge": related_knowledge,
                        "question_number": 1,
                    })
        except Exception as exc:  # noqa: BLE001
            errors.append({"index": original_index, "error": str(exc)})

    return enriched, errors


def _build_ideas_cache(
    file_name: str,
    config: Config,
    generator: GeneratorAgent,
    prepared_items: List[Tuple[int, Dict]],
    ideas_path: Path,
    teacher_instruction: str,
    reference_graph,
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

    if ideas_path.exists():
        ideas_path.unlink()

    if not prepared_items:
        ideas_path.parent.mkdir(parents=True, exist_ok=True)
        with open(ideas_path, "w", encoding="utf-8") as f:
            json.dump([], f, indent=2, ensure_ascii=False)
        _log("group_ideas_generation", "success", {"ideas_path": str(ideas_path), "num_idea_items": 0, "num_pairs": 0})
        return ideas_path

    batch_size = max(1, int(config.concurrent_workers))
    batches = _chunk_items(prepared_items, size=batch_size)
    max_workers = min(max(1, len(batches)), max(1, int(config.concurrent_workers)))

    all_ideas: List[Dict] = []
    batch_errors: List[Dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _build_ideas_for_batch,
                file_name,
                config,
                generator,
                batch,
                teacher_instruction,
                reference_graph,
            ): batch_index
            for batch_index, batch in enumerate(batches)
        }

        batch_results: List[Tuple[int, List[Dict]]] = []
        for future in tqdm(as_completed(futures), total=len(futures), desc="Idea generation"):
            batch_index = futures[future]
            try:
                idea_items, errors = future.result()
                batch_results.append((batch_index, idea_items))
                batch_errors.extend(errors)
            except Exception as exc:  # noqa: BLE001
                batch_errors.append({"batch_index": batch_index, "error": str(exc)})

    for _, idea_items in sorted(batch_results, key=lambda x: x[0]):
        all_ideas.extend([item for item in idea_items if isinstance(item, dict)])

    ideas_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ideas_path, "w", encoding="utf-8") as f:
        json.dump(all_ideas, f, indent=2, ensure_ascii=False)

    error_payload = {
        "stage": "ideas",
        "ideas_path": str(ideas_path),
        "num_idea_items": len(all_ideas),
        "num_pairs": len(prepared_items),
        "num_errors": len(batch_errors),
        "errors": batch_errors,
    }
    _save_generator_errors(config.process_dir, file_name, {"ideas": error_payload, "questions": []})
    _log(
        "group_ideas_generation",
        "success",
        {
            "ideas_path": str(ideas_path),
            "num_idea_items": len(all_ideas),
            "num_pairs": len(prepared_items),
            "num_errors": len(batch_errors),
            "errors": batch_errors[:20],
        },
    )
    return ideas_path


def _generate_qa_from_ideas_cache(
    file_name: str,
    config: Config,
    generator: GeneratorAgent,
    ideas_path: Path,
    output_dir: Path,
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

    def _generate_single_qa(idea_index: int, idea_item: Dict) -> bool:
        knowledge = str(idea_item.get("knowledge", "") or idea_item.get("knowledge1", "") or "")
        related_knowledge = str(idea_item.get("related_knowledge", "") or idea_item.get("knowledge2", "") or "")
        q_idea = str(
            idea_item.get("Question Generation Idea", "")
            or idea_item.get("question generation idea", "")
            or ""
        )
        if not q_idea:
            _log(f"generate_i{idea_index}", "error", {"error": "idea_empty"})
            return False

        try:
            qa_pair = generator.question_generation(
                knowledge1=knowledge,
                knowledge2=related_knowledge,
                question_generation_idea=q_idea,
                file_name=file_name,
                process_dir=config.process_dir,
            )

            qa_file = output_dir / f"{idea_index}.txt"
            with open(qa_file, "w", encoding="utf-8") as f:
                f.write(qa_pair + "\n--knowledge--\n" + knowledge + "\n--related_knowledge--\n" + related_knowledge)

            _log(f"generate_i{idea_index}", "success")
            return True
        except Exception as e:
            _log(f"generate_i{idea_index}", "error", {"error": str(e)})
            return False

    generated_count = 0
    question_errors: List[Dict] = []
    max_workers = min(max(1, len(grouped_ideas)), max(1, int(config.concurrent_workers)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_generate_single_qa, idea_index, idea_item): idea_index
            for idea_index, idea_item in enumerate(grouped_ideas)
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Generating questions"):
            idea_index = futures[future]
            try:
                if future.result():
                    generated_count += 1
                else:
                    question_errors.append({"index": idea_index, "error": "generation_failed"})
            except Exception as exc:  # noqa: BLE001
                question_errors.append({"index": idea_index, "error": str(exc)})

    _save_generator_errors(config.process_dir, file_name, {"ideas": [], "questions": question_errors})
    return generated_count


def _generate_qa_from_ideas_cache_combine(
    file_name: str,
    config: Config,
    generator: GeneratorAgent,
    ideas_path: Path,
    output_dir: Path,
    knowledge_keys: List[str],
) -> int:
    """Generate Q&A from ideas cache for knowledge combinations (size 3 or 4)."""
    def _log(step: str, status: str, details: Optional[Dict] = None) -> None:
        log_step(
            file_name,
            step,
            status,
            details,
            process_dir=config.process_dir,
            verbose=config.verbose,
        )

    try:
        with open(ideas_path, "r", encoding="utf-8") as f:
            grouped_ideas = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid question_ideas.json at {ideas_path}: {e}") from e

    if not isinstance(grouped_ideas, list):
        raise ValueError("question_ideas.json must be a JSON list")

    if getattr(config, "resume", False):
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

    def _generate_single_qa(idea_index: int, idea_item: Dict) -> bool:
        knowledge_values = [str(idea_item.get(k, "") or "") for k in knowledge_keys]
        q_idea = str(
            idea_item.get("Question Generation Idea", "")
            or idea_item.get("question generation idea", "")
            or ""
        )
        if not q_idea:
            _log(f"generate_i{idea_index}", "error", {"error": "idea_empty"})
            return False

        try:
            qa_pair = generator.question_generation_combine(
                knowledge_points=knowledge_values,
                question_generation_idea=q_idea,
                file_name=file_name,
                process_dir=config.process_dir,
            )

            qa_file = output_dir / f"{idea_index}.txt"
            knowledge_labels = "\n".join(
                f"--{k}--\n{v}" for k, v in zip(knowledge_keys, knowledge_values) if v
            )
            with open(qa_file, "w", encoding="utf-8") as f:
                f.write(qa_pair + "\n" + knowledge_labels)

            _log(f"generate_i{idea_index}", "success")
            return True
        except Exception as e:
            _log(f"generate_i{idea_index}", "error", {"error": str(e)})
            return False

    generated_count = 0
    question_errors: List[Dict] = []
    max_workers = min(max(1, len(grouped_ideas)), max(1, int(config.concurrent_workers)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_generate_single_qa, idea_index, idea_item): idea_index
            for idea_index, idea_item in enumerate(grouped_ideas)
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Generating questions (combine)"):
            idea_index = futures[future]
            try:
                if future.result():
                    generated_count += 1
                else:
                    question_errors.append({"index": idea_index, "error": "generation_failed"})
            except Exception as exc:  # noqa: BLE001
                question_errors.append({"index": idea_index, "error": str(exc)})

    _save_generator_errors(config.process_dir, file_name, {"ideas": [], "questions": question_errors})
    return generated_count


def _build_ideas_for_single_item_combine(
    file_name: str,
    config: Config,
    generator: GeneratorAgent,
    item_index: int,
    item: Dict,
    teacher_instruction: str,
    reference_graph,
    knowledge_keys: List[str],
    combination_size: int = 3,
) -> Tuple[int, List[Dict], List[Dict]]:
    """Build ideas for a single knowledge combination item (size 3 or 4).

    Returns (item_index, enriched_ideas, errors) so callers can sort by original order.
    """
    enriched: List[Dict] = []
    errors: List[Dict] = []

    try:
        knowledge_values = [str(item.get(k, "") or "") for k in knowledge_keys]
        knowledge_points_list = [kp for kp in knowledge_values if kp]
        question_total = int(item.get("question_number", item.get("question_num", 1)) or 1)

        reference_material = _build_source_summary_from_list(knowledge_values, reference_graph)
        for _ in range(max(1, question_total)):
            idea = generator.generate_idea_combine(
                knowledge_points_list=knowledge_points_list,
                provided_knowledge_materials=reference_material,
                combination_size=combination_size,
                teacher_instruction=teacher_instruction,
                file_name=file_name,
                process_dir=config.process_dir,
            )
            if isinstance(idea, dict):
                entry = {**idea, "question_number": 1, "original_index": item_index}
                for key in knowledge_keys:
                    entry[key] = str(item.get(key, "") or "")
                enriched.append(entry)
    except Exception as exc:
        errors.append({"index": item_index, "error": str(exc)})

    return item_index, enriched, errors


def _build_ideas_cache_combine(
    file_name: str,
    config: Config,
    generator: GeneratorAgent,
    prepared_items: List[Tuple[int, Dict]],
    ideas_path: Path,
    teacher_instruction: str,
    reference_graph,
    knowledge_keys: List[str],
    combination_size: int = 3,
) -> Path:
    """Build ideas cache for knowledge combinations (size 3 or 4)."""
    def _log(step: str, status: str, details: Optional[Dict] = None) -> None:
        log_step(
            file_name,
            step,
            status,
            details,
            process_dir=config.process_dir,
            verbose=config.verbose,
        )

    if ideas_path.exists():
        ideas_path.unlink()

    if not prepared_items:
        ideas_path.parent.mkdir(parents=True, exist_ok=True)
        with open(ideas_path, "w", encoding="utf-8") as f:
            json.dump([], f, indent=2, ensure_ascii=False)
        _log("group_ideas_generation", "success", {"ideas_path": str(ideas_path), "num_idea_items": 0, "num_pairs": 0})
        return ideas_path

    max_workers = max(1, int(config.concurrent_workers))

    all_ideas: List[Dict] = []
    batch_errors: List[Dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _build_ideas_for_single_item_combine,
                file_name,
                config,
                generator,
                original_index,
                item,
                teacher_instruction,
                reference_graph,
                knowledge_keys,
                combination_size,
            ): original_index
            for original_index, item in prepared_items
        }

        item_results: List[Tuple[int, List[Dict]]] = []
        for future in tqdm(as_completed(futures), total=len(futures), desc="Idea generation (combine)"):
            original_index = futures[future]
            try:
                item_index, idea_items, errors = future.result()
                item_results.append((item_index, idea_items))
                batch_errors.extend(errors)
            except Exception as exc:
                batch_errors.append({"item_index": original_index, "error": str(exc)})

    for _, idea_items in sorted(item_results, key=lambda x: x[0]):
        all_ideas.extend([item for item in idea_items if isinstance(item, dict)])

    ideas_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ideas_path, "w", encoding="utf-8") as f:
        json.dump(all_ideas, f, indent=2, ensure_ascii=False)

    error_payload = {
        "stage": "ideas",
        "ideas_path": str(ideas_path),
        "num_idea_items": len(all_ideas),
        "num_pairs": len(prepared_items),
        "num_errors": len(batch_errors),
        "errors": batch_errors,
    }
    _save_generator_errors(config.process_dir, file_name, {"ideas": error_payload, "questions": []})
    _log(
        "group_ideas_generation",
        "success",
        {
            "ideas_path": str(ideas_path),
            "num_idea_items": len(all_ideas),
            "num_pairs": len(prepared_items),
            "num_errors": len(batch_errors),
            "errors": batch_errors[:20],
        },
    )
    return ideas_path


def run_generator_system(
    file_name: str,
    config: Config,
    selected_steps: Optional[Set[str]] = None,
    teacher_instruction: str = "",
) -> Optional[Path]:
    process_file_dir = Path(config.process_dir)
    pairs_path = process_file_dir / "propose" / "knowledge_pair.json"
    generator_dir = process_file_dir / "generator"
    ideas_path = generator_dir / "question_ideas.json"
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

    steps = selected_steps
    run_ideas = "ideas" in steps
    run_generate = "generate" in steps

    _log("generator_system", "started", {"steps": sorted(list(steps)), "pairs_path": str(pairs_path), "teacher_instruction": bool(teacher_instruction)})

    try:
        generator = GeneratorAgent(config.agent3_config)
        teacher_instruction = teacher_instruction.strip()
        reference_graph_value = getattr(config, "reference_graph", "")
        reference_graph_path = Path(reference_graph_value) if reference_graph_value else Path(config.process_dir) / "graph" / "draft.json"
        reference_graph = load_graph(reference_graph_path) if reference_graph_path.exists() else None

        if run_ideas:
            if not pairs_path.exists():
                raise FileNotFoundError("Knowledge pairs not found. Run step 'propose' first or provide process/{file}/propose/knowledge_pair.json")

            with open(pairs_path, "r", encoding="utf-8") as f:
                raw_pairs = json.load(f)
            if not isinstance(raw_pairs, list):
                raise ValueError("knowledge_pair.json must be a JSON list")

            prepared_items: List[Tuple[int, Dict]] = []

            for original_index, pair in enumerate(raw_pairs):
                if not isinstance(pair, dict):
                    continue
                prepared_items.append((original_index, pair))

            _log("load_pairs", "success", {"pairs_path": str(pairs_path), "num_pairs_raw": len(raw_pairs), "num_pairs_grouped": len(prepared_items)})

            _build_ideas_cache(
                file_name,
                config,
                generator,
                prepared_items,
                ideas_path,
                teacher_instruction,
                reference_graph,
            )

        if run_generate:
            if not ideas_path.exists():
                raise FileNotFoundError("Question ideas cache not found. Run step 'ideas' first or provide process/{file}/generator/question_ideas.json")

            generated_count = _generate_qa_from_ideas_cache(
                file_name=file_name,
                config=config,
                generator=generator,
                ideas_path=ideas_path,
                output_dir=output_dir,
            )

            _log("generator_system", "completed", {"generated_count": generated_count, "ideas_path": str(ideas_path), "output_dir": str(output_dir), "concurrent_workers": int(config.concurrent_workers)})
            return output_dir

        _log("generator_system", "completed", {"ideas_path": str(ideas_path), "output_dir": str(output_dir)})
        return ideas_path if ideas_path.exists() else output_dir

    except Exception as e:
        _save_generator_errors(config.process_dir, file_name, {"ideas": [], "questions": [], "system_error": str(e)})
        _log("generator_system", "error", {"error": str(e), "ideas_path": str(ideas_path), "output_dir": str(output_dir)})
        return output_dir if output_dir.exists() else ideas_path if ideas_path.exists() else None


def run_generator_system_combine(
    file_name: str,
    config: Config,
    selected_steps: Optional[Set[str]] = None,
    teacher_instruction: str = "",
    combination_size: int = 3,
) -> Optional[Path]:
    """
    System 3: Generator (Combine variant) - Generate Q&A for knowledge combinations of size 3 or 4.

    Args:
        combination_size: Number of knowledge points per combination (3 or 4).
    """
    if combination_size not in (3, 4):
        raise ValueError(f"combination_size must be 3 or 4, got {combination_size}")

    knowledge_keys = ["knowledge", "related_knowledge"] + [f"knowledge_{i}" for i in range(3, combination_size + 1)]

    process_file_dir = Path(config.process_dir)
    pairs_path = process_file_dir / "propose" / "knowledge_pair.json"
    generator_dir = process_file_dir / "generator"
    ideas_path = generator_dir / "question_ideas.json"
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

    steps = selected_steps
    run_ideas = "ideas" in steps
    run_generate = "generate" in steps

    _log("generator_system_combine", "started", {
        "steps": sorted(list(steps)),
        "pairs_path": str(pairs_path),
        "combination_size": combination_size,
        "teacher_instruction": bool(teacher_instruction),
    })

    try:
        generator = GeneratorAgent(config.agent3_config)
        teacher_instruction = teacher_instruction.strip()
        reference_graph_value = getattr(config, "reference_graph", "")
        reference_graph_path = Path(reference_graph_value) if reference_graph_value else Path(config.process_dir) / "graph" / "draft.json"
        reference_graph = load_graph(reference_graph_path) if reference_graph_path.exists() else None

        if run_ideas:
            if not pairs_path.exists():
                raise FileNotFoundError(
                    "Knowledge combinations not found. Run step 'propose' first or provide "
                    "process/{file}/propose/knowledge_pair.json"
                )

            try:
                with open(pairs_path, "r", encoding="utf-8") as f:
                    raw_pairs = json.load(f)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid knowledge_pair.json at {pairs_path}: {e}") from e
            if not isinstance(raw_pairs, list):
                raise ValueError("knowledge_pair.json must be a JSON list")

            prepared_items: List[Tuple[int, Dict]] = []

            for original_index, pair in enumerate(raw_pairs):
                if not isinstance(pair, dict):
                    continue
                prepared_items.append((original_index, pair))

            _log("load_pairs", "success", {
                "pairs_path": str(pairs_path),
                "num_pairs_raw": len(raw_pairs),
                "num_pairs_grouped": len(prepared_items),
            })

            _build_ideas_cache_combine(
                file_name,
                config,
                generator,
                prepared_items,
                ideas_path,
                teacher_instruction,
                reference_graph,
                knowledge_keys,
                combination_size,
            )

        if run_generate:
            if not ideas_path.exists():
                raise FileNotFoundError(
                    "Question ideas cache not found. Run step 'ideas' first or provide "
                    "process/{file}/generator/question_ideas.json"
                )

            generated_count = _generate_qa_from_ideas_cache_combine(
                file_name=file_name,
                config=config,
                generator=generator,
                ideas_path=ideas_path,
                output_dir=output_dir,
                knowledge_keys=knowledge_keys,
            )

            _log("generator_system_combine", "completed", {
                "generated_count": generated_count,
                "ideas_path": str(ideas_path),
                "output_dir": str(output_dir),
                "concurrent_workers": int(config.concurrent_workers),
            })
            return output_dir

        _log("generator_system_combine", "completed", {
            "ideas_path": str(ideas_path),
            "output_dir": str(output_dir),
        })
        return ideas_path if ideas_path.exists() else output_dir

    except Exception as e:
        _save_generator_errors(config.process_dir, file_name, {
            "ideas": [],
            "questions": [],
            "system_error": str(e),
        })
        _log("generator_system_combine", "error", {
            "error": str(e),
            "ideas_path": str(ideas_path),
            "output_dir": str(output_dir),
        })
        return output_dir if output_dir.exists() else ideas_path if ideas_path.exists() else None
