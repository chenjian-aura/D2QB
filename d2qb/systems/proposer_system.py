import json
import traceback
from pathlib import Path
from typing import Dict, Iterable, Optional

from config import Config

from utils import generate_knowledge_pairs, load_graph, log_step
from utils.preference_manager import load_text


def _iter_reference_ids(pair: Dict) -> Iterable[str]:
    source_ids = pair.get("source_ids")
    if isinstance(source_ids, list):
        for sid in source_ids:
            if isinstance(sid, str):
                yield sid
        return
    # backward compat: fallback to old keys
    source_id = pair.get("source_id")
    related_id = pair.get("related_id")
    if isinstance(source_id, str):
        yield source_id
    if isinstance(related_id, str) and related_id != source_id:
        yield related_id


def _build_subtopic_stats_json(
    graph,
    knowledge_pairs,
) -> Dict:
    subtopics = []
    for node_id, attrs in graph.nodes(data=True):
        if isinstance(attrs, dict) and attrs.get("node_type") == "Subtopic":
            subtopics.append(
                {
                    "id": node_id,
                    "name": attrs.get("name", node_id),
                    "importance": float(attrs.get("importance", 0.0) or 0.0),
                }
            )

    pair_counts: Dict[str, int] = {item["id"]: 0 for item in subtopics}
    for pair in knowledge_pairs:
        if not isinstance(pair, dict):
            continue
        for rid in _iter_reference_ids(pair):
            if rid in pair_counts:
                pair_counts[rid] += 1

    total_pairs = len(knowledge_pairs)
    items = []
    for item in sorted(subtopics, key=lambda x: x["importance"], reverse=True):
        count = pair_counts.get(item["id"], 0)
        ratio = (count / total_pairs) if total_pairs > 0 else 0.0
        items.append(
            {
                "id": item["id"],
                "name": item["name"],
                "importance": item["importance"],
                "pair_count": count,
                "pair_ratio": ratio,
            }
        )

    return {
        "total_pairs": total_pairs,
        "items": items,
    }


def run_proposer_system(file_name: str, config: Config) -> Optional[Path]:
    """
    System 2: Proposer - Generate knowledge pairs.
    """
    process_dir = Path(config.process_dir)
    graph_path = process_dir / "graph" / "graph.json"
    propose_dir = process_dir / "propose"
    log_dir = process_dir / "log"
    propose_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    def _log(step: str, status: str, details: Optional[Dict] = None) -> None:
        log_step(
            file_name,
            step,
            status,
            details,
            process_dir=config.process_dir,
            verbose=config.verbose,
        )

    _log("proposer_system", "started", {})

    try:
        if not graph_path.exists():
            _log("proposer_system", "error", {"error": "Graph not found"})
            return None

        graph = load_graph(graph_path)
        subtopic_count = sum(
            1
            for _, attrs in graph.nodes(data=True)
            if isinstance(attrs, dict) and attrs.get("node_type") == "Subtopic"
        )
        question_multiplier = int(config.question_multiplier)
        final_num_questions = subtopic_count * question_multiplier

        _log(
            "load_graph",
            "success",
            {
                "subtopic_count": subtopic_count,
                "question_multiplier": question_multiplier,
                "final_num_questions": final_num_questions,
            },
        )

        threshold = getattr(config, "threshold", 0.4)
        teacher_instruction = ""
        selection_requestion = ""
        if getattr(config, "request_file", ""):
            request_path = Path(config.request_file)
            if request_path.exists():
                teacher_instruction = request_path.read_text(encoding="utf-8").strip()
        selection_path = process_dir / "requirement" / "selection.txt"
        if selection_path.exists():
            selection_requestion = load_text(selection_path)
        knowledge_pairs = generate_knowledge_pairs(
            graph,
            total_questions=final_num_questions,
            top_p=0.8,
            temperature=0.5,
            threshold=threshold,
            related_selection_mode=getattr(config, "related_selection_mode", "top_p_temperature"),
            tuple_size=getattr(config, "knowledge_tuple_size", 2),
            selection_agent_config=getattr(config, "selection_agent_config", None),
            teacher_instruction=teacher_instruction,
            selection_requestion=selection_requestion,
            file_name=file_name,
            process_dir=config.process_dir,
        )
        pairs_path = propose_dir / "knowledge_pair.json"
        with open(pairs_path, "w", encoding="utf-8") as f:
            json.dump(knowledge_pairs, f, indent=2, ensure_ascii=False)

        stats_json_path = log_dir / "knowledge_pair_stats.json"
        stats_payload = _build_subtopic_stats_json(graph, knowledge_pairs)
        with open(stats_json_path, "w", encoding="utf-8") as f:
            json.dump(stats_payload, f, indent=2, ensure_ascii=False)

        _log(
            "proposer_system",
            "completed",
            {
                "num_pairs": len(knowledge_pairs),
                "pairs_path": str(pairs_path),
                "subtopic_count": subtopic_count,
                "question_multiplier": question_multiplier,
                "final_num_questions": final_num_questions,
                "stats_json_path": str(stats_json_path),
                "request_dir": str(propose_dir / "request"),
            },
        )

        return pairs_path

    except Exception as e:
        _log("proposer_system", "error", {"error": str(e), "traceback": traceback.format_exc()})
        return None
