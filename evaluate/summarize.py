#!/usr/bin/env python3
"""Summarize eval_*.txt results under evaluate/result/ into a single CSV.

Usage: cd evaluate && python summarize.py
Output: evaluate/result/summary.csv
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


RESULT_DIR = Path(__file__).resolve().parent / "result"
OUTPUT_CSV = RESULT_DIR / "summary.csv"

COLUMNS = [
    "Experiment",
    "Task",
    "Model",
    "Count",
    "Knowledge Pair Count",
    "Mapped Pair Dedup Count",
    "Pearson Coefficient",
    "llm graph pearson",
    "relevance",
    "important knowledge coverage",
    "knowledge pair diversity",
    "mapped pair type diversity",
    "scenario diversity",
    "exam focus diversity",
    "question diversity",
    "question generation idea diversity",
    "critique question diversity",
    "question bert diversity",
    "scene bert diversity",
    "idea bert diversity",
    "critique bert diversity",
    "knowledge acc",
    "question acc",
    "final acc",
    "graph node jaccard",
    "graph edge jaccard",
    "graph weighted jaccard",
    "graph sv",
    "graph se",
    "graph stotal",
    "avg_kp",
    "coverage",
    "KCS",
    "alignment",
]


def _safe_float(value: Any, decimals: int = 8) -> str:
    """Safely convert to a fixed-decimal string. Returns "N/A" on failure."""
    if value is None:
        return "N/A"
    try:
        num = float(value)
        return f"{num:.{decimals}f}"
    except (TypeError, ValueError):
        return "N/A"


def _safe_get(data: dict, *keys: str, default: Any = None) -> Any:
    """Safely access a value in a nested dict via the given key sequence."""
    current = data
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key, default)
    return current


def _infer_task_model(experiment_name: str) -> tuple[str, str]:
    """Infer task type and model name from the experiment name."""
    name_lower = experiment_name.lower()
    task = "N/A"
    model = "N/A"

    if "d2q" in name_lower:
        task = "d2q"
        model = "deepseek"
    elif "baseline" in name_lower:
        task = "baseline"
        if "gemini" in name_lower:
            model = "gemini"
        elif "gpt" in name_lower:
            model = "gpt"
        elif "deepseek" in name_lower:
            model = "deepseek"
    elif "ablation" in name_lower:
        task = "ablation"
        if "gemini" in name_lower:
            model = "gemini"
        elif "gpt" in name_lower:
            model = "gpt"
        elif "deepseek" in name_lower:
            model = "deepseek"

    return task, model


def _load_eval_file(eval_path: Path) -> Optional[Dict]:
    """Load an eval_*.txt summary JSON file."""
    if not eval_path.exists():
        return None
    try:
        with eval_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _discover_experiments() -> List[Dict]:
    """Discover all experiments and return a list of summary data dicts."""
    experiments: List[Dict] = []
    if not RESULT_DIR.exists():
        return experiments

    for subdir in sorted(RESULT_DIR.iterdir()):
        if not subdir.is_dir():
            continue
        # Look for eval_{name}.txt
        eval_candidates = list(subdir.glob("eval_*.txt"))
        if not eval_candidates:
            continue
        eval_path = eval_candidates[0]
        data = _load_eval_file(eval_path)
        if data is None:
            continue
        experiments.append({
            "experiment_name": data.get("experiment_name", subdir.name),
            "data": data,
            "result_subdir": subdir,
        })
    return experiments


def _load_detail_json(subdir: Path, filename: str) -> Optional[Dict]:
    """Load a JSON file from the details/ subdirectory of a result folder."""
    detail_path = subdir / "details" / filename
    if not detail_path.exists():
        return None
    try:
        with detail_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _extract_row(exp_name: str, data: Dict, result_subdir: Path) -> Dict[str, str]:
    """Extract a single CSV row from the summary data of one experiment."""
    task, model = _infer_task_model(exp_name)

    # question_count
    question_count = _safe_get(data, "question", "diversity", "question_count")
    if question_count is None or question_count == 0:
        question_count = _safe_get(data, "question", "correctness", "question_count")
    if question_count is None or question_count == 0:
        correctness_detail = _load_detail_json(result_subdir, "correctness.json")
        if isinstance(correctness_detail, dict):
            items = correctness_detail.get("items", [])
            question_count = len(items) if isinstance(items, list) else 0
    if question_count is None:
        question_count = 0
    question_count_str = str(question_count) if question_count else "0"

    # knowledge point pair count: diversity.pair_type_count (LLM, deduplicated)
    pair_type_count = _safe_get(data, "question", "diversity", "pair_type_count", default=0)
    if not pair_type_count:
        pair_type_count = _safe_get(data, "relevance", "pair_count", default=0)
    pair_count_str = str(pair_type_count) if pair_type_count else "0"

    # mapped pair dedup count: diversity.mapped_pair_type_count
    mapped_pair_type_count = _safe_get(data, "question", "diversity", "mapped_pair_type_count", default=0)
    mapped_pair_count_str = str(mapped_pair_type_count) if mapped_pair_type_count else "0"

    # pearson coefficient
    pearson = _safe_get(data, "pearson", "importance_question_count_pearson")

    # llm graph pearson
    llm_graph_pearson = _safe_get(data, "pearson", "llm_importance_question_count_pearson")

    # relevance: mean_rho_ij
    relevance_val = _safe_get(data, "relevance", "mean_rho_ij")

    # important knowledge coverage: pair_importance_sum
    importance_coverage = _safe_get(data, "relevance", "pair_importance_sum")

    # diversity metrics
    diversity = _safe_get(data, "question", "diversity", default={})
    # fallback to details/diversity.json if diversity data is not in eval output
    if not isinstance(diversity, dict) or not diversity:
        diversity_detail = _load_detail_json(result_subdir, "diversity.json")
        if isinstance(diversity_detail, dict):
            diversity = diversity_detail.get("summary", diversity_detail)
        if not isinstance(diversity, dict):
            diversity = {}
    pair_type_density = diversity.get("pair_type_density") if isinstance(diversity, dict) else None
    mapped_pair_type_density = diversity.get("mapped_pair_type_density") if isinstance(diversity, dict) else None
    scene_diversity = diversity.get("scene_diversity_score") if isinstance(diversity, dict) else None
    exam_focus_diversity = diversity.get("knowledgepoint_exam_focus_diversity_score") if isinstance(diversity, dict) else None
    question_diversity = diversity.get("question_text_diversity_score") if isinstance(diversity, dict) else None
    idea_diversity = diversity.get("question_generation_idea_diversity_score") if isinstance(diversity, dict) else None
    critique_diversity = diversity.get("critique_question_diversity_score") if isinstance(diversity, dict) else None

    # bert semantic diversity metrics
    question_bert_diversity = diversity.get("question_text_semantic_diversity_score") if isinstance(diversity, dict) else None
    scene_bert_diversity = diversity.get("scene_semantic_diversity_score") if isinstance(diversity, dict) else None
    idea_bert_diversity = diversity.get("question_generation_idea_semantic_diversity_score") if isinstance(diversity, dict) else None
    critique_bert_diversity = diversity.get("critique_question_semantic_diversity_score") if isinstance(diversity, dict) else None

    # correctness metrics
    correctness = _safe_get(data, "question", "correctness", default={})
    knowledge_acc = correctness.get("knowledge_pair_validness_accuracy") if isinstance(correctness, dict) else None
    question_acc = correctness.get("qa_validness_accuracy") if isinstance(correctness, dict) else None
    final_acc = correctness.get("final_validness_accuracy") if isinstance(correctness, dict) else None
    # fallback to details/correctness.json if acc data is not in eval output
    if knowledge_acc is None and question_acc is None and final_acc is None:
        correctness_detail = _load_detail_json(result_subdir, "correctness.json")
        if isinstance(correctness_detail, dict):
            items = [it for it in correctness_detail.get("items", []) if isinstance(it, dict)]
            if items:
                # Only judged items count toward accuracy; unjudged items (empty
                # question text, exhausted judge retries) are excluded.
                qa_judged = [it for it in items if it.get("qa_judged", True)]
                pair_judged = [it for it in items if it.get("knowledge_pair_judged", True)]
                final_judged = [it for it in items if it.get("final_judged", True)]
                knowledge_acc = (sum(1 for it in pair_judged if it.get("knowledge_pair_validness") is True) / len(pair_judged)
                                 if pair_judged else None)
                question_acc = (sum(1 for it in qa_judged if it.get("qa_validness") is True) / len(qa_judged)
                                if qa_judged else None)
                final_acc = (sum(1 for it in final_judged if it.get("final_validness") is True) / len(final_judged)
                             if final_judged else None)

    # graph metrics
    graph = _safe_get(data, "graph", default={})
    node_jaccard = graph.get("node_jaccard") if isinstance(graph, dict) else None
    edge_jaccard = graph.get("edge_jaccard") if isinstance(graph, dict) else None
    # weighted jaccard: from weighted_graph_metrics only; "N/A" if absent
    weighted_jaccard = None
    if isinstance(graph, dict):
        wgm = graph.get("weighted_graph_metrics")
        if isinstance(wgm, dict):
            wj = wgm.get("weighted_jaccard")
            if isinstance(wj, dict):
                weighted_jaccard = wj.get("global_weighted_jaccard")
    # sv / se / stotal: read directly from the graph top-level dict
    sv = graph.get("sv") if isinstance(graph, dict) else None
    se = graph.get("se") if isinstance(graph, dict) else None
    stotal = graph.get("stotal") if isinstance(graph, dict) else None

    # KCS metrics
    avg_kp_val = diversity.get("avg_kp") if isinstance(diversity, dict) else None
    coverage_val = diversity.get("coverage") if isinstance(diversity, dict) else None
    kcs_val = diversity.get("kcs") if isinstance(diversity, dict) else None

    # human alignment: prefer eval, fallback to details
    alignment_val = _safe_get(data, "question", "human_alignment", "mean_final_score")
    if alignment_val is None:
        alignment_detail = _load_detail_json(result_subdir, "human_alignment.json")
        if isinstance(alignment_detail, dict):
            alignment_val = _safe_get(alignment_detail, "summary", "mean_final_score")

    return {
        "Experiment": exp_name,
        "Task": task,
        "Model": model,
        "Count": question_count_str,
        "Knowledge Pair Count": pair_count_str,
        "Mapped Pair Dedup Count": mapped_pair_count_str,
        "Pearson Coefficient": _safe_float(pearson),
        "llm graph pearson": _safe_float(llm_graph_pearson),
        "relevance": _safe_float(relevance_val),
        "important knowledge coverage": _safe_float(importance_coverage),
        "knowledge pair diversity": _safe_float(pair_type_density),
        "mapped pair type diversity": _safe_float(mapped_pair_type_density),
        "scenario diversity": _safe_float(scene_diversity),
        "exam focus diversity": _safe_float(exam_focus_diversity),
        "question diversity": _safe_float(question_diversity),
        "question generation idea diversity": _safe_float(idea_diversity),
        "critique question diversity": _safe_float(critique_diversity),
        "question bert diversity": _safe_float(question_bert_diversity),
        "scene bert diversity": _safe_float(scene_bert_diversity),
        "idea bert diversity": _safe_float(idea_bert_diversity),
        "critique bert diversity": _safe_float(critique_bert_diversity),
        "knowledge acc": _safe_float(knowledge_acc),
        "question acc": _safe_float(question_acc),
        "final acc": _safe_float(final_acc),
        "graph node jaccard": _safe_float(node_jaccard),
        "graph edge jaccard": _safe_float(edge_jaccard),
        "graph weighted jaccard": _safe_float(weighted_jaccard),
        "graph sv": _safe_float(sv),
        "graph se": _safe_float(se),
        "graph stotal": _safe_float(stotal),
        "avg_kp": _safe_float(avg_kp_val, decimals=4),
        "coverage": _safe_float(coverage_val, decimals=4),
        "KCS": _safe_float(kcs_val, decimals=4),
        "alignment": _safe_float(alignment_val, decimals=4),
    }


def main() -> None:
    experiments = _discover_experiments()
    if not experiments:
        print("No experiment eval files found. Exiting.")
        return

    rows = [_extract_row(exp["experiment_name"], exp["data"], exp["result_subdir"]) for exp in experiments]

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUTPUT_CSV}")

    for row in rows:
        print(" | ".join(f"{col}={row[col]}" for col in COLUMNS[:5]))
        print("   " + " | ".join(f"{col}={row[col]}" for col in COLUMNS[5:10]))
        print("   " + " | ".join(f"{col}={row[col]}" for col in COLUMNS[10:15]))
        print("   " + " | ".join(f"{col}={row[col]}" for col in COLUMNS[15:20]))
        print("   " + " | ".join(f"{col}={row[col]}" for col in COLUMNS[20:25]))
        print("   " + " | ".join(f"{col}={row[col]}" for col in COLUMNS[25:30]))
        print("   " + " | ".join(f"{col}={row[col]}" for col in COLUMNS[30:]))
        print()


if __name__ == "__main__":
    main()
