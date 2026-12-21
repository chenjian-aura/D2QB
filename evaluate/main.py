from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parent.parent))

from evaluate.metric import (
    compute_correctness,
    compute_diversity_metrics,
    compute_human_alignment,
    evaluate_pearson,
    evaluate_relevance,
    evaluate_token_efficiency,
)
from evaluate.metric.alignment import _alignment_metrics, refresh_reflect_knowledge_pair
from evaluate.metric.utils import pairs_path_for
from evaluate.preprocess import prepare_artifacts
from evaluate.metric.graph import _graph_metrics


def _str2bool(value: str) -> bool:
    return str(value).lower() in {"1", "true", "yes", "y"}


def _output_path(result_dir: str, experiment_name: str) -> Path:
    return Path(result_dir) / experiment_name / f"eval_{experiment_name}.txt"


def _validate_input_document(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Input document not found: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Input document is not a file: {path}")


def _safe_metric(report: Dict[str, Any], key: str, fn, *args, **kwargs) -> None:
    try:
        report[key] = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        report.setdefault("errors", {})[key] = {
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }


def _graph_paths(
    experiment_name: str,
    process_dir: str,
    human_graph_path: str,
    llm_graph_path: str,
) -> tuple[str, str]:
    human_path = human_graph_path or str(Path(process_dir) / experiment_name / "graph" / "human_graph.json")
    if llm_graph_path:
        llm_path = llm_graph_path
    else:
        graph_dir = Path(process_dir) / experiment_name / "graph"
        llm_path = str(graph_dir / "graph.json")
        if not Path(llm_path).exists() and (graph_dir / "draft.json").exists():
            llm_path = str(graph_dir / "draft.json")
    return human_path, llm_path


def _question_metrics_from_args(
    experiment_name: str,
    process_dir: str,
    output_dir: str,
    args: argparse.Namespace,
    human_graph_path: str,
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    if _str2bool(args.run_correctness):
        if not args.judge_url or not args.judge_key:
            raise ValueError("Correctness evaluation requires judge api url/key")
        summary["correctness"] = compute_correctness(
            experiment_name=experiment_name,
            judge_api_url=args.judge_url,
            judge_api_key=args.judge_key,
            judge_model_name=args.judge_model,
            judge_temperature=args.judge_temp,
            process_dir=process_dir,
            output_dir=output_dir,
            max_workers=args.correctness_workers,
            result_dir=args.result_dir,
        )
    if _str2bool(args.run_diversity):
        summary["diversity"] = compute_diversity_metrics(
            file_name=experiment_name,
            process_dir=process_dir,
            output_dir=output_dir,
            eval_mode=args.eval_mode,
            human_graph_path=human_graph_path,
            result_dir=args.result_dir,
            sentence_bert_model_path=args.sentence_bert_model_path,
            threshold=args.threshold,
        )
    if _str2bool(args.run_human):
        if not args.rubric_path:
            raise ValueError("Human alignment evaluation requires --rubric_path")
        if not args.human_url or not args.human_key:
            raise ValueError("Human alignment evaluation requires human api url/key")
        summary["human_alignment"] = compute_human_alignment(
            experiment_name=experiment_name,
            rubric_path=args.rubric_path,
            api_url=args.human_url,
            api_key=args.human_key,
            model_name=args.human_model,
            temperature=args.human_temp,
            output_dir=output_dir,
            max_workers=args.human_workers,
            result_dir=args.result_dir,
        )
    return summary


def _reflect_pairs_path(experiment_name: str, result_dir: str, process_dir: str) -> Path:
    # Relevance is tuple-level, so use the normalized tuples rather than the
    # C(n, 2)-expanded views written by graph alignment.
    return pairs_path_for(process_dir, experiment_name)


def _relevance_metrics(
    experiment_name: str,
    process_dir: str,
    result_dir: str,
    human_graph_path: str,
    llm_graph_path: str,
    alignment_path: str = "",
    **kwargs,
) -> Dict[str, Any]:
    pairs_path = _reflect_pairs_path(experiment_name, result_dir, process_dir)
    return evaluate_relevance(
        str(pairs_path),
        process_dir=process_dir,
        result_dir=result_dir,
        experiment_name=experiment_name,
        human_graph_path=human_graph_path,
        llm_graph_path=llm_graph_path,
        alignment_path=alignment_path,
    )


def _pearson_metrics(
    experiment_name: str,
    process_dir: str,
    result_dir: str,
    human_graph_path: str,
    llm_graph_path: str,
    alignment_path: str = "",
    **kwargs,
) -> Dict[str, Any]:
    stats_path = Path(process_dir) / experiment_name / "log" / "knowledge_pair_stats.json"
    return evaluate_pearson(
        str(stats_path),
        process_dir=process_dir,
        result_dir=result_dir,
        experiment_name=experiment_name,
        human_graph_path=human_graph_path,
        llm_graph_path=llm_graph_path,
        alignment_path=alignment_path,
    )


def _token_efficiency_metrics(experiment_name: str, process_dir: str, output_dir: str, result_dir: str) -> Dict[str, Any]:
    result = evaluate_token_efficiency(experiment_name, process_dir=process_dir, output_dir=output_dir, result_dir=result_dir)
    return {
        "file_name": result.file_name,
        "total_tokens": result.total_tokens,
        "question_count": result.question_count,
        "avg_tokens_per_question": result.avg_tokens_per_question,
    }


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified evaluation runner")
    parser.add_argument("--experiment_name", "--filename", dest="experiment_name", required=True)
    parser.add_argument("--input_file_path", default="", help="Input document path, validated before metrics run")
    parser.add_argument("--process_dir", default="process")
    parser.add_argument("--output_dir", default="output")
    parser.add_argument("--result_dir", default="result")
    parser.add_argument("--eval_mode", default="pipeline", choices=["pipeline", "baseline"])
    parser.add_argument("--human_graph_path", default="")
    parser.add_argument("--llm_graph_path", default="")
    parser.add_argument("--alignment_path", default="")
    parser.add_argument("--use_llm_alignment", default="true", choices=["true", "false"], help="Whether to use LLM-based alignment mapping")
    parser.add_argument("--threshold", type=float, default=0.0, help="Threshold for ideal pair density calculation")
    parser.add_argument("--sentence_bert_model_path", default="", help="Path to Sentence-BERT model (e.g., all-MiniLM-L6-v2)")

    parser.add_argument("--run_question", default="true")
    parser.add_argument("--run_relevance", default="true")
    parser.add_argument("--run_alignment", default="true")
    parser.add_argument("--run_graph", default="true")
    parser.add_argument("--run_pearson", default="true")
    parser.add_argument("--run_token_efficiency", default="true")

    parser.add_argument("--run_correctness", default="true")
    parser.add_argument("--run_diversity", default="true")
    parser.add_argument("--run_human", default="true")

    parser.add_argument("--rubric_path", default="")
    parser.add_argument("--judge_url", default="")
    parser.add_argument("--judge_key", default="")
    parser.add_argument("--judge_model", default="")
    parser.add_argument("--judge_temp", type=float, default=0)
    parser.add_argument("--human_url", default="")
    parser.add_argument("--human_key", default="")
    parser.add_argument("--human_model", default="")
    parser.add_argument("--human_temp", type=float, default=0)
    parser.add_argument("--correctness_workers", type=int, default=10, help="Thread count for correctness evaluation")
    parser.add_argument("--human_workers", type=int, default=10, help="Thread count for human alignment evaluation")

    return parser


def main() -> None:
    args = create_parser().parse_args()
    experiment_name = args.experiment_name
    process_dir = args.process_dir
    output_dir = args.output_dir
    result_dir = args.result_dir

    if args.input_file_path:
        _validate_input_document(Path(args.input_file_path))

    human_graph_path, llm_graph_path = _graph_paths(
        experiment_name,
        process_dir,
        args.human_graph_path,
        args.llm_graph_path,
    )
    use_llm_alignment = _str2bool(args.use_llm_alignment)

    prepare_artifacts(experiment_name, process_dir=process_dir, graph_path=llm_graph_path)

    report: Dict[str, Any] = {"experiment_name": experiment_name}
    alignment_enabled = _str2bool(args.run_alignment)
    graph_enabled = _str2bool(args.run_graph)
    alignment_source_path = args.alignment_path
    if graph_enabled and not alignment_enabled and not alignment_source_path:
        print("Graph evaluation requires --alignment_path when --run_alignment is false")
        sys.exit(1)

    if alignment_source_path and not use_llm_alignment:
        refresh_reflect_knowledge_pair(
            alignment_source_path,
            human_graph_path,
            result_dir=result_dir,
            experiment_name=experiment_name,
            process_dir=process_dir,
        )

    if alignment_enabled:
        _safe_metric(
            report,
            "alignment",
            _alignment_metrics,
            experiment_name,
            process_dir,
            human_graph_path,
            llm_graph_path,
            alignment_source_path,
            use_llm_alignment,
            result_dir,
            args.judge_url,
            args.judge_key,
            args.judge_model,
            args.judge_temp,
        )
    if graph_enabled:
        _safe_metric(
            report,
            "graph",
            _graph_metrics,
            experiment_name,
            process_dir,
            human_graph_path,
            llm_graph_path,
            alignment_source_path,
            use_llm_alignment,
            result_dir,
            args.judge_url,
            args.judge_key,
            args.judge_model,
            args.judge_temp,
        )
    if _str2bool(args.run_relevance):
        _safe_metric(report, "relevance", _relevance_metrics, experiment_name, process_dir, result_dir, human_graph_path, llm_graph_path, alignment_source_path)
    if _str2bool(args.run_pearson):
        _safe_metric(report, "pearson", _pearson_metrics, experiment_name, process_dir, result_dir, human_graph_path, llm_graph_path, alignment_source_path)
    if _str2bool(args.run_question):
        _safe_metric(report, "question", _question_metrics_from_args, experiment_name, process_dir, output_dir, args, human_graph_path)
    if _str2bool(args.run_token_efficiency):
        _safe_metric(report, "token_efficiency", _token_efficiency_metrics, experiment_name, process_dir, output_dir, result_dir)

    report_path = _output_path(result_dir, experiment_name)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    report_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
