#!/usr/bin/env python3
"""
Multi-Agent Document-to-Question Pipeline
"""

import argparse
import sys
import traceback
from pathlib import Path
from typing import Dict, Set, Tuple

from config import Config
from systems import run_analyze_system, run_generator_system, run_learner_system, run_proposer_system
from utils.logger import load_token_summary, reset_token_logs, summarize_token_usage

STEP_ORDER = ["analyze", "chunk", "read", "graph", "evaluate", "propose", "ideas", "generate"]
SYSTEM_STEPS = {
    "analyze_system": {"analyze"},
    "reader_system": {"chunk", "read", "graph", "evaluate"},
    "propose_system": {"propose"},
    "generate_system": {"ideas", "generate"},
}


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-Agent Document-to-Question Pipeline")
    parser.add_argument("--input_file_path", required=True, help="Input file name or absolute/relative path")
    parser.add_argument("--request_file", required=True, help="Path to a file containing raw user request text")
    parser.add_argument("--config_file", required=True, help="Configuration JSON path")
    parser.add_argument("--experiment_name", default="", help="Namespace for process and output directories")
    parser.add_argument("--analyze_system", default="true", help="Whether to run analyze system")
    parser.add_argument("--reader_system", default="true", help="Whether to run reader system")
    parser.add_argument("--propose_system", default="true", help="Whether to run propose system")
    parser.add_argument("--generate_system", default="true", help="Whether to run generate system")
    parser.add_argument("--critique", default=None, help="Whether to run critique after generation")
    parser.add_argument("--memory", default=None, help="Whether to use history idea memory in generation (default: true)")
    parser.add_argument("--resume", default=None, help="Whether to skip already-generated questions and resume from where it left off (default: false)")
    parser.add_argument("--steps", nargs="*", help="Explicit steps to run, e.g. --steps analyze chunk read. Overrides system flags.")
    parser.add_argument("--question_multiplier", "--question_multiper", dest="question_multiplier", type=int, default=None, help="Number of questions to generate per idea")
    parser.add_argument("--threshold", type=float, default=0.4, help="Threshold for relevance matrix filtering")
    parser.add_argument(
        "--related_selection_mode",
        default=None,
        choices=["top_p_temperature", "top_p_random", "top_p_llm_selection"],
        help="Mode used to select related_knowledge in proposer system",
    )
    parser.add_argument(
        "--knowledge_tuple_size",
        type=int,
        default=None,
        help="Number of knowledge points per tuple (2=pair, 3=triple, 4=quad). Default: 2",
    )
    return parser


def resolve_input_file(input_arg: str, input_dir: str) -> Tuple[str, Path]:
    given = Path(input_arg)
    if given.exists():
        resolved = given
    else:
        stem = given.stem if given.suffix else input_arg
        resolved = Path(input_dir) / f"{stem}.txt"

    file_name = resolved.stem
    return file_name, resolved


def normalize_steps(raw_steps) -> Set[str]:
    steps = set(raw_steps or [])
    invalid = sorted([s for s in steps if s not in STEP_ORDER])
    if invalid:
        raise ValueError(f"Invalid step(s): {invalid}. Allowed: {STEP_ORDER}")
    return steps


def derive_requested_steps(config: Config) -> Set[str]:
    explicit_steps = normalize_steps(config.steps)
    if explicit_steps:
        return explicit_steps

    requested = set()
    if config.analyze_system:
        requested.update(SYSTEM_STEPS["analyze_system"])
    if config.reader_system:
        requested.update(SYSTEM_STEPS["reader_system"])
    if config.propose_system:
        requested.update(SYSTEM_STEPS["propose_system"])
    if config.generate_system:
        requested.update(SYSTEM_STEPS["generate_system"])
    return requested


def _print_token_summary(summary: Dict) -> None:
    if not isinstance(summary, dict) or not summary:
        return

    total_tokens = int(summary.get("total_tokens", 0) or 0)
    total_prompt = int(summary.get("total_prompt_tokens", 0) or 0)
    total_completion = int(summary.get("total_completion_tokens", 0) or 0)
    print(f"Token summary: total={total_tokens}, prompt={total_prompt}, completion={total_completion}")

    by_agent = summary.get("by_agent", {})
    if isinstance(by_agent, dict) and by_agent:
        print("Token by agent:")
        sorted_agents = sorted(
            by_agent.items(),
            key=lambda kv: float(kv[1].get("total_tokens", 0) or 0),
            reverse=True,
        )
        for agent_name, stats in sorted_agents:
            agent_tokens = int(stats.get("total_tokens", 0) or 0)
            ratio = float(stats.get("ratio", 0.0) or 0.0)
            calls = int(stats.get("calls", 0) or 0)
            print(f"  - {agent_name}: {agent_tokens} tokens ({ratio:.2%}), calls={calls}")


def main() -> None:
    parser = create_parser()
    args = parser.parse_args()
    config = Config.from_args(args)
    if hasattr(args, "experiment_name") and args.experiment_name:
        config.experiment_name = args.experiment_name

    request_path = Path(args.request_file)
    if not request_path.exists():
        print(f"Request file not found: {request_path}")
        sys.exit(1)
    config.request_file = str(request_path)

    reset_token_logs()

    try:
        requested_steps = derive_requested_steps(config)
    except ValueError as e:
        print(str(e))
        sys.exit(1)

    file_name, input_path = resolve_input_file(args.input_file_path, config.input_dir)
    experiment_name = config.experiment_name
    config.experiment_name = experiment_name
    config.process_dir = str(Path(config.process_dir) / experiment_name)
    config.output_dir = str(Path(config.output_dir) / experiment_name)

    if "chunk" in requested_steps and not input_path.exists():
        print(
            "Input file not found. "
            f"input_file_path={args.input_file_path}, resolved_path={input_path}. "
            "Use an existing full path, or pass a file name like chapter_3 / chapter_3.txt under input_dir."
        )
        sys.exit(1)

    print(f"Run file: {file_name}")
    print(f"Input path: {input_path}")
    print(f"Request path: {request_path}")
    print(f"Requested steps: {sorted(list(requested_steps), key=lambda x: STEP_ORDER.index(x))}")

    try:
        analyze_steps = requested_steps.intersection(SYSTEM_STEPS["analyze_system"])
        learner_steps = requested_steps.intersection(SYSTEM_STEPS["reader_system"])
        proposer_steps = requested_steps.intersection(SYSTEM_STEPS["propose_system"])
        generator_steps = requested_steps.intersection(SYSTEM_STEPS["generate_system"])

        if analyze_steps:
            out = run_analyze_system(file_name=file_name, config=config)
            if not out:
                raise RuntimeError("Analyze system failed")
            print(f"--- {Path(config.process_dir).resolve()} :: analyze system completed ---")

        if learner_steps:
            out = run_learner_system(
                file_name=file_name,
                config=config,
                input_path=input_path,
                selected_steps=learner_steps,
            )
            needs_graph = bool(learner_steps & {"read", "graph", "evaluate"})
            if not out and needs_graph:
                raise RuntimeError("Reader system failed")
            print(f"--- {Path(config.process_dir).resolve()} :: reader system completed ---")

        if proposer_steps:
            out = run_proposer_system(file_name=file_name, config=config)
            if not out:
                raise RuntimeError("Propose system failed")
            print(f"--- {Path(config.process_dir).resolve()} :: propose system completed ---")

        if generator_steps:
            out = run_generator_system(file_name=file_name, config=config, selected_steps=generator_steps)
            if not out:
                raise RuntimeError("Generate system failed")
            print(f"--- {Path(config.process_dir).resolve()} :: generate system completed ---")

        stats_path = summarize_token_usage(
            file_name,
            process_dir=config.process_dir,
            output_dir=config.output_dir,
        )
        print(f"Token stats saved to: {stats_path}")
        summary = load_token_summary(file_name, process_dir=config.process_dir)
        _print_token_summary(summary)

    except Exception as e:
        print(f"Pipeline failed: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
