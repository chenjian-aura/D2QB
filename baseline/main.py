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
from systems import run_generator_system, run_learner_system, run_proposer_system
from systems.proposer_system import run_proposer_system_combine
from systems.generator_system import run_generator_system_combine
from utils.logger import load_token_summary, reset_token_logs, summarize_token_usage

STEP_ORDER = ["chunk", "read", "graph", "propose", "ideas", "generate"]
SYSTEM_TO_STEPS = {
    "system1": {"chunk", "read", "graph"},
    "system2": {"propose"},
    "system3": {"ideas", "generate"},
}


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-Agent Document-to-Question Pipeline")
    parser.add_argument("--input_file_path", required=True, help="Input file name or absolute/relative path")
    parser.add_argument("--request_file", required=True, help="Path to a file containing raw user request text")
    parser.add_argument("--config_file", required=True, help="Configuration JSON path")
    parser.add_argument("--experiment_name", default="", help="Namespace for process and output directories")
    parser.add_argument("--run_system1", default="true", help="Whether to run System 1 (Chunk)")
    parser.add_argument("--run_system2", default="true", help="Whether to run System 2 (Propose)")
    parser.add_argument("--run_system3", default="true", help="Whether to run System 3 (Generate)")
    parser.add_argument("--steps", nargs="*", help="Explicit steps to run, e.g. --steps chunk read graph. Overrides system flags.")
    parser.add_argument("--question_multiplier", "--question_multiper", dest="question_multiplier", type=int, default=1, help="Number of questions to generate per idea")
    parser.add_argument("--concurrent_workers", type=int, default=4, help="Concurrency for proposer and generator")
    parser.add_argument("--knowledge_pair_total", type=int, default=20, help="Total knowledge pairs to generate")
    parser.add_argument("--combination_size", "--knowledge_tuple_size", dest="combination_size", type=int, default=2, help="Knowledge combination size: 2 (pair), 3, or 4")
    parser.add_argument("--resume", default="false", help="Resume QA generation: skip already-generated output files")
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
    if config.run_system1:
        requested.update(SYSTEM_TO_STEPS["system1"])
    if config.run_system2:
        requested.update(SYSTEM_TO_STEPS["system2"])
    if config.run_system3:
        requested.update(SYSTEM_TO_STEPS["system3"])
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
    config.reference_graph = str(Path(config.process_dir) / "graph" / "draft.json")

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
        learner_steps = requested_steps.intersection(SYSTEM_TO_STEPS["system1"])
        proposer_steps = requested_steps.intersection(SYSTEM_TO_STEPS["system2"])
        generator_steps = requested_steps.intersection(SYSTEM_TO_STEPS["system3"])

        draft_path = None

        teacher_instruction = request_path.read_text(encoding="utf-8").strip()

        if learner_steps:
            draft_path = run_learner_system(
                file_name=file_name,
                config=config,
                input_path=input_path,
                selected_steps=learner_steps,
                teacher_instruction=teacher_instruction,
            )
            needs_graph = bool(learner_steps & {"read", "graph"})
            if not draft_path and needs_graph:
                raise RuntimeError("System1 failed")
            print(f"--- {Path(config.process_dir).resolve()} :: system1 completed ---")

        if proposer_steps:
            if config.combination_size >= 3:
                out = run_proposer_system_combine(
                    file_name=file_name,
                    config=config,
                    draft_path=draft_path,
                    teacher_instruction=teacher_instruction,
                    combination_size=config.combination_size,
                )
            else:
                out = run_proposer_system(
                    file_name=file_name,
                    config=config,
                    draft_path=draft_path,
                    teacher_instruction=teacher_instruction,
                )
            if not out:
                raise RuntimeError("System2 failed")
            print(f"--- {Path(config.process_dir).resolve()} :: system2 completed ---")

        if generator_steps:
            if config.combination_size >= 3:
                out = run_generator_system_combine(
                    file_name=file_name,
                    config=config,
                    selected_steps=generator_steps,
                    teacher_instruction=teacher_instruction,
                    combination_size=config.combination_size,
                )
            else:
                out = run_generator_system(
                    file_name=file_name,
                    config=config,
                    selected_steps=generator_steps,
                    teacher_instruction=teacher_instruction,
                )
            if not out:
                raise RuntimeError("System3 failed")
            print(f"--- {Path(config.process_dir).resolve()} :: system3 completed ---")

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
