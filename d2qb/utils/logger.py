import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional


_LOGGERS: Dict[str, logging.Logger] = {}
_VERBOSE_FLAGS: Dict[str, bool] = {}
_TOKEN_LOGS: Dict[str, Dict] = {}


def setup_logger(file_name: str, process_dir: str = "process", verbose: Optional[bool] = None) -> logging.Logger:
    """Setup per-file pipeline logger with console + file handlers."""
    logger_name = f"d2q.{Path(process_dir).resolve()}::{file_name}"
    if verbose is None:
        verbose_flag = _VERBOSE_FLAGS.get(logger_name, False)
    else:
        verbose_flag = bool(verbose)
        _VERBOSE_FLAGS[logger_name] = verbose_flag

    if logger_name in _LOGGERS:
        logger = _LOGGERS[logger_name]
        logger.setLevel(logging.DEBUG if verbose_flag else logging.INFO)
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler):
                handler.setLevel(logging.DEBUG if verbose_flag else logging.INFO)
        return logger


    log_dir = Path(process_dir) / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "pipeline.log"

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)

    divider = "-" * 60
    logger.info(divider)
    logger.info(f"--- {datetime.now().isoformat(sep=' ', timespec='seconds')} ---")
    logger.info(divider)

    _LOGGERS[logger_name] = logger
    return logger


def log_token_usage(
    file_name: str,
    agent_name: str,
    tokens: Dict,
    process_dir: str = "process",
) -> None:
    log_dir = Path(process_dir) / "log"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"{agent_name}.json"
    cache_key = str(log_file.resolve())

    if cache_key not in _TOKEN_LOGS:
        _TOKEN_LOGS[cache_key] = {
            "calls": [],
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
        }

    logs = _TOKEN_LOGS[cache_key]
    logs["calls"].append(
        {
            "timestamp": datetime.now().isoformat(),
            "prompt_tokens": int(tokens.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(tokens.get("completion_tokens", 0) or 0),
            "total_tokens": int(tokens.get("total_tokens", 0) or 0),
        }
    )

    logs["total_prompt_tokens"] += int(tokens.get("prompt_tokens", 0) or 0)
    logs["total_completion_tokens"] += int(tokens.get("completion_tokens", 0) or 0)
    logs["total_tokens"] += int(tokens.get("total_tokens", 0) or 0)

    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2, ensure_ascii=False)


def summarize_token_usage(
    file_name: str,
    process_dir: str = "process",
    output_dir: str = "output",
) -> Path:
    """Aggregate all token logs into token_stats.json with task-level averages."""
    log_dir = Path(process_dir) / "log"
    log_dir.mkdir(parents=True, exist_ok=True)

    token_files = [
        p
        for p in sorted(log_dir.glob("*.json"))
        if p.name not in {"errors.json", "summary.json", "token_stats.json"}
    ]

    by_agent: Dict[str, Dict[str, float]] = {}
    total_prompt = 0
    total_completion = 0
    total_tokens = 0

    for tf in token_files:
        with open(tf, "r", encoding="utf-8") as f:
            data = json.load(f)

        prompt_tokens = int(data.get("total_prompt_tokens", 0) or 0)
        completion_tokens = int(data.get("total_completion_tokens", 0) or 0)
        agent_total = int(data.get("total_tokens", 0) or 0)
        calls = len(data.get("calls", []))

        by_agent[tf.stem] = {
            "calls": calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": agent_total,
        }

        total_prompt += prompt_tokens
        total_completion += completion_tokens
        total_tokens += agent_total

    for stats in by_agent.values():
        stats["ratio"] = (stats["total_tokens"] / total_tokens) if total_tokens > 0 else 0.0
        stats["avg_tokens_per_call"] = (
            stats["total_tokens"] / stats["calls"] if stats["calls"] > 0 else 0.0
        )

    chunk_count = len(list((Path(process_dir) / "chunk").glob("chunk_*.txt")))

    pair_count = 0
    pairs_path = Path(process_dir) / "propose" / "knowledge_pair.json"
    if pairs_path.exists():
        try:
            with open(pairs_path, "r", encoding="utf-8") as f:
                pair_data = json.load(f)
            if isinstance(pair_data, list):
                pair_count = len(pair_data)
        except Exception:
            pair_count = 0

    question_count = len(list(Path(output_dir).glob("*.txt")))

    note_taker_tokens = int(by_agent.get("note_taker", {}).get("total_tokens", 0) or 0)
    idea_tokens = int(by_agent.get("generator_ideas", {}).get("total_tokens", 0) or 0) + int(
        by_agent.get("proposer_preference", {}).get("total_tokens", 0) or 0
    ) + int(by_agent.get("generator_memory_summary", {}).get("total_tokens", 0) or 0)
    qa_tokens = int(by_agent.get("generator_qa", {}).get("total_tokens", 0) or 0)

    task_level = {
        "chunk_count": chunk_count,
        "knowledge_pair_count": pair_count,
        "question_count": question_count,
        "avg_tokens_per_chunk": (note_taker_tokens / chunk_count) if chunk_count > 0 else 0.0,
        "avg_tokens_per_knowledge_pair": (idea_tokens / pair_count) if pair_count > 0 else 0.0,
        "avg_tokens_per_question": (qa_tokens / question_count) if question_count > 0 else 0.0,
    }

    summary = {
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_tokens": total_tokens,
        "by_agent": by_agent,
        "task_level": task_level,
    }

    out_path = log_dir / "token_stats.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return out_path


def reset_token_logs() -> None:
    _TOKEN_LOGS.clear()


def load_token_summary(file_name: str, process_dir: str = "process") -> Dict:
    stats_path = Path(process_dir) / "log" / "token_stats.json"
    if not stats_path.exists():
        return {}
    with open(stats_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def log_step(
    file_name: str,
    step: str,
    status: str,
    details: Optional[Dict] = None,
    process_dir: str = "process",
    verbose: Optional[bool] = None,
) -> None:
    logger = setup_logger(file_name, process_dir=process_dir, verbose=verbose)
    message = f"[{step}] {status}"
    if details:
        message += f" | {json.dumps(details, ensure_ascii=False)}"

    level = logging.ERROR if status.lower() == "error" else logging.INFO
    logger.log(level, message)
