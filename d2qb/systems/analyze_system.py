import traceback
from pathlib import Path
from typing import Dict, Optional

from agent import AnalyzeAgent
from config import Config
from utils import log_step
from utils.preference_manager import analyze_teacher_request, load_text
import re


def run_analyze_system(file_name: str, config: Config) -> Optional[Path]:
    """System 0: Analyze raw request text into downstream requirement files."""
    process_dir = Path(config.process_dir)
    requirement_dir = process_dir / "requirement"
    requirement_dir.mkdir(parents=True, exist_ok=True)
    log_dir = process_dir / "log"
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

    _log("analyze_system", "started")

    try:
        teacher_instruction = load_text(Path(config.request_file))
        if not teacher_instruction.strip():
            raise ValueError("request_file is required and must not be empty")

        _log(
            "build_examiner_ideology",
            "started",
            {"request_file": str(config.request_file)},
        )
        analyzer = AnalyzeAgent(config.analyze_agent_config)
        request_paths = analyze_teacher_request(file_name, config, analyzer, requirement_dir, teacher_instruction)
        _log(
            "build_examiner_ideology",
            "success",
            {"ideology_path": str(request_paths.get("ideology", ""))},
        )
        _log(
            "build_note_requirement",
            "success",
            {
                "note_path": str(request_paths.get("note", "")),
                "note_ideology_path": str(request_paths.get("note_ideology", "")),
            },
        )
        _log(
            "build_weight_requirement",
            "success",
            {
                "weight_ideology_path": str(request_paths.get("weight_ideology", "")),
                "importance_request_path": str(request_paths.get("importance_request", "")),
                "relevance_request_path": str(request_paths.get("relevance_request", "")),
            },
        )
        _log(
            "build_generation_requirement",
            "success",
            {
                "generation_path": str(request_paths.get("generation", "")),
                "generate_ideology_path": str(request_paths.get("generate_ideology", "")),
            },
        )
        _log(
            "build_selection_requirement",
            "success",
            {
                "selection_path": str(request_paths.get("selection", "")),
            },
        )

        _log(
            "analyze_system",
            "completed",
            {
                "requirement_dir": str(requirement_dir),
                "ideology_path": str(request_paths.get("ideology", "")),
                "note_path": str(request_paths.get("note", "")),
                "note_ideology_path": str(request_paths.get("note_ideology", "")),
                "weight_ideology_path": str(request_paths.get("weight_ideology", "")),
                "generate_ideology_path": str(request_paths.get("generate_ideology", "")),
                "importance_request_path": str(request_paths.get("importance_request", "")),
                "relevance_request_path": str(request_paths.get("relevance_request", "")),
                "generation_path": str(request_paths.get("generation", "")),
                "selection_path": str(request_paths.get("selection", "")),
            },
        )
        return requirement_dir

    except Exception as e:
        _log("analyze_system", "error", {"error": str(e), "traceback": traceback.format_exc()})
        return None
