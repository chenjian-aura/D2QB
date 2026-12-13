import json
from pathlib import Path
from typing import Dict
from agent import AnalyzeAgent
from config import Config
import re


def load_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def _save_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text or "", encoding="utf-8")
    return path



def analyze_teacher_request(
    file_name: str,
    config: Config,
    analyzer: AnalyzeAgent,
    requirement_dir: Path,
    teacher_instruction: str,
) -> Dict[str, Path]:
    if not teacher_instruction.strip():
        raise ValueError("request_file is required and must not be empty")

    examiner_ideology = analyzer.build_examiner_ideology(teacher_instruction, file_name=file_name, process_dir=config.process_dir)

    ideology_parts = [part.strip() for part in re.split(r"(?=## )", examiner_ideology) if part.strip()]
    note_ideology = ideology_parts[0] if len(ideology_parts) > 0 else ""
    weight_ideology = ideology_parts[1] if len(ideology_parts) > 1 else ""
    generate_ideology = ideology_parts[2] if len(ideology_parts) > 2 else ""

    note_text = analyzer.build_note_requirement(
        teacher_instruction,
        note_ideology,
        file_name=file_name,
        process_dir=config.process_dir,
    )
    weight_text = analyzer.build_weight_requirement(
        teacher_instruction,
        weight_ideology,
        file_name=file_name,
        process_dir=config.process_dir,
    )
    generation_text = analyzer.build_generation_requirement(
        teacher_instruction,
        generate_ideology,
        file_name=file_name,
        process_dir=config.process_dir,
    )
    selection_text = analyzer.build_selection_requirement(
        teacher_instruction,
        weight_ideology,
        file_name=file_name,
        process_dir=config.process_dir,
    )

    weight_parts = [part.strip() for part in re.split(r"(?=## ?\d.)", weight_text) if part.strip()]
    importance_text = weight_parts[-2] 
    relevance_text = weight_parts[-1]

    paths = {
        "ideology": _save_text(requirement_dir / "ideology.txt", examiner_ideology),
        "note": _save_text(requirement_dir / "note.txt", note_text),
        "importance_request": _save_text(requirement_dir / "importance.txt", importance_text),
        "relevance_request": _save_text(requirement_dir / "relevance.txt", relevance_text),
        "generation": _save_text(requirement_dir / "generation.txt", generation_text),
        "selection": _save_text(requirement_dir / "selection.txt", selection_text),
    }
    _save_text(requirement_dir / "analysis.json", json.dumps({
        "raw_request_text": teacher_instruction,
        "ideology": examiner_ideology,
        "note_ideology": note_ideology,
        "weight_ideology": weight_ideology,
        "generate_ideology": generate_ideology,
        "note": note_text,
        "weight_text": weight_text,
        "generation": generation_text,
        "selection": selection_text,
    }, ensure_ascii=False, indent=2))
    return paths
