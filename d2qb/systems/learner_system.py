import json
import traceback
from pathlib import Path
from typing import Dict, Optional, Set

from tqdm import tqdm

from agent import EvaluatorAgent, ReaderAgent
from config import Config
from utils import (
    create_graph,
    load_chunks,
    load_graph,
    log_step,
    save_chunks,
    save_graph,
    split_document,
)


LEARNER_STEPS = ["chunk", "read", "graph", "evaluate"]


def _notes_path(process_dir: Path) -> Path:
    return process_dir / "graph" / "notes.json"


def _load_notes(notes_path: Path) -> Dict[str, list]:
    if not notes_path.exists():
        return {}
    with open(notes_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _save_notes(notes: Dict[str, list], notes_path: Path) -> None:
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    with open(notes_path, "w", encoding="utf-8") as f:
        json.dump(notes, f, indent=2, ensure_ascii=False)


def _load_request_text(requirement_dir: Path, name: str, fallback: str = "") -> str:
    path = requirement_dir / name
    if not path.exists():
        return fallback
    return path.read_text(encoding="utf-8").strip()


def run_learner_system(
    file_name: str,
    config: Config,
    input_path: Optional[Path] = None,
    selected_steps: Optional[Set[str]] = None,
) -> Optional[Path]:
    """
    System 1: Learner - Extract knowledge from document.
    """
    process_root = Path(config.process_dir)
    process_dir = process_root
    chunk_dir = process_dir / "chunk"
    graph_dir = process_dir / "graph"
    requirement_dir = process_dir / "requirement"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)

    def _log(step: str, status: str, details: Optional[Dict] = None) -> None:
        log_step(
            file_name,
            step,
            status,
            details,
            process_dir=config.process_dir,
            verbose=config.verbose,
        )

    steps = selected_steps or set(LEARNER_STEPS)
    run_chunk = "chunk" in steps
    run_read = "read" in steps
    run_graph = "graph" in steps
    run_evaluate = "evaluate" in steps

    draft_path = graph_dir / "draft.json"
    graph_path = graph_dir / "graph.json"
    notes_path = _notes_path(process_dir)
 

    _log("learner_system", "started", {"steps": sorted(list(steps))})

    try:
        chunks = None
        all_notes: Dict[str, list] = {}
        note_request = _load_request_text(requirement_dir, "note.txt")
        teacher_instructions = open(config.request_file, "r", encoding="utf-8").read().strip() if config.request_file else ""

        if run_chunk:
            if input_path is None or not input_path.exists():
                raise FileNotFoundError("Input file is required for step 'chunk' and was not found")

            with open(input_path, "r", encoding="utf-8") as f:
                document = f.read()

            chunks = split_document(
                document,
                chunk_size=config.chunk_size,
                overlap=config.chunk_overlap,
                strategy=config.chunk_strategy,
            )
            save_chunks(chunks, chunk_dir)
            _log(
                "split_document",
                "success",
                {
                    "num_chunks": len(chunks),
                    "chunk_strategy": config.chunk_strategy,
                    "chunk_dir": str(chunk_dir),
                },
            )

        if run_read:
            if chunks is None:
                loaded_chunks = load_chunks(chunk_dir)
                if not loaded_chunks:
                    raise FileNotFoundError(
                        "No chunk files found. Run step 'chunk' first or provide existing chunks in process/{file}/chunk"
                    )
                chunks = [item.get("content", "") for item in loaded_chunks]

            reader = ReaderAgent(config.reader_agent_config)
            for i, chunk_content in enumerate(tqdm(chunks, desc="reading_chunks")):
                chunk_id = f"chunk_{i}"
                try:
                    prev_notes = all_notes.get(f"chunk_{i-1}", []) if i > 0 else []
                    last_note = json.dumps(prev_notes[-1] if prev_notes else "", ensure_ascii=False)
                    notes = reader.take_note(
                        text=chunk_content,
                        last_note=last_note,
                        file_name=file_name,
                        process_dir=config.process_dir,
                        teacher_instruction=teacher_instructions,
                        note_request=note_request
                    )
                    all_notes[chunk_id] = notes
                    _log(f"reader_{chunk_id}", "success", {"notes": len(notes)})
                except Exception as e:
                    _log(f"reader_{chunk_id}", "error", {"error": str(e), "traceback": traceback.format_exc()})

            if not all_notes:
                raise RuntimeError("Reader produced no notes")

            _save_notes(all_notes, notes_path)
            _log("reader", "success", {"num_chunks": len(all_notes), "notes_path": str(notes_path)})

        if run_graph:
            if not all_notes:
                all_notes = _load_notes(notes_path)
            if not all_notes:
                raise FileNotFoundError(
                    "No notes found. Run step 'read' first or provide process/{file}/graph/notes.json"
                )

            draft_graph = create_graph(
                all_notes,
                file_name=file_name,
                process_dir=config.process_dir,
                verbose=config.verbose,
            )
            save_graph(draft_graph, draft_path)
            _log("graph_generator", "success", {"draft_path": str(draft_path)})

        if run_evaluate:
            if run_graph:
                draft_graph = load_graph(draft_path)
            else:
                if not draft_path.exists():
                    raise FileNotFoundError(
                        "Draft graph not found. Run step 'graph' first or provide process/{file}/graph/draft.json"
                    )
                draft_graph = load_graph(draft_path)

            evaluator = EvaluatorAgent(config.evaluate_agent_config)
            importance_request = _load_request_text(requirement_dir, "importance.txt")
            relevance_request = _load_request_text(requirement_dir, "relevance.txt")
            try:
                weighted_graph = evaluator.weight_graph(
                    draft_graph,
                    file_name=file_name,
                    process_dir=config.process_dir,
                    alpha=config.alpha,
                    beta=config.beta,
                    gamma=config.gamma,
                    importance_request=importance_request,
                    relevance_request=relevance_request,
                    teacher_instructions=teacher_instructions,
                    lambda_weight=config.lambda_weight,
                )
            except Exception as e:
                _log("evaluator", "error", {"error": str(e), "traceback": traceback.format_exc(), "fallback": "use_draft_graph"})
                weighted_graph = draft_graph

            save_graph(weighted_graph, graph_path)
            _log("evaluator", "success", {"graph_path": str(graph_path)})

        if graph_path.exists():
            _log("learner_system", "completed", {"graph_path": str(graph_path)})
            return graph_path

        if draft_path.exists():
            _log("learner_system", "completed", {"draft_path": str(draft_path)})
            return draft_path

        _log("learner_system", "completed", {"status": "no_output"})
        return None

    except Exception as e:
        _log("learner_system", "error", {"error": str(e), "traceback": traceback.format_exc()})
        return None
