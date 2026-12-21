from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict
from .utils import save_json

@dataclass
class TokenEfficiencyResult:
    file_name: str
    total_tokens: int
    question_count: int
    avg_tokens_per_question: float

def _load_json(path: Path) -> Dict:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}

def _collect_agent_logs(log_dir: Path) -> Dict[str, Dict[str, int]]:
    by_agent: Dict[str, Dict[str, int]] = {}
    for path in sorted(log_dir.glob('*.json')):
        if path.name in {'errors.json', 'summary.json', 'token_stats.json'}:
            continue
        data = _load_json(path)
        total_tokens = int(data.get('total_tokens', 0) if data.get('total_tokens', 0) else 0)
        prompt_tokens = int(data.get('total_prompt_tokens', 0) if data.get('total_prompt_tokens', 0) else 0)
        completion_tokens = int(data.get('total_completion_tokens', 0) if data.get('total_completion_tokens', 0) else 0)
        calls = len(data.get('calls', [])) if isinstance(data.get('calls', []), list) else 0
        by_agent[path.stem] = {'total_tokens': total_tokens, 'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens, 'calls': calls}
    return by_agent

def _count_questions(output_dir: Path, file_name: str) -> int:
    question_dir = output_dir / file_name
    if not question_dir.exists():
        return 0
    return len([p for p in question_dir.glob('*.txt') if p.is_file()])

def evaluate_token_efficiency(file_name: str, process_dir: str='process', output_dir: str='output', result_dir: str='result') -> TokenEfficiencyResult:
    log_dir = Path(process_dir) / file_name / 'log'
    question_dir = Path(output_dir)
    by_agent = _collect_agent_logs(log_dir) if log_dir.exists() else {}
    total_tokens = sum((item['total_tokens'] for item in by_agent.values()))
    question_count = _count_questions(question_dir, file_name)
    avg_tokens_per_question = total_tokens / question_count if question_count > 0 else 0.0
    save_json(Path(result_dir) / file_name / 'details' / 'token_efficiency.json', {'file_name': file_name, 'by_agent': by_agent})
    return TokenEfficiencyResult(file_name=file_name, total_tokens=total_tokens, question_count=question_count, avg_tokens_per_question=avg_tokens_per_question)
