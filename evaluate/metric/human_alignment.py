from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple
from tqdm import tqdm

from .client import LLMClient
from .utils import load_question_records, save_json

DEFAULT_RUBRIC_PATH = ''


def _dim_mean(dim_scores: dict) -> float:
    """Compute the mean of sub-items within a dimension. Sub-item values should be 0 or 1."""
    if not isinstance(dim_scores, dict) or not dim_scores:
        return 0.0
    vals = [v for v in dim_scores.values() if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else 0.0


def _evaluate_record(system_prompt: str, record: Dict, client: LLMClient) -> Tuple[str, Dict]:
    """Evaluate a single question record. Returns (file_stem, item)."""
    user_prompt = f'# input question content\n{record.get("raw_text", "")}'
    response = client.complete(prompt=user_prompt, system=system_prompt)
    content = response.get('content', '')
    parsed = client.parse_json_output(content)
    if not isinstance(parsed, dict):
        parsed = {}

    # Auto-discover top-level dimension keys (any value that is a dict is treated as a dimension)
    dim_keys = [k for k, v in parsed.items() if isinstance(v, dict)]
    dim_avgs = {}
    for key in dim_keys:
        dim_avgs[key] = _dim_mean(parsed.get(key, {}))

    final_score = sum(dim_avgs.values()) / len(dim_avgs) if dim_avgs else 0.0

    item = {
        'file': record.get('file', ''),
        'model_output': parsed,
        'dimension_scores': dim_avgs,
        'final_score': final_score,
    }
    return (Path(record.get('file', '')).stem, item)


def compute_human_alignment(
    experiment_name: str,
    rubric_path: str,
    api_url: str,
    api_key: str,
    model_name: str = '',
    temperature: float = 0.2,
    output_dir: str = 'output',
    max_workers: int = 10,
    result_dir: str = 'result',
) -> Dict:
    rubric = Path(rubric_path).read_text(encoding='utf-8').strip()
    if not rubric:
        raise ValueError('Rubric content is empty.')
    records = load_question_records(Path(output_dir) / experiment_name)
    client = LLMClient(
        api_url,
        api_key,
        model_name=model_name,
        temperature=temperature,
        reasoning={"effort": "low"},
    )

    items: Dict[str, Dict] = {}
    final_scores: List[float] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_evaluate_record, rubric, record, client) for record in records]
        for future in tqdm(as_completed(futures), total=len(futures), desc='Evaluating human alignment'):
            file_stem, item = future.result()
            items[file_stem] = item
            final_scores.append(float(item['final_score']))

    mean_final = mean(final_scores) if final_scores else 0.0

    summary = {
        'experiment_name': experiment_name,
        'rubric_path': rubric_path,
        'question_count': len(records),
        'mean_final_score': mean_final,
    }
    save_json(Path(result_dir) / experiment_name / 'details' / 'human_alignment.json', {'summary': summary, 'items': items})
    return summary
