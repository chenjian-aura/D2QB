from __future__ import annotations
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
from .client import LLMClient
from .utils import _extract_knowledge_list, load_json_file, load_question_records, pairs_path_for, save_json
QA_SYSTEM_PROMPT = 'You are given a question along with its reference answer and analysis. Please verify the following items:\n1. Whether the question itself is reasonable.Do not reject a question solely because of minor imprecisions in wording that are clearly resolved by the standard conventions of the related subfield.\n2. Whether the reference answerare accurate.\n3. Whether the format is standardized: ensure valid answers or evaluation criteria be attached.\n\nReturn true only when all above requirements are fully satisfied. If any requirement fails to be met, return false together with a concise reason.\n\nStrictly output JSON format only without any extra content:\n{\n  "qa_validness": true/false,\n  "reason": "Fill in specific reason if invalid, leave blank if valid"\n}'
QA_USER_PROMPT = '# Given Question and Answer\n{content}'
KNOWLEDGE_PAIR_SYSTEM_PROMPT = 'You are a professional exam setter assessing whether a given knowledge list (one or more elements) is acceptable.\n\n- One element: automatically return true.\n- Two or more elements: verify the combination has sound pedagogical logic and meaningful connections — not forced or arbitrary.\n\nStrictly output JSON format only without any extra content:\nOutput format: {"knowledge_pair_validness": true/false}\n'
KNOWLEDGE_PAIR_USER_PROMPT = '# the given knowledge list\n{knowledge_content}'

def _normalize_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {'true', '1', 'yes', 'y'}
    return False

def _extract_block(text: str, marker: str) -> str:
    if not text:
        return ''
    if marker not in text:
        return ''
    after = text.split(marker, 1)[1]
    next_markers = ['\n--knowledge--\n', '\n--related_knowledge--\n']
    for next_marker in next_markers:
        if next_marker in after:
            after = after.split(next_marker, 1)[0]
    return after.strip()

def _build_qa_content(record: Dict) -> str:
    question_content = str(record.get('question_content', '') if record.get('question_content', '') else '').strip()
    reference_answer = str(record.get('reference_answer_and_analysis', '') if record.get('reference_answer_and_analysis', '') else '').strip()
    return '\n'.join((part for part in [question_content, reference_answer] if part))

def _resolve_knowledge_list(record: Dict) -> List[str]:
    """Return all knowledge points in the record (supports 1..N points)."""
    knowledge_list = record.get('knowledge_list')
    if isinstance(knowledge_list, list):
        points = [str(point).strip() for point in knowledge_list if str(point).strip()]
        if points:
            return points

    points: List[str] = []
    for key in ('knowledge', 'related_knowledge', 'knowledge_3', 'knowledge_4'):
        value = str(record.get(key, '') or '').strip()
        if value:
            points.append(value)
    if points:
        return points

    raw_text = str(record.get('raw_text', '') or '')
    return _extract_knowledge_list(raw_text)

def _resolve_knowledge_fields(record: Dict) -> Tuple[str, str]:
    points = _resolve_knowledge_list(record)
    return (points[0] if len(points) > 0 else '', points[1] if len(points) > 1 else '')

def _build_knowledge_content(record: Dict) -> str:
    return '\n'.join(_resolve_knowledge_list(record))

def _knowledge_key(value: str) -> str:
    """Normalize a knowledge point for identity comparison (case/whitespace-insensitive)."""
    return ' '.join(str(value).split()).casefold()

def _is_identical_knowledge_pair(record: Dict) -> bool:
    """A list whose knowledge points are all identical is trivially valid."""
    points = _resolve_knowledge_list(record)
    return bool(points) and len({_knowledge_key(point) for point in points}) == 1

def _is_single_knowledge_point(record: Dict) -> bool:
    """A list with exactly one knowledge point is valid by definition."""
    return len(_resolve_knowledge_list(record)) == 1

def _load_knowledge_pair_records(process_dir: Path, experiment_name: str) -> List[Dict[str, str]]:
    path = pairs_path_for(process_dir, experiment_name)
    data = load_json_file(path, [])
    if not isinstance(data, list):
        return []
    records: List[Dict[str, str]] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        points = item.get('knowledge_list')
        if not (isinstance(points, list) and points):
            points = [str(item.get(key, '') or '').strip() for key in ('knowledge', 'related_knowledge', 'knowledge_3', 'knowledge_4')]
            points = [point for point in points if point]
        records.append({'file': f'pair_{index}.json', 'stem': f'pair_{index}', 'path': str(path), 'question_content': '', 'reference_answer_and_analysis': '', 'assessment_point_explanation': '', 'knowledge': points[0] if len(points) > 0 else '', 'related_knowledge': points[1] if len(points) > 1 else '', 'knowledge_list': [str(point) for point in points], 'raw_text': '', 'source': 'knowledge_pair'})
    return records

JUDGE_ATTEMPT_MODES: Tuple[Dict, ...] = (
    {'label': 'reasoning-low', 'max_tokens': 8192, 'extra_body': {'reasoning': {'effort': 'low'}}},
    {'label': 'reasoning-low-retry', 'max_tokens': 8192, 'extra_body': {'reasoning': {'effort': 'low'}}},
    {'label': 'thinking-disabled', 'max_tokens': 4096, 'extra_body': {'thinking': {'type': 'disabled'}}},
    {'label': 'thinking-disabled-retry', 'max_tokens': 4096, 'extra_body': {'thinking': {'type': 'disabled'}}},
)

def _parse_verdict(judge_client: LLMClient, text: str, expected_key: str) -> Tuple[Optional[bool], Dict]:
    parsed = judge_client.parse_json_output(text)
    if isinstance(parsed, dict) and expected_key in parsed:
        return (_normalize_bool(parsed[expected_key]), parsed)
    match = re.search(f'"{re.escape(expected_key)}"\\s*:\\s*(true|false)', text or '', re.I)
    if match:
        value = match.group(1).lower() == 'true'
        reason = re.search('"reason"\\s*:\\s*"([^"]*)', text or '')
        return (value, {expected_key: value, 'reason': reason.group(1) if reason else '', 'recovered_by': 'regex'})
    return (None, parsed if isinstance(parsed, dict) else {})

def _call_judge(judge_client: LLMClient, system_prompt: str, user_prompt: str, expected_key: str) -> Tuple[Optional[bool], Dict, str, str]:
    last_text = ''
    for attempt, mode in enumerate(JUDGE_ATTEMPT_MODES, 1):
        try:
            judge_response = judge_client.complete(prompt=user_prompt, system=system_prompt, max_tokens=mode['max_tokens'], extra_body=mode['extra_body'])
        except RuntimeError:
            if attempt < len(JUDGE_ATTEMPT_MODES):
                time.sleep(min(attempt, 3))
            continue
        judged_text = str(judge_response.get('content') or '')
        last_text = judged_text
        valid, parsed = _parse_verdict(judge_client, judged_text, expected_key)
        if valid is not None:
            return (valid, parsed, judged_text, mode['label'])
        if attempt < len(JUDGE_ATTEMPT_MODES):
            time.sleep(min(attempt, 3))
    return (None, {}, last_text, 'failed')

def _evaluate_record(record: Dict, judge_client: LLMClient, evaluation_source: str='output') -> Tuple[Dict, bool, bool, bool]:
    qa_content = _build_qa_content(record)
    qa_validness = False
    qa_judged = False
    qa_parsed: Dict = {}
    qa_raw = ''
    qa_mode = ''
    if evaluation_source == 'output':
        if qa_content:
            verdict, qa_parsed, qa_raw, qa_mode = _call_judge(judge_client, QA_SYSTEM_PROMPT, QA_USER_PROMPT.format(content=qa_content), 'qa_validness')
            if verdict is None:
                qa_parsed = dict(qa_parsed or {})
                qa_parsed.setdefault('skipped', 'judge returned no verdict after retries; item excluded from QA accuracy')
            else:
                qa_validness = verdict
                qa_judged = True
        else:
            qa_parsed = {'skipped': 'question content is empty; item excluded from QA accuracy'}
    else:
        qa_parsed = {'skipped': 'knowledge_pair evaluation source'}

    knowledge_content = _build_knowledge_content(record)
    knowledge_pair_validness = False
    knowledge_pair_judged = False
    knowledge_parsed: Dict = {}
    knowledge_raw = ''
    knowledge_mode = ''
    if not knowledge_content:
        knowledge_parsed = {'skipped': 'no knowledge points; item excluded from pair accuracy'}
    elif _is_identical_knowledge_pair(record):
        # The two knowledge points are the same; the combination is trivially correct,
        # so skip the judge call instead of asking the LLM to validate it.
        knowledge_pair_validness = True
        knowledge_pair_judged = True
        knowledge_parsed = {'knowledge_pair_validness': True, 'skipped': 'knowledge == related_knowledge'}
    elif _is_single_knowledge_point(record):
        # The metric's own rule: one knowledge point is automatically valid.
        knowledge_pair_validness = True
        knowledge_pair_judged = True
        knowledge_parsed = {'knowledge_pair_validness': True, 'skipped': 'single knowledge point'}
    else:
        verdict, knowledge_parsed, knowledge_raw, knowledge_mode = _call_judge(judge_client, KNOWLEDGE_PAIR_SYSTEM_PROMPT, KNOWLEDGE_PAIR_USER_PROMPT.format(knowledge_content=knowledge_content), 'knowledge_pair_validness')
        if verdict is None:
            knowledge_parsed = dict(knowledge_parsed or {})
            knowledge_parsed.setdefault('skipped', 'judge returned no verdict after retries; item excluded from pair accuracy')
        else:
            knowledge_pair_validness = verdict
            knowledge_pair_judged = True

    if evaluation_source != 'output':
        final_validness = knowledge_pair_validness
        final_judged = knowledge_pair_judged
    else:
        final_validness = qa_validness and knowledge_pair_validness
        final_judged = qa_judged and knowledge_pair_judged
    item = {'file': record.get('file', ''), 'question_content': record.get('question_content', ''), 'reference_answer_and_analysis': record.get('reference_answer_and_analysis', ''), 'knowledge': record.get('knowledge', ''), 'related_knowledge': record.get('related_knowledge', ''), 'knowledge_list': _resolve_knowledge_list(record), 'qa_validness': qa_validness, 'knowledge_pair_validness': knowledge_pair_validness, 'final_validness': final_validness, 'qa_judged': qa_judged, 'knowledge_pair_judged': knowledge_pair_judged, 'final_judged': final_judged, 'qa_judge_mode': qa_mode, 'knowledge_pair_judge_mode': knowledge_mode, 'qa_raw_response': qa_raw, 'knowledge_pair_raw_response': knowledge_raw, 'qa_parsed': qa_parsed, 'knowledge_pair_parsed': knowledge_parsed}
    return (item, qa_validness, knowledge_pair_validness, final_validness)

def compute_correctness(experiment_name: str, judge_api_url: str, judge_api_key: str, judge_model_name: str='', judge_temperature: float=0.2, process_dir: str='process', output_dir: str='output', max_workers: int=10, result_dir: str='result') -> Dict:
    process_root = Path(process_dir)
    output_root = Path(output_dir)
    records = load_question_records(output_root / experiment_name)
    evaluation_source = 'output'
    has_meaningful_output = any((str(record.get('question_content', '') if record.get('question_content', '') else '').strip() if str(record.get('question_content', '') if record.get('question_content', '') else '').strip() else str(record.get('reference_answer_and_analysis', '') if record.get('reference_answer_and_analysis', '') else '').strip() for record in records))
    if not records if not records else not has_meaningful_output:
        print('Output is empty; falling back to knowledge_pair for validity evaluation')
        records = _load_knowledge_pair_records(process_root, experiment_name)
        evaluation_source = 'knowledge_pair'
    judge_client = LLMClient(
        judge_api_url,
        judge_api_key,
        model_name=judge_model_name,
        temperature=judge_temperature,
        reasoning={"effort": "low"},
    )
    items: List[Dict] = []
    qa_valid_true = 0
    knowledge_valid_true = 0
    final_valid_true = 0
    qa_judged_count = 0
    knowledge_judged_count = 0
    final_judged_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for item, qa_validness, knowledge_pair_validness, final_validness in tqdm(executor.map(lambda record: _evaluate_record(record, judge_client, evaluation_source), records), total=len(records), desc='Evaluating correctness……'):
            if item.get('qa_judged'):
                qa_judged_count += 1
                if qa_validness:
                    qa_valid_true += 1
            if item.get('knowledge_pair_judged'):
                knowledge_judged_count += 1
                if knowledge_pair_validness:
                    knowledge_valid_true += 1
            if item.get('final_judged'):
                final_judged_count += 1
                if final_validness:
                    final_valid_true += 1
            items.append(item)
    total = len(records)
    qa_accuracy = qa_valid_true / qa_judged_count if qa_judged_count else 0.0
    knowledge_pair_accuracy = knowledge_valid_true / knowledge_judged_count if knowledge_judged_count else 0.0
    final_accuracy = final_valid_true / final_judged_count if final_judged_count else 0.0
    summary = {'experiment_name': experiment_name, 'evaluation_source': evaluation_source, 'question_count': total, 'qa_validness_judged_count': qa_judged_count, 'knowledge_pair_validness_judged_count': knowledge_judged_count, 'final_validness_judged_count': final_judged_count, 'qa_validness_correct_count': qa_valid_true, 'knowledge_pair_validness_correct_count': knowledge_valid_true, 'final_validness_correct_count': final_valid_true, 'qa_validness_accuracy': qa_accuracy, 'knowledge_pair_validness_accuracy': knowledge_pair_accuracy, 'final_validness_accuracy': final_accuracy}
    detail = {'items': items}
    save_json(Path(result_dir) / experiment_name / 'details' / 'correctness.json', detail)
    return summary
