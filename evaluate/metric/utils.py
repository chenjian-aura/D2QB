from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
_SECTION_RE = re.compile('^#{1,2}\\s+(Question Content|Reference Answer and Analysis|Assessment Point Explanation)\\s*$', re.MULTILINE)

def list_question_files(output_dir: Path) -> List[Path]:
    if not output_dir.exists():
        return []

    def _sort_key(path: Path):
        if path.stem.isdigit():
            return (0, int(path.stem), path.name)
        return (1, path.stem, path.name)
    return sorted(output_dir.glob('*.txt'), key=_sort_key)

def parse_question_file(text: str) -> Dict[str, str]:
    sections = {'Question Content': '', 'Reference Answer and Analysis': '', 'Assessment Point Explanation': ''}
    matches = list(_SECTION_RE.finditer(text if text else ''))
    if not matches:
        return sections
    for idx, match in enumerate(matches):
        title = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections[title] = text[start:end].strip()
    return sections

def _extract_trailing_marker_value(text: str, marker: str) -> str:
    pattern = f'(?ms)^--{re.escape(marker)}--\\s*\\n(.*?)(?=\\n--[A-Za-z0-9_]+--\\s*\\n|\\Z)'
    match = re.search(pattern, text if text else '')
    if not match:
        return ''
    return match.group(1).strip()

def _extract_numbered_knowledge(text: str) -> List[str]:
    """Extract --knowledge_1--, --knowledge_2--, ... in numeric order."""
    pattern = re.compile(r'^--knowledge_(\d+)--\s*\n(.*?)(?=\n--[A-Za-z][A-Za-z0-9_]*--\s*\n|\Z)', re.MULTILINE | re.DOTALL)
    indexed = []
    for match in pattern.finditer(text if text else ''):
        try:
            index = int(match.group(1))
        except ValueError:
            continue
        value = match.group(2).strip()
        if value:
            indexed.append((index, value))
    indexed.sort(key=lambda item: item[0])
    return [value for _, value in indexed]


def _extract_knowledge_list(text: str) -> List[str]:
    """Extract knowledge points from either output convention.

    Method convention:  --knowledge_1-- / --knowledge_2-- / ...
    Baseline convention: --knowledge-- / --related_knowledge-- / --knowledge_3-- / --knowledge_4--
    """
    if not text:
        return []

    numbered = _extract_numbered_knowledge(text)
    has_first = re.search(r'^--knowledge_1--\s*$', text, re.MULTILINE) is not None
    if numbered and has_first:
        return numbered

    points: List[str] = []
    for marker in ('knowledge', 'related_knowledge'):
        value = _extract_trailing_marker_value(text, marker)
        if value:
            points.append(value)
    points.extend(numbered)
    return points


def load_question_records(output_dir: Path) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    for path in list_question_files(output_dir):
        content = path.read_text(encoding='utf-8')
        sections = parse_question_file(content)
        knowledge_list = _extract_knowledge_list(content)
        records.append({
            'file': path.name,
            'stem': path.stem,
            'path': str(path),
            'question_content': sections.get('Question Content', ''),
            'reference_answer_and_analysis': sections.get('Reference Answer and Analysis', ''),
            'assessment_point_explanation': sections.get('Assessment Point Explanation', ''),
            'knowledge': knowledge_list[0] if len(knowledge_list) > 0 else '',
            'related_knowledge': knowledge_list[1] if len(knowledge_list) > 1 else '',
            'knowledge_list': knowledge_list,
            'raw_text': content,
        })
    return records

def pairs_path_for(process_root: Path, experiment_name: str) -> Path:
    """Prefer the normalized evaluation copy produced by ``evaluate/preprocess.py``."""
    propose_dir = Path(process_root) / experiment_name / 'propose'
    normalized = propose_dir / 'knowledge_pair_eval.json'
    if normalized.exists():
        return normalized
    return propose_dir / 'knowledge_pair.json'


def knowledge_points_of(record: Dict) -> List[str]:
    """Return the knowledge-point names of a pair/tuple record."""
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
    return points


def source_ids_of(record: Dict) -> List[str]:
    """Return the graph node IDs of a pair/tuple record."""
    source_ids = record.get('source_ids')
    if isinstance(source_ids, list):
        ids = [str(node_id).strip() for node_id in source_ids if str(node_id).strip()]
        if ids:
            return ids
    ids = []
    for key in ('source_id', 'related_id'):
        value = str(record.get(key, '') or '').strip()
        if value:
            ids.append(value)
    return ids


def expand_pair_records(pairs: Iterable[Dict]) -> List[Dict]:
    """Expand every n-way knowledge tuple into its C(n, 2) pair views.

    Pair-level metrics (graph similarity, pair-type density, alignment) operate on
    two endpoints, so an n-way tuple contributes one view per unordered pair.
    Records with fewer than two points are passed through unchanged.
    """
    expanded: List[Dict] = []
    for record in pairs:
        if not isinstance(record, dict):
            continue
        names = knowledge_points_of(record)
        ids = source_ids_of(record)
        if len(names) < 2 and len(ids) < 2:
            expanded.append(dict(record))
            continue
        count = max(len(names), len(ids))
        names = names + [''] * (count - len(names))
        ids = ids + [''] * (count - len(ids))
        for left in range(count):
            for right in range(left + 1, count):
                view = dict(record)
                view.update({
                    'knowledge': names[left],
                    'related_knowledge': names[right],
                    'source_id': ids[left],
                    'related_id': ids[right],
                    'knowledge_list': [names[left], names[right]],
                    'source_ids': [ids[left], ids[right]],
                })
                expanded.append(view)
    return expanded


def load_json_file(path: Path, default):
    if not path.exists():
        return default
    with path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    return data if data is not None else default

def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def pairwise(iterable: Iterable):
    items = list(iterable)
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            yield (i, j, items[i], items[j])

def _extract_block_value(block: str, key: str) -> str:
    match = re.search(f'{re.escape(key)}\\s*[:：]\\s*(.*)', block, re.I)
    if not match:
        return ''
    return match.group(1).strip()

def extract_section_body(text: str, section_name: str) -> str:
    sections = parse_question_file(text)
    return (sections.get(section_name, '') if sections.get(section_name, '') else '').strip()

def parse_assessment_point_explanation(text: str) -> List[Tuple[str, str]]:
    """Extract (knowledge_point, excerpt) pairs from an assessment section."""
    content = (text if text else '').strip()
    if not content:
        return []
    blocks = re.split('(?=^【[^】]+】)', content, flags=re.MULTILINE)
    items: List[Tuple[str, str]] = []
    for block in blocks:
        block = block.strip()
        if not block.startswith('【'):
            continue
        header_match = re.match('^【([^】]+)】\\s*[:：]?\\s*', block)
        if not header_match:
            continue
        knowledge_point = header_match.group(1).strip()
        body = block[header_match.end():].strip()
        excerpt = ''
        excerpt_match = re.search('Excerpt from Reference Answer\\s*[:：]\\s*(.*)', body, re.I)
        if excerpt_match:
            excerpt = excerpt_match.group(1).strip()
        else:
            excerpt = _extract_block_value(body, '- Excerpt from Reference Answer')
        if not excerpt:
            continue
        excerpt = excerpt.split('\n')[0].strip()
        excerpt = excerpt.strip().strip('"\'“”')
        items.append((knowledge_point, excerpt))
    return items

def load_question_ideas(process_dir: Path, file_name: str) -> List[Dict]:
    path = process_dir / file_name / 'generator' / 'question_ideas.json'
    data = load_json_file(path, [])
    return data if isinstance(data, list) else []
