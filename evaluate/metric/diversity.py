from __future__ import annotations
import os
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import DefaultDict, Dict, Iterable, List, Set, Tuple
import networkx as nx
import numpy as np

from ._graph_utils import load_graph

from .utils import expand_pair_records, knowledge_points_of, load_json_file, pairs_path_for, load_question_ideas, load_question_records, parse_question_file, save_json
_TOKEN_RE = re.compile(r'[\w\u4e00-\u9fff]+')
DEFAULT_SENTENCE_BERT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


def _tokenize(text: str) -> List[str]:
    return [token for token in _TOKEN_RE.findall((text if text else '').lower()) if token]

def _normalize_text(value: str) -> str:
    return (value if value else '').strip()

def _first_non_empty(item: Dict, keys: Iterable[str]) -> str:
    for key in keys:
        value = _normalize_text(str(item.get(key, '') if item.get(key, '') else ''))
        if value:
            return value
    return ''

def _load_grouped_pairs(process_dir: Path, file_name: str) -> List[Dict]:
    path = pairs_path_for(process_dir, file_name)
    data = load_json_file(path, [])
    return data if isinstance(data, list) else []

def _resolve_graph_path(process_root: Path, file_name: str, graph_path: str) -> Path:
    if graph_path:
        return Path(graph_path)
    candidates = [process_root / file_name / 'graph' / 'graph.json', process_root / file_name / 'graph' / 'draft.json']
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]

def _edge_distance(_: str, __: str, attrs: Dict) -> float:
    weight = float(attrs.get('weight', 0.0) if attrs.get('weight', 0.0) else 0.0)
    return weight if weight > 0 else 1000000.0

def _load_pipeline_focus_records(process_dir: Path, file_name: str) -> List[Dict]:
    ideas = load_question_ideas(process_dir, file_name)
    records: List[Dict] = []
    for index, item in enumerate(ideas):
        records.append({
            'index': index,
            'knowledge': str(item.get('knowledge', item.get('knowledge1'))),
            'related_knowledge': str(item.get('related_knowledge', item.get('knowledge2'))),
            'knowledge_1_exam_focus': str(item.get('Knowledge 1 Exam Focus', '')),
            'knowledge_2_exam_focus': str(item.get('Knowledge 2 Exam Focus', '')),
            'scene': str(item.get('Scene', '')),
            'question_generation_idea': str(item.get('Question Generation Idea', item.get('idea', ''))),
        })
    return records

@lru_cache(maxsize=1)
def _load_sentence_bert_model(model_path: str=DEFAULT_SENTENCE_BERT_MODEL):
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_path, device='cpu')

def _semantic_similarity(text_a: str, text_b: str, model) -> float:
    embeddings = model.encode([text_a, text_b], normalize_embeddings=True, device='cpu')
    return float(np.dot(embeddings[0], embeddings[1]))

def _knowledgepoint_exam_focus_metrics(focus_groups: Dict[str, List[str]]) -> Tuple[float, List[Dict]]:
    model = _load_sentence_bert_model()
    all_similarities: List[float] = []
    details: List[Dict] = []
    for knowledge_point, texts in sorted(focus_groups.items()):
        normalized_texts = [text.strip() for text in texts if text and text.strip()]
        if len(normalized_texts) < 2:
            continue
        pair_similarities = [_semantic_similarity(left, right, model) for left, right in combinations(normalized_texts, 2)]
        if not pair_similarities:
            continue
        all_similarities.extend(pair_similarities)
        details.append({'knowledgepoint': knowledge_point, 'count': len(normalized_texts), 'mean_similarity': mean(pair_similarities)})
    return (mean(all_similarities) if all_similarities else 0.0, details)

def _sentence_bleu(candidate: List[str], references: List[List[str]], max_n: int=4) -> float:
    if not candidate or not references:
        return 0.0
    precisions: List[float] = []
    for n in range(1, max_n + 1):
        cand_ngrams = Counter((tuple(candidate[i:i + n]) for i in range(len(candidate) - n + 1)))
        cand_total = sum(cand_ngrams.values())
        if cand_total == 0:
            precisions.append(1e-09)
            continue
        max_ref_counts: Dict[Tuple[str, ...], int] = defaultdict(int)
        for ref in references:
            ref_ngrams = Counter((tuple(ref[i:i + n]) for i in range(len(ref) - n + 1)))
            for ngram, count in ref_ngrams.items():
                if count > max_ref_counts[ngram]:
                    max_ref_counts[ngram] = count
        clipped = sum((min(count, max_ref_counts[ngram]) for ngram, count in cand_ngrams.items()))
        precisions.append(clipped / cand_total if clipped > 0 else 1e-09)
    candidate_len = len(candidate)
    reference_lens = [len(ref) for ref in references if ref]
    if not reference_lens or candidate_len == 0:
        return 0.0
    closest_ref_len = min(reference_lens, key=lambda value: (abs(value - candidate_len), value))
    if candidate_len > closest_ref_len:
        bp = 1.0
    else:
        bp = math.exp(1.0 - closest_ref_len / candidate_len)
    weights = [1.0 / max_n] * max_n
    score = bp * math.exp(sum((weight * math.log(max(precision, 1e-09)) for weight, precision in zip(weights, precisions))))
    return float(score)

def _self_bleu(texts: List[str]) -> Tuple[float, List[Dict]]:
    normalized = [text.strip() for text in texts if text and text.strip()]
    if len(normalized) < 2:
        return (0.0, [])
    tokenized = [_tokenize(text) for text in normalized]
    scores: List[float] = []
    details: List[Dict] = []
    for index, candidate in enumerate(tokenized):
        references = [tokens for i, tokens in enumerate(tokenized) if i != index]
        score = _sentence_bleu(candidate, references)
        scores.append(score)
        details.append({'index': index, 'bleu': score})
    return (mean(scores) if scores else 0.0, details)

def _self_semantic_diversity(texts: List[str]) -> Tuple[float, List[Dict]]:
    """Compute pairwise semantic similarity using Sentence-BERT embeddings.

    Returns (mean_similarity, details).
    Lower mean_similarity = higher diversity.
    """
    normalized = [text.strip() for text in texts if text and text.strip()]
    if len(normalized) < 2:
        return (0.0, [{'note': 'insufficient texts for pairwise comparison', 'count': len(normalized)}])
    model = _load_sentence_bert_model()
    embeddings = model.encode(normalized, normalize_embeddings=True, device='cpu')
    similarities: List[float] = []
    n = len(normalized)
    for i in range(n):
        for j in range(i + 1, n):
            sim = float(np.dot(embeddings[i], embeddings[j]))
            similarities.append(sim)
    mean_sim = mean(similarities) if similarities else 0.0
    details = [{'pair_count': len(similarities), 'mean_similarity': mean_sim}]
    return (mean_sim, details)


def _group_question_texts(records: List[Dict]) -> Dict[str, List[str]]:
    question_groups: DefaultDict[str, List[str]] = defaultdict(list)
    for record in records:
        knowledge = _normalize_text(record.get('knowledge', ''))
        related_knowledge = _normalize_text(record.get('related_knowledge', ''))
        text = _normalize_text(record.get('question_content', ''))
        if not text:
            continue

        for concept in {knowledge, related_knowledge}:
            if concept:
                question_groups[concept].append(text)
    return dict(question_groups)

def _extract_focus_groups(records: List[Dict]) -> Dict[str, List[str]]:
    focus_groups: DefaultDict[str, List[str]] = defaultdict(list)
    for record in records:
        knowledge = record.get('knowledge', '')
        related_knowledge = record.get('related_knowledge', '')
        focus_1 = record.get('knowledge_1_exam_focus', '')
        focus_2 = record.get('knowledge_2_exam_focus', '')
        if knowledge and focus_1:
            focus_groups[knowledge].append(focus_1)
        if related_knowledge and focus_2:
            focus_groups[related_knowledge].append(focus_2)
    return dict(focus_groups)

def _scene_self_bleu(records: List[Dict]) -> Tuple[float, List[Dict]]:
    scenes = [record.get('scene', '') for record in records]
    return _self_bleu(scenes)


def _idea_self_bleu(records: List[Dict]) -> Tuple[float, List[Dict]]:
    ideas = [record.get('question_generation_idea', '') for record in records]
    return _self_bleu(ideas)


def _load_critique_question_texts(process_dir: Path, file_name: str) -> List[str]:
    critique_path = process_dir / file_name / 'critique' / 'critique.json'
    data = load_json_file(critique_path, [])
    if not isinstance(data, list):
        return []
    texts: List[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        full_text = str(item.get('question_generation', ''))
        if not full_text.strip():
            continue
        sections = parse_question_file(full_text)
        question_content = sections.get('Question Content', '').strip()
        if question_content:
            texts.append(question_content)
    return texts


def _critique_question_self_bleu(process_dir: Path, file_name: str) -> Tuple[float, List[Dict]]:
    texts = _load_critique_question_texts(process_dir, file_name)
    return _self_bleu(texts)


def _load_actual_pairs(process_root: Path, file_name: str) -> List[Tuple[str, str]]:
    pairs = expand_pair_records(_load_grouped_pairs(process_root, file_name))
    actual_pairs: List[Tuple[str, str]] = []
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        left = _normalize_text(_first_non_empty(pair, ['source_id', 'knowledge']))
        right = _normalize_text(_first_non_empty(pair, ['related_id', 'related_knowledge']))
        if not left if not left else not right:
            continue
        actual_pairs.append((left, right))
    return actual_pairs

def _normalized_pair(left: str, right: str) -> Tuple[str, str]:
    return tuple(sorted((_normalize_text(left), _normalize_text(right))))

def _load_ideal_pair_types(process_root: Path, file_name: str, graph_path: str='', threshold: float=0.0) -> List[Tuple[str, str]]:
    graph_file = _resolve_graph_path(process_root, file_name, graph_path)
    graph = load_graph(graph_file)
    subtopic_nodes = {str(node_id) for node_id, attrs in graph.nodes(data=True) if str(attrs.get('node_type', '')).lower() == 'subtopic'}
    if not subtopic_nodes:
        return []
    ideal_pairs = set()
    for source_id in subtopic_nodes:
        try:
            distances = nx.single_source_dijkstra_path_length(graph, source_id, cutoff=float(threshold), weight=_edge_distance)
        except (nx.NodeNotFound, nx.NetworkXError):
            continue
        for target_id, distance in distances.items():
            if target_id not in subtopic_nodes:
                continue
            if str(source_id) == str(target_id):
                continue
            if float(distance) > float(threshold):
                continue
            pair = _normalized_pair(str(source_id), str(target_id))
            if not pair[0] if not pair[0] else not pair[1]:
                continue
            ideal_pairs.add(pair)
    return sorted(ideal_pairs)

def _question_self_bleu_by_knowledge(question_groups: Dict[str, List[str]]) -> Tuple[float, List[Dict]]:
    group_scores: List[float] = []
    details: List[Dict] = []
    for knowledge, texts in sorted(question_groups.items()):
        count = len([text for text in texts if text and text.strip()])
        if count == 0:
            continue
        score, group_details = _self_bleu(texts)
        group_scores.append(score)
        details.append({'knowledge': knowledge, 'count': count, 'self_bleu': score, 'details': group_details})
    return (mean(group_scores) if group_scores else 0.0, details)


def _question_self_semantic_diversity_by_knowledge(question_groups: Dict[str, List[str]]) -> Tuple[float, List[Dict]]:
    group_scores: List[float] = []
    details: List[Dict] = []
    for knowledge, texts in sorted(question_groups.items()):
        count = len([text for text in texts if text and text.strip()])
        if count == 0:
            continue
        score, group_details = _self_semantic_diversity(texts)
        group_scores.append(score)
        details.append({'knowledge': knowledge, 'count': count, 'self_semantic_similarity': score, 'details': group_details})
    return (mean(group_scores) if group_scores else 0.0, details)


def _pair_type_density(process_root: Path, file_name: str, human_graph_path: str='', threshold: float=0.0, result_dir: str='result') -> Tuple[float, float, int, int, Dict]:
    """Compute pair type density. Returns both LLM and mapped (human) metrics."""
    llm_pairs = _load_actual_pairs(process_root, file_name)
    llm_pair_types = {_normalized_pair(left, right) for left, right in llm_pairs}
    llm_pair_type_count = len(llm_pair_types)
    llm_ideal_pair_types = _load_ideal_pair_types(process_root, file_name, graph_path='', threshold=threshold)
    llm_ideal_count = len(llm_ideal_pair_types)
    llm_density = llm_pair_type_count / llm_ideal_count if llm_ideal_count else 0.0

    reflect_pairs_path = Path(result_dir) / file_name / 'details' / 'reflect_knowledge_pair.json'
    mapped_pair_type_count = 0
    mapped_density = 0.0
    human_ideal_count = 0
    remap_stats = {'pair_count': len(llm_pairs), 'mapped_pair_count': len(llm_pairs), 'skipped_pair_count': 0, 'skipped_reasons': {}}

    if human_graph_path and reflect_pairs_path.exists():
        reflect_pairs = load_json_file(reflect_pairs_path, [])
        if isinstance(reflect_pairs, list) and reflect_pairs:
            mapped_pairs: List[Tuple[str, str]] = []
            for pair in reflect_pairs:
                if not isinstance(pair, dict):
                    continue
                left = str(pair.get('source_human_id') if pair.get('source_human_id') else pair.get('source_id') if pair.get('source_id') else pair.get('knowledge') if pair.get('knowledge') else '')
                right = str(pair.get('related_human_id') if pair.get('related_human_id') else pair.get('related_id') if pair.get('related_id') else pair.get('related_knowledge') if pair.get('related_knowledge') else '')
                if left and right:
                    mapped_pairs.append((left, right))
            mapped_pair_types = {_normalized_pair(left, right) for left, right in mapped_pairs}
            mapped_pair_type_count = len(mapped_pair_types)
            human_ideal_pair_types = _load_ideal_pair_types(process_root, file_name, graph_path=human_graph_path, threshold=threshold)
            human_ideal_count = len(human_ideal_pair_types)
            mapped_density = mapped_pair_type_count / human_ideal_count if human_ideal_count else 0.0
            remap_stats = {'pair_count': len(llm_pairs), 'mapped_pair_count': len(reflect_pairs), 'skipped_pair_count': len(llm_pairs) - len(reflect_pairs), 'skipped_reasons': {}}

    detail = {
        'pair_type_count': llm_pair_type_count,
        'ideal_pair_type_count': llm_ideal_count,
        'pair_types': sorted(llm_pair_types),
        'ideal_pair_types': sorted(llm_ideal_pair_types),
        'pairs': llm_pairs,
        'mapped_pair_type_count': mapped_pair_type_count,
        'human_ideal_pair_type_count': human_ideal_count,
        'threshold': threshold,
        'graph_path': str(_resolve_graph_path(process_root, file_name, human_graph_path if human_graph_path else '')),
        'remap_stats': remap_stats,
    }
    return (llm_density, mapped_density, llm_pair_type_count, mapped_pair_type_count, detail)

def _kcs(question_records: List[Dict]) -> Tuple[float, float, float]:
    """Compute Knowledge Coverage Strength: KCS = avg_kp * coverage.

    Returns (kcs, avg_kp, coverage)
    - avg_kp: average number of DISTINCT knowledge points per question
      (supports 1..N points per question; repeated points count once).
    - coverage: unique knowledge-point set count / M, in the range [0, 1]
    """
    if not question_records:
        return 0.0, 0.0, 0.0
    M = len(question_records)
    unique_pairs: Set[Tuple[str, ...]] = set()
    total_kp = 0
    for r in question_records:
        kp_list = []
        for point in knowledge_points_of(r):
            if point and point not in kp_list:
                kp_list.append(point)
        total_kp += len(kp_list)
        unique_pairs.add(tuple(sorted(kp_list)))
    avg_kp = total_kp / M
    coverage = len(unique_pairs) / M if M > 0 else 0.0
    kcs = avg_kp * coverage
    return kcs, avg_kp, coverage


def compute_diversity_metrics(file_name: str, process_dir: str='process', output_dir: str='output', eval_mode: str='pipeline', human_graph_path: str='', result_dir: str='result', sentence_bert_model_path: str=DEFAULT_SENTENCE_BERT_MODEL, threshold: float=0.0, all_embedding: bool=False, concurrent: int=10, **kwargs) -> Dict:
    process_root = Path(process_dir)
    output_root = Path(output_dir)
    records = _load_pipeline_focus_records(process_root, file_name)
    focus_groups = _extract_focus_groups(records)
    question_records = load_question_records(output_root / file_name)
    kcs_val, avg_kp, coverage = _kcs(question_records)
    question_groups = _group_question_texts(question_records)
    question_self_bleu, question_self_bleu_details = _question_self_bleu_by_knowledge(question_groups)
    question_diversity_score = 1.0 - question_self_bleu
    scene_self_bleu, scene_self_bleu_details = _scene_self_bleu(records)
    scene_diversity_score = 1.0 - scene_self_bleu
    idea_self_bleu, idea_self_bleu_details = _idea_self_bleu(records)
    idea_diversity_score = 1.0 - idea_self_bleu
    critique_question_self_bleu, critique_question_self_bleu_details = _critique_question_self_bleu(process_root, file_name)
    critique_question_diversity_score = 1.0 - critique_question_self_bleu
    
    if all_embedding:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        print('all embedding evaluation')
        _load_sentence_bert_model(sentence_bert_model_path)
        focus_similarity_mean, focus_similarity_details = _knowledgepoint_exam_focus_metrics(focus_groups)
        focus_diversity_score = 1.0 - focus_similarity_mean

        scene_texts = [record.get('scene', '') for record in records]
        idea_texts = [record.get('question_generation_idea', '') for record in records]
        critique_texts = _load_critique_question_texts(process_root, file_name)

        tasks = {
            'question': lambda: _question_self_semantic_diversity_by_knowledge(question_groups),
            'scene': lambda: _self_semantic_diversity(scene_texts),
            'idea': lambda: _self_semantic_diversity(idea_texts),
            'critique': lambda: _self_semantic_diversity(critique_texts),
        }
        results: Dict[str, Tuple[float, List[Dict]]] = {}
        if concurrent > 1:
            with ThreadPoolExecutor(max_workers=min(concurrent, len(tasks))) as executor:
                futures = {executor.submit(fn): key for key, fn in tasks.items()}
                for future in as_completed(futures):
                    results[futures[future]] = future.result()
        else:
            for key, fn in tasks.items():
                results[key] = fn()

        scene_self_semantic_sim, scene_self_semantic_details = results['scene']
        scene_semantic_diversity_score = 1.0 - scene_self_semantic_sim
        idea_self_semantic_sim, idea_self_semantic_details = results['idea']
        idea_semantic_diversity_score = 1.0 - idea_self_semantic_sim
    pair_type_density, mapped_pair_type_density, pair_type_count, mapped_pair_type_count, edge_density_details = _pair_type_density(process_root, file_name, human_graph_path=human_graph_path, threshold=threshold, result_dir=result_dir)
    if not all_embedding:
        print("[diversity] Semantic embedding metrics are disabled (all_embedding=False). "
              "Set all_embedding=True in compute_diversity_metrics() to enable "
              "Sentence-BERT-based semantic similarity calculations.")
        focus_similarity_mean, focus_diversity_score, focus_similarity_details = 0.0, 0.0, []
        question_self_semantic_sim, question_semantic_diversity_score, question_self_semantic_details = 0.0, 0.0, []
        scene_self_semantic_sim, scene_semantic_diversity_score, scene_self_semantic_details = 0.0, 0.0, []
        idea_self_semantic_sim, idea_semantic_diversity_score, idea_self_semantic_details = 0.0, 0.0, []
        critique_self_semantic_sim, critique_semantic_diversity_score, critique_self_semantic_details = 0.0, 0.0, []
    summary = {'filename': file_name, 'source': file_name, 'question_count': len(question_records), 'avg_kp': avg_kp, 'coverage': coverage, 'kcs': kcs_val, 'focus_record_count': len(records), 'knowledgepoint_count': len(focus_groups), 'knowledgepoint_exam_focus_similarity_mean': focus_similarity_mean, 'knowledgepoint_exam_focus_diversity_score': focus_diversity_score, 'question_text_self_bleu': question_self_bleu, 'question_text_diversity_score': question_diversity_score, 'question_text_self_semantic_similarity': question_self_semantic_sim, 'question_text_semantic_diversity_score': question_semantic_diversity_score, 'scene_self_bleu': scene_self_bleu, 'scene_diversity_score': scene_diversity_score, 'scene_self_semantic_similarity': scene_self_semantic_sim, 'scene_semantic_diversity_score': scene_semantic_diversity_score, 'question_generation_idea_self_bleu': idea_self_bleu, 'question_generation_idea_diversity_score': idea_diversity_score, 'question_generation_idea_self_semantic_similarity': idea_self_semantic_sim, 'question_generation_idea_semantic_diversity_score': idea_semantic_diversity_score, 'critique_question_self_bleu': critique_question_self_bleu, 'critique_question_diversity_score': critique_question_diversity_score, 'critique_question_self_semantic_similarity': critique_self_semantic_sim, 'critique_question_semantic_diversity_score': critique_semantic_diversity_score, 'pair_type_density': pair_type_density, 'pair_type_count': pair_type_count, 'mapped_pair_type_density': mapped_pair_type_density, 'mapped_pair_type_count': mapped_pair_type_count, 'eval_mode': eval_mode}
    detail = {'knowledgepoint_exam_focus_details': focus_similarity_details, 'question_text_self_bleu_details': question_self_bleu_details, 'question_text_self_semantic_diversity_details': question_self_semantic_details, 'scene_self_bleu_details': scene_self_bleu_details, 'scene_self_semantic_diversity_details': scene_self_semantic_details, 'question_generation_idea_self_bleu_details': idea_self_bleu_details, 'question_generation_idea_self_semantic_diversity_details': idea_self_semantic_details, 'critique_question_self_bleu_details': critique_question_self_bleu_details, 'critique_question_self_semantic_diversity_details': critique_self_semantic_details, 'knowledge_pair_edge_density_details': edge_density_details}
    save_json(Path(result_dir) / file_name / 'details' / 'diversity.json', detail)
    return summary
