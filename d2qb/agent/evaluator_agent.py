import json
import math
import re
import unicodedata
from itertools import combinations
from typing import Any, Dict, List, Tuple

import networkx as nx

from config import AgentConfig
from utils.logger import log_token_usage

from .base_agent import BaseAgent


class EvaluatorAgent(BaseAgent):
    """
    Agent2: Compute topic importance and topic/subtopic relevance weights.

    Input: draft graph (networkx.Graph)
    Output: weighted graph (networkx.Graph)
    """

    DEFAULT_IMPORTANCE_PROPMT = '''You are a professional exam setter. Following the Given Information & Requirements,you assess the importance level of each given knowledge points extracted from the given material.

# Given Information & Requirements
{Teacher_Instruction}

# Assessment Rules
1. Assign an integer importance score ranging from 1 to 5: 1 indicates the lowest importance, 5 indicates the highest importance.
2. Evaluate every knowledge point independently. Each assessment is standalone and must not be affected or referenced by other knowledge points.

# Subject Constraints
{importance_request}

# Output Requirements
1. Output only pure, standard valid JSON with no extra explanations, descriptions, or redundant content.
2. All JSON keys must be the **verbatim original text** of each knowledge point. No modification, omission, paraphrasing, rewording, or simplification is permitted.
3. Strictly follow the fixed output structure below:
{"original knowledge point text 1": score, "original knowledge point text 2": score, ...}
'''

    DEFAULT_RELEVENCE_PROPMT = '''You are a professional exam setter. Following the Given Information & Requirements,you assess the relevance level of each given knowledge points extracted from the given material.

# Given Information & Requirements:
{Teacher_Instruction}

# Clustering & Correlation Assessment Rules
1. Build a two-level hierarchical cluster structure: basic clusters and parent clusters.
   - First, group strongly correlated knowledge points into the same basic cluster.
   - Then aggregate closely related basic clusters into a higher-level parent cluster.

2. Coverage constraint: Generate at least one valid cluster. All knowledge points must be assigned to exactly one basic cluster, with no omission, duplication, or vacant content.

3. Text retention rule: All knowledge points in the output must retain their original verbatim wording. No modification, abbreviation, rephrasing, or simplification is allowed.

# Subject Relevance Judgment Rule
{relevance_request}

# outputformat

Strictly follow the nested JSON output format as shown in the example:
[
  {
    "Parent Cluster A": {
      "Basic Cluster 1": ["knowledge point 1", "knowledge point 2"],
      "Basic Cluster 2": ["knowledge point 3"]
    }
  },
  {
    "Parent Cluster B": {
      "Basic Cluster 3": ["knowledge point 4", "knowledge point 5"]
    }
  }
]
'''

    def __init__(self, config: AgentConfig, prompt: str = None):
        super().__init__(config)
        self.prompt_template = prompt or self.DEFAULT_IMPORTANCE_PROPMT

    def create_prompt(self, input_data: Any) -> str:
        """Required by BaseAgent; evaluator uses dedicated prompts in methods."""
        return str(input_data)

    @staticmethod
    def _build_importance_system_prompt(teacher_instructions: str, importance_request: str) -> str:
        """Build importance prompt, removing the Subject Constraints section when empty."""
        importance_request_clean = (importance_request or "").strip()
        if importance_request_clean:
            return EvaluatorAgent.DEFAULT_IMPORTANCE_PROPMT.replace(
                "{importance_request}", importance_request_clean
            ).replace("{Teacher_Instruction}", teacher_instructions)
        else:
            sp = EvaluatorAgent.DEFAULT_IMPORTANCE_PROPMT.replace("{importance_request}", "").replace("{Teacher_Instruction}", teacher_instructions)
            return re.sub(r'# Subject Constraints\s*\n\s*\n?', '', sp)

    @staticmethod
    def _build_relevance_system_prompt(teacher_instructions: str, relevance_request: str) -> str:
        """Build relevance prompt, removing the Subject Relevance Judgment Rule section when empty."""
        relevance_request_clean = (relevance_request or "").strip()
        if relevance_request_clean:
            return EvaluatorAgent.DEFAULT_RELEVENCE_PROPMT.replace(
                "{relevance_request}", relevance_request_clean
            ).replace("{Teacher_Instruction}", teacher_instructions)
        else:
            sp = EvaluatorAgent.DEFAULT_RELEVENCE_PROPMT.replace("{relevance_request}", "").replace("{Teacher_Instruction}", teacher_instructions)
            return re.sub(r'# Subject Relevance Judgment Rule\s*\n\s*\n?', '', sp)

    def _extract_json_obj(self, text: str) -> Any:
        if not text:
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if fenced:
            try:
                return json.loads(fenced.group(1))
            except json.JSONDecodeError:
                pass

        brace = re.search(r"\{[\s\S]*\}", text)
        if brace:
            try:
                return json.loads(brace.group(0))
            except json.JSONDecodeError:
                pass

        return {}

    def _topic_nodes(self, graph: nx.Graph) -> Dict[str, str]:
        topic_nodes: Dict[str, str] = {}
        for node_id, attrs in graph.nodes(data=True):
            if attrs.get("node_type") == "Topic":
                topic_nodes[node_id] = attrs.get("name", node_id)
        return topic_nodes

    def _subtopics_by_topic(self, graph: nx.Graph) -> Dict[str, List[Tuple[str, str]]]:
        result: Dict[str, List[Tuple[str, str]]] = {}
        for node_id, attrs in graph.nodes(data=True):
            if attrs.get("node_type") != "Subtopic":
                continue
            topic_name = attrs.get("topic", "")
            if not topic_name:
                continue
            result.setdefault(topic_name, []).append((node_id, attrs.get("name", node_id)))
        return result

    def _normalize_scores(self, score_map: Dict[str, float], names: List[str]) -> Dict[str, float]:
        cleaned_scores: Dict[str, float] = {}
        for name in names:
            raw = score_map.get(name, 1)
            try:
                score = float(raw)
            except (ValueError, TypeError):
                score = 1.0
            score = max(1.0, min(5.0, score))
            cleaned_scores[name] = score

        denom = sum(cleaned_scores.values())
        if denom <= 0:
            uniform = 1.0 / len(names) if names else 0.0
            return {name: uniform for name in names}

        return {name: cleaned_scores[name] / denom for name in names}

    def _softmax_scores(self, score_map: Dict[str, float], names: List[str]) -> Dict[str, float]:
        scores: List[float] = []
        for name in names:
            raw = score_map.get(name, 0.0)
            try:
                score = float(raw)
            except (ValueError, TypeError):
                score = 0.0
            scores.append(score)

        if not scores:
            return {}

        denom = sum(scores)
        if denom <= 0:
            uniform = 1.0 / len(names) if names else 0.0
            return {name: uniform for name in names}

        return {name: score / denom for name, score in zip(names, scores)}

    def _parse_score_map(self, text: str, allowed_names: List[str]) -> Dict[str, float]:
        data = self._extract_json_obj(text)
        if not isinstance(data, dict):
            return {}

        allowed = set(allowed_names)
        parsed: Dict[str, float] = {}
        for k, v in data.items():
            if k not in allowed:
                continue
            try:
                parsed[k] = float(v)
            except (ValueError, TypeError):
                continue
        return parsed

    def _normalize_name(self, name: str) -> str:
        text = unicodedata.normalize("NFKC", str(name or "")).strip()
        return text

    def _extract_knowledge_points(self, obj: Any, allowed: set) -> List[str]:
        points: List[str] = []

        if isinstance(obj, str):
            return [obj] if self._normalize_name(obj) in allowed else []

        if isinstance(obj, list):
            for item in obj:
                points.extend(self._extract_knowledge_points(item, allowed))
            return list(dict.fromkeys(points))

        if isinstance(obj, dict):
            for value in obj.values():
                points.extend(self._extract_knowledge_points(value, allowed))
            return list(dict.fromkeys(points))

        return points

    def _extract_cluster_groups(self, obj: Any, allowed: set) -> List[List[List[str]]]:
        if isinstance(obj, list):
            groups: List[List[List[str]]] = []
            for item in obj:
                groups.extend(self._extract_cluster_groups(item, allowed))
            return groups

        if isinstance(obj, dict):
            # Expected shape:
            # {"Parent Cluster": {"Basic Cluster A": [kp...], "Basic Cluster B": [kp...]}}
            if obj and all(isinstance(v, dict) for v in obj.values()):
                parent_groups: List[List[List[str]]] = []
                for parent_value in obj.values():
                    basic_clusters: List[List[str]] = []
                    for basic_value in parent_value.values():
                        knowledge_points = self._extract_knowledge_points(basic_value, allowed)
                        if knowledge_points:
                            basic_clusters.append(knowledge_points)
                    if basic_clusters:
                        parent_groups.append(basic_clusters)
                return parent_groups

            # Some outputs may omit the parent wrapper and directly expose the basic-cluster dict.
            if obj and all(isinstance(v, list) for v in obj.values()):
                basic_clusters: List[List[str]] = []
                for value in obj.values():
                    knowledge_points = self._extract_knowledge_points(value, allowed)
                    if knowledge_points:
                        basic_clusters.append(knowledge_points)
                return [basic_clusters] if basic_clusters else []

            groups: List[List[List[str]]] = []
            for value in obj.values():
                groups.extend(self._extract_cluster_groups(value, allowed))
            return groups

        if isinstance(obj, str):
            points = self._extract_knowledge_points(obj, allowed)
            return [[points]] if points else []

        return []

    def _parse_relevance_clusters(self, text: str, allowed_names: List[str]) -> List[List[List[str]]]:
        data = self._extract_json_obj(text)
        if not isinstance(data, (dict, list)):
            raise ValueError(f"relevance output is not valid JSON: {text[:500]}")

        allowed = {self._normalize_name(name) for name in allowed_names}
        outer_clusters = self._extract_cluster_groups(data, allowed)

        if not outer_clusters:
            raise ValueError(
                "relevance output parsed as JSON but contained no valid clusters; "
                f"allowed_names={allowed_names[:20]}, raw={text[:500]}"
            )

        return outer_clusters

    def _call_with_prompt(
        self,
        user_prompt: str,
        file_name: str = "",
        process_dir: str = "process",
        agent_name: str = "evaluator",
        system_prompt: str = "",
    ) -> str:
        response = self.call_api(system_prompt=system_prompt, user_prompt=user_prompt)
        if response is None:
            return ""
        if file_name:
            log_token_usage(file_name, agent_name, response.get("usage", {}), process_dir=process_dir)
        return response.get("content", "")

    def weight_importance(
        self,
        graph: nx.Graph,
        file_name: str = "",
        process_dir: str = "process",
        importance_request: str = "",
        teacher_instructions: str = "",
        lambda_weight: float = 0.7,
    ) -> nx.Graph:
        """Compute importance for Topic and Subtopic nodes and store on each node."""
        topic_nodes = self._topic_nodes(graph)
        topic_names = list(topic_nodes.values())
        topic_weights: Dict[str, float] = {}
        lam = float(lambda_weight or 0.0)

        if topic_names:
            topic_list_str = json.dumps(topic_names, ensure_ascii=False, indent=2)
            system_prompt = self._build_importance_system_prompt(teacher_instructions, importance_request)
            user_prompt = '''# Given Knowledge Point List
{Knowledge_Point_List}
'''.replace("{Knowledge_Point_List}", topic_list_str)
            raw_text = self._call_with_prompt(
                user_prompt,
                file_name=file_name,
                process_dir=process_dir,
                agent_name="evaluator_importance",
                system_prompt=system_prompt,
            )
            score_map = self._parse_score_map(raw_text, topic_names)
            topic_weights = self._normalize_scores(score_map, topic_names)

            for topic_id, topic_name in topic_nodes.items():
                graph.nodes[topic_id]["importance"] = topic_weights.get(topic_name, 0.0)

        subtopics_by_topic = self._subtopics_by_topic(graph)

        for topic_name, subtopic_items in subtopics_by_topic.items():
            subtopic_names = [name for _, name in subtopic_items]
            if not subtopic_names:
                continue

            topic_list_str = json.dumps(subtopic_names, ensure_ascii=False, indent=2)
            system_prompt = self._build_importance_system_prompt(teacher_instructions, importance_request)
            user_prompt = '''# Given Knowledge Point List
{Knowledge_Point_List}
'''.replace("{Knowledge_Point_List}", topic_list_str)
            raw_text = self._call_with_prompt(
                user_prompt,
                file_name=file_name,
                process_dir=process_dir,
                agent_name="evaluator_importance",
                system_prompt=system_prompt,
            )
            score_map = self._parse_score_map(raw_text, subtopic_names)
            local_weights = self._normalize_scores(score_map, subtopic_names)
            topic_weight = topic_weights.get(topic_name, 0.0)

            for sub_id, sub_name in subtopic_items:
                subtopic_weight = local_weights.get(sub_name, 0.0)
                importance = lam * topic_weight + (1.0 - lam) * subtopic_weight
                graph.nodes[sub_id]["topic_weights"] = topic_weight
                graph.nodes[sub_id]["subtopic_weights"] = subtopic_weight
                graph.nodes[sub_id]["importance"] = importance

        subtopic_nodes = [
            (node_id, attrs)
            for node_id, attrs in graph.nodes(data=True)
            if attrs.get("node_type") == "Subtopic"
        ]
        softmax_source = {node_id: float(attrs.get("importance", 0.0) or 0.0) for node_id, attrs in subtopic_nodes}
        softmax_weights = self._softmax_scores(softmax_source, [node_id for node_id, _ in subtopic_nodes])
        for node_id, _ in subtopic_nodes:
            graph.nodes[node_id]["softmax_importance"] = softmax_weights.get(node_id, 0.0)

        return graph

    def _add_undirected_edge(self, graph: nx.Graph, u: str, v: str, **attrs: Any) -> None:
        graph.add_edge(u, v, **attrs)

    def _set_root_topic_edge_weights(self, graph: nx.Graph, weight: float) -> None:
        topic_nodes = self._topic_nodes(graph)
        root_id = "root"
        if root_id not in graph:
            graph.add_node(root_id, node_type="Root", name="Root")

        for topic_id in topic_nodes:
            self._add_undirected_edge(graph, root_id, topic_id, weight=weight, relation_type="root_topic")

    def _set_topic_subtopic_edge_weights(self, graph: nx.Graph, weight: float) -> None:
        subtopics_by_topic = self._subtopics_by_topic(graph)

        for topic_name, subtopic_items in subtopics_by_topic.items():
            topic_id = f"topic::{topic_name}"
            if topic_id not in graph:
                graph.add_node(topic_id, node_type="Topic", name=topic_name)

            for subtopic_id, _ in subtopic_items:
                self._add_undirected_edge(
                    graph,
                    topic_id,
                    subtopic_id,
                    weight=weight,
                    relation_type="topic_subtopic",
                    topic=topic_name,
                )

    def _set_edges_from_clusters(
        self,
        graph: nx.Graph,
        node_name_to_ids: Dict[str, List[str]],
        clusters: List[List[List[str]]],
        strong_weight: float,
        medium_weight: float,
        relation_type: str,
        topic_name: str = "",
    ) -> None:
        if not clusters:
            return

        normalized_clusters = [
            [list(dict.fromkeys(inner_cluster)) for inner_cluster in outer_cluster if inner_cluster]
            for outer_cluster in clusters
            if outer_cluster
        ]
        if not normalized_clusters:
            return

        for outer_cluster in normalized_clusters:
            for inner_cluster in outer_cluster:
                if len(inner_cluster) < 2:
                    continue
                for a, b in combinations(inner_cluster, 2):
                    for ida in node_name_to_ids.get(a, []):
                        for idb in node_name_to_ids.get(b, []):
                            if ida == idb:
                                continue
                            self._add_undirected_edge(
                                graph,
                                ida,
                                idb,
                                weight=strong_weight,
                                relation_type=relation_type,
                                topic=topic_name,
                                relevance_scope="strong",
                                strong_group_size=len(inner_cluster),
                            )

            if len(outer_cluster) < 2:
                continue

            for left_idx in range(len(outer_cluster)):
                for right_idx in range(left_idx + 1, len(outer_cluster)):
                    left_cluster = outer_cluster[left_idx]
                    right_cluster = outer_cluster[right_idx]
                    for a in left_cluster:
                        for b in right_cluster:
                            if a == b:
                                continue
                            for ida in node_name_to_ids.get(a, []):
                                for idb in node_name_to_ids.get(b, []):
                                    if ida == idb:
                                        continue
                                    self._add_undirected_edge(
                                        graph,
                                        ida,
                                        idb,
                                        weight=medium_weight,
                                        relation_type=relation_type,
                                        topic=topic_name,
                                        relevance_scope="medium",
                                        strong_group_size=len(left_cluster) + len(right_cluster),
                                    )

    def weight_relevance(
        self,
        graph: nx.Graph,
        file_name: str = "",
        process_dir: str = "process",
        alpha: float = 0.2,
        beta: float = 0.2,
        gamma: float = 0.1,
        relevance_request: str = "",
        teacher_instructions: str = "",
    ) -> nx.Graph:
        """Add hierarchy and topic/subtopic relevance edges."""
        subtopic_strong = float(gamma or 0.0)
        subtopic_medium = float(beta or 0.0)
        subtopic_hierarchy = float(alpha or 0.0)
        topic_strong = float(gamma or 0.0) * 2
        topic_medium = float(beta or 0.0) * 2
        topic_hierarchy = float(alpha or 0.0) * 2

        topic_nodes = self._topic_nodes(graph)
        subtopics_by_topic = self._subtopics_by_topic(graph)

        self._set_root_topic_edge_weights(graph, topic_hierarchy)
        self._set_topic_subtopic_edge_weights(graph, subtopic_hierarchy)

        topic_names = list(topic_nodes.values())
        if len(topic_names) >= 2:
            knowledge_list_str = json.dumps(topic_names, ensure_ascii=False, indent=2)
            system_prompt = self._build_relevance_system_prompt(teacher_instructions, relevance_request)
            prompt = '''# Given Knowledge Point List
{Knowledge_Point_List}
'''.replace("{Knowledge_Point_List}", knowledge_list_str)
            raw = self._call_with_prompt(
                prompt,
                file_name=file_name,
                process_dir=process_dir,
                agent_name="evaluator_relevance_topic",
                system_prompt=system_prompt,
            )
            topic_clusters = self._parse_relevance_clusters(raw, topic_names)
            topic_name_to_id = {name: node_id for node_id, name in topic_nodes.items()}
            self._set_edges_from_clusters(
                graph,
                {name: [topic_name_to_id[name]] for name in topic_names if name in topic_name_to_id},
                topic_clusters,
                topic_strong,
                topic_medium,
                relation_type="topic_relevance",
            )

        for topic_name, subtopic_items in subtopics_by_topic.items():
            subtopic_names = [name for _, name in subtopic_items]
            if len(subtopic_names) < 2:
                continue
            knowledge_list_str = json.dumps(subtopic_names, ensure_ascii=False, indent=2)
            system_prompt = self._build_relevance_system_prompt(teacher_instructions, relevance_request)
            prompt = '''# Given Knowledge Point List
{Knowledge_Point_List}
'''.replace("{Knowledge_Point_List}", knowledge_list_str)
            raw = self._call_with_prompt(
                prompt,
                file_name=file_name,
                process_dir=process_dir,
                agent_name="evaluator_relevance_subtopic",
                system_prompt=system_prompt,
            )
            subtopic_clusters = self._parse_relevance_clusters(raw, subtopic_names)
            name_to_ids: Dict[str, List[str]] = {}
            for node_id, sub_name in subtopic_items:
                name_to_ids.setdefault(sub_name, []).append(node_id)

            self._set_edges_from_clusters(
                graph,
                name_to_ids,
                subtopic_clusters,
                subtopic_strong,
                subtopic_medium,
                relation_type="subtopic_relevance",
                topic_name=topic_name,
            )

        return graph

    def weight_graph(
        self,
        graph: nx.Graph,
        file_name: str = "",
        process_dir: str = "process",
        alpha: float = 0.2,
        beta: float = 0.2,
        gamma: float = 0.1,
        importance_request: str = "",
        relevance_request: str = "",
        teacher_instructions: str = "",
        lambda_weight: float = 0.7,
    ) -> nx.Graph:
        """Main method to apply importance/relevance weighting on graph."""

        graph = self.weight_importance(
            graph,
            file_name=file_name,
            process_dir=process_dir,
            importance_request=importance_request,
            teacher_instructions=teacher_instructions,
            lambda_weight=lambda_weight,
        )
        graph = self.weight_relevance(
            graph,
            file_name=file_name,
            process_dir=process_dir,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            relevance_request=relevance_request,
            teacher_instructions=teacher_instructions
        )
        return graph
