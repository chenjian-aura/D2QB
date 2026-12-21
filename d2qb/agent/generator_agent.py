import json
import re
from typing import Any, Dict, List, Optional

from config import AgentConfig
from utils.logger import log_token_usage

from .base_agent import BaseAgent


class GeneratorAgent(BaseAgent):
    """
    Agent4: Generate final Q&A pairs.

    Input: knowledge pair, reference content, question idea.
    Output: question/answer text.
    """

    DEFAULT_PROMPT = '''# Role
You are a professional exam setter. Based on the provided knowledge points and predefined question generation ideas, you need to independently generate complete, standard examination questions.

# Request
Ensure that the question stem is clear and rigorous, the reference answer is accurate and authoritative, and the assessed knowledge points are explicitly reflected.
- For multiple-choice questions: give the correct answer and explanation.
- For short-answer questions: provide the answer directly.
- For open-ended questions: provide a detailed evaluation rubric.

# Output Format
## Question Content
[Write the complete and formal question stem here]

## Reference Answer and Analysis
[Provide a full, standardized reference answer, together with detailed, step-by-step problem-solving analysis and reasoning]
'''

    IDEA_PROMPT = '''You are a professional exam setter. Following the Given Information & Requirements,you genrate question designs for the given knowledge points extracted from the given material.

# Given Information & Requirements:
{Teacher_Instruction}

# Basic Design Rules
1. All question designs should be referenced from the provided knowledge materials.
2. Avoid repetitive exam scenarios and question themes, and assess knowledge points in diverse dimensions to maintain question diversity.
3. genrate question and its reference answer

# Subject Relevance Judgment Rule
{Generation_Request}

# Output Requirement
Only output a standard valid JSON array with no extra explanations, comments or redundant text. Strictly follow the fixed structure below:

```json
[
  {
    "Knowledge 1 Exam Focus": "Examined detail/dimension of knowledge point 1 (do not repeat the knowledge point name)",
    "Knowledge 2 Exam Focus": "Examined detail/dimension of knowledge point 2 (do not repeat the knowledge point name)",
    "Scene": "A brief description of the scenario for this question.",
    "Question Generation Idea": "A detailed and comprehensive INSTRUCTION for directly generating the designed question"
  }
]
```
Note: If more than 2 knowledge points are provided, add "Knowledge 3 Exam Focus", "Knowledge 4 Exam Focus", etc. for each additional knowledge point.
'''

    REVISE_PROMPT = '''# Role
You are a question polisher. You will received a generated question, its answer, and a revision suggestion. Improve the question while preserving the core knowledge points and question intent.

# Request
Ensure that the question stem is clear and rigorous, the reference answer is accurate and authoritative, and the assessed knowledge points are explicitly reflected.
- For multiple-choice questions: give the correct answer and explanation.
- For short-answer questions: provide the answer directly.
- For open-ended questions: provide a detailed evaluation rubric.

# Output Format
For your improved question and answer, strictly follow the format below:

## Question Content
[Write the revised complete and formal question stem here]

## Reference Answer and Analysis
[Provide a revised full, standardized reference answer, together with detailed, step-by-step problem-solving analysis and reasoning]
'''

    def __init__(self, config: AgentConfig, prompt: str = None):
        super().__init__(config)
        self.prompt_template = prompt or self.DEFAULT_PROMPT

    def create_prompt(
        self,
        knowledge_list: List[str],
        question_generation_idea: str,
        reference_material: str
    ) -> str:
        knowledge_points_list = json.dumps(knowledge_list, ensure_ascii=False)

        user_prompt = '''
# Knowledge Points List
{knowledge_points_list}

# Question Generation Idea
{question_generation_idea}

# Reference Material
{reference_material}
'''.replace("{knowledge_points_list}", knowledge_points_list).replace("{question_generation_idea}", question_generation_idea).replace("{reference_material}", reference_material)

        return user_prompt

    def _build_idea_prompt(
        self,
        knowledge_list: List[str],
        reference_material: str,
        history_idea: str,
        teacher_instruction: str,
        generate_request: str
    ) -> tuple[str, str]:
        knowledge_points_list = json.dumps(knowledge_list, ensure_ascii=False)

        user_prompt = '''# Knowledge Points List
{Knowledge_Points_List}

# Provided Knowledge Materials
{Provided_Knowledge_Materials}

# Historical Design Records
{History_Idea}
'''.replace(
            "{Knowledge_Points_List}", knowledge_points_list
        ).replace(
            "{Provided_Knowledge_Materials}", reference_material
        ).replace(
            "{History_Idea}", history_idea
        )

        generate_request_clean = (generate_request or "").strip()
        if generate_request_clean:
            system_prompt = self.IDEA_PROMPT.replace(
                "{Teacher_Instruction}", teacher_instruction
            ).replace(
                "{Generation_Request}", generate_request_clean
            )
        else:
            system_prompt = self.IDEA_PROMPT.replace(
                "{Teacher_Instruction}", teacher_instruction
            ).replace("{Generation_Request}", "")
            system_prompt = re.sub(
                r'# Subject Relevance Judgment Rule\s*\n\s*\n?',
                '',
                system_prompt,
            )

        return system_prompt, user_prompt

    def _normalize_ideas(self, parsed: Any) -> Dict[str, str]:
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    return item
            return {}

        if isinstance(parsed, dict):
            return parsed

        return {}

    def generate_idea(
        self,
        knowledge_list: List[str],
        reference_material: str,
        history_idea: str,
        teacher_instruction: str,
        generate_request: str,
        file_name: str = "",
        process_dir: str = "process",
    ) -> Dict[str, str]:
        system_prompt, user_prompt = self._build_idea_prompt(
            knowledge_list=knowledge_list,
            reference_material=reference_material,
            history_idea=history_idea,
            teacher_instruction=teacher_instruction,
            generate_request=generate_request,
        )
        response = self.call_api(system_prompt=system_prompt, user_prompt=user_prompt)
        if response is None:
            raise RuntimeError("API returned None for idea generation")

        if file_name:
            log_token_usage(file_name, "generator_ideas", response.get("usage", {}), process_dir=process_dir)

        parsed = self.parse_json_output(response.get("content", ""))
        idea = self._normalize_ideas(parsed)
        if not idea:
            raise RuntimeError("No valid idea generated")
        return idea

    def question_generation(
        self,
        knowledge_list: List[str],
        question_generation_idea: str,
        reference_material: str,
        file_name: str = "",
        process_dir: str = "process",
    ) -> str:
        user_prompt = self.create_prompt(
            knowledge_list=knowledge_list,
            question_generation_idea=question_generation_idea,
            reference_material=reference_material,
        )
        if not user_prompt:
            return ""
        system_prompt = self.prompt_template
        response = self.call_api(system_prompt=system_prompt, user_prompt=user_prompt)
        if response is None:
            raise RuntimeError("API returned None for question generation")

        if file_name:
            log_token_usage(file_name, "generator_qa", response.get("usage", {}), process_dir=process_dir)

        return response.get("content", "")

    def revise_question_generation(
        self,
        question_generation_idea: str,
        reference_material: str,
        original_qa: str,
        critique_advice: str,
        knowledge_list: Optional[List[str]] = None,
        file_name: str = "",
        process_dir: str = "process",
    ) -> str:

        system_prompt: str = self.REVISE_PROMPT

        knowledge_points_list = json.dumps(knowledge_list or [], ensure_ascii=False)

        user_prompt = '''# Knowledge Points List
{knowledge_points_list}

# Question Generation Idea
{question_generation_idea}

# Reference Materials
{reference_material}

# Original Question and Answer
{original_qa}

# Critique Advice
{critique_advice}
'''.replace("{knowledge_points_list}", knowledge_points_list).replace("{reference_material}", reference_material).replace("{original_qa}", original_qa).replace("{critique_advice}", critique_advice).replace("{question_generation_idea}", question_generation_idea)

        response = self.call_api(system_prompt=system_prompt, user_prompt=user_prompt)
        if response is None:
            raise RuntimeError("API returned None for question revision")

        if file_name:
            log_token_usage(file_name, "generator_qa_revise", response.get("usage", {}), process_dir=process_dir)

        return response.get("content", "")
