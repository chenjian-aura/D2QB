import json
from typing import Dict, List

from config import AgentConfig
from utils.logger import log_token_usage

from .base_agent import BaseAgent


class GeneratorAgent(BaseAgent):
    """
    Agent4: Generate final Q&A pairs.
    """

    IDEA_PROMPT = '''You are a professional exam setter. Following the Given Information & Requirements,you genrate question designs for the given knowledge points extracted from the given material.

# Given Information & Requirements:
{Teacher_Instruction}

# Basic Design Rules
1. All question designs should be referenced from the provided knowledge materials.
2. Avoid repetitive exam scenarios and question themes, and assess knowledge points in diverse dimensions to maintain question diversity.
3. genrate question and its reference answer

# Output Requirement
Only output a standard valid JSON array with no extra explanations, comments or redundant text. Strictly follow the fixed structure below:

```json
[
  {
    "Knowledge 1 Exam Focus": "Examined detail/dimension of this knowledge point (do not repeat the knowledge point)",
    "Knowledge 2 Exam Focus": "Examined detail/dimension of this knowledge point (do not repeat the knowledge point)",
    "Scene": "A brief description of the scenario for this question (e.g., 'Building a classical poetry agent, ...')",
    "Question Generation Idea": "A detailed and comprehensive INSTRUCTION for directly generating the designed question"
  }
]'''

    IDEA_PROMPT_COMBINE_3 = '''You are a professional exam setter. Following the Given Information & Requirements, you generate question designs for the given knowledge points extracted from the given material.

# Given Information & Requirements:
{Teacher_Instruction}

# Basic Design Rules
1. All question designs should be referenced from the provided knowledge materials.
2. Avoid repetitive exam scenarios and question themes, and assess knowledge points in diverse dimensions to maintain question diversity.
3. Generate question and its reference answer

# Output Requirement
Only output a standard valid JSON array with no extra explanations, comments or redundant text. Strictly follow the fixed structure below:

```json
[
  {
    "Knowledge 1 Exam Focus": "Examined detail/dimension of this knowledge point (do not repeat the knowledge point)",
    "Knowledge 2 Exam Focus": "Examined detail/dimension of this knowledge point (do not repeat the knowledge point)",
    "Knowledge 3 Exam Focus": "Examined detail/dimension of this knowledge point (do not repeat the knowledge point)",
    "Scene": "A brief description of the scenario for this question (e.g., 'Building a classical poetry agent, ...')",
    "Question Generation Idea": "A detailed and comprehensive INSTRUCTION for directly generating the designed question"
  }
]'''

    IDEA_PROMPT_COMBINE_4 = '''You are a professional exam setter. Following the Given Information & Requirements, you generate question designs for the given knowledge points extracted from the given material.

# Given Information & Requirements:
{Teacher_Instruction}

# Basic Design Rules
1. All question designs should be referenced from the provided knowledge materials.
2. Avoid repetitive exam scenarios and question themes, and assess knowledge points in diverse dimensions to maintain question diversity.
3. Generate question and its reference answer

# Output Requirement
Only output a standard valid JSON array with no extra explanations, comments or redundant text. Strictly follow the fixed structure below:

```json
[
  {
    "Knowledge 1 Exam Focus": "Examined detail/dimension of this knowledge point (do not repeat the knowledge point)",
    "Knowledge 2 Exam Focus": "Examined detail/dimension of this knowledge point (do not repeat the knowledge point)",
    "Knowledge 3 Exam Focus": "Examined detail/dimension of this knowledge point (do not repeat the knowledge point)",
    "Knowledge 4 Exam Focus": "Examined detail/dimension of this knowledge point (do not repeat the knowledge point)",
    "Scene": "A brief description of the scenario for this question (e.g., 'Building a classical poetry agent, ...')",
    "Question Generation Idea": "A detailed and comprehensive INSTRUCTION for directly generating the designed question"
  }
]'''

    QUESTION_PROMPT = '''# Role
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

    def __init__(self, config: AgentConfig, prompt: str = None):
        super().__init__(config)
        self.prompt_template = prompt or self.QUESTION_PROMPT

    @staticmethod
    def _build_idea_user_prompt(
        knowledge_points_list: List[Dict[str, str]],
        provided_knowledge_materials: str,
    ) -> str:
        knowledge_points_json = json.dumps(knowledge_points_list, ensure_ascii=False, indent=2)
        return (
            "# Knowledge Points List\n"
            f"{knowledge_points_json}\n\n"
            "# Provided Knowledge Materials\n"
            f"{provided_knowledge_materials}"
        )

    @staticmethod
    def _build_question_user_prompt(
        knowledge1: str,
        knowledge2: str,
        question_generation_idea: str,
    ) -> str:
        knowledge_points_list = '["{}"]'.format(knowledge1) if not knowledge2 else '["{}", "{}"]'.format(knowledge1, knowledge2)
        return (
            "# Knowledge Points List\n"
            f"{knowledge_points_list}\n\n"
            "# Question Generation Idea\n"
            f"{question_generation_idea}"
        )

    @staticmethod
    def _normalize_idea(parsed):
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    return item
        return {}

    def generate_idea(
        self,
        knowledge_points_list: List[Dict[str, str]],
        provided_knowledge_materials: str,
        teacher_instruction: str = "",
        file_name: str = "",
        process_dir: str = "process",
    ) -> Dict[str, str]:
        system_prompt = self.IDEA_PROMPT.replace("{Teacher_Instruction}", teacher_instruction)
        user_prompt = self._build_idea_user_prompt(
            knowledge_points_list=knowledge_points_list,
            provided_knowledge_materials=provided_knowledge_materials,
        )
        response = self.call_api(user_prompt=user_prompt, system_prompt=system_prompt)
        if response is None:
            raise RuntimeError("API returned None for idea generation")

        if file_name:
            log_token_usage(file_name, "generator_ideas", response.get("usage", {}), process_dir=process_dir)

        parsed = self.parse_json_output(response.get("content", ""))
        idea = self._normalize_idea(parsed)
        if not idea:
            raise RuntimeError("No valid idea generated")
        return idea

    def question_generation(
        self,
        knowledge1: str,
        knowledge2: str,
        question_generation_idea: str,
        file_name: str = "",
        process_dir: str = "process",
    ) -> str:
        user_prompt = self._build_question_user_prompt(
            knowledge1=knowledge1,
            knowledge2=knowledge2,
            question_generation_idea=question_generation_idea,
        )
        if not user_prompt:
            return ""

        response = self.call_api(user_prompt=user_prompt, system_prompt=self.QUESTION_PROMPT)
        if response is None:
            raise RuntimeError("API returned None for question generation")

        if file_name:
            log_token_usage(file_name, "generator_qa", response.get("usage", {}), process_dir=process_dir)

        return response.get("content", "")

    @staticmethod
    def _build_question_user_prompt_combine(
        knowledge_points: List[str],
        question_generation_idea: str,
    ) -> str:
        """Build question user prompt for variable-length knowledge combinations."""
        knowledge_points_json = json.dumps(knowledge_points, ensure_ascii=False)
        return (
            "# Knowledge Points List\n"
            f"{knowledge_points_json}\n\n"
            "# Question Generation Idea\n"
            f"{question_generation_idea}"
        )

    def generate_idea_combine(
        self,
        knowledge_points_list: List[str],
        provided_knowledge_materials: str,
        combination_size: int = 3,
        teacher_instruction: str = "",
        file_name: str = "",
        process_dir: str = "process",
    ) -> Dict[str, str]:
        """Generate idea for knowledge combinations (size 3 or 4)."""
        if combination_size == 4:
            idea_prompt = self.IDEA_PROMPT_COMBINE_4
        else:
            idea_prompt = self.IDEA_PROMPT_COMBINE_3

        system_prompt = idea_prompt.replace("{Teacher_Instruction}", teacher_instruction)
        user_prompt = self._build_idea_user_prompt(
            knowledge_points_list=knowledge_points_list,
            provided_knowledge_materials=provided_knowledge_materials,
        )
        response = self.call_api(user_prompt=user_prompt, system_prompt=system_prompt)
        if response is None:
            raise RuntimeError("API returned None for idea generation")

        if file_name:
            log_token_usage(file_name, "generator_ideas", response.get("usage", {}), process_dir=process_dir)

        raw_content = response.get("content", "")
        parsed = self.parse_json_output(raw_content)
        idea = self._normalize_idea(parsed)
        if not idea:
            raise RuntimeError(f"No valid idea parsed (combination_size={combination_size})")
        return idea

    def question_generation_combine(
        self,
        knowledge_points: List[str],
        question_generation_idea: str,
        file_name: str = "",
        process_dir: str = "process",
    ) -> str:
        """Generate Q&A for knowledge combinations (variable-length knowledge list)."""
        user_prompt = self._build_question_user_prompt_combine(
            knowledge_points=knowledge_points,
            question_generation_idea=question_generation_idea,
        )
        if not user_prompt:
            return ""

        response = self.call_api(user_prompt=user_prompt, system_prompt=self.QUESTION_PROMPT)
        if response is None:
            raise RuntimeError("API returned None for question generation")

        if file_name:
            log_token_usage(file_name, "generator_qa", response.get("usage", {}), process_dir=process_dir)

        return response.get("content", "")
