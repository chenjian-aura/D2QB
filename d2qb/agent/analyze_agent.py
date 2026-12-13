import re
from typing import Dict

from config import AgentConfig
from utils.logger import log_token_usage

from .base_agent import BaseAgent


class AnalyzeAgent(BaseAgent):
    """Agent0: Expand raw request text into downstream requirement files."""

    IDEOLOGY_PROMPT = """# Role
You are professional examiner. You will receive: Document Introduction, Student Profile, Exam Focus, Question Type Preference. Your final task is: design a balanced, diverse, importance-driven set of exam questions.

# Process

## 1. Identify Key Points
I consider the student profile and exam focus: what must they master? What is unnecessary? Based on the preferred question types, what perspective should I take when studying the material?

I evaluate each knowledge point:
- Importance: What factors should I consider to assess importance, given the student profile and exam focus?
- Relevance: How should I group or sequence knowledge points based on the exam focus?
I then filter knowledge pairs to be tested together：
- Precisely matching exam goals while respecting knowledge logic: How can I select a combination of knowledge points that best aligns with the exam objectives, without violating the intrinsic logic of the subject matter or sound pedagogical principles?

## 3. Question Design
Based on Question Type Preference, Student Profile, and Exam Focus:
- How should I design questions?
- How do I balance question diversity?
- What should I pay attention to regarding question format?
- What must I avoid?

# Output
First-person, present tense, internal monologue. Structure your response with exactly these three headings: ## 1. Identify Key Points, ## 2. Prioritize & Filter, ## 3. Question Design. No sample questions.
"""

    NOTE_PROMPT = """# Role
You are a professional examiner. Your final task is to design a balanced, diverse, importance-driven set of exam questions based on the Given Information & Requirements below.

You are now studying the given document to select knowledge points and record excerpts. You already have your own subjective thinking based on the Given Information & Requirements. However, you must also consider the objective formatting requirements.

# Your Task
Now, from a first-person perspective, think about how to fill in the format to satisfy both the formatting requirements and your own subjective thinking.

# Output Format
Output three sets of principles. Each principle must be clear, concise, and actionable. No first-person. No narratives. No examples. No sample questions. Bullet points allowed.

## 1. How I select knowledge points from the source text

## 2. How I write the Knowledge Point field to effectively summarize knowledge for later importance and relevance tagging

## 3. How I write the Excerpt field to support effective question design later
"""

    WEIGHT_PROMPT = """# Role
You are a professional exam setter. Based on the Teacher Instruction, you need to generate a set of assessment questions with balanced knowledge coverage, reasonable importance distribution, and sufficient question diversity.

You already have your own subjective thinking based on the Given Information & Requirements. However, you must also consider the objective requirements below.

# Output Format
Output two sets of principles. Each principle must be clear, concise, and actionable. No first-person. No narratives. No examples. No sample questions. Bullet points allowed.

## 1. How I assign importance scores to each knowledge point

## 2. How I group knowledge points into basic clusters and parent clusters
"""

    GENERATE_PROMPT = """You are a professional exam setter. Based on the Teacher Instruction, you need to generate a set of assessment questions with balanced knowledge coverage, reasonable importance distribution, and sufficient question diversity.

You already have your own subjective thinking based on the Given Information & Requirements. However, you must also consider the objective requirements below.

# Output Format
Output four sets of principles. Each principle must be clear, concise, and actionable. No first-person. No narratives. No examples. No sample questions. Bullet points allowed.

## 1. How I align each question with the exam focus

## 2. How I implement the preferred question types

## 3. How I ensure diversity in question scenarios

## 4. How I provide effective reference answers and rubrics
"""

    SELECTION_PROMPT = """# Role
You are a professional exam setter. You are now required to select one knowledge point from the recommended list to serve as the joint assessment candidate. 

# Task
You have to consider the requirments when selecting the knowledge point. While you already have your own subjective thinking based on the Given Information & Requirements, you must also consider the objective requirements below.

# Output Format
Output one set of principles. Each principle must be clear, concise, and actionable. No first-person. No narratives. No examples. No sample questions. Bullet points allowed.

## 1. Based on the Given Information & Requirements, how do I eliminate unqualified knowledge points from the candidates?
"""

    def __init__(self, config: AgentConfig):
        super().__init__(config)

    def _run(
        self,
        user_prompt: str,
        file_name: str,
        process_dir: str,
        agent_name: str,
        system_prompt: str = "",
    ) -> str:
        response = self.call_api(system_prompt=system_prompt, user_prompt=user_prompt)
        if response is None:
            raise RuntimeError(f"API returned None for {agent_name}")
        if file_name:
            log_token_usage(file_name, agent_name, response.get("usage", {}), process_dir=process_dir)
        content = response.get("content", "")
        return content.strip() if isinstance(content, str) else ""



    def build_examiner_ideology(
        self,
        Teacher_Instruction: str,
        file_name: str = "",
        process_dir: str = "process",
    ) -> str:
        user_prompt = '''
# Input
{Teacher_Instruction}'''.format(Teacher_Instruction=Teacher_Instruction)
        system_prompt = self.IDEOLOGY_PROMPT
        return self._run(user_prompt, file_name, process_dir, "analyze_ideology", system_prompt=system_prompt)

    def build_note_requirement(
        self,
        Teacher_Instruction: str,
        examiner_ideology: str,
        file_name: str = "",
        process_dir: str = "process",
    ) -> str:
        user_prompt = '''
# Given Information & Requirements
{Teacher_Instruction}

# Your Subjective Thinking
{Identify_Key_Points_monologue}

# Objective Formatting Requirements
Each annotated knowledge point entry must follow this fixed structure:
- **Knowledge Point**: Specific name of the knowledge point
- **Excerpt**: Verbatim original text extracted directly from the current page
'''.format(Teacher_Instruction = Teacher_Instruction,Identify_Key_Points_monologue = examiner_ideology)
        system_prompt = self.NOTE_PROMPT
        content = self._run(user_prompt, file_name, process_dir, "analyze_note", system_prompt=system_prompt)
        return content

    def build_weight_requirement(
        self,
        Teacher_Instruction: str,
        examiner_ideology: str,
        file_name: str = "",
        process_dir: str = "process",
    ) -> Dict[str, str]:
        system_prompt = self.WEIGHT_PROMPT
        user_prompt = '''# Given Information & Requirements
{Teacher_Instruction}

# Your Subjective Thinking
{Identify_Key_Points_monologue}

# Objective Requirements

## 1. Importance Marking
Receive the full list of extracted knowledge points. Independently assign an importance score from 1 to 5 to each knowledge point (1 = lowest importance, 5 = highest importance).

## 2. Relevance Clustering
Group highly correlated knowledge points into the same basic cluster. Then aggregate closely related basic clusters into higher-level parent clusters.
- Knowledge points within the same basic cluster: strongly correlated
- Knowledge points from different basic clusters but under the same parent cluster: moderately correlated
'''.format(
            Teacher_Instruction=Teacher_Instruction,
            Identify_Key_Points_monologue=examiner_ideology,
        )
        content = self._run(user_prompt, file_name, process_dir, "analyze_weight", system_prompt=system_prompt)
        return content

    def build_generation_requirement(
        self,
        Teacher_Instruction: str,
        examiner_ideology: str,
        file_name: str = "",
        process_dir: str = "process",
    ) -> str:
        system_prompt = self.GENERATE_PROMPT
        user_prompt = '''# Given Information & Requirements
{Teacher_Instruction}

# Your Subjective Thinking
{Identify_Key_Points_monologue}

# Objective Requirements

1. **Question Type** – Strictly follow the teacher's preference.
2. **Question Focus** – Strictly follow the teacher's instruction.
3. **Question Content** – Provide all necessary material for answering.
4. **Question Diversity** – Maintain sufficient diversity across questions.
5. **Question Answer** – Provide answers accordingly:
   - For multiple-choice questions: give the correct answer and explanation.
   - For short-answer questions: provide the answer directly.
   - For open-ended questions: provide a detailed evaluation rubric.

'''.format(
            Teacher_Instruction=Teacher_Instruction,
            Identify_Key_Points_monologue=examiner_ideology,
        )
        content = self._run(user_prompt, file_name, process_dir, "analyze_generate", system_prompt=system_prompt)
        return content

    def build_selection_requirement(
        self,
        Teacher_Instruction: str,
        examiner_ideology: str,
        file_name: str = "",
        process_dir: str = "process",
    ) -> str:
        system_prompt = self.SELECTION_PROMPT
        user_prompt = '''# Given Information & Requirements
{Teacher_Instruction}

# Your Subjective Thinking
{Identify_Key_Points_monologue}

# Objective Requirements

1. Evaluate candidates in order from 1st to 5th:
   - If the 1st candidate is suitable for joint design, select it and stop—do not consider the remaining ones.
   - If the 1st is unsuitable, move to the 2nd.
   - Continue this process sequentially.
2. If none of the first 5 candidates is suitable, select "Independent Question Design". In this case, return the target knowledge point itself as the selected knowledge point.
'''.format(
            Teacher_Instruction=Teacher_Instruction,
            Identify_Key_Points_monologue=examiner_ideology,
        )
        content = self._run(user_prompt, file_name, process_dir, "analyze_selection", system_prompt=system_prompt)
        return content

