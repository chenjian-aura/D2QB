from typing import Dict, List

import re

from config import AgentConfig
from utils.logger import log_token_usage

from .base_agent import BaseAgent


class ReaderAgent(BaseAgent):
    """
    Agent1: Extract topic and subtopic from text chunks

    Input: chunk_{id}.txt
    Output: [{"Topic", "Subtopic", "Note"}, ...]
    """

    DEFAULT_NOTE_PROMPT = '''You are a professional exam setter. Following the Teacher Instruction,you read the provided reading material and extract all examinable knowledge points.

# Teacher Instruction:
{Teacher_Instruction}

# Extraction Field Specifications
- Topic: The first-level chapter title of the material.
- Subtopic: A precise, concise name that summarizes a single specific knowledge point.
- Note.Excerpt: Complete, verbatim original text from the current page corresponding to the targeted knowledge point.

# Extraction Principles
## Basic Rule
Objectively extract **all valid examinable content** without omission, repetition, or missing details.

## Custom Subjective Extraction Principles
{note_request}

# Mandatory Continuation Rule
Last knowledge point from the previous page is provided for page continuation judgment
If the current page continues the same unfinished knowledge point from the previous page:
1. Keep the Topic exactly the same as the previous page.
2. Retain the original Subtopic and append **(Cont.)** at the end, e.g.: Application Practice of Role-playing Method (Cont.).
3. Extract the corresponding original text from the current page for Excerpt
                                                                 
# Output Requirement
Output only a standard valid JSON array. Follow the fixed structure strictly

[
  {
    "Topic": "Chapter Title / [Title] Chapter Exercise",
    "Subtopic": "Specific Knowledge Point Name",
    "Note": {
      "Excerpt": "Verbatim full original text from the page"
    }
  }
]
'''

    def __init__(self, config: AgentConfig, prompt: str = None):
        super().__init__(config)
        self.prompt_template =  self.DEFAULT_NOTE_PROMPT

    def create_prompt(self, text: str, last_note: str, note_request: str = "", teacher_instruction: str = "") ->  tuple[str, str]:
        note_request_clean = (note_request or "").strip()
        if note_request_clean:
            system_prompt = self.DEFAULT_NOTE_PROMPT.replace("{note_request}", note_request_clean).replace("{Teacher_Instruction}", teacher_instruction)
        else:
            system_prompt = self.DEFAULT_NOTE_PROMPT.replace("{note_request}", "").replace("{Teacher_Instruction}", teacher_instruction)
            system_prompt = re.sub(
                r'## Custom Subjective Extraction Principles\s*\n\s*\n?',
                '',
                system_prompt,
            )

        user_prompt = '''# Input Content
Current Page Content:
{Content_of_this_page}

Last knowledge point from the previous page (for page continuation judgment):
{Last_note_from_the_previous_page}
'''.replace('{Content_of_this_page}',text).replace('{Last_note_from_the_previous_page}',last_note)

        return system_prompt,user_prompt
    
    def parse_json_output(self, text: str) -> List[Dict[str, str]]:
        if not text:
            return []

        print('text')
        print(text)


        pattern = r'"Topic":\s*"([^"]*?)",\s*"Subtopic":\s*"([^"]*?)",\s*"Note":\s*\{\s*"Excerpt":\s*"([^"]*?)"\s*\}'
        matches = re.findall(pattern, text, re.DOTALL)

        notes = []
        for topic, subtopic, excerpt in matches:
            notes.append(
                {
                    "Topic": topic,
                    "Subtopic": subtopic,
                    "Note": {
                        "Excerpt": excerpt
                    },
                }
            )
        
        return notes

    def take_note(
        self,
        text: str,
        last_note: str,
        file_name: str,
        process_dir: str,
        note_request: str = "",
        teacher_instruction: str = "",
    ) -> List[Dict[str, str]]:
        

        system_prompt,user_prompt = self.create_prompt(text, last_note, note_request=note_request, teacher_instruction=teacher_instruction)
        response = self.call_api(system_prompt=system_prompt, user_prompt=user_prompt)
        if response is None:
            raise RuntimeError("API returned None for reader note generation")
        notes = self.parse_json_output(response.get("content", ""))
        log_token_usage(file_name, "note_taker", response.get("usage", {}), process_dir=process_dir)
        return notes
