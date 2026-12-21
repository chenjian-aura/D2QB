import json
from typing import List

from config import AgentConfig
from utils.logger import log_token_usage

from .base_agent import BaseAgent


class MemorySummaryAgent(BaseAgent):
    DEFAULT_PROMPT = """You are sorting your memory. The history has been input as an array. Compress the input JSON string array into a new JSON string array.
Rule 1: Output only pure valid JSON array. No extra explanation, no markdown.
Rule 2: Merge only highly similar and closely related content into one array element.
Rule 3: Content belonging to different majors, different application scenarios, or different problem types must be split into separate elements. Do not merge all into one.
Rule 4: Sort and group by major category first. Each category should be one independent string element. Keep the core problem characteristics of each category intact, with wording concise and organized.
Rule 5: Do not over-unify generalization. Preserve the obvious differentiation of each category.
"""

    def __init__(self, config: AgentConfig, prompt: str = None):
        super().__init__(config)
        self.prompt_template = prompt or self.DEFAULT_PROMPT

    def summarize_items(
        self,
        items: List[str],
        field_name: str,
        file_name: str = "",
        process_dir: str = "process",
    ) -> List[str]:
        system_prompt = self.prompt_template
        prompt = '''# input items
{items}
'''.format(
            field_name=field_name,
            items=json.dumps(items, ensure_ascii=False, indent=2),
        )
        response = self.call_api(system_prompt=system_prompt, user_prompt=prompt)
        if response is None:
            raise RuntimeError("API returned None for memory summary")

        if file_name:
            log_token_usage(file_name, "generator_memory_summary", response.get("usage", {}), process_dir=process_dir)

        parsed = self.parse_json_output(response.get("content", ""))
        if isinstance(parsed, list):
            result = [str(item).strip() for item in parsed if str(item).strip()]
            if result:
                return result[:10]

        return [str(item).strip() for item in items if str(item).strip()][:10]
