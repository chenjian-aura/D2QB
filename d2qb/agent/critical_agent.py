import json
import os
from typing import Any, Dict, List, Optional

from config import AgentConfig
from utils.logger import log_token_usage

from .base_agent import BaseAgent


CRITIQUE_RAW_LOG_DIR = "process/_debug_critique"


class CriticalAgent(BaseAgent):
    DEFAULT_SYSTEM_PROMPT = '''# Role
You are a strict question setter. You are given a question along with its reference answer and analysis. Please verify the following items:
1. Whether the question itself is reasonable. Even minor imprecisions in wording must be corrected. One cannot omit certain conditions merely because the relevant subfield has established standards or conventional practices.
2. Whether the reference answerare/criteria accurate. Strictly check the reference answer/criteria and make it as rigorous and correct as possible.
3. Whether the format is standardized: ensure valid answers or complete evaluation criteria are attached. Ensure that the reference answer meets the format requirements specified in the question text, such as word count, number of bullet points, etc.

Return true only when all above requirements are fully satisfied. If any requirement fails to be met, return false together with a concise suggestion.

# Examples of suggestions you may provide:
For the question: the reconstruction of Russell's criterion could be more explicitly grounded in the passage's wording to avoid interpretive ambiguity.
For the reference answer: The reference answer subtly shifts the meaning of "complete" from "internally coherent" to "comprehensively inclusive," which weakens the force of its criticism. A more precise reading of Russell's original intent would strengthen the argument.

# Output format
Strictly output a single JSON object only, with NO extra text before or after:
{
  "is_valid": true/false,
  "suggestion": "if is_valid is false, you MUST write a specific, concrete and actionable suggestion here; if true, use empty string"
}
'''

    def __init__(self, config: AgentConfig, prompt: str = None):
        super().__init__(config)
        self.system_prompt = prompt or self.DEFAULT_SYSTEM_PROMPT

    def create_prompt(self, qa_text: str, knowledge_list: Optional[List[str]] = None) -> str:
        knowledge_points_list = json.dumps(knowledge_list or [], ensure_ascii=False)
        user_prompt = '''# Knowledge Points List
{knowledge_points_list}

# Given Question and Answer
{qa_text}
'''.format(
            qa_text=qa_text,
            knowledge_points_list=knowledge_points_list,
        )
        return user_prompt

    def _normalize_result(self, parsed: Any, raw_content: str = "") -> Dict[str, Any]:
        if not isinstance(parsed, dict):
            self._log_raw_on_parse_failure(raw_content)
            return {"is_valid": True, "suggestion": ""}

        raw_is_valid = parsed.get("is_valid", parsed.get("is valid", parsed.get("valid", parsed.get("is_correct", parsed.get("is correct", False)))))
        if isinstance(raw_is_valid, bool):
            is_valid = raw_is_valid
        else:
            is_valid = str(raw_is_valid).strip().lower() in {"true", "1", "yes", "y"}

        suggestion = parsed.get("suggestion", parsed.get("advice", ""))
        if suggestion is None:
            suggestion = ""
        suggestion = str(suggestion).strip()

        if not is_valid and not suggestion:
            print(f"[critique] WARNING: is_valid=false but suggestion is empty. Raw keys: {sorted(parsed.keys())}")

        return {"is_valid": is_valid, "suggestion": suggestion}

    def _log_raw_on_parse_failure(self, raw_content: str) -> None:
        """Save the raw model output when JSON parsing fails, for debugging."""
        preview = (raw_content or "").strip()
        if not preview:
            return
        print("[critique] WARNING: critique model returned unparseable output. "
              "Defaulting to is_valid=true (conservative). "
              f"Raw preview (first 200 chars): {preview[:200]}")
        try:
            os.makedirs(CRITIQUE_RAW_LOG_DIR, exist_ok=True)
            import time
            ts = int(time.time() * 1000)
            log_path = os.path.join(CRITIQUE_RAW_LOG_DIR, f"critique_raw_{ts}.txt")
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(raw_content)
        except Exception:
            pass

    def critique_qa(
        self,
        qa_text: str,
        knowledge_list: Optional[List[str]] = None,
        teacher_instruction: str = "",
        file_name: str = "",
        process_dir: str = "process",
    ) -> Dict[str, Any]:
        user_prompt = self.create_prompt(qa_text, knowledge_list=knowledge_list)
        system_prompt = self.system_prompt.replace("{Teacher_Instruction}", teacher_instruction)
        response = self.call_api(system_prompt=system_prompt, user_prompt=user_prompt)
        if response is None:
            raise RuntimeError("API returned None for critique generation")

        if file_name:
            log_token_usage(file_name, "critical_agent", response.get("usage", {}), process_dir=process_dir)

        raw_content = response.get("content", "")
        parsed = self.parse_json_output(raw_content)
        result = self._normalize_result(parsed, raw_content)
        return result
