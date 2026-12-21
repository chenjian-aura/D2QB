import json
import re
import time
from typing import Dict, Optional

from openai import OpenAI

from config import AgentConfig


class BaseAgent:
    """Base agent with configurable settings and retry mechanisms."""

    def __init__(self, config: AgentConfig):
        self.config = config
        self._client_cache: Dict[str, OpenAI] = {}

    def _get_client(self, cfg: AgentConfig) -> OpenAI:
        cache_key = f"{(cfg.url or '').rstrip('/') }::{cfg.api_key}"
        client = self._client_cache.get(cache_key)
        if client is None:
            client = OpenAI(api_key=cfg.api_key, base_url=(cfg.url or None))
            self._client_cache[cache_key] = client
        return client

    @staticmethod
    def _model_family(model_name: str) -> str:
        name = (model_name or "").lower()
        if "deepseek" in name:
            return "deepseek"
        if "gpt" in name or "gemini" in name:
            return "gpt_gemini"
        return "default"

    def call_api(
        self,
        user_prompt: str,
        system_prompt: str = "",
        agent_config: Optional[AgentConfig] = None,
    ) -> Optional[Dict]:
        """Call chat-completions APIs with retries and unified token usage output."""
        cfg = agent_config or self.config

        if not (cfg.url or "").strip():
            raise ValueError("API url is empty")
        if not cfg.api_key:
            raise ValueError("API key is empty")

        client = self._get_client(cfg)
        family = self._model_family(cfg.model_name)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload = {
            "model": cfg.model_name,
            "temperature": cfg.temperature,
            "messages": messages,
        }
        if family == "deepseek":
            payload["max_tokens"] = 8192
            payload["extra_body"] = {"thinking": {"type": "disabled"}}
        elif family == "gpt_gemini":
            payload["max_tokens"] = 8192
        else:
            payload["max_tokens"] = 10240

        for attempt in range(cfg.max_retries):
            try:
                response = client.chat.completions.create(**payload)
                content = response.choices[0].message.content
                usage = getattr(response, "usage", None)
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0
                total_tokens = getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or (prompt_tokens + completion_tokens)

                if not content:
                    print(response)
                return {
                    "content": content,
                    "usage": {
                        "prompt_tokens": int(prompt_tokens or 0),
                        "completion_tokens": int(completion_tokens or 0),
                        "total_tokens": int(total_tokens or 0),
                    },
                }

            except Exception as e:
                if attempt < cfg.max_retries - 1:
                    wait_time = cfg.retry_delay * (2**attempt)
                    time.sleep(wait_time)
                else:
                    raise RuntimeError(f"API call failed after {cfg.max_retries} attempts: {e}")

        return None

    _JSON_UNWRAP_PATTERNS = [
        r"```(?:json)?\s*([\s\S]*?)\s*```",
        r"(?:json\s*)?'''\s*([\s\S]*?)\s*'''",
        r'(?:json\s*)?"{3}\s*([\s\S]*?)\s*"{3}',
    ]

    def parse_json_output(self, text: str):
        """Parse JSON from LLM output.

        Handles common wrapper formats (```json, ''', \"\"\") and trailing commas.
        On failure, prints the raw model output and returns None.
        """
        if not text:
            return None

        candidates = []
        seen = set()

        for pattern in self._JSON_UNWRAP_PATTERNS:
            m = re.search(pattern, text)
            if m:
                content = m.group(1).strip()
                if content and content not in seen:
                    seen.add(content)
                    candidates.append(content)

        if text not in seen:
            candidates.append(text)

        for candidate in candidates:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

            repaired = re.sub(r",\s*(\]|\})", r"\1", candidate)
            if repaired != candidate:
                try:
                    return json.loads(repaired)
                except json.JSONDecodeError:
                    pass

        print(f"\n{'='*60}")
        print(f"[ERROR] Failed to parse JSON from LLM output ({len(text)} chars):")
        print(text)
        print(f"{'='*60}\n")
        return None
