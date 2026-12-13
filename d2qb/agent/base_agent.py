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

    def call_api(
        self,
        *args,
        agent_config: Optional[AgentConfig] = None,
        system_prompt: str = "",
        user_prompt: str = "",
    ) -> Optional[Dict]:
        """Call chat-completions APIs with retries and unified token usage output."""
        if len(args) > 2:
            raise TypeError("call_api accepts at most two positional prompt arguments")
        if len(args) == 1:
            if system_prompt or user_prompt:
                raise TypeError("call_api cannot mix positional prompt arguments with keyword prompts")
            user_prompt = str(args[0])
        elif len(args) == 2:
            if system_prompt or user_prompt:
                raise TypeError("call_api cannot mix positional prompt arguments with keyword prompts")
            system_prompt = str(args[0])
            user_prompt = str(args[1])

        cfg = agent_config or self.config

        if not (cfg.url or "").strip():
            raise ValueError("API url is empty")
        if not cfg.api_key:
            raise ValueError("API key is empty")

        client = self._get_client(cfg)
        messages = []
        if str(system_prompt).strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        if 'deepseek' in cfg.model_name:
            payload = {
                "model": cfg.model_name,
                "temperature": cfg.temperature,
                "max_tokens": 8192,
                "messages": messages,
                "extra_body":{"thinking": {"type": "disabled"}},
            }
        else:
            payload = {
                "model": cfg.model_name,
                "temperature": cfg.temperature,
                "max_tokens": 10240,
                "messages": messages,
            }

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

    def parse_json_output(self, text: str, max_retries: int = 3):
        """Parse JSON from output with retry on failure."""
        for _ in range(max_retries):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass

            match = re.search(r"\[[\s\S]*\]", text)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass

            match = re.search(r"\{[\s\S]*\}", text)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass

            # targeted: find {"is_valid"...} or {"valid"...} object with balanced braces
            match = re.search(r'\{\s*"(?:is_valid|valid|is valid|is_correct|is correct)"\s*:\s*(?:true|false)\s*,[\s\S]*?\}', text)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass

            match = re.search(r"```json\s*([\s\S]*?)\s*```", text)
            if match:
                try:
                    return json.loads(match.group(1))
                except json.JSONDecodeError:
                    pass

            match = re.search(r"```\s*([\s\S]*?)\s*```", text)
            if match:
                try:
                    return json.loads(match.group(1))
                except json.JSONDecodeError:
                    pass

        return None
