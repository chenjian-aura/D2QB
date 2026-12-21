from __future__ import annotations
import json
import re
import time
from dataclasses import dataclass, field
from typing import Dict
from openai import OpenAI

@dataclass
class LLMClient:
    url: str
    api_key: str
    model_name: str = ''
    temperature: float = 0.2
    max_retries: int = 3
    retry_delay: float = 1.0
    # Explicitly request low reasoning effort on every evaluation LLM call.
    reasoning: Dict[str, str] | None = field(default_factory=lambda: {"effort": "low"})

    def __post_init__(self) -> None:
        if not self.url:
            raise ValueError('API url is empty')
        if not self.api_key:
            raise ValueError('API key is empty')
        self.client = OpenAI(api_key=self.api_key, base_url=self.url.rstrip('/'))

    def complete(self, prompt: str, system: str = "", *, max_tokens: int = 8192,
                 extra_body: Dict | None = None) -> Dict:
        if not self.model_name:
            raise ValueError('Model name is empty')
        messages = []
        if system:
            messages.append({'role': 'system', 'content': system})
        messages.append({'role': 'user', 'content': prompt})
        last_error = None
        for attempt in range(self.max_retries):
            try:
                request_kwargs = {
                    'model': self.model_name,
                    'temperature': self.temperature,
                    'max_tokens': max_tokens,
                    'messages': messages,
                }
                if extra_body is not None:
                    request_kwargs['extra_body'] = extra_body
                elif self.reasoning:
                    request_kwargs['extra_body'] = {'reasoning': self.reasoning}
                response = self.client.chat.completions.create(**request_kwargs)
                content = ''
                if response.choices:
                    message = response.choices[0].message
                    content = getattr(message, 'content', '') if getattr(message, 'content', '') else ''
                usage = getattr(response, 'usage', None)
                prompt_tokens = int(getattr(usage, 'prompt_tokens', 0) if getattr(usage, 'prompt_tokens', 0) else 0)
                completion_tokens = int(getattr(usage, 'completion_tokens', 0) if getattr(usage, 'completion_tokens', 0) else 0)
                total_tokens = int(getattr(usage, 'total_tokens', 0) if getattr(usage, 'total_tokens', 0) else 0)
                if not total_tokens:
                    total_tokens = prompt_tokens + completion_tokens
                return {'content': content, 'usage': {'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens, 'total_tokens': total_tokens}}
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * 2 ** attempt)
                else:
                    raise RuntimeError(f'LLM call failed after {self.max_retries} attempts: {exc}') from exc
        raise RuntimeError(f'LLM call failed: {last_error}')

    @staticmethod
    def _try_load(text: str):
        candidates = [text]
        # Repair invalid backslash escapes produced by LaTeX in model output
        # (e.g. "\(" and "\frac"), which make the JSON unparsable otherwise.
        candidates.append(re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', text))
        for candidate in candidates:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
        return None

    @staticmethod
    def parse_json_output(text: str):
        if not text:
            return None
        parsed = LLMClient._try_load(text)
        if parsed is not None:
            return parsed
        for pattern in ('```json\\s*([\\s\\S]*?)\\s*```', '```\\s*([\\s\\S]*?)\\s*```', '\\{[\\s\\S]*\\}', '\\[[\\s\\S]*\\]'):
            match = re.search(pattern, text)
            if not match:
                continue
            candidate = match.group(1) if match.groups() else match.group(0)
            parsed = LLMClient._try_load(candidate)
            if parsed is not None:
                return parsed
        return None
