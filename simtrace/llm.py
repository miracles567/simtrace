import json
import os
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class ChatModel:
    base_url: str
    model: str
    api_key: str

    @classmethod
    def from_env(cls):
        base_url = os.environ.get("SIMTRACE_BASE_URL", "").rstrip("/")
        model = os.environ.get("SIMTRACE_MODEL", "").strip()
        if not base_url.startswith(("http://", "https://")) or not model:
            raise ValueError("--llm requires SIMTRACE_BASE_URL and SIMTRACE_MODEL")
        return cls(base_url, model, os.environ.get("SIMTRACE_API_KEY", ""))

    async def complete(self, instruction, data):
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        async with httpx.AsyncClient(timeout=25, headers=headers) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": instruction},
                        {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
                    ],
                },
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("Expected text content from chat endpoint")
            return content.strip()
