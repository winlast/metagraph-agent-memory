"""Optional local language-model generator for the LangGraph demonstration."""

from __future__ import annotations

import json
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

Language = Literal["Python", "JavaScript"]


class ModelAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    language: Language
    code: str = Field(min_length=8, max_length=4000)


def generate_answer(url: str, model: str, task: str, language: Language) -> str:
    schema = ModelAnswer.model_json_schema()
    request = {
        "model": model,
        "stream": False,
        "think": False,
        "format": schema,
        "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 512},
        "messages": [
            {
                "role": "system",
                "content": (
                    "Write a short runnable code example for this programming task. "
                    "Use the requested language. When processing text, handle non-ASCII letters, including Cyrillic."
                    " For word counting, treat punctuation as separators and compare case-insensitively."
                    " In JavaScript use Unicode property escapes with the u flag, without ASCII word boundaries."
                    " Return a JSON object following this schema: " + json.dumps(schema)
                ),
            },
            {
                "role": "user",
                "content": json.dumps({"task": task, "language": language}, ensure_ascii=False),
            },
        ],
    }
    with httpx.Client(timeout=120, trust_env=False) as client:
        response = client.post(url.rstrip("/") + "/api/chat", json=request)
        response.raise_for_status()
    answer = ModelAnswer.model_validate_json(response.json()["message"]["content"])
    if answer.language != language:
        raise ValueError(f"Ollama returned {answer.language}, expected {language}")
    return answer.code
