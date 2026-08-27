"""Hosted NVIDIA NIM client for Nemotron models."""

import os
from typing import Optional

from openai import OpenAI


class NimClient:
    """Send chat completions to NVIDIA's OpenAI-compatible NIM endpoint."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        resolved_api_key = api_key or os.getenv("NIM_API_KEY")
        if not resolved_api_key:
            raise ValueError("NIM_API_KEY is not set")

        self.model = model or os.getenv(
            "NIM_MODEL", "nvidia/llama-3.1-nemotron-ultra-253b-v1"
        )
        self.client = OpenAI(
            api_key=resolved_api_key,
            base_url=base_url or os.getenv(
                "NIM_BASE_URL", "https://integrate.api.nvidia.com/v1"
            ),
        )

    def chat(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Return Nemotron's response to a prompt."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_tokens=512,
        )
        return response.choices[0].message.content or ""