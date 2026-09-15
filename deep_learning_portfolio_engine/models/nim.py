"""Hosted NVIDIA NIM client for Nemotron models."""

import os
from pathlib import Path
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

    def edit_file(
        self,
        file_path: str,
        instruction: str,
        workspace_root: Optional[str] = None,
        apply: bool = False,
    ) -> str:
        """Generate a replacement file and optionally write it after review."""
        root = Path(workspace_root or os.getcwd()).resolve()
        target = (root / file_path).resolve()
        if target != root and root not in target.parents:
            raise ValueError("file_path must stay inside workspace_root")

        original = target.read_text(encoding="utf-8") if target.exists() else ""
        prompt = f"""
You are editing one source file.
Path: {target.relative_to(root).as_posix()}
User instruction: {instruction}

Current file:
```text
{original}
```

Return the complete replacement file only, inside one ```text fenced block.
Do not include explanations, patch markers, or unrelated files.
""".strip()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=4096,
        )
        content = response.choices[0].message.content or ""
        start = content.find("```")
        if start < 0:
            raise ValueError("Model response did not contain a fenced replacement file")
        first_line_end = content.find("\n", start)
        end = content.find("```", first_line_end + 1)
        if first_line_end < 0 or end < 0:
            raise ValueError("Model response contained an incomplete fenced file")
        replacement = content[first_line_end + 1:end]
        if not apply:
            return replacement

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(replacement, encoding="utf-8")
        return replacement