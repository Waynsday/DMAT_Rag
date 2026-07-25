"""Section 3.4 — generation with a quantized small language model.

Ollama is the default serving runtime. An extractive baseline is provided for
validation runs on machines with no local model server; like the embedding
stub it labels itself in the audit event.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .config import GenerationConfig
from .retrieve import RetrievedChunk

PROMPT_DIR = Path(__file__).parent / "prompts"

_env = Environment(
    loader=FileSystemLoader(str(PROMPT_DIR)),
    autoescape=select_autoescape(enabled_extensions=(), default=False),
    trim_blocks=True,
    lstrip_blocks=True,
)


def render_prompt(template: str, query: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
    tpl = _env.get_template(f"{template}.j2")
    source = (PROMPT_DIR / f"{template}.j2").read_text(encoding="utf-8")
    prompt = tpl.render(
        query=query,
        contexts=[
            {"n": c.rank, "source": c.source_doc, "text": c.text} for c in chunks
        ],
    )
    return prompt, hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


@dataclass
class Generation:
    answer: str
    prompt_tokens: int
    completion_tokens: int
    refusal: bool


class Generator(Protocol):
    model_id: str
    quantization: str

    def generate(self, prompt: str) -> Generation: ...


_REFUSAL_MARKERS = (
    "i do not know",
    "i don't know",
    "not in the provided context",
    "insufficient context",
    "cannot be determined from the provided",
)


def _is_refusal(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in _REFUSAL_MARKERS)


class OllamaGenerator:
    """Framework default (Section 3.4)."""

    def __init__(self, cfg: GenerationConfig):
        self.cfg = cfg
        self.model_id = cfg.model_id
        self.quantization = cfg.quantization

    def generate(self, prompt: str) -> Generation:
        import requests

        r = requests.post(
            f"{self.cfg.ollama_host}/api/generate",
            json={
                "model": self.cfg.model_id,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": self.cfg.temperature,
                    "num_predict": self.cfg.max_tokens,
                    "seed": self.cfg.seed,
                },
            },
            timeout=self.cfg.timeout_s,
        )
        r.raise_for_status()
        data = r.json()
        answer = data.get("response", "").strip()
        return Generation(
            answer=answer,
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
            refusal=_is_refusal(answer),
        )


class ExtractiveStubGenerator:
    """Validation-only generator.

    Returns the highest-ranked retrieved passage verbatim, prefixed with an
    explicit marker. It performs no language modelling and its output must
    never be reported as a generation result.
    """

    def __init__(self, cfg: GenerationConfig):
        self.cfg = cfg
        self.model_id = cfg.model_id
        self.quantization = cfg.quantization
        self._chunks: list[RetrievedChunk] = []

    def bind_context(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    def generate(self, prompt: str) -> Generation:
        if not self._chunks:
            return Generation("I do not know.", len(prompt.split()), 4, True)
        top = self._chunks[0].text.strip()
        excerpt = " ".join(top.split())[:600]
        answer = f"[VALIDATION STUB - extractive, no language model] {excerpt}"
        return Generation(
            answer=answer,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(answer.split()),
            refusal=False,
        )


def build_generator(cfg: GenerationConfig) -> Generator:
    if cfg.backend == "ollama":
        return OllamaGenerator(cfg)
    if cfg.backend == "extractive-stub":
        return ExtractiveStubGenerator(cfg)
    raise ValueError(f"unknown generation backend {cfg.backend!r}")
