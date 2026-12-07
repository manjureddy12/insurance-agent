"""All OpenAI calls live here, so another provider can replace this file later."""
import logging

from openai import OpenAI
from pydantic import BaseModel

from . import config

log = logging.getLogger("llm")
_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        if not config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set. Add it to backend/.env and restart the server.")
        _client = OpenAI(api_key=config.OPENAI_API_KEY, timeout=90, max_retries=3)
    return _client


def chat(system: str, user: str, history: list[dict] | None = None) -> str:
    """Plain text completion."""
    messages = [{"role": "system", "content": system}, *(history or []), {"role": "user", "content": user}]
    resp = client().chat.completions.create(model=config.OPENAI_MODEL, messages=messages)
    log.info("chat model=%s tokens=%s", config.OPENAI_MODEL, resp.usage.total_tokens if resp.usage else "?")
    return resp.choices[0].message.content or ""


def structured(system: str, user: str, schema: type[BaseModel]):
    """Completion that must match a Pydantic schema (OpenAI structured outputs)."""
    resp = client().chat.completions.parse(
        model=config.OPENAI_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format=schema,
    )
    msg = resp.choices[0].message
    log.info("structured schema=%s tokens=%s", schema.__name__, resp.usage.total_tokens if resp.usage else "?")
    if msg.refusal:
        raise ValueError(f"Model refused: {msg.refusal}")
    return msg.parsed


def embed(texts: list[str]) -> list[list[float]]:
    """Embed texts in batches."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), 64):
        resp = client().embeddings.create(model=config.EMBEDDING_MODEL, input=texts[i:i + 64])
        vectors.extend(d.embedding for d in resp.data)
    return vectors