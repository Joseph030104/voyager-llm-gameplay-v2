"""Thin LLM / embedding / vector-store layer that replaces Voyager's langchain usage.

Upstream Voyager (2023) depended on `langchain.chat_models.ChatOpenAI`,
`OpenAIEmbeddings` and `langchain.vectorstores.Chroma`. Those import paths no
longer exist in current langchain releases, which is the main reason the
original code no longer installs. This module keeps the exact call surface the
agents use (``llm(messages).content``, ``vectordb.add_texts(...)``,
``vectordb.similarity_search_with_score(...)``, ``vectordb._collection``) but is
implemented directly on the `openai` v1 SDK and `chromadb`, so any
OpenAI-compatible server (Ollama, vLLM, llama.cpp server, LocalAI, OpenAI
itself) works by changing environment variables only.

Environment variables
---------------------
VOYAGER_LLM_BASE_URL     OpenAI-compatible base URL (default: http://localhost:11434/v1, Ollama)
VOYAGER_LLM_API_KEY      API key; local servers ignore it (default: "local")
VOYAGER_EMBED_BASE_URL   Base URL for embeddings (default: same as VOYAGER_LLM_BASE_URL)
VOYAGER_EMBED_MODEL      Embedding model name (default: nomic-embed-text)
VOYAGER_LLM_LOG          If set, a JSONL file that every request/response is appended to
VOYAGER_LLM_EXTRA_BODY   Optional JSON object merged into every chat request, for sampling options
                         the agents do not set, e.g. {"top_p": 0.95, "presence_penalty": 0}
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chromadb
from openai import OpenAI

DEFAULT_BASE_URL = "http://localhost:11434/v1"


# ---------------------------------------------------------------------------
# Message types (same attribute names as langchain.schema so agents are unchanged)
# ---------------------------------------------------------------------------


@dataclass
class BaseMessage:
    content: str
    role: str = field(default="user", init=False)

    def to_openai(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class SystemMessage(BaseMessage):
    role: str = field(default="system", init=False)


@dataclass
class HumanMessage(BaseMessage):
    role: str = field(default="user", init=False)


@dataclass
class AIMessage(BaseMessage):
    role: str = field(default="assistant", init=False)


class SystemMessagePromptTemplate:
    """Minimal stand-in for langchain's template: ``str.format`` on ``{var}`` slots."""

    def __init__(self, template: str):
        self.template = template

    @classmethod
    def from_template(cls, template: str) -> "SystemMessagePromptTemplate":
        return cls(template)

    def format(self, **kwargs: Any) -> SystemMessage:
        return SystemMessage(content=self.template.format(**kwargs))


# ---------------------------------------------------------------------------
# Chat model
# ---------------------------------------------------------------------------


def _client(base_url_env: str = "VOYAGER_LLM_BASE_URL", timeout: float = 600) -> OpenAI:
    base_url = os.environ.get(base_url_env) or os.environ.get(
        "VOYAGER_LLM_BASE_URL", DEFAULT_BASE_URL
    )
    api_key = os.environ.get("VOYAGER_LLM_API_KEY") or os.environ.get(
        "OPENAI_API_KEY", "local"
    )
    return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)


class ChatModel:
    """Callable chat model: ``ChatModel(...)(messages) -> AIMessage``.

    ``request_timeout`` matches the old langchain argument name so call sites
    stay the same. ``extra_body`` is forwarded verbatim, which is how
    server-specific options (e.g. Ollama ``options.num_ctx``) are passed.
    """

    def __init__(
        self,
        model_name: str,
        temperature: float = 0,
        request_timeout: float = 600,
        max_tokens: Optional[int] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        agent: str = "",
        extra_overrides: Optional[Dict[str, Any]] = None,
    ):
        """``extra_overrides`` is merged on top of the extra body (from the argument or the
        environment), e.g. ``{"reasoning_effort": "none"}`` to turn thinking off for one agent."""
        self.model_name = model_name
        self.temperature = temperature
        self.request_timeout = request_timeout
        self.max_tokens = max_tokens
        env_extra = os.environ.get("VOYAGER_LLM_EXTRA_BODY")
        if extra_body is None and env_extra:
            extra_body = json.loads(env_extra)
            if not isinstance(extra_body, dict):
                raise ValueError("VOYAGER_LLM_EXTRA_BODY must be a JSON object")
        if extra_overrides:
            extra_body = {**(extra_body or {}), **extra_overrides}
        self.extra_body = extra_body
        self.agent = agent
        self._client = _client(timeout=request_timeout)
        self._log_path = os.environ.get("VOYAGER_LLM_LOG")

    def __call__(self, messages: Sequence[BaseMessage]) -> AIMessage:
        kwargs: Dict[str, Any] = dict(
            model=self.model_name,
            messages=[m.to_openai() for m in messages],
            temperature=self.temperature,
        )
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        start = time.time()
        resp = self._client.chat.completions.create(**kwargs)
        elapsed = time.time() - start
        content = resp.choices[0].message.content or ""
        self._log(kwargs, resp, content, elapsed)
        return AIMessage(content=content)

    def _log(self, request: Dict[str, Any], resp: Any, content: str, elapsed: float):
        if not self._log_path:
            return
        usage = getattr(resp, "usage", None)
        record = {
            "ts": time.time(),
            "agent": self.agent,
            "model": self.model_name,
            "elapsed_s": round(elapsed, 3),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "finish_reason": resp.choices[0].finish_reason,
            "messages": request["messages"],
            "response": content,
        }
        os.makedirs(os.path.dirname(os.path.abspath(self._log_path)), exist_ok=True)
        with open(self._log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Embeddings + vector store
# ---------------------------------------------------------------------------


class Embeddings:
    def __init__(self, model: Optional[str] = None):
        self.model = model or os.environ.get("VOYAGER_EMBED_MODEL", "nomic-embed-text")
        self._client = _client("VOYAGER_EMBED_BASE_URL", timeout=120)

    def embed(self, texts: List[str]) -> List[List[float]]:
        resp = self._client.embeddings.create(model=self.model, input=texts)
        vectors = [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        # Normalise so L2 distances are comparable across embedding models
        # (Voyager's QA-cache threshold of 0.05 assumed unit-length OpenAI vectors).
        out = []
        for v in vectors:
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / norm for x in v])
        return out


@dataclass
class Document:
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class VectorStore:
    """The subset of langchain's Chroma wrapper that Voyager uses."""

    def __init__(
        self,
        collection_name: str,
        persist_directory: str,
        embedding_function: Optional[Embeddings] = None,
    ):
        self._embeddings = embedding_function or Embeddings()
        self._client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "l2"}
        )

    def add_texts(
        self,
        texts: List[str],
        ids: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> List[str]:
        ids = ids or [str(uuid.uuid4()) for _ in texts]
        kwargs: Dict[str, Any] = dict(
            ids=ids, documents=texts, embeddings=self._embeddings.embed(texts)
        )
        if metadatas:
            kwargs["metadatas"] = metadatas
        self._collection.add(**kwargs)
        return ids

    def similarity_search_with_score(
        self, query: str, k: int = 4
    ) -> List[Tuple[Document, float]]:
        if self._collection.count() == 0:
            return []
        res = self._collection.query(
            query_embeddings=self._embeddings.embed([query]),
            n_results=min(k, self._collection.count()),
        )
        docs = []
        metadatas = res.get("metadatas") or [[{}] * len(res["documents"][0])]
        for text, meta, dist in zip(
            res["documents"][0], metadatas[0], res["distances"][0]
        ):
            docs.append((Document(page_content=text, metadata=meta or {}), dist))
        return docs

    def persist(self) -> None:
        # chromadb.PersistentClient writes through; kept for call-site compatibility.
        return None
