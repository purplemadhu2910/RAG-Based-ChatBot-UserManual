"""Retrieval-Augmented Generation (RAG) pipeline backed by FAISS and Ollama / Groq."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import httpx
from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq, RateLimitError

from config import (
    NOT_AVAILABLE_MESSAGE,
    SYSTEM_PROMPT_TEMPLATE,
    Settings,
    get_settings,
    is_groq_api_key_configured,
    redact_secrets,
)
from embeddings import EmbeddingGenerator
from vector_store import FAISSVectorStore, RetrievedChunk

logger = logging.getLogger(__name__)


class RAGPipelineError(Exception):
    """Raised when the RAG pipeline cannot complete due to configuration or LLM errors."""


@dataclass(frozen=True)
class RAGResponse:
    """Structured response produced by the RAG pipeline."""

    answer: str
    citations: list[int] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    is_grounded: bool = True
    max_score: float = 0.0
    model_used: str = ""


def format_context(retrieved_chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit page numbers for LLM context grounding."""
    formatted_sections: list[str] = []
    for idx, item in enumerate(retrieved_chunks, start=1):
        formatted_sections.append(
            f"[Passage {idx} | Page {item.chunk.page_number} | Similarity: {item.score:.2f}]\n"
            f"{item.chunk.text}"
        )
    return "\n\n---\n\n".join(formatted_sections)


def _is_refusal_response(answer_text: str) -> bool:
    """Return True if the LLM answer is purely a refusal / out-of-scope response."""
    lowered = answer_text.strip().lower()
    if not lowered:
        return True
    if NOT_AVAILABLE_MESSAGE.lower() in lowered:
        if not re.search(r"\bpage\s+\d+\b", lowered):
            return True
    unrelated_markers = (
        "i can only answer questions based on the uploaded",
        "i can only answer questions based on the document",
        "unrelated to the uploaded manual",
        "unrelated to the hp laptop manual",
    )
    if any(marker in lowered for marker in unrelated_markers) and not re.search(
        r"\bpage\s+\d+\b", lowered
    ):
        return True
    return False


class RAGPipeline:
    """Coordinates query embedding, FAISS retrieval, strict prompting, and LLM generation."""

    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        vector_store: FAISSVectorStore,
        settings: Settings | None = None,
        groq_client: Any | None = None,
        http_client: Any | None = None,
    ) -> None:
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store
        self.settings = settings or get_settings()
        self._groq_client = groq_client
        self._http_client = http_client

    def _get_groq_client(self) -> Any:
        """Return an initialized Groq client, validating the API key."""
        if self._groq_client is not None:
            return self._groq_client

        api_key = self.settings.groq_api_key
        if not is_groq_api_key_configured(api_key):
            raise RAGPipelineError(
                "GROQ_API_KEY is missing. Please set a valid GROQ_API_KEY in your .env file."
            )
        self._groq_client = Groq(api_key=api_key)
        return self._groq_client

    def _generate_with_groq(self, system_prompt: str, question: str) -> str:
        """Generate an answer using the Groq Cloud chat completions API."""
        client = self._get_groq_client()
        try:
            completion = client.chat.completions.create(
                model=self.settings.groq_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                ],
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
        except AuthenticationError as exc:
            logger.exception("Groq API authentication failed.")
            raise RAGPipelineError(
                "Groq API authentication failed. Please verify your GROQ_API_KEY."
            ) from exc
        except RateLimitError as exc:
            logger.warning("Groq API rate limit reached: %s", exc)
            raise RAGPipelineError(
                "Groq API rate limit reached. Please wait a moment and try again."
            ) from exc
        except APIConnectionError as exc:
            logger.exception("Unable to connect to Groq API.")
            raise RAGPipelineError(
                "Could not connect to the Groq API. Please check your internet connection."
            ) from exc
        except APIStatusError as exc:
            logger.exception("Groq API returned an error status: %s", exc.status_code)
            detail = ""
            if isinstance(getattr(exc, "body", None), dict):
                detail = str(exc.body.get("error", {}).get("message", "")).strip()
            detail = redact_secrets(detail or str(exc))
            raise RAGPipelineError(
                f"Groq API error ({exc.status_code}): {detail}"
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error during Groq LLM generation.")
            raise RAGPipelineError(f"Unexpected LLM error: {redact_secrets(str(exc))}") from exc

        if completion.choices and completion.choices[0].message:
            return (completion.choices[0].message.content or "").strip()
        return ""

    def _generate_with_ollama(self, system_prompt: str, question: str) -> str:
        """Generate an answer using Ollama (/api/chat) or an OpenAI-compatible (/v1) endpoint."""
        base_url = self.settings.ollama_base_url.rstrip("/")
        if not base_url:
            raise RAGPipelineError(
                "OLLAMA_BASE_URL is missing. Set OLLAMA_BASE_URL in your .env file."
            )
        if not self.settings.ollama_model:
            raise RAGPipelineError(
                "OLLAMA_MODEL is missing. Set OLLAMA_MODEL in your .env file."
            )

        headers = {"Content-Type": "application/json"}
        if self.settings.ollama_api_key:
            headers["Authorization"] = f"Bearer {self.settings.ollama_api_key}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        is_openai_compat = base_url.endswith("/v1")
        if is_openai_compat:
            endpoint = f"{base_url}/chat/completions"
            payload: dict[str, Any] = {
                "model": self.settings.ollama_model,
                "messages": messages,
                "temperature": self.settings.llm_temperature,
                "max_tokens": self.settings.llm_max_tokens,
            }
        else:
            endpoint = f"{base_url}/api/chat"
            payload = {
                "model": self.settings.ollama_model,
                "messages": messages,
                "stream": False,
                "keep_alive": "15m",
                "options": {
                    "temperature": self.settings.llm_temperature,
                    "num_predict": self.settings.llm_max_tokens,
                    "num_ctx": self.settings.ollama_num_ctx,
                },
            }

        try:
            if self._http_client is not None:
                response = self._http_client.post(
                    endpoint,
                    json=payload,
                    headers=headers,
                    timeout=self.settings.llm_timeout_seconds,
                )
                response.raise_for_status()
                data = response.json()
            elif not is_openai_compat:
                stream_payload = {**payload, "stream": True}
                timeout = httpx.Timeout(
                    connect=10.0,
                    read=self.settings.llm_timeout_seconds,
                    write=30.0,
                    pool=10.0,
                )
                chunks_out: list[str] = []
                with httpx.stream(
                    "POST",
                    endpoint,
                    json=stream_payload,
                    headers=headers,
                    timeout=timeout,
                ) as response:
                    if response.is_error:
                        response.read()
                        response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue
                        chunk_data = json.loads(line)
                        piece = (chunk_data.get("message") or {}).get("content") or ""
                        if piece:
                            chunks_out.append(str(piece))
                return "".join(chunks_out).strip()
            else:
                response = httpx.post(
                    endpoint,
                    json=payload,
                    headers=headers,
                    timeout=self.settings.llm_timeout_seconds,
                )
                response.raise_for_status()
                data = response.json()
        except httpx.ConnectError as exc:
            logger.exception("Unable to connect to Ollama endpoint '%s'.", endpoint)
            raise RAGPipelineError(
                f"Could not connect to Ollama at {base_url}. "
                "Make sure Ollama is running (or verify OLLAMA_BASE_URL)."
            ) from exc
        except httpx.TimeoutException as exc:
            logger.warning("Ollama request to '%s' timed out.", endpoint)
            raise RAGPipelineError(
                f"Ollama request timed out after {self.settings.llm_timeout_seconds:.0f}s."
            ) from exc
        except httpx.HTTPStatusError as exc:
            logger.exception("Ollama endpoint returned HTTP %s.", exc.response.status_code)
            detail = ""
            try:
                err_body = exc.response.json()
                if isinstance(err_body, dict):
                    detail = str(err_body.get("error") or err_body.get("detail") or "").strip()
            except Exception:
                detail = ""
            detail = detail or exc.response.text or str(exc)
            hint = (
                f" Run 'ollama pull {self.settings.ollama_model}' if the model is not downloaded."
                if exc.response.status_code == 404 and not is_openai_compat
                else ""
            )
            raise RAGPipelineError(
                f"Ollama API error ({exc.response.status_code}): {detail}.{hint}".strip()
            ) from exc
        except httpx.RequestError as exc:
            logger.exception("Network error calling Ollama endpoint '%s'.", endpoint)
            raise RAGPipelineError(
                f"Error communicating with Ollama endpoint: {redact_secrets(str(exc))}"
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error during Ollama LLM generation.")
            raise RAGPipelineError(f"Unexpected Ollama error: {redact_secrets(str(exc))}") from exc

        if is_openai_compat:
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                return str((choices[0].get("message") or {}).get("content") or "").strip()
            return ""

        return str((data.get("message") or {}).get("content") or "").strip()

    def answer_question(self, question: str) -> RAGResponse:
        """Retrieve relevant PDF passages and generate a strictly grounded answer."""
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            raise ValueError("Please enter a valid question.")

        if not self.vector_store.is_ready:
            raise RAGPipelineError("No processed PDF index is available. Please upload a PDF first.")

        query_embedding = self.embedding_generator.embed_query(cleaned_question)
        search_result = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=self.settings.top_k_results,
            score_threshold=self.settings.similarity_threshold,
        )

        model_used = (
            self.settings.groq_model
            if (self._groq_client is not None or self.settings.llm_provider == "groq")
            else self.settings.ollama_model
        )

        if not search_result.relevant_chunks:
            logger.info(
                "Question rejected by similarity threshold (max_score=%.4f < %.2f).",
                search_result.max_score,
                self.settings.similarity_threshold,
            )
            return RAGResponse(
                answer=NOT_AVAILABLE_MESSAGE,
                citations=[],
                retrieved_chunks=[],
                is_grounded=False,
                max_score=search_result.max_score,
                model_used=model_used,
            )

        context_text = format_context(search_result.relevant_chunks)
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            context=context_text,
            question=cleaned_question,
        )

        if self._groq_client is not None or self.settings.llm_provider == "groq":
            answer_text = self._generate_with_groq(system_prompt, cleaned_question)
        elif self.settings.llm_provider == "ollama":
            answer_text = self._generate_with_ollama(system_prompt, cleaned_question)
        else:
            raise RAGPipelineError(
                f"Unsupported LLM_PROVIDER '{self.settings.llm_provider}'. Use 'ollama' or 'groq'."
            )

        if not answer_text:
            answer_text = NOT_AVAILABLE_MESSAGE

        is_refusal = _is_refusal_response(answer_text)
        citations = (
            []
            if is_refusal
            else sorted({item.chunk.page_number for item in search_result.relevant_chunks})
        )

        logger.info(
            "Generated answer using '%s' (provider=%s, grounded=%s, citations=%s).",
            model_used,
            "groq" if (self._groq_client is not None or self.settings.llm_provider == "groq") else self.settings.llm_provider,
            not is_refusal,
            citations,
        )
        return RAGResponse(
            answer=answer_text,
            citations=citations,
            retrieved_chunks=search_result.relevant_chunks,
            is_grounded=not is_refusal,
            max_score=search_result.max_score,
            model_used=model_used,
        )
