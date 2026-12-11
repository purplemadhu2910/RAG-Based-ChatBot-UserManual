"""Comprehensive unit and integration tests for the HP Laptop Manual RAG Assistant."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pymupdf as fitz
import pytest

from config import (
    NOT_AVAILABLE_MESSAGE,
    Settings,
    is_groq_api_key_configured,
    redact_secrets,
)
from embeddings import EmbeddingGenerator
from pdf_processor import PDFValidationError, clean_text, process_pdf
from rag_pipeline import RAGPipeline, RAGPipelineError, format_context
from text_chunker import DocumentChunker
from vector_store import FAISSVectorStore


def build_sample_hp_manual_pdf() -> bytes:
    """Create a realistic multi-page HP Laptop User Manual PDF in memory using PyMuPDF."""
    pages = [
        (
            "HP Pavilion Aero 13-be2000 Laptop PC\n"
            "User Guide & Technical Reference\n\n"
            "Chapter 1: Getting to know your computer\n"
            "Right side components:\n"
            "1. USB Type-A 5 Gbps port (connects standard USB accessories).\n"
            "2. AC power connector and battery charge LED indicator.\n"
            "   - White light: AC adapter connected and battery is fully charged.\n"
            "   - Amber light: AC adapter connected and battery is charging.\n"
            "   - Off: AC adapter is disconnected.\n"
            "Left side components:\n"
            "1. HDMI 2.1 port for external 4K displays.\n"
            "2. SuperSpeed USB Type-C 10 Gbps port supporting USB Power Delivery and DisplayPort 1.4.\n"
            "3. Headphone/microphone combo jack (3.5 mm)."
        ),
        (
            "Chapter 2: Hardware Specifications\n"
            "Display: 13.3-inch diagonal WUXGA (1920 x 1200) IPS, anti-glare, 400 nits, 100% sRGB.\n"
            "Processor: AMD Ryzen 7 7735U (up to 4.75 GHz max boost clock, 8 cores, 16 threads).\n"
            "Memory: 16 GB LPDDR5-6400 MHz onboard RAM (non-upgradeable).\n"
            "Storage: 512 GB PCIe NVMe M.2 Solid State Drive.\n"
            "Battery: 3-cell, 43 Wh Li-ion polymer internal non-removable battery.\n"
            "Power Adapter: 65 W Smart AC power adapter.\n"
            "Wireless: Realtek Wi-Fi 6 (2x2) and Bluetooth 5.3 wireless card.\n"
            "Weight: Starting at 0.99 kg (2.18 lb)."
        ),
        (
            "Chapter 3: Power Management and Battery Care\n"
            "Charging the battery:\n"
            "Connect the 65 W AC adapter to the AC power connector on the right side or use a "
            "compatible USB Type-C Power Delivery charger on the left USB-C port.\n"
            "HP Fast Charge recharges the battery up to 50% within 30 minutes when the computer "
            "is turned off or in Sleep mode.\n"
            "To preserve battery lifespan during long-term storage (more than 2 weeks), charge "
            "the battery to approximately 50% and turn off the computer completely using Shut down."
        ),
        (
            "Chapter 4: Keyboard and Precision Touchpad\n"
            "Using touchpad gestures:\n"
            "- Tap with one finger to select an item.\n"
            "- Tap with two fingers to open the context menu (right-click).\n"
            "- Place two fingers on the touchpad and slide up or down to scroll.\n"
            "- Pinch or stretch with two fingers to zoom in or out.\n"
            "Keyboard backlight:\n"
            "Press the f4 key (or fn + f4 depending on Action Keys Mode) to toggle keyboard "
            "backlight brightness between low, high, and off."
        ),
        (
            "Chapter 5: Troubleshooting Common Issues\n"
            "Issue 1: Computer does not turn on.\n"
            "- Connect the AC adapter and verify the battery LED illuminates amber or white.\n"
            "- Perform a hard reset: disconnect AC power and all external devices, then press "
            "and hold the power button for 15 seconds. Reconnect the AC adapter and press the power button.\n\n"
            "Issue 2: Wi-Fi connection drops or cannot connect.\n"
            "- Press the Airplane mode key (f12) to ensure Airplane mode is turned off.\n"
            "- Restart the wireless router and run Windows Network Diagnostics.\n\n"
            "Issue 3: Computer feels warm or fan noise is loud.\n"
            "- Place the laptop on a hard, flat surface so air vents on the bottom are not blocked.\n"
            "- Open HP Command Center and switch thermal profile to Cool or Quiet mode."
        ),
        (
            "Chapter 6: Battery Calibration and Replacement Notice\n"
            "Because the 43 Wh battery is sealed internally, do not attempt to remove or replace "
            "the battery yourself. Contact HP Authorized Service for battery service.\n"
            "To recalibrate the battery fuel gauge: charge the battery to 100%, leave it connected "
            "for 2 additional hours, disconnect the AC adapter and discharge until the computer "
            "enters hibernation, then recharge uninterrupted to 100%."
        ),
    ]

    doc = fitz.open()
    doc.set_metadata({"title": "HP Pavilion Aero 13 User Guide", "author": "HP Inc."})
    for text in pages:
        page = doc.new_page()
        rect = fitz.Rect(50, 50, 545, 790)
        page.insert_textbox(rect, text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture(scope="module")
def embedder() -> EmbeddingGenerator:
    """Load SentenceTransformer all-MiniLM-L6-v2 once per test module."""
    return EmbeddingGenerator(model_name="all-MiniLM-L6-v2")


@pytest.fixture(scope="module")
def indexed_manual(embedder: EmbeddingGenerator):
    """Process, chunk, embed, and index the sample HP laptop manual PDF."""
    pdf_bytes = build_sample_hp_manual_pdf()
    doc_data = process_pdf(pdf_bytes, filename="hp_pavilion_aero_13_manual.pdf")
    chunker = DocumentChunker(chunk_size=800, chunk_overlap=150)
    chunks = chunker.chunk_document(doc_data)
    embeddings = embedder.embed_texts([c.text for c in chunks])
    store = FAISSVectorStore()
    store.build_index(chunks=chunks, embeddings=embeddings)
    return doc_data, chunks, store


def _make_mock_groq(reply_text: str) -> MagicMock:
    """Build a mock Groq client returning a fixed chat completion text."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=reply_text))]
    )
    return mock_client


# ---------------------------------------------------------------------------
# PDF Validation & Text Processing Tests
# ---------------------------------------------------------------------------


def test_clean_text_removes_artifacts_preserves_structure():
    raw = "HP\x00 Pavilion\u200b   Aero\t13\r\n\r\n\r\nLine   two  "
    cleaned = clean_text(raw)
    assert cleaned == "HP Pavilion Aero 13\n\nLine two"


def test_pdf_validation_rejects_empty_file():
    with pytest.raises(PDFValidationError, match="empty"):
        process_pdf(b"", "manual.pdf")


def test_pdf_validation_rejects_non_pdf_extension():
    with pytest.raises(PDFValidationError, match="Unsupported file type"):
        process_pdf(b"%PDF-1.4 content", "manual.txt")


def test_pdf_validation_rejects_corrupted_pdf():
    with pytest.raises(PDFValidationError, match="corrupted|Unable to open"):
        process_pdf(b"%PDF-1.4\nnot valid pdf structure at all", "broken.pdf")


def test_pdf_validation_rejects_blank_image_only_pdf():
    doc = fitz.open()
    doc.new_page()
    blank_bytes = doc.tobytes()
    doc.close()

    with pytest.raises(PDFValidationError, match="No extractable text"):
        process_pdf(blank_bytes, "blank.pdf")


def test_pdf_validation_rejects_encrypted_pdf():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret manual")
    encrypted_bytes = doc.tobytes(
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()

    with pytest.raises(PDFValidationError, match="encrypted|password-protected"):
        process_pdf(encrypted_bytes, "locked.pdf")


def test_chunker_preserves_page_numbers_and_metadata(indexed_manual):
    doc_data, chunks, _ = indexed_manual
    assert doc_data.total_pages == 6
    assert doc_data.pages_with_text == 6
    assert doc_data.metadata["title"] == "HP Pavilion Aero 13 User Guide"
    assert len(chunks) >= 6
    for chunk in chunks:
        assert 1 <= chunk.page_number <= 6
        assert chunk.metadata["source"] == "hp_pavilion_aero_13_manual.pdf"
        assert chunk.metadata["page_number"] == chunk.page_number


# ---------------------------------------------------------------------------
# Scenarios A–H RAG Pipeline Tests
# ---------------------------------------------------------------------------


def test_scenario_a_explicit_answer_in_pdf(embedder, indexed_manual):
    """Scenario A: Explicit information (touchpad gestures / keyboard backlight on page 4)."""
    _, _, store = indexed_manual
    mock_groq = _make_mock_groq(
        "To scroll using the touchpad, place two fingers on the touchpad and slide up or down (Page 4)."
    )
    settings = Settings(groq_api_key="test-key", similarity_threshold=0.28)
    pipeline = RAGPipeline(embedder, store, settings=settings, groq_client=mock_groq)

    response = pipeline.answer_question("How do I scroll using the touchpad?")
    assert response.is_grounded is True
    assert 4 in response.citations
    assert "Page 4" in response.answer
    assert any(rc.chunk.page_number == 4 for rc in response.retrieved_chunks)


def test_scenario_b_multi_page_synthesis(embedder, indexed_manual):
    """Scenario B: Question spanning multiple pages (charging on p.3 & calibration/replacement on p.6)."""
    _, _, store = indexed_manual
    mock_groq = _make_mock_groq(
        "You can charge via the 65 W AC adapter or USB-C PD (Page 3), and recalibrate the "
        "battery fuel gauge by charging to 100% for 2 extra hours, discharging to hibernation, "
        "and recharging to 100% (Page 6)."
    )
    settings = Settings(groq_api_key="test-key", similarity_threshold=0.25, top_k_results=5)
    pipeline = RAGPipeline(embedder, store, settings=settings, groq_client=mock_groq)

    response = pipeline.answer_question(
        "How should I charge the battery, store it long-term, and recalibrate the battery fuel gauge?"
    )
    assert response.is_grounded is True
    assert 3 in response.citations
    assert 6 in response.citations


def test_scenario_c_laptop_specifications(embedder, indexed_manual):
    """Scenario C: Hardware specifications (Page 2)."""
    _, _, store = indexed_manual
    mock_groq = _make_mock_groq(
        "The laptop features 16 GB LPDDR5-6400 MHz onboard RAM (non-upgradeable) and a 512 GB "
        "PCIe NVMe M.2 SSD (Page 2)."
    )
    settings = Settings(groq_api_key="test-key", similarity_threshold=0.28)
    pipeline = RAGPipeline(embedder, store, settings=settings, groq_client=mock_groq)

    response = pipeline.answer_question("What are the RAM and SSD storage specifications?")
    assert response.is_grounded is True
    assert 2 in response.citations


def test_scenario_d_troubleshooting_question(embedder, indexed_manual):
    """Scenario D: Troubleshooting steps (Page 5)."""
    _, _, store = indexed_manual
    mock_groq = _make_mock_groq(
        "Disconnect AC power and external devices, hold the power button for 15 seconds, then "
        "reconnect the AC adapter and press the power button (Page 5)."
    )
    settings = Settings(groq_api_key="test-key", similarity_threshold=0.28)
    pipeline = RAGPipeline(embedder, store, settings=settings, groq_client=mock_groq)

    response = pipeline.answer_question("What should I do if my HP laptop does not turn on?")
    assert response.is_grounded is True
    assert 5 in response.citations


def test_scenario_e_unrelated_question_rejected_by_threshold(embedder, indexed_manual):
    """Scenario E: Unrelated off-topic question must be rejected without calling LLM."""
    _, _, store = indexed_manual
    mock_groq = _make_mock_groq("SHOULD NOT BE CALLED")
    settings = Settings(groq_api_key="test-key", similarity_threshold=0.28)
    pipeline = RAGPipeline(embedder, store, settings=settings, groq_client=mock_groq)

    response = pipeline.answer_question("What is the best recipe for chocolate chip cookies?")
    assert response.answer == NOT_AVAILABLE_MESSAGE
    assert response.is_grounded is False
    assert response.citations == []
    assert response.retrieved_chunks == []
    mock_groq.chat.completions.create.assert_not_called()


def test_scenario_f_missing_detail_not_in_pdf(embedder, indexed_manual):
    """Scenario F: Question about detail absent from the PDF returns strict fallback."""
    _, _, store = indexed_manual
    mock_groq = _make_mock_groq(NOT_AVAILABLE_MESSAGE)
    settings = Settings(groq_api_key="test-key", similarity_threshold=0.28)
    pipeline = RAGPipeline(embedder, store, settings=settings, groq_client=mock_groq)

    response = pipeline.answer_question("What is the retail launch price in USD and warranty phone number?")
    assert response.answer == NOT_AVAILABLE_MESSAGE
    assert response.is_grounded is False
    assert response.citations == []


def test_scenario_g_incorrect_assumption_question(embedder, indexed_manual):
    """Scenario G: Question with wrong assumption (removable AA batteries) retrieves battery docs."""
    _, _, store = indexed_manual
    mock_groq = _make_mock_groq(
        "The manual states the laptop has a 3-cell, 43 Wh Li-ion polymer internal non-removable "
        "battery (Page 2) and instructs users not to attempt removing or replacing it (Page 6). "
        "There is no mention of removable AA batteries."
    )
    settings = Settings(groq_api_key="test-key", similarity_threshold=0.25)
    pipeline = RAGPipeline(embedder, store, settings=settings, groq_client=mock_groq)

    response = pipeline.answer_question("How do I replace the removable AA batteries in this laptop?")
    assert response.is_grounded is True
    assert any(p in response.citations for p in (2, 6))
    # Verify strict rules were sent to Groq in system prompt
    sent_messages = mock_groq.chat.completions.create.call_args.kwargs["messages"]
    assert "Never make assumptions" in sent_messages[0]["content"]
    assert "Retrieved Context:" in sent_messages[0]["content"]


def test_scenario_h_insufficient_context_refusal(embedder, indexed_manual):
    """Scenario H: Insufficient info in retrieved chunks produces refusal with zero citations."""
    _, _, store = indexed_manual
    mock_groq = _make_mock_groq(NOT_AVAILABLE_MESSAGE)
    settings = Settings(groq_api_key="test-key", similarity_threshold=0.25)
    pipeline = RAGPipeline(embedder, store, settings=settings, groq_client=mock_groq)

    response = pipeline.answer_question("What exact Linux kernel version ships preinstalled on this laptop?")
    assert response.answer == NOT_AVAILABLE_MESSAGE
    assert response.is_grounded is False
    assert response.citations == []


def test_missing_api_key_raises_clear_error(embedder, indexed_manual):
    _, _, store = indexed_manual
    settings = Settings(llm_provider="groq", groq_api_key="", similarity_threshold=0.25)
    pipeline = RAGPipeline(embedder, store, settings=settings)

    with pytest.raises(RAGPipelineError, match="GROQ_API_KEY is missing"):
        pipeline.answer_question("What is the display resolution?")


def test_ollama_native_api_chat_endpoint(embedder, indexed_manual):
    """Verify Ollama /api/chat integration produces grounded answers and citations."""
    _, _, store = indexed_manual
    mock_http = MagicMock()
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "message": {
            "role": "assistant",
            "content": "The laptop has a 13.3-inch WUXGA (1920 x 1200) IPS display (Page 2).",
        }
    }
    mock_http.post.return_value = mock_resp

    settings = Settings(
        llm_provider="ollama",
        ollama_base_url="http://localhost:11434",
        ollama_model="llama3.1:8b",
        similarity_threshold=0.25,
    )
    pipeline = RAGPipeline(embedder, store, settings=settings, http_client=mock_http)

    response = pipeline.answer_question("What are the display specifications?")
    assert response.is_grounded is True
    assert 2 in response.citations
    assert response.model_used == "llama3.1:8b"
    call_args = mock_http.post.call_args
    assert call_args.args[0] == "http://localhost:11434/api/chat"
    assert call_args.kwargs["json"]["stream"] is False
    assert call_args.kwargs["json"]["model"] == "llama3.1:8b"


def test_ollama_openai_compatible_v1_endpoint(embedder, indexed_manual):
    """Verify OpenAI-compatible /v1/chat/completions endpoint and bearer token support."""
    _, _, store = indexed_manual
    mock_http = MagicMock()
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "Hold the power button for 15 seconds to perform a hard reset (Page 5)."
                }
            }
        ]
    }
    mock_http.post.return_value = mock_resp

    settings = Settings(
        llm_provider="ollama",
        ollama_base_url="http://company-llm.internal:8000/v1",
        ollama_model="llama3.1:8b",
        ollama_api_key="internal-secret",
        similarity_threshold=0.25,
    )
    pipeline = RAGPipeline(embedder, store, settings=settings, http_client=mock_http)

    response = pipeline.answer_question("What should I do if the laptop does not turn on?")
    assert response.is_grounded is True
    assert 5 in response.citations
    call_args = mock_http.post.call_args
    assert call_args.args[0] == "http://company-llm.internal:8000/v1/chat/completions"
    assert call_args.kwargs["headers"]["Authorization"] == "Bearer internal-secret"


def test_ollama_connection_error_raises_clear_message(embedder, indexed_manual):
    """Verify clear error when Ollama server is unreachable."""
    import httpx

    _, _, store = indexed_manual
    mock_http = MagicMock()
    mock_http.post.side_effect = httpx.ConnectError("Connection refused")

    settings = Settings(
        llm_provider="ollama",
        ollama_base_url="http://localhost:11434",
        ollama_model="llama3.1:8b",
        similarity_threshold=0.25,
    )
    pipeline = RAGPipeline(embedder, store, settings=settings, http_client=mock_http)

    with pytest.raises(RAGPipelineError, match="Could not connect to Ollama"):
        pipeline.answer_question("What is the display resolution?")


def test_ollama_404_model_not_found_hints_pull(embedder, indexed_manual):
    """Verify 404 from Ollama surfaces model pull hint."""
    import httpx

    _, _, store = indexed_manual
    mock_http = MagicMock()
    req = httpx.Request("POST", "http://localhost:11434/api/chat")
    resp = httpx.Response(404, request=req, json={"error": "model 'llama3.1:8b' not found"})
    mock_http.post.return_value = resp

    settings = Settings(
        llm_provider="ollama",
        ollama_base_url="http://localhost:11434",
        ollama_model="llama3.1:8b",
        similarity_threshold=0.25,
    )
    pipeline = RAGPipeline(embedder, store, settings=settings, http_client=mock_http)

    with pytest.raises(RAGPipelineError, match="ollama pull llama3.1:8b"):
        pipeline.answer_question("What is the display resolution?")


def test_streamlit_three_stage_workflow():
    """Verify Screen 1 (Welcome), Screen 2 (Processing), and Screen 3 (Chat) end-to-end."""
    import hashlib
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45)

    # Screen 1: Welcome / Upload Screen (no chat interface before upload)
    at.run()
    assert not at.exception
    assert at.session_state["screen"] == "welcome"
    assert len(at.chat_input) == 0
    for md in at.markdown:
        for line in md.value.splitlines():
            assert not line.startswith("    "), f"Indented HTML line risks code block: {line!r}"

    # Transition to Screen 2: Processing Screen with sample HP manual bytes
    pdf_bytes = build_sample_hp_manual_pdf()
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()[:16]
    at.session_state["pending_file"] = {
        "name": "hp_pavilion_aero_13_manual.pdf",
        "bytes": pdf_bytes,
        "size_bytes": len(pdf_bytes),
        "signature": f"hp_pavilion_aero_13_manual.pdf:{len(pdf_bytes)}:{file_hash}",
    }
    at.session_state["pdf_filename"] = "hp_pavilion_aero_13_manual.pdf"
    at.session_state["file_size_label"] = f"{len(pdf_bytes) / 1024:.1f} KB"
    at.session_state["screen"] = "processing"
    at.run()

    assert not at.exception
    assert at.session_state["processing_complete"] is True
    assert at.session_state["pages_processed"] == 6
    assert at.session_state["total_pages"] == 6
    assert at.session_state["chunks_generated"] >= 6
    assert at.session_state["vector_store"].is_ready is True
    assert all(v == "done" for v in at.session_state["processing_stages"].values())

    start_btn = next(b for b in at.button if b.label == "Start Chatting")
    start_btn.click().run()

    # Screen 3: AI Chat Interface
    assert not at.exception
    assert at.session_state["screen"] == "chat"
    assert len(at.chat_input) == 1
    assert at.chat_input[0].placeholder == "Ask anything about your HP laptop manual..."
    assert any(b.label == "New Document" for b in at.button)
    assert any(b.label == "Clear Chat" for b in at.button)
    assert len(at.sidebar.button) >= 4  # Suggested questions in sidebar

    # Clear Chat preserves active document
    clear_btn = next(b for b in at.button if b.label == "Clear Chat")
    clear_btn.click().run()
    assert not at.exception
    assert at.session_state["screen"] == "chat"
    assert at.session_state["messages"] == []

    # New Document resets back to Welcome Screen
    new_doc_btn = next(b for b in at.button if b.label == "New Document")
    new_doc_btn.click().run()
    assert not at.exception
    assert at.session_state["screen"] == "welcome"
    assert at.session_state["vector_store"] is None


# ---------------------------------------------------------------------------
# Secret Management & Configuration Security Tests
# ---------------------------------------------------------------------------


def test_settings_repr_redacts_api_keys():
    """Verify API keys are excluded from Settings.__repr__ to prevent log/traceback leaks."""
    secret_groq = "gsk_" + "dummy_secret_value_for_repr_test_12345"
    secret_ollama = "ollama_" + "dummy_secret_value_for_repr_test"
    settings = Settings(groq_api_key=secret_groq, ollama_api_key=secret_ollama)
    rendered = repr(settings)
    assert secret_groq not in rendered
    assert secret_ollama not in rendered


def test_placeholder_groq_api_key_rejected(embedder, indexed_manual):
    """Verify placeholder or whitespace-only GROQ_API_KEY values are rejected."""
    _, _, store = indexed_manual
    for bad_key in ("", "   ", "your_groq_api_key_here", "CHANGEME"):
        assert is_groq_api_key_configured(bad_key) is False
        settings = Settings(llm_provider="groq", groq_api_key=bad_key, similarity_threshold=0.25)
        pipeline = RAGPipeline(embedder, store, settings=settings)
        with pytest.raises(RAGPipelineError, match="GROQ_API_KEY is missing"):
            pipeline.answer_question("What is the display resolution?")


def test_settings_reads_newly_set_env_groq_key_and_initializes_client(
    monkeypatch, embedder, indexed_manual
):
    """Verify Settings loads GROQ_API_KEY from os.getenv() and passes it to Groq client."""
    import rag_pipeline as rag_mod

    dummy_new_key = "gsk_" + "new_generated_dummy_key_9876543210abcdef"
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", dummy_new_key)

    settings = Settings()
    assert settings.llm_provider == "groq"
    assert settings.groq_api_key == dummy_new_key
    assert is_groq_api_key_configured(settings.groq_api_key) is True

    mock_client = _make_mock_groq("The laptop features a 13.3-inch WUXGA display (Page 2).")
    groq_ctor = MagicMock(return_value=mock_client)
    monkeypatch.setattr(rag_mod, "Groq", groq_ctor)

    _, _, store = indexed_manual
    pipeline = RAGPipeline(embedder, store, settings=settings)
    response = pipeline.answer_question("What are the display specifications?")

    groq_ctor.assert_called_once_with(api_key=dummy_new_key)
    assert response.is_grounded is True
    assert 2 in response.citations


def test_redact_secrets_masks_tokens():
    """Verify secret redaction masks Groq API keys and Bearer tokens."""
    synthetic_key = "gsk_" + "1234567890abcdef12345"
    sample = f"Failed auth with {synthetic_key} and Authorization: Bearer supersecret.token"
    masked = redact_secrets(sample)
    assert synthetic_key not in masked
    assert "supersecret.token" not in masked
    assert "gsk_[REDACTED]" in masked
    assert "Bearer [REDACTED]" in masked
