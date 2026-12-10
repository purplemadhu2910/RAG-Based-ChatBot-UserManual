"""Streamlit web interface for the HP Laptop Manual Assistant (3-stage SaaS UI)."""

from __future__ import annotations

import hashlib
import html
import logging
from typing import Any

import streamlit as st

from config import Settings, get_settings, setup_logging
from embeddings import EmbeddingGenerator
from pdf_processor import PDFDocumentData, PDFValidationError, process_pdf
from rag_pipeline import RAGPipeline, RAGPipelineError
from text_chunker import DocumentChunker
from vector_store import FAISSVectorStore

bootstrap_settings = get_settings()
setup_logging(bootstrap_settings.log_level)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="HP Laptop Manual Assistant",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
)

SUGGESTED_QUESTIONS: list[str] = [
    "What ports and connectors are on the laptop?",
    "What are the hardware specifications?",
    "How do I charge and care for the battery?",
    "How do I troubleshoot if the laptop won't turn on?",
]

STAGE_DEFINITIONS: list[tuple[str, str]] = [
    ("upload", "PDF uploaded"),
    ("extract", "Text extracted"),
    ("chunk", "Text divided into chunks"),
    ("embed", "Embeddings generated"),
    ("vector_db", "Vector database populated"),
]

LOGO_SVG = (
    '<svg width="38" height="38" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="hpRagGrad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#3B82F6"/><stop offset="100%" stop-color="#8B5CF6"/>'
    '</linearGradient></defs>'
    '<rect width="40" height="40" rx="11" fill="url(#hpRagGrad)"/>'
    '<path d="M12 13.5C12 12.6716 12.6716 12 13.5 12H22.5L28 17.5V26.5C28 27.3284 27.3284 28 26.5 28H13.5C12.6716 28 12 27.3284 12 26.5V13.5Z" stroke="white" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M22 12V18H28" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M16 21.5H24M16 24.5H21" stroke="white" stroke-width="2" stroke-linecap="round"/>'
    '</svg>'
)


def clean_html(markup: str) -> str:
    """Strip line indentation and blank lines so Markdown never treats HTML as code."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def render_html(markup: str) -> None:
    """Render sanitized multi-line HTML cleanly in Streamlit."""
    st.markdown(clean_html(markup), unsafe_allow_html=True)


def inject_custom_styles(hide_sidebar: bool = False) -> None:
    """Apply dark-navy SaaS styling, gradients, rounded cards, and typography."""
    sidebar_css = (
        """
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"] {
            display: none !important;
        }
        """
        if hide_sidebar
        else ""
    )

    render_html(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}

        .stApp {{
            background:
                radial-gradient(circle at 15% 10%, rgba(59, 130, 246, 0.14), transparent 36%),
                radial-gradient(circle at 85% 15%, rgba(139, 92, 246, 0.14), transparent 38%),
                linear-gradient(180deg, #070B14 0%, #0B1120 60%, #0D1426 100%);
            color: #F1F5F9;
        }}

        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0B1222 0%, #0F172A 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }}

        {sidebar_css}

        /* Primary & secondary buttons */
        .stButton > button {{
            border-radius: 12px;
            font-weight: 600;
            transition: all 0.2s ease;
            border: 1px solid rgba(148, 163, 184, 0.22);
        }}

        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #3B82F6 0%, #7C3AED 100%);
            border: none;
            color: #FFFFFF;
            box-shadow: 0 8px 24px rgba(99, 102, 241, 0.35);
        }}

        .stButton > button[kind="primary"]:hover {{
            transform: translateY(-1px);
            box-shadow: 0 12px 28px rgba(124, 58, 237, 0.48);
        }}

        .stButton > button[kind="secondary"] {{
            background: rgba(15, 23, 42, 0.85);
            color: #E2E8F0;
        }}

        .stButton > button[kind="secondary"]:hover {{
            border-color: rgba(139, 92, 246, 0.65);
            background: rgba(30, 41, 59, 0.9);
        }}

        /* Hero & Cards */
        .hero-wrap {{
            text-align: center;
            max-width: 760px;
            margin: 1rem auto 1.75rem auto;
        }}

        .brand-row {{
            display: inline-flex;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.65rem;
        }}

        .hero-title {{
            font-size: 2.35rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #FFFFFF 0%, #C7D2FE 55%, #A78BFA 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }}

        .hero-subtitle {{
            font-size: 1.12rem;
            color: #94A3B8;
            margin: 0.25rem 0 0 0;
        }}

        .glass-card {{
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 18px;
            padding: 1.5rem;
            box-shadow: 0 18px 45px rgba(2, 6, 23, 0.55);
            backdrop-filter: blur(12px);
        }}

        .upload-zone-header {{
            text-align: center;
            margin-bottom: 0.75rem;
        }}

        .upload-zone-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 0.25rem;
        }}

        .upload-zone-desc {{
            font-size: 0.9rem;
            color: #94A3B8;
        }}

        /* Styled File Uploader dropzone */
        [data-testid="stFileUploader"] {{
            background: rgba(15, 23, 42, 0.65);
            border: 1.5px dashed rgba(99, 102, 241, 0.55);
            border-radius: 16px;
            padding: 1.25rem;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }}

        [data-testid="stFileUploader"]:hover {{
            border-color: #8B5CF6;
            box-shadow: 0 0 28px rgba(99, 102, 241, 0.2);
        }}

        .format-pill {{
            display: inline-block;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #C7D2FE;
            background: rgba(99, 102, 241, 0.14);
            border: 1px solid rgba(99, 102, 241, 0.32);
            margin: 0.6rem 0.25rem 0 0.25rem;
        }}

        .step-feature-card {{
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 14px;
            padding: 1.1rem 1.15rem;
            height: 100%;
            transition: transform 0.2s ease, border-color 0.2s ease;
        }}

        .step-feature-card:hover {{
            transform: translateY(-2px);
            border-color: rgba(99, 102, 241, 0.45);
        }}

        .step-num {{
            display: inline-flex;
            align-items: center;
            justify-content: cw;
            width: 26px;
            height: 26px;
            border-radius: 8px;
            background: linear-gradient(135deg, #3B82F6, #8B5CF6);
            color: #FFFFFF;
            font-size: 0.8rem;
            font-weight: 700;
            margin-bottom: 0.6rem;
        }}

        .step-title {{
            font-size: 0.96rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 0.3rem;
        }}

        .step-desc {{
            font-size: 0.84rem;
            color: #94A3B8;
            line-height: 1.45;
        }}

        /* Processing stage list */
        .stage-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.8rem 1rem;
            margin-bottom: 0.55rem;
            border-radius: 12px;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.14);
            transition: all 0.2s ease;
        }}

        .stage-row.active {{
            border-color: rgba(59, 130, 246, 0.65);
            box-shadow: 0 0 18px rgba(59, 130, 246, 0.16);
        }}

        .stage-row.done {{
            border-color: rgba(16, 185, 129, 0.45);
            background: rgba(16, 185, 129, 0.08);
        }}

        .stage-row.error {{
            border-color: rgba(239, 68, 68, 0.55);
            background: rgba(239, 68, 68, 0.09);
        }}

        .stage-left {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            font-size: 0.95rem;
            font-weight: 600;
            color: #F1F5F9;
        }}

        .stage-badge {{
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
        }}

        .badge-pending {{
            color: #94A3B8;
            background: rgba(148, 163, 184, 0.12);
        }}

        .badge-active {{
            color: #93C5FD;
            background: rgba(59, 130, 246, 0.18);
        }}

        .badge-done {{
            color: #6EE7B7;
            background: rgba(16, 185, 129, 0.18);
        }}

        .badge-error {{
            color: #FCA5A5;
            background: rgba(239, 68, 68, 0.18);
        }}

        .metric-mini {{
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
        }}

        .metric-mini-label {{
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #94A3B8;
            margin-bottom: 0.2rem;
        }}

        .metric-mini-val {{
            font-size: 1.05rem;
            font-weight: 700;
            color: #F8FAFC;
            word-break: break-word;
        }}

        /* Chat Header & Messages */
        .chat-header-bar {{
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 16px;
            padding: 0.9rem 1.2rem;
            margin-bottom: 1rem;
            box-shadow: 0 10px 28px rgba(2, 6, 23, 0.45);
        }}

        .doc-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.26rem 0.72rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            color: #C7D2FE;
            background: rgba(99, 102, 241, 0.16);
            border: 1px solid rgba(99, 102, 241, 0.35);
        }}

        [data-testid="stChatMessage"] {{
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 16px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 6px 20px rgba(2, 6, 23, 0.3);
        }}

        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.16), rgba(99, 102, 241, 0.14));
            border-color: rgba(99, 102, 241, 0.35);
        }}

        .citation-badge {{
            display: inline-block;
            padding: 0.22rem 0.62rem;
            margin-right: 0.35rem;
            margin-top: 0.25rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #A7F3D0;
            background: rgba(16, 185, 129, 0.15);
            border: 1px solid rgba(16, 185, 129, 0.38);
        }}

        .passage-card {{
            padding: 0.85rem 1rem;
            border-radius: 12px;
            background: rgba(7, 11, 20, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.18);
            margin-bottom: 0.65rem;
            font-size: 0.88rem;
            color: #E2E8F0;
            line-height: 1.5;
        }}

        .passage-meta {{
            font-size: 0.78rem;
            font-weight: 600;
            color: #93C5FD;
            margin-bottom: 0.35rem;
        }}

        .sidebar-card {{
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.85rem;
        }}

        .sidebar-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
            margin-bottom: 0.18rem;
        }}

        .sidebar-value {{
            font-size: 0.9rem;
            font-weight: 600;
            color: #F8FAFC;
            word-break: break-word;
            margin-bottom: 0.6rem;
        }}

        .chat-welcome-card {{
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.1), rgba(139, 92, 246, 0.1));
            border: 1px solid rgba(99, 102, 241, 0.3);
            border-radius: 16px;
            padding: 1.25rem 1.35rem;
            margin-bottom: 1rem;
        }}
        </style>
        """
    )


@st.cache_resource(show_spinner=False)
def load_embedding_generator(model_name: str) -> EmbeddingGenerator:
    """Cache the SentenceTransformer model across Streamlit reruns."""
    return EmbeddingGenerator(model_name=model_name)


def format_file_size(num_bytes: int) -> str:
    """Format byte size into a human-readable KB/MB string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults: dict[str, Any] = {
        "screen": "welcome",
        "pending_file": None,
        "pending_prompt": None,
        "messages": [],
        "doc_signature": None,
        "pdf_filename": None,
        "file_size_label": "0 KB",
        "pdf_status": "Waiting for PDF",
        "pdf_error": None,
        "pages_processed": 0,
        "total_pages": 0,
        "chunks_generated": 0,
        "vector_store": None,
        "processing_stages": {key: "pending" for key, _ in STAGE_DEFINITIONS},
        "processing_progress": 0,
        "processing_complete": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_to_welcome() -> None:
    """Clear active document state and return to Screen 1 (Welcome / Upload)."""
    st.session_state.screen = "welcome"
    st.session_state.pending_file = None
    st.session_state.pending_prompt = None
    st.session_state.messages = []
    st.session_state.doc_signature = None
    st.session_state.pdf_filename = None
    st.session_state.file_size_label = "0 KB"
    st.session_state.pdf_status = "Waiting for PDF"
    st.session_state.pdf_error = None
    st.session_state.pages_processed = 0
    st.session_state.total_pages = 0
    st.session_state.chunks_generated = 0
    st.session_state.vector_store = None
    st.session_state.processing_stages = {key: "pending" for key, _ in STAGE_DEFINITIONS}
    st.session_state.processing_progress = 0
    st.session_state.processing_complete = False


def render_stage_list_html(stages: dict[str, str]) -> str:
    """Render HTML rows for the five document processing stages."""
    icon_map = {
        "pending": "○",
        "in_progress": "◌",
        "done": "✓",
        "error": "✕",
    }
    label_map = {
        "pending": ("Pending", "badge-pending"),
        "in_progress": ("In Progress", "badge-active"),
        "done": ("Completed", "badge-done"),
        "error": ("Failed", "badge-error"),
    }
    css_class_map = {
        "pending": "",
        "in_progress": "active",
        "done": "done",
        "error": "error",
    }

    rows: list[str] = []
    for key, title in STAGE_DEFINITIONS:
        state = stages.get(key, "pending")
        badge_text, badge_cls = label_map.get(state, ("Pending", "badge-pending"))
        row_cls = css_class_map.get(state, "")
        icon = icon_map.get(state, "○")
        rows.append(
            f"""
            <div class="stage-row {row_cls}">
                <div class="stage-left">
                    <span>{icon}</span>
                    <span>{html.escape(title)}</span>
                </div>
                <span class="stage-badge {badge_cls}">{badge_text}</span>
            </div>
            """
        )
    return clean_html("".join(rows))


def render_llm_config_warning(active_settings: Settings) -> None:
    """Display a configuration warning only when the active LLM provider is misconfigured."""
    if active_settings.llm_provider == "groq":
        if not active_settings.groq_api_key or active_settings.groq_api_key == "your_groq_api_key_here":
            st.warning(
                "GROQ_API_KEY is not configured. Add your Groq API key to `.env` in "
                "`hp_manual_rag/` (or switch `LLM_PROVIDER=ollama`) before chatting."
            )
    elif active_settings.llm_provider == "ollama":
        if not active_settings.ollama_base_url or not active_settings.ollama_model:
            st.warning(
                "Ollama settings are incomplete. Set `OLLAMA_BASE_URL` and `OLLAMA_MODEL` "
                "in `.env` inside `hp_manual_rag/`."
            )


def render_welcome_screen(active_settings: Settings) -> None:
    """Render Screen 1: Welcome & Drag-and-Drop PDF Upload Screen."""
    render_html(
        f"""
        <div class="hero-wrap">
            <div class="brand-row">
                {LOGO_SVG}
                <h1 class="hero-title">HP Laptop Manual Assistant</h1>
            </div>
            <p class="hero-subtitle">Chat with your documents using AI.</p>
        </div>
        """
    )

    _, center_col, _ = st.columns([1, 2.4, 1])
    with center_col:
        render_html(
            """
            <div class="upload-zone-header">
                <div class="upload-zone-title">Upload your HP Laptop User Manual</div>
                <div class="upload-zone-desc">
                    Drag and drop your PDF below or click <strong>Browse files</strong> to begin.
                </div>
            </div>
            """
        )

        uploaded_file = st.file_uploader(
            "Upload HP Laptop Manual (PDF)",
            type=["pdf"],
            label_visibility="collapsed",
            help="Upload an unlocked, text-searchable HP laptop manual in PDF format.",
        )

        render_html(
            f"""
            <div style="text-align:center; margin-top: 0.45rem;">
                <span class="format-pill">PDF Format (.pdf)</span>
                <span class="format-pill">Max {active_settings.max_file_size_mb} MB</span>
                <span class="format-pill">100% Document-Grounded Answers</span>
            </div>
            """
        )

        render_llm_config_warning(active_settings)

        render_html("<div style='height: 1.25rem;'></div>")

        c1, c2, c3 = st.columns(3)
        with c1:
            render_html(
                """
                <div class="step-feature-card">
                    <div class="step-num">1</div>
                    <div class="step-title">Upload PDF Manual</div>
                    <div class="step-desc">
                        PyMuPDF validates your file and extracts clean text page by page while preserving page numbers.
                    </div>
                </div>
                """
            )
        with c2:
            render_html(
                """
                <div class="step-feature-card">
                    <div class="step-num">2</div>
                    <div class="step-title">Index Knowledge</div>
                    <div class="step-desc">
                        Pages are split into overlapping chunks, embedded with MiniLM, and indexed in FAISS.
                    </div>
                </div>
                """
            )
        with c3:
            render_html(
                """
                <div class="step-feature-card">
                    <div class="step-num">3</div>
                    <div class="step-title">Ask &amp; Verify</div>
                    <div class="step-desc">
                        Ask questions and get strictly grounded answers with page citations and expandable source passages.
                    </div>
                </div>
                """
            )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
        signature = f"{uploaded_file.name}:{len(file_bytes)}:{file_hash}"

        st.session_state.pending_file = {
            "name": uploaded_file.name,
            "bytes": file_bytes,
            "size_bytes": len(file_bytes),
            "signature": signature,
        }
        st.session_state.pdf_filename = uploaded_file.name
        st.session_state.file_size_label = format_file_size(len(file_bytes))
        st.session_state.pdf_status = "Processing"
        st.session_state.pdf_error = None
        st.session_state.pages_processed = 0
        st.session_state.total_pages = 0
        st.session_state.chunks_generated = 0
        st.session_state.vector_store = None
        st.session_state.doc_signature = None
        st.session_state.messages = []
        st.session_state.processing_stages = {key: "pending" for key, _ in STAGE_DEFINITIONS}
        st.session_state.processing_progress = 0
        st.session_state.processing_complete = False
        st.session_state.screen = "processing"
        st.rerun()


def _render_processing_metrics(
    filename: str,
    file_size_label: str,
    pages_processed: int,
    total_pages: int,
    chunks_generated: int,
    status_label: str,
) -> str:
    """Build HTML for the 4 live metrics shown on the processing screen."""
    pages_text = f"{pages_processed} / {total_pages}" if total_pages > 0 else "—"
    chunks_text = str(chunks_generated) if chunks_generated > 0 else "—"
    return clean_html(
        f"""
    <div style="display:grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.75rem; margin: 1rem 0;">
        <div class="metric-mini">
            <div class="metric-mini-label">File Name</div>
            <div class="metric-mini-val">{html.escape(filename)}</div>
        </div>
        <div class="metric-mini">
            <div class="metric-mini-label">File Size</div>
            <div class="metric-mini-val">{html.escape(file_size_label)}</div>
        </div>
        <div class="metric-mini">
            <div class="metric-mini-label">Pages Processed</div>
            <div class="metric-mini-val">{pages_text}</div>
        </div>
        <div class="metric-mini">
            <div class="metric-mini-label">Chunks &bull; Status</div>
            <div class="metric-mini-val">{chunks_text} &bull; {html.escape(status_label)}</div>
        </div>
    </div>
    """
    )


def run_real_processing_pipeline(
    pending: dict[str, Any],
    active_settings: Settings,
    progress_bar: Any,
    metrics_placeholder: Any,
    stages_placeholder: Any,
) -> None:
    """Execute the 5 real RAG indexing stages sequentially with live UI updates."""
    stages = {key: "pending" for key, _ in STAGE_DEFINITIONS}
    filename = pending["name"]
    file_bytes = pending["bytes"]
    size_label = format_file_size(pending["size_bytes"])
    signature = pending["signature"]

    def sync_ui(progress_val: int, status_text: str) -> None:
        st.session_state.processing_stages = dict(stages)
        st.session_state.processing_progress = progress_val
        st.session_state.pdf_status = status_text
        progress_bar.progress(progress_val)
        metrics_placeholder.markdown(
            _render_processing_metrics(
                filename=filename,
                file_size_label=size_label,
                pages_processed=st.session_state.pages_processed,
                total_pages=st.session_state.total_pages,
                chunks_generated=st.session_state.chunks_generated,
                status_label=status_text,
            ),
            unsafe_allow_html=True,
        )
        stages_placeholder.markdown(render_stage_list_html(stages), unsafe_allow_html=True)

    current_stage = "upload"
    try:
        # Stage 1: PDF uploaded
        stages["upload"] = "done"
        sync_ui(20, "Extracting Text")

        # Stage 2: Text extracted
        current_stage = "extract"
        stages["extract"] = "in_progress"
        sync_ui(25, "Extracting Text")

        doc_data: PDFDocumentData = process_pdf(
            file_bytes=file_bytes,
            filename=filename,
            max_file_size_mb=active_settings.max_file_size_mb,
        )
        st.session_state.pages_processed = doc_data.pages_with_text
        st.session_state.total_pages = doc_data.total_pages
        stages["extract"] = "done"
        sync_ui(45, "Chunking Text")

        # Stage 3: Text divided into chunks
        current_stage = "chunk"
        stages["chunk"] = "in_progress"
        sync_ui(50, "Chunking Text")

        chunker = DocumentChunker(
            chunk_size=active_settings.chunk_size,
            chunk_overlap=active_settings.chunk_overlap,
        )
        chunks = chunker.chunk_document(doc_data)
        st.session_state.chunks_generated = len(chunks)
        stages["chunk"] = "done"
        sync_ui(65, "Generating Embeddings")

        # Stage 4: Embeddings generated
        current_stage = "embed"
        stages["embed"] = "in_progress"
        sync_ui(70, "Generating Embeddings")

        embedder = load_embedding_generator(active_settings.embedding_model_name)
        embeddings = embedder.embed_texts([chunk.text for chunk in chunks])
        stages["embed"] = "done"
        sync_ui(85, "Populating Vector DB")

        # Stage 5: Vector database populated
        current_stage = "vector_db"
        stages["vector_db"] = "in_progress"
        sync_ui(90, "Populating Vector DB")

        vector_store = FAISSVectorStore()
        vector_store.build_index(chunks=chunks, embeddings=embeddings)
        stages["vector_db"] = "done"

        st.session_state.doc_signature = signature
        st.session_state.vector_store = vector_store
        st.session_state.processing_complete = True
        st.session_state.pdf_error = None
        sync_ui(100, "Ready")
        logger.info("Successfully processed and indexed '%s' (%d chunks).", filename, len(chunks))

    except PDFValidationError as exc:
        logger.warning("PDF validation failed for '%s': %s", filename, exc)
        stages[current_stage] = "error"
        st.session_state.pdf_error = str(exc)
        st.session_state.processing_complete = False
        sync_ui(st.session_state.processing_progress, "Error")
    except Exception as exc:
        logger.exception("Unexpected error during processing of '%s'.", filename)
        stages[current_stage] = "error"
        st.session_state.pdf_error = f"Unexpected error while processing PDF: {exc}"
        st.session_state.processing_complete = False
        sync_ui(st.session_state.processing_progress, "Error")


def render_processing_screen(active_settings: Settings) -> None:
    """Render Screen 2: Real-time Document Processing Screen."""
    pending = st.session_state.pending_file
    if not pending:
        reset_to_welcome()
        st.rerun()
        return

    render_html(
        f"""
        <div class="hero-wrap" style="margin-bottom: 1.1rem;">
            <div class="brand-row">
                {LOGO_SVG}
                <h1 class="hero-title" style="font-size: 1.95rem;">Processing Your Document</h1>
            </div>
            <p class="hero-subtitle">Building a searchable semantic index from your HP laptop manual</p>
        </div>
        """
    )

    _, center_col, _ = st.columns([1, 2.5, 1])
    with center_col:
        progress_bar = st.progress(st.session_state.processing_progress)
        metrics_placeholder = st.empty()
        stages_placeholder = st.empty()

        metrics_placeholder.markdown(
            _render_processing_metrics(
                filename=pending["name"],
                file_size_label=format_file_size(pending["size_bytes"]),
                pages_processed=st.session_state.pages_processed,
                total_pages=st.session_state.total_pages,
                chunks_generated=st.session_state.chunks_generated,
                status_label=st.session_state.pdf_status,
            ),
            unsafe_allow_html=True,
        )
        stages_placeholder.markdown(
            render_stage_list_html(st.session_state.processing_stages),
            unsafe_allow_html=True,
        )

        # Only run processing if this document hasn't already finished or errored
        if (
            not st.session_state.processing_complete
            and st.session_state.pdf_error is None
            and st.session_state.doc_signature != pending["signature"]
        ):
            run_real_processing_pipeline(
                pending=pending,
                active_settings=active_settings,
                progress_bar=progress_bar,
                metrics_placeholder=metrics_placeholder,
                stages_placeholder=stages_placeholder,
            )

        render_html("<div style='height: 0.75rem;'></div>")

        if st.session_state.pdf_error:
            st.error(st.session_state.pdf_error)
            if st.button("Upload Another PDF", use_container_width=True, type="primary"):
                reset_to_welcome()
                st.rerun()
        elif st.session_state.processing_complete and st.session_state.vector_store is not None:
            st.success("Document ready! All chunks and embeddings are indexed in FAISS.")
            btn_col1, btn_col2 = st.columns([2, 1])
            with btn_col1:
                if st.button("Start Chatting", use_container_width=True, type="primary"):
                    st.session_state.screen = "chat"
                    st.rerun()
            with btn_col2:
                if st.button("Change PDF", use_container_width=True, type="secondary"):
                    reset_to_welcome()
                    st.rerun()


def render_chat_sidebar(active_settings: Settings) -> None:
    """Render Screen 3 sidebar with document metadata, status, and suggested questions."""
    with st.sidebar:
        render_html(
            f"""
            <div style="display:flex; align-items:center; gap:0.6rem; margin-bottom:1rem;">
                {LOGO_SVG}
                <div>
                    <div style="font-weight:700; font-size:0.98rem; color:#F8FAFC;">Document Details</div>
                    <div style="font-size:0.76rem; color:#94A3B8;">Active RAG Index</div>
                </div>
            </div>
            """
        )

        pages_display = (
            f"{st.session_state.pages_processed} / {st.session_state.total_pages}"
            if st.session_state.total_pages > 0
            else "0"
        )
        render_html(
            f"""
            <div class="sidebar-card">
                <div class="sidebar-label">Uploaded Filename</div>
                <div class="sidebar-value">{html.escape(st.session_state.pdf_filename or "Unknown")}</div>
                <div class="sidebar-label">File Size</div>
                <div class="sidebar-value">{html.escape(st.session_state.file_size_label)}</div>
                <div class="sidebar-label">Total Pages Processed</div>
                <div class="sidebar-value">{pages_display}</div>
                <div class="sidebar-label">Total Chunks</div>
                <div class="sidebar-value">{st.session_state.chunks_generated}</div>
                <div class="sidebar-label">Active LLM</div>
                <div class="sidebar-value">{html.escape(active_settings.llm_provider.upper())} &bull; {html.escape(active_settings.active_model_name)}</div>
                <div class="sidebar-label">Processing Status</div>
                <div style="margin-top:0.2rem;">
                    <span class="stage-badge badge-done">● {html.escape(st.session_state.pdf_status)}</span>
                </div>
            </div>
            """
        )

        st.markdown("### Suggested Questions")
        st.caption("Click any prompt to ask about your manual:")
        for idx, suggestion in enumerate(SUGGESTED_QUESTIONS):
            if st.button(suggestion, key=f"sidebar_suggest_{idx}", use_container_width=True):
                st.session_state.pending_prompt = suggestion
                st.rerun()


def render_assistant_metadata(message: dict[str, Any]) -> None:
    """Render page references and expandable retrieved PDF passages."""
    citations: list[int] = message.get("citations") or []
    passages: list[dict[str, Any]] = message.get("passages") or []

    if citations:
        badges = "".join(
            f'<span class="citation-badge">Page {page_num}</span>' for page_num in citations
        )
        st.markdown(f"**Page References:** {badges}", unsafe_allow_html=True)

    if passages:
        with st.expander(f"View Retrieved PDF Passages ({len(passages)})", expanded=False):
            for idx, passage in enumerate(passages, start=1):
                escaped_text = html.escape(passage["text"]).replace("\n", "<br>")
                render_html(
                    f"""
                    <div class="passage-card">
                        <div class="passage-meta">
                            Passage {idx} &bull; Page {passage['page_number']} &bull; Similarity Score: {passage['score']:.2f}
                        </div>
                        <div>{escaped_text}</div>
                    </div>
                    """
                )


def process_user_question(question: str, active_settings: Settings) -> None:
    """Append user message, execute RAGPipeline, and store grounded assistant answer."""
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            embedder = load_embedding_generator(active_settings.embedding_model_name)
            pipeline = RAGPipeline(
                embedding_generator=embedder,
                vector_store=st.session_state.vector_store,
                settings=active_settings,
            )
            with st.spinner("Searching manual and generating grounded answer..."):
                response = pipeline.answer_question(question)

            passages = [
                {
                    "page_number": item.chunk.page_number,
                    "score": item.score,
                    "text": item.chunk.text,
                }
                for item in response.retrieved_chunks
            ]

            st.markdown(response.answer)
            assistant_record = {
                "role": "assistant",
                "content": response.answer,
                "citations": response.citations,
                "passages": passages,
            }
            render_assistant_metadata(assistant_record)
            st.session_state.messages.append(assistant_record)

        except RAGPipelineError as exc:
            error_msg = f"Unable to generate answer: {exc}"
            st.error(error_msg)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_msg,
                    "citations": [],
                    "passages": [],
                }
            )
        except Exception as exc:
            logger.exception("Unexpected error answering question.")
            error_msg = f"An unexpected error occurred: {exc}"
            st.error(error_msg)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_msg,
                    "citations": [],
                    "passages": [],
                }
            )


def render_chat_screen(active_settings: Settings) -> None:
    """Render Screen 3: AI Chat Interface."""
    if st.session_state.vector_store is None or not st.session_state.vector_store.is_ready:
        reset_to_welcome()
        st.rerun()
        return

    render_chat_sidebar(active_settings)

    # Header bar
    h_left, h_btn1, h_btn2 = st.columns([4.2, 1.15, 1.05])
    with h_left:
        doc_name = html.escape(st.session_state.pdf_filename or "Uploaded Manual.pdf")
        render_html(
            f"""
            <div style="display:flex; align-items:center; flex-wrap:wrap; gap:0.75rem;">
                {LOGO_SVG}
                <div>
                    <div style="font-size:1.35rem; font-weight:800; color:#F8FAFC; line-height:1.15;">
                        HP Laptop Manual Assistant
                    </div>
                    <div style="margin-top:0.25rem;">
                        <span class="doc-chip">📄 {doc_name}</span>
                    </div>
                </div>
            </div>
            """
        )
    with h_btn1:
        if st.button("New Document", use_container_width=True, type="secondary"):
            reset_to_welcome()
            st.rerun()
    with h_btn2:
        if st.button("Clear Chat", use_container_width=True, type="secondary"):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.rerun()

    st.markdown(
        "<hr style='margin:0.75rem 0 1.1rem 0; border-color:rgba(148,163,184,0.16);'/>",
        unsafe_allow_html=True,
    )

    render_llm_config_warning(active_settings)

    # First-time welcome & suggested questions when chat history is empty
    if not st.session_state.messages:
        render_html(
            f"""
            <div class="chat-welcome-card">
                <div style="font-size:1.02rem; font-weight:700; color:#F8FAFC; margin-bottom:0.3rem;">
                    Ready to answer questions from {html.escape(st.session_state.pdf_filename or "your manual")}
                </div>
                <div style="font-size:0.88rem; color:#CBD5E1; line-height:1.5;">
                    Every answer is generated strictly from retrieved passages in your uploaded PDF with page citations.
                    If an answer is not in the document, the assistant will clearly state that it is unavailable.
                </div>
            </div>
            """
        )
        q_cols = st.columns(2)
        for idx, suggestion in enumerate(SUGGESTED_QUESTIONS):
            with q_cols[idx % 2]:
                if st.button(
                    suggestion,
                    key=f"main_suggest_{idx}",
                    use_container_width=True,
                    type="secondary",
                ):
                    st.session_state.pending_prompt = suggestion
                    st.rerun()

    # Render existing conversation history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_assistant_metadata(message)

    # Chat input (includes integrated Send button)
    user_input = (st.chat_input("Ask anything about your HP laptop manual...") or "").strip()

    active_prompt = user_input or (st.session_state.pending_prompt or "").strip()
    if active_prompt:
        st.session_state.pending_prompt = None
        process_user_question(active_prompt, active_settings)


def main() -> None:
    """Main entry point routing across Welcome, Processing, and Chat screens."""
    active_settings = get_settings()
    init_session_state()

    current_screen = st.session_state.screen
    inject_custom_styles(hide_sidebar=(current_screen != "chat"))

    if current_screen == "welcome":
        render_welcome_screen(active_settings)
    elif current_screen == "processing":
        render_processing_screen(active_settings)
    elif current_screen == "chat":
        render_chat_screen(active_settings)
    else:
        reset_to_welcome()
        render_welcome_screen(active_settings)


if __name__ == "__main__":
    main()
