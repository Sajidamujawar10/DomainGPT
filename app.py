"""
DomainGPT — AI Career Learning Assistant
Main Streamlit application.
"""

import streamlit as st

from config.config import DOMAINS, MODES, APP_TITLE, APP_TAGLINE
from llm.gemini import is_configured
from rag.pipeline import answer_question
from utils.loader import load_file_text, chunk_text
from embeddings.build_vector import add_chunks_to_index, domain_chunk_count, clear_domain_index

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DomainGPT",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — "console" design system
# Identity: DomainGPT reads like a developer terminal / IDE session — the
# mentor "runs" inside a console, domains are env flags, and chat plays out
# like a REPL. Monospace carries headings/labels; a humanist sans carries
# the actual answers so long-form text stays easy to read.
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');

    :root {
        --bg:        #0b0f14;
        --panel:     #121821;
        --panel-alt: #171f2b;
        --border:    #223042;
        --amber:     #ffb454;
        --teal:      #5fd4c4;
        --text:      #dbe4ee;
        --muted:     #7c8ba1;
        --danger:    #ff6b6b;
    }

    .stApp { background: var(--bg); }
    html, body, [class*="css"] { color: var(--text); }

    /* ---- Terminal-style hero ------------------------------------------ */
    .term-window {
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 18px 22px;
        margin-bottom: 6px;
        font-family: 'JetBrains Mono', monospace;
    }
    .term-prompt {
        color: var(--teal);
        font-size: 0.95rem;
        margin: 0;
    }
    .term-prompt .sym { color: var(--amber); }
    .hero-title {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.9rem;
        font-weight: 700;
        color: var(--text);
        margin: 6px 0 2px 0;
        letter-spacing: -0.02em;
    }
    .hero-title .cursor {
        display: inline-block;
        width: 10px; height: 1.5rem;
        background: var(--amber);
        margin-left: 4px;
        animation: blink 1.1s steps(1) infinite;
        vertical-align: -3px;
    }
    @keyframes blink { 50% { opacity: 0; } }
    .hero-tagline {
        font-family: 'Inter', sans-serif;
        color: var(--muted);
        font-size: 0.95rem;
        margin-top: 2px;
    }
    .flag-strip {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: var(--muted);
        margin-top: 10px;
        display: flex; gap: 18px; flex-wrap: wrap;
    }
    .flag-strip b { color: var(--teal); font-weight: 500; }

    /* ---- Env-var style domain badge ------------------------------------ */
    .domain-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: var(--panel-alt);
        border: 1px solid var(--border);
        color: var(--amber);
        padding: 6px 14px;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 500;
        font-size: 0.82rem;
        margin-bottom: 10px;
    }
    .domain-badge .dot {
        width: 7px; height: 7px; border-radius: 50%;
        background: var(--teal);
        box-shadow: 0 0 6px var(--teal);
    }

    /* ---- Chat, REPL-flavoured ------------------------------------------ */
    .chat-bubble-user {
        background: var(--panel-alt);
        border-left: 3px solid var(--amber);
        color: var(--text);
        padding: 10px 16px;
        border-radius: 4px 10px 10px 4px;
        margin: 10px 0 4px 0;
        max-width: 88%;
        margin-left: auto;
        font-family: 'Inter', sans-serif;
        font-size: 0.95rem;
    }
    .chat-bubble-user .tag {
        font-family: 'JetBrains Mono', monospace;
        color: var(--amber);
        font-size: 0.72rem;
        display: block;
        margin-bottom: 3px;
        opacity: 0.85;
    }
    .chat-bubble-bot {
        background: var(--panel);
        color: var(--text);
        padding: 16px 20px;
        border-radius: 10px 10px 10px 4px;
        margin: 4px 0 10px 0;
        max-width: 96%;
        border: 1px solid var(--border);
        border-left: 3px solid var(--teal);
        font-family: 'Inter', sans-serif;
        font-size: 0.95rem;
        animation: fadeIn 0.25s ease-out;
    }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

    /* ---- Sidebar --------------------------------------------------------- */
    section[data-testid="stSidebar"] {
        background: var(--panel);
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3 {
        font-family: 'JetBrains Mono', monospace;
    }

    /* ---- Buttons & inputs -------------------------------------------- */
    .stButton>button {
        border-radius: 6px;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        border: 1px solid var(--border);
    }
    .stChatInput textarea, .stChatInput input {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* ---- Scrollbar ------------------------------------------------------ */
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: var(--bg); }
    ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }

    .footer-note {
        font-family: 'JetBrains Mono', monospace;
        color: var(--muted);
        font-size: 0.72rem;
        text-align: center;
        margin-top: 30px;
        border-top: 1px solid var(--border);
        padding-top: 14px;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------
if "domain_key" not in st.session_state:
    st.session_state.domain_key = list(DOMAINS.keys())[0]
if "mode_key" not in st.session_state:
    st.session_state.mode_key = "tutor"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}  # domain_key -> list of turns

for dk in DOMAINS:
    st.session_state.chat_history.setdefault(dk, [])

# ---------------------------------------------------------------------------
# Sidebar — domain selection, mode selection, knowledge base upload
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="font-family:\'JetBrains Mono\',monospace;font-size:1.15rem;'
        'font-weight:700;color:#dbe4ee;">&gt; DomainGPT<span style="color:#ffb454;">_</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("AI Career Learning Assistant · console v1.0")
    st.divider()

    if not is_configured():
        st.error("⚠️ GEMINI_API_KEY not set. Add it in Space Secrets or a local `.env`.")

    st.markdown("### 📚 Choose your domain")
    domain_labels = [f"{v['icon']}  {v['label']}" for v in DOMAINS.values()]
    domain_keys = list(DOMAINS.keys())
    current_idx = domain_keys.index(st.session_state.domain_key)
    selected_label = st.selectbox("Domain", domain_labels, index=current_idx, label_visibility="collapsed")
    st.session_state.domain_key = domain_keys[domain_labels.index(selected_label)]

    st.markdown("### 🎯 Choose a mode")
    mode_keys = list(MODES.keys())
    mode_labels = [MODES[k]["label"] for k in mode_keys]
    current_mode_idx = mode_keys.index(st.session_state.mode_key)
    selected_mode_label = st.radio("Mode", mode_labels, index=current_mode_idx, label_visibility="collapsed")
    st.session_state.mode_key = mode_keys[mode_labels.index(selected_mode_label)]
    st.caption(MODES[st.session_state.mode_key]["desc"])

    st.divider()
    st.markdown("### 📁 Domain knowledge base (optional)")
    st.caption("Upload PDFs / DOCX / TXT / MD / CSV to ground answers in your own trusted material (RAG).")

    uploaded_files = st.file_uploader(
        "Upload files",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.domain_key}",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        build_clicked = st.button("➕ Add to KB", use_container_width=True)
    with col_b:
        clear_clicked = st.button("🗑️ Clear KB", use_container_width=True)

    if build_clicked and uploaded_files:
        with st.spinner("Processing documents & building embeddings..."):
            total_chunks = 0
            for f in uploaded_files:
                try:
                    text = load_file_text(f.name, f.read())
                    chunks = chunk_text(text)
                    added = add_chunks_to_index(st.session_state.domain_key, chunks, f.name)
                    total_chunks += added
                except Exception as e:
                    st.warning(f"Could not process {f.name}: {e}")
        st.success(f"Added {total_chunks} chunks to the {DOMAINS[st.session_state.domain_key]['label']} knowledge base.")

    if clear_clicked:
        clear_domain_index(st.session_state.domain_key)
        st.success("Knowledge base cleared for this domain.")

    kb_count = domain_chunk_count(st.session_state.domain_key)
    if kb_count:
        st.info(f"📦 {kb_count} chunks indexed for {DOMAINS[st.session_state.domain_key]['label']}")
    else:
        st.caption("No custom documents indexed yet — answers use Gemini's own domain expertise.")

    st.divider()
    if st.button("🧹 Clear chat for this domain", use_container_width=True):
        st.session_state.chat_history[st.session_state.domain_key] = []
        st.rerun()

# ---------------------------------------------------------------------------
# Main area — hero header
# ---------------------------------------------------------------------------
domain_info = DOMAINS[st.session_state.domain_key]

st.markdown(
    f"""
    <div class="term-window">
        <p class="term-prompt"><span class="sym">guest@domaingpt</span>:~$ ./mentor --start</p>
        <p class="hero-title">DomainGPT<span class="cursor"></span></p>
        <p class="hero-tagline">{APP_TAGLINE}</p>
        <div class="flag-strip">
            <span><b>--domains</b> {len(DOMAINS)}</span>
            <span><b>--modes</b> {len(MODES)}</span>
            <span><b>--engine</b> gemini</span>
            <span><b>--rag</b> faiss</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    f'<span class="domain-badge"><span class="dot"></span>DOMAIN={domain_info["icon"]} {domain_info["label"]} '
    f'&nbsp;|&nbsp; MODE={MODES[st.session_state.mode_key]["label"]}</span>',
    unsafe_allow_html=True,
)
st.write("")

# ---------------------------------------------------------------------------
# Chat history render
# ---------------------------------------------------------------------------
history = st.session_state.chat_history[st.session_state.domain_key]

chat_container = st.container()
with chat_container:
    if not history:
        st.markdown(
            f"""
            <div class="chat-bubble-bot">
            <span class="tag">[mentor:{st.session_state.domain_key}]</span>
            👋 Hi! I'm your <b>{domain_info['label']}</b> mentor, currently in
            <b>{MODES[st.session_state.mode_key]['label']}</b>.<br>
            Ask me anything about {domain_info['label']} — concepts, interview prep,
            code, or roadmaps. I'll only answer within this domain to keep things focused.
            </div>
            """,
            unsafe_allow_html=True,
        )
    for turn in history:
        if turn["role"] == "user":
            st.markdown(
                f'<div class="chat-bubble-user"><span class="tag">&gt; you</span>{turn["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            with st.chat_message("assistant", avatar="🎓"):
                st.markdown(turn["content"])

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
question = st.chat_input(f"Ask a {domain_info['label']} question...")

if question:
    history.append({"role": "user", "content": question})
    with chat_container:
        st.markdown(
            f'<div class="chat-bubble-user"><span class="tag">&gt; you</span>{question}</div>',
            unsafe_allow_html=True,
        )

        with st.chat_message("assistant", avatar="🎓"):
            with st.spinner("Thinking..."):
                result = answer_question(
                    domain_key=st.session_state.domain_key,
                    mode_key=st.session_state.mode_key,
                    question=question,
                    history=history[:-1],
                )
            st.markdown(result["answer"])
            if result["used_context"]:
                with st.expander("📎 Retrieved context used for this answer"):
                    st.caption(result["context_preview"] + "...")

    history.append({"role": "assistant", "content": result["answer"]})
    st.session_state.chat_history[st.session_state.domain_key] = history

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    '<p class="footer-note">DomainGPT · Built with Streamlit + Gemini API + FAISS RAG · '
    'Answers are AI-generated — always verify critical information.</p>',
    unsafe_allow_html=True,
)
