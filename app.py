import streamlit as st
import requests
st.config.set_option("server.enableXsrfProtection", False)
st.config.set_option("server.enableCORS", False)
# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG DOCUMENT Q&A",
    page_icon="🤖",
    layout="centered",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;800&family=Exo+2:wght@300;400;500&display=swap');

/* ── Global reset & background ── */
html, body, [data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at 20% 30%, #0a0e2a 0%, #020510 60%, #000208 100%);
    min-height: 100vh;
}

[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
        radial-gradient(1px 1px at 10% 15%, rgba(255,255,255,0.6) 0%, transparent 100%),
        radial-gradient(1px 1px at 30% 60%, rgba(255,255,255,0.4) 0%, transparent 100%),
        radial-gradient(1.5px 1.5px at 55% 25%, rgba(255,255,255,0.5) 0%, transparent 100%),
        radial-gradient(1px 1px at 75% 80%, rgba(255,255,255,0.35) 0%, transparent 100%),
        radial-gradient(1px 1px at 85% 10%, rgba(255,255,255,0.55) 0%, transparent 100%),
        radial-gradient(1px 1px at 90% 45%, rgba(255,255,255,0.3) 0%, transparent 100%),
        radial-gradient(1px 1px at 5%  90%, rgba(255,255,255,0.4) 0%, transparent 100%),
        radial-gradient(1px 1px at 65% 55%, rgba(255,255,255,0.25) 0%, transparent 100%),
        radial-gradient(1px 1px at 40% 85%, rgba(255,255,255,0.45) 0%, transparent 100%),
        radial-gradient(1.5px 1.5px at 20% 70%, rgba(180,200,255,0.5) 0%, transparent 100%);
    pointer-events: none;
    z-index: 0;
}

[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stSidebar"] { display: none; }
section[data-testid="stMain"] { padding-top: 1rem; }
.block-container { max-width: 780px; padding: 2rem 1.5rem 4rem; }

/* ── Title ── */
.rag-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 50%, #38bdf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: 0.05em;
    margin-bottom: 0.2rem;
    text-shadow: none;
    filter: drop-shadow(0 0 18px rgba(96,165,250,0.5));
}

/* ── Section headers ── */
.section-label {
    font-family: 'Orbitron', sans-serif;
    font-size: 1.05rem;
    font-weight: 600;
    color: #e2e8f0;
    text-align: center;
    letter-spacing: 0.08em;
    margin: 1.4rem 0 0.8rem;
}

/* ── Upload card ── */
.upload-card {
    background: linear-gradient(135deg, rgba(15,25,60,0.85) 0%, rgba(8,15,40,0.9) 100%);
    border: 1.5px solid rgba(96,165,250,0.35);
    border-radius: 16px;
    padding: 1.2rem 1.5rem 1.5rem;
    box-shadow: 0 0 30px rgba(96,165,250,0.12), inset 0 0 20px rgba(96,165,250,0.04);
    margin-bottom: 1rem;
}

/* ── Streamlit file uploader overrides ── */
[data-testid="stFileUploader"] {
    background: rgba(10,18,50,0.7) !important;
    border: 1.5px dashed rgba(96,165,250,0.5) !important;
    border-radius: 12px !important;
    padding: 1.2rem !important;
}
[data-testid="stFileUploader"] label { display: none !important; }
[data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
    border: none !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] span {
    font-family: 'Exo 2', sans-serif !important;
    color: #93c5fd !important;
    font-size: 0.95rem !important;
}

/* ── Success badge ── */
.success-badge {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    background: rgba(16,185,129,0.12);
    border: 1px solid rgba(16,185,129,0.4);
    border-radius: 8px;
    padding: 0.45rem 1rem;
    margin-top: 0.8rem;
    font-family: 'Exo 2', sans-serif;
    font-size: 0.9rem;
    color: #6ee7b7;
}

/* ── Question area ── */
.question-card {
    background: linear-gradient(135deg, rgba(15,25,60,0.85) 0%, rgba(8,15,40,0.9) 100%);
    border: 1.5px solid rgba(96,165,250,0.3);
    border-radius: 16px;
    padding: 1.2rem 1.5rem 1.5rem;
    box-shadow: 0 0 30px rgba(96,165,250,0.1), inset 0 0 20px rgba(96,165,250,0.04);
    margin-bottom: 1rem;
}

/* ── Text input override ── */
[data-testid="stTextInput"] input {
    background: rgba(8,15,45,0.8) !important;
    border: 1.5px solid rgba(96,165,250,0.4) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-family: 'Exo 2', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 1rem !important;
    box-shadow: 0 0 12px rgba(96,165,250,0.06) inset !important;
}
[data-testid="stTextInput"] input::placeholder { color: rgba(148,163,184,0.6) !important; }
[data-testid="stTextInput"] input:focus {
    border-color: rgba(96,165,250,0.8) !important;
    box-shadow: 0 0 20px rgba(96,165,250,0.15) inset, 0 0 15px rgba(96,165,250,0.15) !important;
}
[data-testid="stTextInput"] label { display: none !important; }

/* ── Submit button ── */
[data-testid="stButton"] button {
    background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 60%, #1e40af 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Orbitron', sans-serif !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.05em !important;
    padding: 0.65rem 2rem !important;
    cursor: pointer !important;
    box-shadow: 0 0 20px rgba(37,99,235,0.5), 0 4px 15px rgba(0,0,0,0.3) !important;
    transition: all 0.25s ease !important;
    width: 100% !important;
}
[data-testid="stButton"] button:hover {
    box-shadow: 0 0 30px rgba(37,99,235,0.7), 0 6px 20px rgba(0,0,0,0.4) !important;
    transform: translateY(-1px) !important;
}

/* ── Answer box ── */
.answer-header {
    font-family: 'Orbitron', sans-serif;
    font-size: 0.9rem;
    font-weight: 600;
    color: #93c5fd;
    letter-spacing: 0.1em;
    margin-bottom: 0.6rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}

.answer-box {
    background: rgba(8,15,45,0.8);
    border: 1.5px solid rgba(96,165,250,0.3);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    font-family: 'Exo 2', sans-serif;
    font-size: 0.95rem;
    color: #cbd5e1;
    line-height: 1.7;
    min-height: 80px;
    box-shadow: 0 0 20px rgba(96,165,250,0.06) inset;
}

.answer-placeholder {
    color: rgba(148,163,184,0.5);
    font-style: italic;
    font-size: 0.9rem;
}

/* ── Error box ── */
.error-box {
    background: rgba(127,29,29,0.3);
    border: 1.5px solid rgba(239,68,68,0.4);
    border-radius: 12px;
    padding: 0.8rem 1.2rem;
    font-family: 'Exo 2', sans-serif;
    font-size: 0.9rem;
    color: #fca5a5;
    margin-top: 0.5rem;
}

/* ── Spinner override ── */
[data-testid="stSpinner"] { color: #60a5fa !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: rgba(15,25,60,0.3); }
::-webkit-scrollbar-thumb { background: rgba(96,165,250,0.4); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── State ─────────────────────────────────────────────────────────────────────
if "answer" not in st.session_state:
    st.session_state.answer = None
if "error" not in st.session_state:
    st.session_state.error = None


# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="rag-title">RAG Document Q&amp;A</div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)


# ── Upload section ────────────────────────────────────────────────────────────
st.markdown('<div class="upload-card">', unsafe_allow_html=True)
st.markdown('<div class="section-label">📤 &nbsp;Upload a Document</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    label="upload",
    type=["pdf", "txt", "docx", "md"],
    label_visibility="hidden",
)

if uploaded_file:
    st.markdown(
        f'<div class="success-badge">✅ &nbsp;<strong>{uploaded_file.name}</strong>'
        f'&nbsp;&nbsp;<span style="color:#34d399;">File uploaded successfully!</span></div>',
        unsafe_allow_html=True,
    )

st.markdown("</div>", unsafe_allow_html=True)


# ── Question section ──────────────────────────────────────────────────────────
st.markdown('<div class="question-card">', unsafe_allow_html=True)
st.markdown('<div class="section-label">💬 &nbsp;Ask a Question</div>', unsafe_allow_html=True)

col_input, col_btn = st.columns([4, 1.2])

with col_input:
    query = st.text_input(
        label="question",
        placeholder="Enter your question here...",
        label_visibility="hidden",
        disabled=uploaded_file is None,
    )

with col_btn:
    st.markdown("<div style='margin-top:0.1rem'>", unsafe_allow_html=True)
    submit = st.button(
        "Submit",
        disabled=(uploaded_file is None or not query.strip()),
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)


# ── API call ──────────────────────────────────────────────────────────────────
# ── API call ──────────────────────────────────────────────────────────────────
if submit and uploaded_file and query.strip():
    st.session_state.error = None
    with st.spinner("🔍 Searching through your document..."):
        try:
            # Reset file pointer before reading
            uploaded_file.seek(0)
            
            response = requests.post(
                "http://localhost:8000/ask",
                files={"file": (uploaded_file.name, uploaded_file.read(), uploaded_file.type)},
                data={"query": query},
                timeout=150,
            )
            if response.status_code == 200:
                st.session_state.answer = response.json().get("answer", "No answer returned.")
            else:
                st.session_state.error = f"Server returned {response.status_code}: {response.text}"
        except requests.exceptions.ConnectionError:
            st.session_state.error = "❌ Could not connect to backend!"
        except Exception as e:
            st.session_state.error = f"❌ Unexpected error: {str(e)}"

# ── Answer display ────────────────────────────────────────────────────────────
st.markdown('<div class="question-card" style="margin-top:0.5rem;">', unsafe_allow_html=True)
st.markdown('<div class="answer-header">💬 &nbsp;Answer:</div>', unsafe_allow_html=True)

if st.session_state.error:
    st.markdown(f'<div class="error-box">{st.session_state.error}</div>', unsafe_allow_html=True)
elif st.session_state.answer:
    st.markdown(f'<div class="answer-box">{st.session_state.answer}</div>', unsafe_allow_html=True)
else:
    st.markdown(
        '<div class="answer-box"><span class="answer-placeholder">'
        '💬 &nbsp;Here is the generated answer to your question...</span></div>',
        unsafe_allow_html=True,
    )

st.markdown("</div>", unsafe_allow_html=True)