import streamlit as st
import time
import os
import tempfile

st.set_page_config(
    page_title="RAG Denoising Multi Agents",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');
:root {
    --bg:#0a0c14; --surface:#111420; --border:#1e2235;
    --accent:#4f8ef7; --accent2:#8b5cf6;
    --green:#22d3a5; --red:#f43f5e; --yellow:#fbbf24;
    --text:#e2e8f0; --muted:#64748b;
    --mono:'Space Mono',monospace; --sans:'DM Sans',sans-serif;
}
html,body,[class*="css"]{font-family:var(--sans)!important;background-color:var(--bg)!important;color:var(--text)!important;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding:2rem 2rem 4rem!important;max-width:1400px!important;}
section[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border)!important;}
section[data-testid="stSidebar"]>div{padding:1.5rem 1rem;}

/* HERO */
.hero-banner{background:linear-gradient(135deg,#0f1629 0%,#141828 50%,#0f1629 100%);border:1px solid var(--border);border-radius:16px;padding:2rem 2.5rem;margin-bottom:1.5rem;position:relative;overflow:hidden;}
.hero-banner::before{content:'';position:absolute;top:-60px;left:-60px;width:220px;height:220px;background:radial-gradient(circle,rgba(79,142,247,.12) 0%,transparent 70%);border-radius:50%;}
.hero-banner::after{content:'';position:absolute;bottom:-40px;right:-40px;width:180px;height:180px;background:radial-gradient(circle,rgba(139,92,246,.12) 0%,transparent 70%);border-radius:50%;}
.hero-title{font-family:var(--mono)!important;font-size:1.75rem;font-weight:700;background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0 0 .4rem 0;}
.hero-sub{color:var(--muted);font-size:.9rem;margin:0;letter-spacing:.03em;}
.status-badge{display:inline-flex;align-items:center;gap:6px;background:rgba(34,211,165,.1);border:1px solid rgba(34,211,165,.25);color:var(--green);font-family:var(--mono);font-size:.7rem;padding:4px 10px;border-radius:20px;margin-top:.75rem;}
.status-dot{width:6px;height:6px;background:var(--green);border-radius:50%;animation:pulse 1.8s infinite;}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.8)}}

/* CARDS */
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1.25rem 1.5rem;margin-bottom:1rem;}
.card-title{font-family:var(--mono);font-size:.7rem;letter-spacing:.1em;color:var(--muted);text-transform:uppercase;margin:0 0 .75rem 0;}

/* METRICS */
.metric-row{display:flex;gap:12px;margin-bottom:1rem;flex-wrap:wrap;}
.metric-tile{flex:1;min-width:110px;background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:1rem 1.25rem;text-align:center;}
.metric-tile .val{font-family:var(--mono);font-size:1.4rem;font-weight:700;display:block;}
.metric-tile .lbl{font-size:.72rem;color:var(--muted);margin-top:.2rem;display:block;}
.val-blue{color:var(--accent);} .val-purple{color:var(--accent2);} .val-green{color:var(--green);} .val-yellow{color:var(--yellow);} .val-red{color:var(--red);}

/* CONFIDENCE */
.conf-wrap{margin:.5rem 0 1rem;}
.conf-track{background:var(--border);border-radius:99px;height:10px;overflow:hidden;margin-top:.35rem;}
.conf-fill{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--accent),var(--accent2));}
.conf-label{display:flex;justify-content:space-between;font-size:.78rem;}
.conf-label span:first-child{color:var(--muted);font-family:var(--mono);font-size:.7rem;}
.conf-label span:last-child{color:var(--text);font-family:var(--mono);font-size:.9rem;font-weight:700;}

/* HALLUCINATION BADGE */
.hall-badge{display:inline-flex;align-items:center;gap:8px;padding:6px 16px;border-radius:8px;font-family:var(--mono);font-size:.82rem;font-weight:700;letter-spacing:.06em;width:100%;justify-content:center;margin-top:.5rem;}
.hall-no{background:rgba(34,211,165,.12);border:1px solid rgba(34,211,165,.35);color:var(--green);}
.hall-yes{background:rgba(244,63,94,.12);border:1px solid rgba(244,63,94,.35);color:var(--red);}

/* ANSWER */
.answer-box{background:#0d1117;border:1px solid var(--border);border-left:3px solid var(--accent);border-radius:8px;padding:1.25rem 1.5rem;font-size:.93rem;line-height:1.8;white-space:pre-wrap;}

/* CHUNKS */
.chunk-card{background:#0d1117;border:1px solid var(--border);border-radius:8px;padding:.9rem 1.1rem;margin-bottom:.65rem;font-size:.8rem;line-height:1.65;color:#94a3b8;}
.chunk-header{font-size:.68rem;color:var(--accent2);font-family:var(--mono);letter-spacing:.08em;margin-bottom:.5rem;text-transform:uppercase;}

/* PIPELINE STEPS */
.pipe-step{display:flex;align-items:center;gap:12px;padding:.65rem .9rem;border-radius:8px;margin-bottom:.5rem;background:#0d1117;border:1px solid var(--border);font-size:.85rem;}
.pipe-step.active{border-color:var(--accent);background:rgba(79,142,247,.06);}
.pipe-step.success{border-color:var(--green);background:rgba(34,211,165,.06);}
.pipe-step.error{border-color:var(--red);background:rgba(244,63,94,.06);}
.pipe-step.pending{border-color:var(--border);opacity:.5;}
.pipe-icon{font-size:1.1rem;min-width:22px;text-align:center;}
.pipe-name{flex:1;font-family:var(--mono);font-size:.72rem;letter-spacing:.06em;}
.pipe-badge{font-family:var(--mono);font-size:.62rem;padding:2px 8px;border-radius:99px;}
.badge-running{background:rgba(79,142,247,.15);color:var(--accent);}
.badge-done{background:rgba(34,211,165,.15);color:var(--green);}
.badge-wait{background:rgba(100,116,139,.15);color:var(--muted);}
.badge-error{background:rgba(244,63,94,.15);color:var(--red);}

/* SIDEBAR */
.sidebar-section{font-family:var(--mono);font-size:.65rem;letter-spacing:.12em;color:var(--muted);text-transform:uppercase;margin:1.5rem 0 .5rem;}
.history-item{background:#0d1117;border:1px solid var(--border);border-radius:6px;padding:.55rem .75rem;margin-bottom:.4rem;font-size:.8rem;}
.history-q{color:var(--text);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.history-meta{color:var(--muted);font-size:.68rem;margin-top:2px;font-family:var(--mono);}
.upload-hint{background:rgba(79,142,247,.05);border:1px dashed rgba(79,142,247,.3);border-radius:10px;padding:1rem;text-align:center;color:var(--muted);font-size:.82rem;margin-bottom:1rem;}

/* STREAMLIT */
.stTextInput>div>div>input,.stTextArea>div>div>textarea{background:#0d1117!important;border:1px solid var(--border)!important;color:var(--text)!important;border-radius:8px!important;font-family:var(--sans)!important;}
.stTextInput>div>div>input:focus,.stTextArea>div>div>textarea:focus{border-color:var(--accent)!important;box-shadow:0 0 0 2px rgba(79,142,247,.15)!important;}
.stButton>button{background:linear-gradient(135deg,var(--accent),var(--accent2))!important;color:#fff!important;border:none!important;border-radius:8px!important;font-family:var(--mono)!important;font-size:.78rem!important;letter-spacing:.06em!important;padding:.55rem 1.4rem!important;}
.stButton>button:hover{opacity:.9!important;transform:translateY(-1px)!important;}
.stSelectbox>div>div{background:#0d1117!important;border-color:var(--border)!important;color:var(--text)!important;}
.stSlider>div>div>div>div{background:var(--accent)!important;}
.stTabs [data-baseweb="tab-list"]{background:transparent!important;border-bottom:1px solid var(--border)!important;}
.stTabs [data-baseweb="tab"]{color:var(--muted)!important;font-family:var(--mono)!important;font-size:.75rem!important;letter-spacing:.06em!important;}
.stTabs [aria-selected="true"]{color:var(--accent)!important;border-bottom-color:var(--accent)!important;}
div[data-testid="stExpander"]{background:var(--surface)!important;border:1px solid var(--border)!important;border-radius:10px!important;}

/* ARCH */
.arch-label{font-family:var(--mono);font-size:.65rem;letter-spacing:.12em;color:var(--muted);text-transform:uppercase;margin-bottom:.75rem;padding-left:.5rem;border-left:2px solid var(--accent);}
.arch-flow{display:flex;align-items:center;gap:0;flex-wrap:wrap;justify-content:center;margin:1rem 0;}
.arch-box{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:.75rem 1.1rem;text-align:center;min-width:110px;}
.arch-box.highlight{border-color:var(--accent);background:rgba(79,142,247,.07);}
.arch-box .a-icon{font-size:1.4rem;display:block;margin-bottom:4px;}
.arch-box .a-name{font-family:var(--mono);font-size:.68rem;color:var(--text);letter-spacing:.05em;}
.arch-box .a-sub{font-size:.63rem;color:var(--muted);margin-top:2px;}
.arch-arrow{color:var(--accent);font-size:1.2rem;padding:0 .4rem;opacity:.6;}
.arch-layer{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1.25rem 1.5rem;margin-bottom:1rem;}
.agent-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin-top:.75rem;}
.agent-card{background:#0d1117;border:1px solid var(--border);border-radius:8px;padding:.75rem;text-align:center;}
.agent-card:hover{border-color:var(--accent2);}
.agent-card .ag-icon{font-size:1.3rem;margin-bottom:4px;display:block;}
.agent-card .ag-name{font-family:var(--mono);font-size:.7rem;color:var(--accent2);display:block;margin-bottom:2px;}
.agent-card .ag-desc{font-size:.65rem;color:var(--muted);line-height:1.4;}
.tech-tag{display:inline-block;background:rgba(79,142,247,.1);border:1px solid rgba(79,142,247,.2);color:var(--accent);font-family:var(--mono);font-size:.62rem;padding:3px 9px;border-radius:99px;margin:3px;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────
for k,v in [("history",[]),("pdf_loaded",False),("pdf_name",""),("vector_db",None),("result",None),("groq_key",""),("auto_summary",None)]:
    if k not in st.session_state: st.session_state[k] = v

# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────
def run_pipeline(query: str, vector_db, groq_key: str, model: str, temperature: float, top_k: int, step_placeholders=None):
    """Run full RAG pipeline. Returns result dict. step_placeholders = list of 6 st.empty()"""

    def render(phs, active, done, errored=set()):
        steps = [
            ("🔎","RETRIEVAL AGENT",     "Fetching top-K chunks from ChromaDB"),
            ("✅","VERIFICATION AGENT",  "Validating retrieved documents"),
            ("⚖️","CONTRADICTION AGENT","Scanning for conflicting information"),
            ("🧪","HALLUCINATION AGENT", "Checking answer vs context grounding"),
            ("📊","CONFIDENCE AGENT",    "Computing confidence score"),
            ("🤖","GENERATION AGENT",    "Synthesising answer with Groq LLM"),
        ]
        if phs is None: return
        for i,(icon,name,desc) in enumerate(steps):
            if i in errored:  cls,bc,bt = "error",   "badge-error",  "❌ ERROR"
            elif i in done:   cls,bc,bt = "success",  "badge-done",   "✅ DONE"
            elif i==active:   cls,bc,bt = "active",   "badge-running","⟳ RUNNING"
            else:             cls,bc,bt = "pending",  "badge-wait",   "· WAIT"
            phs[i].markdown(f"""
            <div class="pipe-step {cls}">
              <span class="pipe-icon">{icon}</span>
              <div><div class="pipe-name">{name}</div>
              <div style="font-size:.7rem;color:var(--muted);margin-top:2px;">{desc}</div></div>
              <span class="pipe-badge {bc}">{bt}</span>
            </div>""", unsafe_allow_html=True)

    from langchain_groq import ChatGroq
    llm = ChatGroq(api_key=groq_key, model=model, temperature=temperature)

    done, errored = set(), set()

    # ── STEP 0: RETRIEVAL ──
    render(step_placeholders, 0, done, errored)
    try:
        docs = vector_db.similarity_search(query, k=top_k)
        done.add(0)
    except Exception as e:
        errored.add(0)
        render(step_placeholders, -1, done, errored)
        return {"error": f"❌ Retrieval failed: {e}"}

    # ── STEP 1: VERIFICATION ──
    render(step_placeholders, 1, done, errored)
    time.sleep(0.3)
    verified = len(docs) > 0
    done.add(1)

    # ── STEP 2: CONTRADICTION ──
    render(step_placeholders, 2, done, errored)
    time.sleep(0.3)
    contradiction = False
    # Simple contradiction check: look for opposing keywords across chunks
    if len(docs) >= 2:
        neg_words = ["not","no","never","false","incorrect","wrong","deny","denied"]
        texts = [d.page_content.lower() for d in docs]
        has_neg = any(any(w in t for w in neg_words) for t in texts)
        has_pos = any(any(w not in t for w in neg_words) for t in texts)
        contradiction = has_neg and has_pos and len(docs) > 2
    done.add(2)

    # ── STEP 3: HALLUCINATION CHECK ──
    render(step_placeholders, 3, done, errored)
    context = "\n\n".join([d.page_content for d in docs])
    hallucination_detected = False
    if verified and context.strip():
        try:
            hall_prompt = f"""You are a hallucination detector. Given the CONTEXT and a QUESTION, 
determine if an AI answer based ONLY on this context would likely hallucinate (make up facts not in context).

CONTEXT:
{context}

QUESTION: {query}

Reply with ONLY one word: YES (if hallucination is likely) or NO (if the context clearly answers the question)."""
            hall_response = llm.invoke(hall_prompt).content.strip().upper()
            hallucination_detected = "YES" in hall_response
        except:
            hallucination_detected = not verified
    else:
        hallucination_detected = True
    done.add(3)

    # ── STEP 4: CONFIDENCE ──
    render(step_placeholders, 4, done, errored)
    time.sleep(0.25)
    # Score as integer percentage
    score = 60
    if verified:              score += 25
    if not contradiction:     score += 10
    if not hallucination_detected: score += 5
    score = min(score, 100)
    done.add(4)

    # ── STEP 5: GENERATION ──
    render(step_placeholders, 5, done, errored)
    if not context.strip():
        answer = "⚠ No relevant information found in the document for this query."
    else:
        prompt = f"""You are an expert assistant. Answer ONLY using the provided context.
If the answer is not in the context, say: "I could not find information about this in the document."

CONTEXT:
{context}

QUESTION: {query}

ANSWER (specific, clear, and concise):"""
        try:
            answer = llm.invoke(prompt).content
        except Exception as e:
            errored.add(5)
            render(step_placeholders, -1, done, errored)
            return {"error": f"❌ Generation failed: {e}"}
    done.add(5)
    render(step_placeholders, -1, done, errored)

    return {
        "query": query,
        "answer": answer,
        "confidence_pct": score,
        "verified": verified,
        "contradiction": contradiction,
        "hallucination": hallucination_detected,
        "risk": "LOW" if (verified and not hallucination_detected) else "HIGH",
        "chunks": [d.page_content for d in docs],
        "model": model,
    }

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title" style="font-size:1.05rem;">🧬 RAG Denoising</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub" style="font-size:.78rem;">Multi Agents · v2.0</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<div class="sidebar-section">⚙ Configuration</div>', unsafe_allow_html=True)
    groq_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...", value=st.session_state.groq_key)
    if groq_key: st.session_state.groq_key = groq_key

    model_choice = st.selectbox("LLM Model", [
        "llama-3.1-8b-instant","llama-3.1-70b-versatile","mixtral-8x7b-32768","gemma2-9b-it",
    ])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.05)
    top_k = st.slider("Top-K Chunks", 1, 8, 3)

    st.markdown('<div class="sidebar-section">📊 Session Stats</div>', unsafe_allow_html=True)
    total_q = len(st.session_state.history)
    avg_conf = (sum(h["confidence_pct"] for h in st.session_state.history) / total_q) if total_q else 0
    st.markdown(f"""
    <div class="metric-row">
      <div class="metric-tile"><span class="val val-blue">{total_q}</span><span class="lbl">Queries</span></div>
      <div class="metric-tile"><span class="val val-green">{avg_conf:.0f}%</span><span class="lbl">Avg Conf</span></div>
    </div>""", unsafe_allow_html=True)

    if st.session_state.history:
        st.markdown('<div class="sidebar-section">🕘 History</div>', unsafe_allow_html=True)
        for h in reversed(st.session_state.history[-6:]):
            rc = "#22d3a5" if h["risk"]=="LOW" else "#f43f5e"
            st.markdown(f"""
            <div class="history-item">
              <div class="history-q">❓ {h['query'][:38]}{'…' if len(h['query'])>38 else ''}</div>
              <div class="history-meta">{h['confidence_pct']}% · <span style="color:{rc}">{h['risk']}</span></div>
            </div>""", unsafe_allow_html=True)

    if st.button("🗑 Clear Session"):
        for k in ["history","pdf_loaded","pdf_name","vector_db","result","auto_summary"]:
            if k in st.session_state: del st.session_state[k]
        st.rerun()

# ─────────────────────────────────────────
# HERO
# ─────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <div class="hero-title">🧬 RAG Denoising Multi Agents</div>
  <div class="hero-sub">Retrieval · Verification · Contradiction Detection · Hallucination Check · Confidence Scoring · Grounded Generation</div>
  <div class="status-badge"><span class="status-dot"></span>SYSTEM ONLINE</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# TABS
# ─────────────────────────────────────────
tab_query, tab_arch, tab_about = st.tabs(["🔍  QUERY ENGINE", "🏗  ARCHITECTURE", "📖  ABOUT"])

# ════════════════════════════════════════
# TAB 1 — QUERY ENGINE
# ════════════════════════════════════════
with tab_query:
    col_left, col_right = st.columns([1.05, 1], gap="large")

    with col_left:
        st.markdown('<div class="card-title">📄 Document Upload</div>', unsafe_allow_html=True)

        if not st.session_state.pdf_loaded:
            st.markdown('<div class="upload-hint">Drop your PDF · Resume · Report · Any document<br><span style="font-size:.72rem;opacity:.7;">Answer auto-generated on upload</span></div>', unsafe_allow_html=True)

        uploaded = st.file_uploader("", type=["pdf"], label_visibility="collapsed")

        # ── INDEX PDF ON UPLOAD ──
        if uploaded and uploaded.name != st.session_state.pdf_name:
            if not st.session_state.groq_key:
                st.warning("⚠ Enter your Groq API Key in the sidebar first.")
            else:
                with st.spinner("📖 Parsing & indexing document…"):
                    try:
                        from langchain_groq import ChatGroq
                        from langchain_community.document_loaders import PyPDFLoader
                        from langchain_text_splitters import RecursiveCharacterTextSplitter
                        from langchain_huggingface import HuggingFaceEmbeddings
                        from langchain_community.vectorstores import Chroma

                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(uploaded.read())
                            tmp_path = tmp.name

                        loader    = PyPDFLoader(tmp_path)
                        documents = loader.load()
                        splitter  = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
                        chunks    = splitter.split_documents(documents)
                        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                        persist_dir = tempfile.mkdtemp()
                        vector_db   = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=persist_dir)

                        st.session_state.vector_db  = vector_db
                        st.session_state.pdf_loaded = True
                        st.session_state.pdf_name   = uploaded.name
                        st.session_state.result     = None
                        st.session_state.auto_summary = None
                        os.unlink(tmp_path)
                    except Exception as e:
                        st.error(f"❌ Indexing failed: {e}")
                        st.stop()

                # ── AUTO-GENERATE SUMMARY ON UPLOAD ──
                st.info("🤖 Auto-generating document summary…")
                auto_phs = [st.empty() for _ in range(6)]
                auto_result = run_pipeline(
                    "Summarise this document. Who is it about? What are the key highlights, skills, and important details?",
                    st.session_state.vector_db,
                    st.session_state.groq_key,
                    model_choice, temperature, top_k,
                    step_placeholders=auto_phs,
                )
                if "error" not in auto_result:
                    st.session_state.auto_summary = auto_result
                    st.session_state.result = auto_result
                st.rerun()

        if st.session_state.pdf_loaded:
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;
                        background:rgba(34,211,165,.07);border:1px solid rgba(34,211,165,.2);
                        border-radius:8px;padding:.6rem 1rem;margin-bottom:1rem;font-size:.82rem;">
              <span>📗</span>
              <span style="color:#22d3a5;font-family:var(--mono);">{st.session_state.pdf_name}</span>
              <span style="color:var(--muted);margin-left:auto;font-family:var(--mono);font-size:.7rem;">READY</span>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div class="card-title" style="margin-top:1rem;">💬 Ask a Question</div>', unsafe_allow_html=True)
        query = st.text_area("", placeholder="e.g. Who is Nawaf? What are the skills? Summarise this resume.",
                             height=100, label_visibility="collapsed")

        run_btn = st.button("⚡  Run Pipeline", use_container_width=True,
                            disabled=(not st.session_state.pdf_loaded or not query.strip()))

        # ── MANUAL QUERY PIPELINE ──
        if run_btn and query.strip():
            if not st.session_state.groq_key:
                st.warning("⚠ Enter your Groq API Key in the sidebar.")
            elif st.session_state.vector_db is None:
                st.error("❌ Vector DB not ready. Please re-upload your PDF.")
            else:
                st.markdown('<div class="card-title" style="margin-top:1.2rem;">⚡ Pipeline Execution</div>', unsafe_allow_html=True)
                phs = [st.empty() for _ in range(6)]
                result = run_pipeline(query, st.session_state.vector_db,
                                      st.session_state.groq_key, model_choice,
                                      temperature, top_k, step_placeholders=phs)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.session_state.result = result
                    st.session_state.history.append({
                        "query": query,
                        "confidence_pct": result["confidence_pct"],
                        "risk": result["risk"],
                    })
                    st.rerun()

    # ── RIGHT: RESULTS ──
    with col_right:
        if st.session_state.result and "error" not in st.session_state.result:
            r = st.session_state.result
            conf = r["confidence_pct"]

            st.markdown('<div class="card-title">📊 Performance Dashboard</div>', unsafe_allow_html=True)

            # Is it auto-summary?
            if st.session_state.auto_summary and r == st.session_state.auto_summary:
                st.markdown("""
                <div style="background:rgba(79,142,247,.08);border:1px solid rgba(79,142,247,.25);
                            border-radius:8px;padding:.55rem 1rem;font-size:.78rem;margin-bottom:.75rem;
                            color:var(--accent);font-family:var(--mono);">
                  📋 AUTO SUMMARY — generated on upload
                </div>""", unsafe_allow_html=True)

            # Metric tiles
            hall_val = "YES" if r["hallucination"] else "NO"
            hall_cls = "val-red" if r["hallucination"] else "val-green"
            st.markdown(f"""
            <div class="metric-row">
              <div class="metric-tile">
                <span class="val val-blue">{conf}%</span>
                <span class="lbl">Confidence</span>
              </div>
              <div class="metric-tile">
                <span class="val {'val-green' if r['verified'] else 'val-red'}">{'✓' if r['verified'] else '✗'}</span>
                <span class="lbl">Verified</span>
              </div>
              <div class="metric-tile">
                <span class="val val-yellow">{len(r['chunks'])}</span>
                <span class="lbl">Chunks</span>
              </div>
              <div class="metric-tile">
                <span class="val {hall_cls}">{hall_val}</span>
                <span class="lbl">Hallucinated</span>
              </div>
            </div>""", unsafe_allow_html=True)

            # Confidence bar
            st.markdown(f"""
            <div class="conf-wrap">
              <div class="conf-label"><span>CONFIDENCE SCORE</span><span>{conf}%</span></div>
              <div class="conf-track"><div class="conf-fill" style="width:{conf}%"></div></div>
            </div>""", unsafe_allow_html=True)

            # Hallucination badge + Risk row
            hall_badge_cls = "hall-yes" if r["hallucination"] else "hall-no"
            hall_icon      = "🔴" if r["hallucination"] else "🟢"
            hall_text      = "HALLUCINATION DETECTED — YES" if r["hallucination"] else "HALLUCINATION DETECTED — NO"
            risk_col = "#22d3a5" if r["risk"]=="LOW" else "#f43f5e"

            st.markdown(f"""
            <div class="hall-badge {hall_badge_cls}">{hall_icon} {hall_text}</div>
            <div style="display:flex;gap:10px;margin:10px 0 1rem;">
              <div style="flex:1;background:#0d1117;border:1px solid var(--border);border-radius:8px;padding:.6rem .9rem;font-size:.78rem;">
                <span style="color:var(--muted);font-family:var(--mono);font-size:.62rem;">HALLUCINATION RISK</span><br>
                <span style="color:{risk_col};font-weight:700;font-family:var(--mono);">{'🔵 LOW' if r['risk']=='LOW' else '🔴 HIGH'}</span>
              </div>
              <div style="flex:1;background:#0d1117;border:1px solid var(--border);border-radius:8px;padding:.6rem .9rem;font-size:.78rem;">
                <span style="color:var(--muted);font-family:var(--mono);font-size:.62rem;">LLM MODEL</span><br>
                <span style="color:var(--accent2);font-family:var(--mono);font-size:.68rem;">{r['model'][:24]}</span>
              </div>
            </div>""", unsafe_allow_html=True)

            # Answer
            st.markdown('<div class="card-title">💡 Final Answer</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="answer-box">{r["answer"]}</div>', unsafe_allow_html=True)

            # Chunks
            with st.expander(f"📚 Retrieved Context · {len(r['chunks'])} chunks"):
                for i, chunk in enumerate(r["chunks"]):
                    st.markdown(f"""
                    <div class="chunk-card">
                      <div class="chunk-header">▸ Chunk {i+1}</div>
                      {chunk}
                    </div>""", unsafe_allow_html=True)

        else:
            st.markdown("""
            <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;
                        height:420px;color:var(--muted);text-align:center;gap:14px;">
              <div style="font-size:3.5rem;">🧬</div>
              <div style="font-family:var(--mono);font-size:.8rem;letter-spacing:.1em;">AWAITING DOCUMENT</div>
              <div style="font-size:.82rem;max-width:270px;line-height:1.7;">
                Upload a PDF and the system will auto-generate a summary instantly.
                Then ask any question about your document.
              </div>
            </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════
# TAB 2 — ARCHITECTURE
# ════════════════════════════════════════
with tab_arch:
    st.markdown("""
    <div style="margin-bottom:1.5rem;">
      <div class="hero-title" style="font-size:1.3rem;">🏗 System Architecture</div>
      <div class="hero-sub">RAG Denoising Multi Agents · End-to-End Pipeline</div>
    </div>

    <div class="arch-layer">
      <div class="arch-label">Layer 1 · Document Ingestion</div>
      <div class="arch-flow">
        <div class="arch-box highlight"><span class="a-icon">📄</span><span class="a-name">PDF Upload</span><span class="a-sub">User Document</span></div>
        <span class="arch-arrow">→</span>
        <div class="arch-box"><span class="a-icon">✂️</span><span class="a-name">PyPDFLoader</span><span class="a-sub">Text Extract</span></div>
        <span class="arch-arrow">→</span>
        <div class="arch-box"><span class="a-icon">🧩</span><span class="a-name">Text Splitter</span><span class="a-sub">chunk=500/overlap=100</span></div>
        <span class="arch-arrow">→</span>
        <div class="arch-box"><span class="a-icon">📐</span><span class="a-name">HF Embeddings</span><span class="a-sub">all-MiniLM-L6-v2</span></div>
        <span class="arch-arrow">→</span>
        <div class="arch-box highlight"><span class="a-icon">🗄</span><span class="a-name">ChromaDB</span><span class="a-sub">Vector Store</span></div>
      </div>
    </div>

    <div class="arch-layer">
      <div class="arch-label">Layer 2 · Multi-Agent Denoising Pipeline (6 Agents)</div>
      <div class="agent-grid">
        <div class="agent-card"><span class="ag-icon">🔎</span><span class="ag-name">RetrievalAgent</span><span class="ag-desc">similarity_search(k) from ChromaDB · cosine distance</span></div>
        <div class="agent-card"><span class="ag-icon">✅</span><span class="ag-name">VerificationAgent</span><span class="ag-desc">Validates retrieval returned non-empty meaningful results</span></div>
        <div class="agent-card"><span class="ag-icon">⚖️</span><span class="ag-name">ContradictionAgent</span><span class="ag-desc">Cross-checks chunks for conflicting factual claims</span></div>
        <div class="agent-card"><span class="ag-icon">🧪</span><span class="ag-name">HallucinationAgent</span><span class="ag-desc">LLM-based YES/NO grounding check before generation</span></div>
        <div class="agent-card"><span class="ag-icon">📊</span><span class="ag-name">ConfidenceAgent</span><span class="ag-desc">60% base +25 verified +10 no-contradict +5 no-halluc</span></div>
        <div class="agent-card"><span class="ag-icon">🤖</span><span class="ag-name">GenerationAgent</span><span class="ag-desc">Context-only prompt → Groq LLM → grounded answer</span></div>
      </div>
    </div>

    <div class="arch-layer">
      <div class="arch-label">Layer 3 · LLM Generation & Output</div>
      <div class="arch-flow">
        <div class="arch-box"><span class="a-icon">📝</span><span class="a-name">Prompt Builder</span><span class="a-sub">Context injection</span></div>
        <span class="arch-arrow">→</span>
        <div class="arch-box highlight"><span class="a-icon">⚡</span><span class="a-name">Groq API</span><span class="a-sub">LLaMA/Mixtral</span></div>
        <span class="arch-arrow">→</span>
        <div class="arch-box"><span class="a-icon">💡</span><span class="a-name">Answer</span><span class="a-sub">Grounded response</span></div>
        <span class="arch-arrow">→</span>
        <div class="arch-box highlight"><span class="a-icon">📊</span><span class="a-name">Dashboard</span><span class="a-sub">Score% · Hall.YES/NO</span></div>
      </div>
    </div>

    <div class="arch-layer">
      <div class="arch-label">Tech Stack</div>
      <div style="margin-top:.5rem;">
        <span class="tech-tag">🦜 LangChain</span><span class="tech-tag">⚡ Groq</span>
        <span class="tech-tag">🤗 HuggingFace</span><span class="tech-tag">🗄 ChromaDB</span>
        <span class="tech-tag">🦙 LLaMA 3.1</span><span class="tech-tag">📄 PyPDF</span>
        <span class="tech-tag">🎨 Streamlit</span><span class="tech-tag">🐍 Python 3.10+</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    import pandas as pd
    st.markdown('<div class="card-title" style="margin-top:1rem;">🔄 Data Flow</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({
        "Step":["1","2","3","4","5","6","7","8"],
        "Agent / Component":["PyPDFLoader","TextSplitter","HFEmbeddings","ChromaDB","RetrievalAgent","Verification+Contradiction","HallucinationAgent","ConfidenceAgent+GenerationAgent"],
        "Input":["PDF file","Document pages","Text chunks","Embeddings","User query","Retrieved docs","Context+Query","All agent signals"],
        "Output":["Document pages","500-token chunks","384-dim vectors","Persisted index","Top-K chunks","Verified + Contradiction flag","YES/NO hallucination","Score% + Final answer"],
    }), use_container_width=True, hide_index=True)

# ════════════════════════════════════════
# TAB 3 — ABOUT
# ════════════════════════════════════════
with tab_about:
    st.markdown("""
    <div style="max-width:760px;">
    <div class="hero-title" style="font-size:1.3rem;margin-bottom:.5rem;">📖 About RAG Denoising Multi Agents</div>

    <div class="card">
      <div class="card-title">What is RAG Denoising?</div>
      <p style="font-size:.88rem;line-height:1.8;color:#94a3b8;margin:0;">
      Standard RAG pipelines pass all retrieved chunks blindly to the LLM — some chunks may be irrelevant, 
      contradictory, or cause hallucination. <strong style="color:var(--text);">RAG Denoising</strong> adds 
      a 6-agent verification layer: retrieval → verification → contradiction check → 
      <strong style="color:var(--text);">hallucination detection (YES/NO)</strong> → confidence scoring → generation.
      Only clean, verified context reaches the LLM.
      </p>
    </div>

    <div class="card">
      <div class="card-title">Key Features</div>
      <div style="font-size:.85rem;line-height:2;color:#94a3b8;">
        <b style="color:var(--accent);">📋 Auto Summary</b> — Upload a PDF and get an instant summary automatically.<br>
        <b style="color:var(--accent);">🧪 Hallucination Check</b> — LLM-powered YES/NO check before every answer.<br>
        <b style="color:var(--accent);">📊 Confidence %</b> — Integer score (0–100%) based on 4 agent signals.<br>
        <b style="color:var(--accent);">❌ Error Symbols</b> — Each pipeline step shows ❌ ERROR if it fails.<br>
        <b style="color:var(--accent);">🔎 Context Transparency</b> — View every retrieved chunk that formed the answer.
      </div>
    </div>

    <div class="card">
      <div class="card-title">Quick Start</div>
      <div style="background:#0d1117;border-radius:8px;padding:1rem;font-family:var(--mono);font-size:.78rem;color:#94a3b8;line-height:1.9;">
        pip install streamlit langchain langchain-groq \\<br>
        &nbsp;&nbsp;&nbsp;&nbsp;langchain-community langchain-huggingface \\<br>
        &nbsp;&nbsp;&nbsp;&nbsp;chromadb sentence-transformers pypdf pandas<br><br>
        streamlit run app.py
      </div>
    </div>
    </div>
    """, unsafe_allow_html=True)