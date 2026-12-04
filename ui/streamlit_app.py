"""Streamlit chat UI. Talks only to the FastAPI service.

Run:  uv run streamlit run ui/streamlit_app.py
Env:  API_URL (default http://localhost:8000)
"""

from __future__ import annotations

import os
import re

import pandas as pd
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
EXAMPLES = [
    "Which submarine sank INS Khukri?",
    "What was Operation Cactus?",
    "How many commands do the Army, Navy and Air Force each have?",
    "Which chapter of the Bhagavad Gita is the IAF motto taken from?",
    "What fee do I pay to send an RTI application to the IAF by post?",
    "Who is the current Chief of the Naval Staff?",
]

st.set_page_config(page_title="WESEE Document Chatbot", page_icon="📄", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1100px;}
.cite {display:inline-block; min-width:1.35em; padding:0 .3em; margin:0 .05em; border-radius:.35em;
       background:#e8eefc; color:#1d4ed8; font-size:.78em; font-weight:600; text-align:center;}
.src-meta {color:#6b7280; font-size:.85em; margin-bottom:.3rem;}
.passage {border-left:3px solid #93c5fd; padding:.4rem .8rem; background:rgba(147,197,253,.08);
          white-space:pre-wrap; font-size:.9em; border-radius:0 .4rem .4rem 0;}
.badge {display:inline-block; padding:.05rem .5rem; border-radius:1rem; font-size:.75rem;
        background:#f3f4f6; color:#374151; margin-right:.3rem;}
.badge.warn {background:#fef3c7; color:#92400e;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ API helpers
def api(method: str, path: str, **kw):
    r = requests.request(method, f"{API}{path}", timeout=kw.pop("timeout", 120), **kw)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=30, show_spinner=False)
def health():
    try:
        return api("GET", "/health", timeout=10)
    except Exception as e:
        return {"status": "down", "error": str(e)}


@st.cache_data(ttl=300, show_spinner=False)
def documents():
    try:
        return api("GET", "/documents", timeout=20)
    except Exception:
        return []


@st.cache_data(ttl=600, show_spinner=False)
def doc_link(doc_id: str) -> str | None:
    try:
        return api("GET", f"/documents/{doc_id}/link", params={"expires": 3600}, timeout=20)["url"]
    except Exception:
        return None


# ------------------------------------------------------------------ state
ss = st.session_state
ss.setdefault("messages", [])        # {"role", "content", "result"}
ss.setdefault("session_id", None)
ss.setdefault("pending", None)


def new_conversation():
    if ss.session_id:
        try:
            api("DELETE", f"/chat/{ss.session_id}", timeout=10)
        except Exception:
            pass
    ss.messages, ss.session_id = [], None


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Retrieval mode", ["hybrid", "dense", "sparse"], index=0,
                    format_func={"hybrid": "Hybrid (dense + BM25)", "dense": "Semantic (dense)",
                                 "sparse": "Keyword (BM25)"}.get,
                    help="Hybrid fuses semantic and keyword results with Reciprocal Rank Fusion in Milvus.")
    top_k = st.slider("Passages given to the LLM (top-k)", 2, 12, 8)
    rerank = st.toggle("Rerank with watsonx.ai", value=False,
                       help="IBM Slate reranker. Off by default: it lowered retrieval quality in our evaluation.")
    st.button("🗑️ New conversation", on_click=new_conversation, width="stretch")

    st.divider()
    h = health()
    if h.get("status") == "ok":
        st.success(f"Connected · {h['milvus']['chunks']} chunks indexed", icon="✅")
    elif h.get("status") == "degraded":
        st.warning("API up, but Milvus or the bucket is unavailable", icon="⚠️")
    else:
        st.error(f"API not reachable at {API}", icon="🛑")
    if h.get("embedding"):
        st.caption(f"Embeddings: `{h['embedding']['model']}` ({h['embedding']['device']})  \n"
                   f"LLM: `{h['llm']['model']}` (watsonx.ai)")

    docs = documents()
    with st.expander(f"📚 Documents ({len(docs)})"):
        for d in docs:
            url = doc_link(d["doc_id"])
            name = f"[{d['title']}]({url})" if url else d["title"]
            st.markdown(f"- {name} <span class='badge'>{d['doc_type']}</span>", unsafe_allow_html=True)


# ------------------------------------------------------------------ rendering
def pages_label(c: dict) -> str:
    if not c.get("page_start"):
        return ""
    return f"p. {c['page_start']}" if c["page_start"] == c["page_end"] else f"pp. {c['page_start']}–{c['page_end']}"


def render_answer_text(text: str) -> str:
    return re.sub(r"\[(\d+)\]", r"<span class='cite'>\1</span>", text)


def render_result(res: dict):
    st.markdown(render_answer_text(res["answer"]), unsafe_allow_html=True)

    badges = []
    if res["standalone_question"] != res["question"]:
        badges.append(f"<span class='badge'>interpreted as: {res['standalone_question']}</span>")
    v = res["validation"]
    if v["invalid_citations"]:
        badges.append(f"<span class='badge warn'>removed invalid citations: {', '.join(v['invalid_citations'])}</span>")
    if v["uncited_sentences"]:
        badges.append(f"<span class='badge warn'>{v['uncited_sentences']} sentence(s) without a citation</span>")
    badges.append(f"<span class='badge'>{res['retrieval']['mode']}{' + rerank' if res['retrieval']['rerank'] else ''}"
                  f" · {res['timings']['total_ms'] / 1000:.1f}s</span>")
    st.markdown(" ".join(badges), unsafe_allow_html=True)

    if res["citations"]:
        st.markdown("**Sources**")
        for c in res["citations"]:
            label = f"[{c['n']}] {c['title']}" + (f" · {pages_label(c)}" if pages_label(c) else "")
            with st.expander(label):
                meta = [f"Section: {c['section']}" if c.get("section") else None,
                        f"Chunk `{c['chunk_id']}`", f"chars {c['char_start']}–{c['char_end']}",
                        f"retrieval rank {c['retrieval_rank']}"]
                st.markdown(f"<div class='src-meta'>{' · '.join(m for m in meta if m)}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='passage'>{c['text']}</div>", unsafe_allow_html=True)
                url = doc_link(c["doc_id"])
                if url:
                    anchor = f"#page={c['page_start']}" if c.get("page_start") and c["source_path"].endswith(".pdf") else ""
                    st.markdown(f"[Open original document ↗]({url}{anchor})  \n"
                                f"<span class='src-meta'>{c['source_path']}</span>", unsafe_allow_html=True)

    with st.expander("🔎 Retrieval trace"):
        cited = {c["chunk_id"] for c in res["citations"]}
        rows = [{
            "rank": c["rank"], "cited": "✓" if c["chunk_id"] in cited else "",
            "document": c["title"], "pages": pages_label(c), "section": c.get("section") or "",
            "score": round(c["score"], 4),
            "dense rank": c.get("dense_rank"), "BM25 rank": c.get("sparse_rank"),
            "pre-rerank rank": c.get("fused_rank"), "chunk": c["chunk_id"],
        } for c in res["retrieval"]["chunks"]]
        df = pd.DataFrame(rows).dropna(axis=1, how="all")
        st.dataframe(df, hide_index=True, width="stretch")
        t = res["timings"]
        st.caption(" · ".join(f"{k.replace('_ms', '')}: {v} ms" for k, v in t.items()) +
                   f"  \nEmbedding: `{res['retrieval']['embedding_model']}` · LLM: `{res['retrieval']['llm']}`"
                   f" · request `{res['request_id']}`")


# ------------------------------------------------------------------ main
st.title("📄 WESEE Document Chatbot")
st.caption("Answers come only from the documents in the watsonx.data bucket, with a citation for every claim.")

if not ss.messages:
    st.markdown("**Try a question:**")
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLES):
        if cols[i % 2].button(q, key=f"ex{i}", width="stretch"):
            ss.pending = q

for m in ss.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "assistant" and m.get("result"):
            render_result(m["result"])
        else:
            st.markdown(m["content"])

prompt = st.chat_input("Ask about the documents…") or ss.pending
if prompt:
    ss.pending = None
    ss.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching the documents and writing an answer…"):
            try:
                res = api("POST", "/chat", json={"message": prompt, "session_id": ss.session_id,
                                                 "mode": mode, "top_k": top_k, "rerank": rerank}, timeout=180)
            except requests.HTTPError as e:
                detail = e.response.json().get("detail") if e.response is not None else str(e)
                st.error(f"The service returned an error: {detail}")
                st.stop()
            except Exception as e:
                st.error(f"Could not reach the API at {API}: {e}")
                st.stop()
        ss.session_id = res["session_id"]
        render_result(res)
    ss.messages.append({"role": "assistant", "content": res["answer"], "result": res})
