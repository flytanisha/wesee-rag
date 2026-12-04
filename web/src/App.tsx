import { useEffect, useMemo, useRef, useState } from "react";
import ChatWidget from "./widget/ChatWidget";
import DocumentLibrary from "./Library";

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

type Tab = "chat" | "library";

export default function App() {
  const initialAsk = useMemo(() => new URLSearchParams(window.location.search).get("ask"), []);
  const [entered, setEntered] = useState(!!initialAsk); // ?ask=... skips the intro
  const [tab, setTab] = useState<Tab>("chat");

  // switch to the chat tab and ask there (the inline widget listens for this event)
  const ask = (question?: string) => {
    setEntered(true);
    setTab("chat");
    setTimeout(() => window.dispatchEvent(new CustomEvent("doc-chat:open", { detail: { question } })), 0);
  };

  useEffect(() => {
    if (!initialAsk) return;
    const t = setTimeout(() => window.dispatchEvent(new CustomEvent("doc-chat:open", { detail: { question: initialAsk } })), 0);
    return () => clearTimeout(t); // StrictMode runs effects twice in dev
  }, [initialAsk]);

  // the page behind the intro should not scroll while the intro is showing
  // and should not be reachable by keyboard / screen readers (React 18 has no `inert` prop)
  const appRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    document.body.style.overflow = entered ? "" : "hidden";
    appRef.current?.toggleAttribute("inert", !entered);
  }, [entered]);

  return (
    <>
      <section
        className={`intro ${entered ? "intro-up" : ""}`}
        aria-hidden={entered}
        onClick={() => setEntered(true)}
      >
        <div className="wrap intro-inner">
          <div className="brand brand-light">
            WESEE RAG Chatbot
          </div>
          <div className="intro-body">
            <p className="eyebrow">Doctrine · history · handbooks · RTI guidance</p>
            <h1>Find answers in the reference documents, with the source for every line.</h1>
            <p className="lead">
              The assistant searches the indexed PDFs, Word files and text files, answers only from what they say, and
              links each statement to the passage and page it came from.
            </p>
            <div className="hero-actions">
              <button className="btn primary" tabIndex={entered ? -1 : 0} onClick={(e) => { e.stopPropagation(); ask(); }}>
                Ask a question
              </button>
              <button
                className="btn"
                tabIndex={entered ? -1 : 0}
                onClick={(e) => { e.stopPropagation(); ask("Which submarine sank INS Khukri?"); }}
              >
                Try: Which submarine sank INS Khukri?
              </button>
            </div>
          </div>
          <div className="intro-hint" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="18" height="18"><path d="M6 15l6-6 6 6" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
            Click anywhere to begin
          </div>
        </div>
      </section>

      <div className="app" ref={appRef}>
        <header className="topbar">
          <div className="wrap topbar-inner">
            <button className="brand" onClick={() => setEntered(false)} title="Back to the start page">
              <span className="brand-mark" aria-hidden="true">GR</span>
              <span className="brand-text">WESEE RAG Chatbot</span>
            </button>
            <nav className="tabs" role="tablist" aria-label="Views">
              <button role="tab" aria-selected={tab === "chat"} className={tab === "chat" ? "active" : ""} onClick={() => setTab("chat")}>
                Embedded view
              </button>
              <button role="tab" aria-selected={tab === "library"} className={tab === "library" ? "active" : ""} onClick={() => setTab("library")}>
                Library
              </button>
            </nav>
          </div>
        </header>

        <main className="wrap main">
          {/* both stay mounted so the conversation survives switching tabs */}
          <div className="chat-frame" hidden={tab !== "chat"} role="tabpanel">
            <ChatWidget apiUrl={API_URL} variant="inline" listen storageKey="doc-chat-inline" title="Ask the library" />
          </div>
          <div hidden={tab !== "library"} role="tabpanel">
            <DocumentLibrary apiUrl={API_URL} onAsk={ask} />
          </div>
        </main>
      </div>
    </>
  );
}
