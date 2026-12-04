import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ChatApi, type ChatResponse, type Citation, type Mode } from "./api";

export interface ChatWidgetProps {
  /** FastAPI base URL, e.g. http://localhost:8000 */
  apiUrl: string;
  title?: string;
  subtitle?: string;
  /** "floating": launcher button + popup panel. "inline": fills its container. */
  variant?: "floating" | "inline";
  /** Question catalog opened with the + button. */
  catalog?: CatalogGroup[];
  defaultOpen?: boolean;
  mode?: Mode;
  topK?: number;
  /** Key used to keep the conversation across page reloads (sessionStorage). */
  storageKey?: string;
  /** "auto" follows the visitor's dark-mode setting. */
  theme?: "light" | "auto";
  /** Respond to page-level "doc-chat:open" events. Default: only the floating variant does. */
  listen?: boolean;
}

interface Msg {
  id: string;
  role: "user" | "assistant";
  text: string;
  result?: ChatResponse;
  error?: boolean;
}

export interface CatalogGroup {
  category: string;
  questions: string[];
}

/** Questions the documents can answer, grouped for browsing (from eval/questions.yaml). */
export const DEFAULT_CATALOG: CatalogGroup[] = [
  { category: "Army", questions: [
    "What is the motto of the Indian Army?",
    "How many soldiers are in an Indian Army platoon, and how is a platoon divided?",
    "What are the Indian Army's T-72 and T-90 tanks called?",
    "Which principle of war does the Indian Army Doctrine add to the widely accepted ones?",
    "What are the seven forms of Information Warfare in the Army Doctrine?",
    "How does the Indian Army Doctrine define a proxy war?",
  ] },
  { category: "Navy", questions: [
    "Who was the first Indian Commander-in-Chief of the Indian Navy?",
    "Why is Navy Day celebrated on 4 December?",
    "Which helicopter gives airborne early warning cover to the Indian Navy's fleet?",
    "What is Sagar Prahari Bal?",
    "Which submarine sank INS Khukri, and when?",
    "Which Navy rank is equivalent to an Army Colonel?",
  ] },
  { category: "Air Force", questions: [
    "How many aircraft are in an IAF fighter squadron, and what rank commands it?",
    "When did the IAF's first operational flight take place, and with what aircraft?",
    "What is the IAF's mission statement?",
    "Which chapter of the Bhagavad Gita is the IAF motto taken from?",
    "What is the Integrated Space Cell?",
    "Where is the headquarters of the IAF's Maintenance Command?",
  ] },
  { category: "Wars and operations", questions: [
    "When did Maharaja Hari Singh sign the Instrument of Accession?",
    "What was Operation Polo and when did it begin?",
    "What was Operation Gibraltar?",
    "Why was the Battle of Assal Uttar called the \"graveyard of Pakistani armour\"?",
    "How many Pakistani prisoners of war did India take in 1971, and what happened to them?",
    "What was Operation Cactus?",
    "What was Pakistan's code name for the Kargil infiltration, and what were its aims?",
  ] },
  { category: "RTI and careers", questions: [
    "What fee do I pay to send an RTI application to the IAF by post, and how?",
    "How many RTI applications did the IAF process in 2024?",
    "How many CPIOs has the IAF designated for the RTI Act, and where are they?",
    "What is the age limit and education needed to join the IAF through the NDA?",
    "What is the age limit for the IAF flying branch through AFCAT, and is any relaxation allowed?",
  ] },
  { category: "Facts and figures", questions: [
    "How long is India's coastline?",
    "How far does India's Exclusive Economic Zone extend, and what area does it cover?",
    "How long is India's border with China, and which sectors is it divided into?",
    "What was India's defence capital expenditure in 2016-17?",
    "How many commands do the Indian Army, Navy and Air Force each have?",
  ] },
];

const uid = () => Math.random().toString(36).slice(2, 10);

function load<T>(key: string, fallback: T): T {
  try {
    const raw = sessionStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

function save(key: string, value: unknown) {
  try {
    sessionStorage.setItem(key, JSON.stringify(value));
  } catch { /* storage unavailable: conversation just won't survive a reload */ }
}

const pages = (c: { page_start?: number | null; page_end?: number | null }) =>
  c.page_start == null || c.page_start < 1 ? "" : // TXT files have no pages
 c.page_end && c.page_end !== c.page_start ? `pp. ${c.page_start}–${c.page_end}` : `p. ${c.page_start}`;

const docType = (path: string) => (path.split(".").pop() || "").toUpperCase();

/* ---------- answer text: paragraphs, bullets, **bold**, [n] citation chips ---------- */

function inline(text: string, onCite: (n: number) => void, cited: Set<number>): ReactNode[] {
  const out: ReactNode[] = [];
  text.split(/(\[\d+\]|\*\*[^*]+\*\*)/g).forEach((part, i) => {
    const cite = part.match(/^\[(\d+)\]$/);
    if (cite && cited.has(Number(cite[1]))) {
      const n = Number(cite[1]);
      out.push(
        <button key={i} className="dc-cite" onClick={() => onCite(n)} aria-label={`Show source ${n}`}>
          {n}
        </button>,
      );
    } else if (/^\*\*[^*]+\*\*$/.test(part)) {
      out.push(<strong key={i}>{part.slice(2, -2)}</strong>);
    } else if (part) {
      out.push(<Fragment key={i}>{part}</Fragment>);
    }
  });
  return out;
}

function AnswerText({ text, citations, onCite }: { text: string; citations: Citation[]; onCite: (n: number) => void }) {
  const cited = useMemo(() => new Set(citations.map((c) => c.n)), [citations]);
  const blocks: ReactNode[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flush = () => {
    if (!list) return;
    const items = list.items.map((it, i) => <li key={i}>{inline(it, onCite, cited)}</li>);
    blocks.push(list.ordered ? <ol key={blocks.length}>{items}</ol> : <ul key={blocks.length}>{items}</ul>);
    list = null;
  };
  for (const line of text.split("\n")) {
    const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
    const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (bullet || numbered) {
      const ordered = !!numbered;
      if (!list || list.ordered !== ordered) {
        flush();
        list = { ordered, items: [] };
      }
      list.items.push((bullet || numbered)![1]);
    } else if (line.trim()) {
      flush();
      blocks.push(<p key={blocks.length}>{inline(line.replace(/^#+\s*/, ""), onCite, cited)}</p>);
    }
  }
  flush();
  return <div className="dc-answer">{blocks}</div>;
}

/* ---------- pieces ---------- */

function Thinking() {
  const [secs, setSecs] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setSecs((s) => s + 1), 1000);
    return () => clearInterval(t);
  }, []);
  return (
    <div className="dc-msg dc-assistant">
      <div className="dc-bubble dc-thinking" role="status">
        <span className="dc-dots" aria-hidden="true"><i /><i /><i /></span>
        {secs < 2 ? "Searching the documents…" : `Writing a cited answer… ${secs}s`}
      </div>
    </div>
  );
}

function SourceViewer({ api, cite, onClose }: { api: ChatApi; cite: Citation; onClose: () => void }) {
  const [linkError, setLinkError] = useState("");
  const [opening, setOpening] = useState(false);
  const isPdf = cite.source_path.toLowerCase().endsWith(".pdf");

  const openOriginal = async () => {
    setOpening(true);
    setLinkError("");
    // open synchronously so popup blockers allow it, then point it at the signed link
    const win = window.open("", "_blank");
    try {
      const url = await api.documentLink(cite.doc_id, isPdf ? cite.page_start : null);
      if (win) win.location.href = url;
      else window.location.href = url;
    } catch (e) {
      win?.close();
      setLinkError((e as Error).message);
    } finally {
      setOpening(false);
    }
  };

  return (
    <div className="dc-viewer" role="dialog" aria-label={`Source ${cite.n}`}>
      <div className="dc-viewer-head">
        <button className="dc-icon-btn" onClick={onClose} aria-label="Back to chat">
          <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M15 18l-6-6 6-6" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
        </button>
        <span className="dc-viewer-label">Source {cite.n}</span>
      </div>
      <div className="dc-viewer-body">
        <h3>{cite.title}</h3>
        <div className="dc-meta">
          <span className="dc-tag">{docType(cite.source_path)}</span>
          {pages(cite) && <span>{pages(cite)}</span>}
          {cite.section && <span className="dc-section">{cite.section}</span>}
        </div>
        <blockquote className="dc-passage">{cite.text}</blockquote>
        <div className="dc-trace">
          Retrieved at rank {cite.retrieval_rank ?? "–"} · chunk <code>{cite.chunk_id}</code>
        </div>
      </div>
      <div className="dc-viewer-foot">
        <button className="dc-btn" onClick={openOriginal} disabled={opening}>
          {opening ? "Opening…" : isPdf && cite.page_start ? `Open original at page ${cite.page_start}` : "Open original document"}
        </button>
        {linkError && <div className="dc-error-text">{linkError}</div>}
      </div>
    </div>
  );
}

function AssistantMessage({ m, onCite }: { m: Msg; onCite: (c: Citation) => void }) {
  const r = m.result;
  if (!r) {
    return (
      <div className="dc-msg dc-assistant">
        <div className={`dc-bubble ${m.error ? "dc-error" : ""}`}>{m.text}</div>
      </div>
    );
  }
  const byN = (n: number) => r.citations.find((c) => c.n === n);
  return (
    <div className="dc-msg dc-assistant">
      <div className={`dc-bubble ${r.answered ? "" : "dc-noanswer"}`}>
        <AnswerText text={r.answer} citations={r.citations} onCite={(n) => { const c = byN(n); if (c) onCite(c); }} />
        {r.citations.length > 0 && (
          <div className="dc-sources">
            <div className="dc-sources-label">Sources</div>
            {r.citations.map((c) => (
              <button key={c.chunk_id} className="dc-source" onClick={() => onCite(c)}>
                <span className="dc-source-n">{c.n}</span>
                <span className="dc-source-body">
                  <span className="dc-source-title">{c.title}</span>
                  <span className="dc-source-meta">{[docType(c.source_path), pages(c)].filter(Boolean).join(" · ")}</span>
                </span>
              </button>
            ))}
          </div>
        )}
        {r.standalone_question && r.standalone_question !== r.question && (
          <div className="dc-rewrite">Searched for: “{r.standalone_question}”</div>
        )}
      </div>
    </div>
  );
}

/* ---------- widget ---------- */

export default function ChatWidget({
  apiUrl,
  title = "Document Assistant",
  subtitle = "Answers from the documents, with sources",
  variant = "floating",
  catalog = DEFAULT_CATALOG,
  defaultOpen = false,
  mode,
  topK,
  storageKey = "doc-chat",
  theme = "light",
  listen = variant === "floating",
}: ChatWidgetProps) {
  const rootClass = `dc-root ${theme === "auto" ? "dc-auto-dark" : ""}`;
  const api = useMemo(() => new ChatApi(apiUrl), [apiUrl]);
  const [open, setOpen] = useState(variant === "inline" || defaultOpen);
  const [expanded, setExpanded] = useState(false);
  const [messages, setMessages] = useState<Msg[]>(() => load(`${storageKey}:messages`, []));
  const [sessionId, setSessionId] = useState<string | undefined>(() => load(`${storageKey}:session`, undefined));
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [source, setSource] = useState<Citation | null>(null);
  const [catalogOpen, setCatalogOpen] = useState(false);
  const logRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => save(`${storageKey}:messages`, messages), [messages, storageKey]);
  useEffect(() => save(`${storageKey}:session`, sessionId), [sessionId, storageKey]);

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, busy]);

  // focus the input when the floating panel opens; never steal focus (or scroll the page) on load
  const opened = useRef(false);
  useEffect(() => {
    if (variant === "floating" && open && !source && opened.current) inputRef.current?.focus({ preventScroll: true });
    opened.current = true;
  }, [open, source, variant]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (source) setSource(null);
      else if (variant === "floating") setOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [source, variant]);

  // host pages can open the chat (and optionally ask something):
  //   window.dispatchEvent(new CustomEvent("doc-chat:open", { detail: { question: "..." } }))
  const sendRef = useRef<(q: string) => void>(() => {});
  useEffect(() => {
    if (!listen) return;
    const onOpen = (e: Event) => {
      setOpen(true);
      setSource(null);
      setCatalogOpen(false);
      const q = (e as CustomEvent<{ question?: string }>).detail?.question;
      if (q) sendRef.current(q);
    };
    window.addEventListener("doc-chat:open", onOpen);
    return () => window.removeEventListener("doc-chat:open", onOpen);
  }, [listen]);

  const send = async (text: string) => {
    const q = text.trim();
    if (!q || busy) return;
    setInput("");
    setCatalogOpen(false);
    setMessages((ms) => [...ms, { id: uid(), role: "user", text: q }]);
    setBusy(true);
    try {
      const r = await api.chat(q, sessionId, { mode, top_k: topK });
      setSessionId(r.session_id);
      setMessages((ms) => [...ms, { id: r.request_id, role: "assistant", text: r.answer, result: r }]);
    } catch (e) {
      setMessages((ms) => [...ms, { id: uid(), role: "assistant", text: `Sorry, something went wrong: ${(e as Error).message}`, error: true }]);
    } finally {
      setBusy(false);
    }
  };

  sendRef.current = send;

  const newChat = () => {
    if (sessionId) api.reset(sessionId).catch(() => {});
    setSessionId(undefined);
    setMessages([]);
    setSource(null);
    setCatalogOpen(false);
  };

  const panel = (
    <section
      className={`dc-panel ${variant === "inline" ? "dc-inline" : "dc-floating"} ${expanded ? "dc-expanded" : ""}`}
      aria-label={title}
    >
      <header className="dc-head">
        <div className="dc-avatar" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="18" height="18"><path d="M6 3h9l4 4v14H6z M14 3v5h5 M9 12h7 M9 16h5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" /></svg>
        </div>
        <div className="dc-head-text">
          <div className="dc-title">{title}</div>
          <div className="dc-subtitle">{subtitle}</div>
        </div>
        {catalog.length > 0 && (
          <button
            className={`dc-icon-btn ${catalogOpen ? "dc-active" : ""}`}
            onClick={() => setCatalogOpen((o) => !o)}
            title={catalogOpen ? "Close question catalog" : "Browse question catalog"}
            aria-label={catalogOpen ? "Close question catalog" : "Browse question catalog"}
            aria-expanded={catalogOpen}
          >
            <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
              <path d={catalogOpen ? "M5 12h14" : "M12 5v14M5 12h14"} fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
            </svg>
          </button>
        )}
        {messages.length > 0 && (
          <button className="dc-icon-btn" onClick={newChat} title="New conversation" aria-label="New conversation">
            <svg viewBox="0 0 24 24" width="17" height="17" aria-hidden="true"><path d="M20 12a8 8 0 1 1-2.34-5.66M20 4v5h-5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
          </button>
        )}
        {variant === "floating" && (
          <>
            <button className="dc-icon-btn dc-hide-mobile" onClick={() => setExpanded((x) => !x)} aria-label={expanded ? "Shrink" : "Expand"} title={expanded ? "Shrink" : "Expand"}>
              <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
                {expanded
                  ? <path d="M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                  : <path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />}
              </svg>
            </button>
            <button className="dc-icon-btn" onClick={() => setOpen(false)} aria-label="Close chat">
              <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" /></svg>
            </button>
          </>
        )}
      </header>

      {catalogOpen && (
        <div className="dc-catalog" aria-label="Question catalog">
          <div className="dc-catalog-head">Question catalog · pick one to ask it</div>
          {catalog.map((g) => (
            <div key={g.category} className="dc-catalog-group">
              <div className="dc-catalog-cat">{g.category}</div>
              {g.questions.map((q) => (
                <button key={q} className="dc-catalog-q" onClick={() => send(q)} disabled={busy}>{q}</button>
              ))}
            </div>
          ))}
        </div>
      )}

      <div className="dc-log" ref={logRef} role="log" aria-live="polite">
        {messages.map((m) =>
          m.role === "user" ? (
            <div key={m.id} className="dc-msg dc-user"><div className="dc-bubble">{m.text}</div></div>
          ) : (
            <AssistantMessage key={m.id} m={m} onCite={setSource} />
          ),
        )}
        {busy && <Thinking />}
      </div>

      <form
        className="dc-compose"
        onSubmit={(e) => {
          e.preventDefault();
          send(input);
        }}
      >
        <textarea
          ref={inputRef}
          rows={1}
          value={input}
          maxLength={2000}
          placeholder="Ask about the documents…"
          aria-label="Your question"
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              send(input);
            }
          }}
        />
        <button className="dc-send" type="submit" disabled={busy || !input.trim()} aria-label="Send">
          <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M5 12h13M13 6l6 6-6 6" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" /></svg>
        </button>
      </form>
      <div className="dc-foot">Answers use only the indexed documents. Check the sources before relying on them.</div>

      {source && <SourceViewer api={api} cite={source} onClose={() => setSource(null)} />}
    </section>
  );

  if (variant === "inline") return <div className={rootClass}>{panel}</div>;

  return (
    <div className={rootClass}>
      {open && panel}
      <button
        className={`dc-launcher ${open ? "dc-launcher-open" : ""}`}
        onClick={() => setOpen((o) => !o)}
        aria-label={open ? "Close chat" : "Ask the documents"}
        aria-expanded={open}
      >
        {open ? (
          <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><path d="M6 9l6 6 6-6" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" /></svg>
        ) : (
          <>
            <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><path d="M4 5h16v11H9l-5 4z" fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" /></svg>
            <span>Ask the documents</span>
          </>
        )}
      </button>
    </div>
  );
}
