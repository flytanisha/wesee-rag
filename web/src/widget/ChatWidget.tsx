import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ChatApi, type ChatResponse, type Citation, type DocumentInfo, type Mode } from "./api";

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

interface DocRef {
  doc_id: string;
  title: string;
}

interface Msg {
  id: string;
  role: "user" | "assistant";
  text: string;
  /** documents the question was scoped to with @ */
  docs?: DocRef[];
  result?: ChatResponse;
  error?: boolean;
}

/** A catalog entry that needs a document: picking it fills the prompt and asks the visitor to @ a document. */
export interface CatalogItem {
  label: string;
  prompt: string;
  pickDocument?: boolean;
}

export interface CatalogGroup {
  category: string;
  questions: (string | CatalogItem)[];
}

/** A short starter set; the "Summaries" entries work with whichever documents are indexed. */
export const DEFAULT_CATALOG: CatalogGroup[] = [
  { category: "Summaries", questions: [
    { label: "Summarise a document", prompt: "Summarise this document.", pickDocument: true },
    { label: "Key points of a document", prompt: "What are the key points of this document?", pickDocument: true },
    { label: "What a document covers and who it is for", prompt: "What does this document cover, and who is it useful for?", pickDocument: true },
  ] },
  { category: "Navy", questions: [
    "What is Sagar Prahari Bal?",
    "Which helicopter gives airborne early warning cover to the Indian Navy's fleet?",
    "Which Navy rank is equivalent to an Army Colonel?",
  ] },
  { category: "Maritime facts", questions: [
    "How long is India's coastline?",
    "How far does India's Exclusive Economic Zone extend, and what area does it cover?",
    "What was Operation Cactus?",
  ] },
];

const MAX_DOCS = 5;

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

/* ---------- sources: one entry per document, each with the passages cited from it ---------- */

interface SourceGroup {
  num: number;            // number shown in the answer and on the card
  doc_id: string;
  title: string;
  source_path: string;
  cites: Citation[];      // passages cited from this document, in page order
}

const pageOf = (c: Citation) => (c.page_start != null && c.page_start > 0 ? c.page_start : Number.MAX_SAFE_INTEGER);

/** Groups passage citations by document, numbered in order of first mention. */
function groupSources(citations: Citation[]): { groups: SourceGroup[]; byCite: Map<number, SourceGroup> } {
  const groups: SourceGroup[] = [];
  const byDoc = new Map<string, SourceGroup>();
  const byCite = new Map<number, SourceGroup>();
  for (const c of [...citations].sort((a, b) => a.n - b.n)) {
    let g = byDoc.get(c.doc_id);
    if (!g) {
      g = { num: groups.length + 1, doc_id: c.doc_id, title: c.title, source_path: c.source_path, cites: [] };
      groups.push(g);
      byDoc.set(c.doc_id, g);
    }
    g.cites.push(c);
    byCite.set(c.n, g);
  }
  for (const g of groups) g.cites.sort((a, b) => pageOf(a) - pageOf(b) || a.n - b.n);
  return { groups, byCite };
}

/** "p. 21", "pp. 21–22", "pp. 4, 9, 12" across a document's cited passages. */
function groupPages(g: SourceGroup): string {
  const ps = [...new Set(g.cites.flatMap((c) => {
    if (c.page_start == null || c.page_start < 1) return [];
    const end = c.page_end && c.page_end > c.page_start ? c.page_end : c.page_start;
    return Array.from({ length: Math.min(end - c.page_start + 1, 50) }, (_, i) => c.page_start! + i);
  }))].sort((a, b) => a - b);
  if (!ps.length) return "";
  if (ps.length === 1) return `p. ${ps[0]}`;
  const contiguous = ps.every((p, i) => i === 0 || p === ps[i - 1] + 1);
  return contiguous ? `pp. ${ps[0]}–${ps[ps.length - 1]}` : `pp. ${ps.join(", ")}`;
}

/* ---------- answer text: paragraphs, bullets, **bold**, [n] citation chips ---------- */

type CiteHandler = (c: Citation, g: SourceGroup) => void;

function inline(text: string, onCite: CiteHandler, byN: Map<number, Citation>, byCite: Map<number, SourceGroup>): ReactNode[] {
  const out: ReactNode[] = [];
  let lastGroup: number | null = null; // collapse "[1][2]" when both passages are from the same document
  text.split(/(\[\d+\]|\*\*[^*]+\*\*)/g).forEach((part, i) => {
    const cite = part.match(/^\[(\d+)\]$/);
    const c = cite ? byN.get(Number(cite[1])) : undefined;
    const g = c ? byCite.get(c.n) : undefined;
    if (c && g) {
      if (lastGroup === g.num) return;
      lastGroup = g.num;
      out.push(
        <button key={i} className="dc-cite" onClick={() => onCite(c, g)} aria-label={`Show source ${g.num}: ${g.title}`}>
          {g.num}
        </button>,
      );
      return;
    }
    if (cite) return; // a citation number that does not resolve: drop it
    if (part) lastGroup = null;
    if (/^\*\*[^*]+\*\*$/.test(part)) {
      out.push(<strong key={i}>{part.slice(2, -2)}</strong>);
    } else if (part) {
      out.push(<Fragment key={i}>{part}</Fragment>);
    }
  });
  return out;
}

function AnswerText({ text, citations, byCite, onCite }: {
  text: string; citations: Citation[]; byCite: Map<number, SourceGroup>; onCite: CiteHandler;
}) {
  const byN = useMemo(() => new Map(citations.map((c) => [c.n, c])), [citations]);
  const blocks: ReactNode[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flush = () => {
    if (!list) return;
    const items = list.items.map((it, i) => <li key={i}>{inline(it, onCite, byN, byCite)}</li>);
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
      blocks.push(<p key={blocks.length}>{inline(line.replace(/^#+\s*/, ""), onCite, byN, byCite)}</p>);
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

interface OpenSource {
  cite: Citation;
  group: SourceGroup;
}

function SourceViewer({ api, source, onPick, onClose }: {
  api: ChatApi; source: OpenSource; onPick: (c: Citation) => void; onClose: () => void;
}) {
  const { cite, group } = source;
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
    <div className="dc-viewer" role="dialog" aria-label={`Source ${group.num}`}>
      <div className="dc-viewer-head">
        <button className="dc-icon-btn" onClick={onClose} aria-label="Back to chat">
          <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M15 18l-6-6 6-6" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
        </button>
        <span className="dc-viewer-label">Source {group.num}</span>
      </div>
      <div className="dc-viewer-body">
        <h3>{cite.title}</h3>
        <div className="dc-meta">
          <span className="dc-tag">{docType(cite.source_path)}</span>
          {pages(cite) && <span>{pages(cite)}</span>}
          {cite.section && <span className="dc-section">{cite.section}</span>}
        </div>
        {group.cites.length > 1 && (
          <div className="dc-passages" role="tablist" aria-label="Cited passages from this document">
            <span className="dc-passages-label">{group.cites.length} cited passages:</span>
            {group.cites.map((c, i) => (
              <button
                key={c.chunk_id}
                role="tab"
                aria-selected={c.chunk_id === cite.chunk_id}
                className={`dc-passage-tab ${c.chunk_id === cite.chunk_id ? "dc-active" : ""}`}
                onClick={() => onPick(c)}
              >
                {pages(c) || `Passage ${i + 1}`}
              </button>
            ))}
          </div>
        )}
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

function AssistantMessage({ m, onCite }: { m: Msg; onCite: CiteHandler }) {
  const r = m.result;
  const { groups, byCite } = useMemo(() => groupSources(r?.citations ?? []), [r]);
  if (!r) {
    return (
      <div className="dc-msg dc-assistant">
        <div className={`dc-bubble ${m.error ? "dc-error" : ""}`}>{m.text}</div>
      </div>
    );
  }
  return (
    <div className="dc-msg dc-assistant">
      <div className={`dc-bubble ${r.answered ? "" : "dc-noanswer"}`}>
        <AnswerText text={r.answer} citations={r.citations} byCite={byCite} onCite={onCite} />
        {groups.length > 0 && (
          <div className="dc-sources">
            <div className="dc-sources-label">Sources</div>
            {groups.map((g) => (
              <button key={g.doc_id} className="dc-source" onClick={() => onCite(g.cites[0], g)}>
                <span className="dc-source-n">{g.num}</span>
                <span className="dc-source-body">
                  <span className="dc-source-title">{g.title}</span>
                  <span className="dc-source-meta">
                    {[docType(g.source_path), groupPages(g), g.cites.length > 1 ? `${g.cites.length} passages` : ""]
                      .filter(Boolean).join(" · ")}
                  </span>
                </span>
              </button>
            ))}
          </div>
        )}
        {r.retrieval.mode === "summary" ? (
          <div className="dc-rewrite">Summarised from {r.retrieval.chunks.length} passages spread across the document</div>
        ) : r.standalone_question && r.standalone_question !== r.question && (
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
  const [source, setSource] = useState<OpenSource | null>(null);
  const [catalogOpen, setCatalogOpen] = useState(false);
  // @ mentions: documents the next questions are scoped to (stay until removed)
  const [tagged, setTagged] = useState<DocRef[]>(() => load(`${storageKey}:docs`, []));
  const [docs, setDocs] = useState<DocumentInfo[] | null>(null);
  const [docsError, setDocsError] = useState("");
  // open picker: query typed after "@", and where that "@" sits in the input (-1: opened from the catalog)
  const [mention, setMention] = useState<{ query: string; start: number } | null>(null);
  const [mentionIdx, setMentionIdx] = useState(0);
  const mentionOpen = useRef(false);
  mentionOpen.current = mention !== null;
  const logRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => save(`${storageKey}:messages`, messages), [messages, storageKey]);
  useEffect(() => save(`${storageKey}:session`, sessionId), [sessionId, storageKey]);
  useEffect(() => save(`${storageKey}:docs`, tagged), [tagged, storageKey]);

  // refresh the document list each time the picker opens (uploads may have finished since)
  const pickerOpen = mention !== null;
  useEffect(() => {
    if (!pickerOpen) return;
    let live = true;
    api.documents()
      .then((d) => { if (live) { setDocs(d); setDocsError(""); } })
      .catch((e) => { if (live) setDocsError((e as Error).message); });
    return () => { live = false; };
  }, [pickerOpen, api]);

  const matches = useMemo(() => {
    if (!mention || !docs) return [];
    const words = mention.query.toLowerCase().split(/\s+/).filter(Boolean);
    const taken = new Set(tagged.map((t) => t.doc_id));
    return docs
      .filter((d) => !taken.has(d.doc_id))
      .filter((d) => words.every((w) => d.title.toLowerCase().includes(w) || d.doc_id.includes(w)))
      .slice(0, 8);
  }, [mention, docs, tagged]);

  // find an "@query" right before the caret
  const updateMention = (value: string, caret: number) => {
    const m = value.slice(0, caret).match(/(?:^|\s)@([^@\n]{0,60})$/);
    if (!m) { setMention(null); return; }
    const query = m[1];
    // a space after the query with nothing matching means the visitor moved on: close the picker
    if (/\s$/.test(query) && docs && !docs.some((d) => d.title.toLowerCase().includes(query.trim().toLowerCase()))) {
      setMention(null);
      return;
    }
    setMention({ query, start: caret - query.length - 1 });
    setMentionIdx(0);
  };

  const pickDoc = (d: DocRef) => {
    if (mention && mention.start >= 0) {
      const end = mention.start + 1 + mention.query.length;
      setInput((v) => (v.slice(0, mention.start) + v.slice(end)).replace(/^\s+/, ""));
    }
    setTagged((t) => (t.some((x) => x.doc_id === d.doc_id) || t.length >= MAX_DOCS ? t : [...t, { doc_id: d.doc_id, title: d.title }]));
    setMention(null);
    inputRef.current?.focus({ preventScroll: true });
  };

  const untag = (id: string) => setTagged((t) => t.filter((x) => x.doc_id !== id));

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
      if (mentionOpen.current) setMention(null);
      else if (source) setSource(null);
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

  const send = async (text: string, scope: DocRef[] = tagged) => {
    // "@Doc" with no question: summarise it
    const q = text.trim() || (scope.length ? `Summarise ${scope.length > 1 ? "these documents" : "this document"}.` : "");
    if (!q || busy) return;
    setInput("");
    setMention(null);
    setCatalogOpen(false);
    setMessages((ms) => [...ms, { id: uid(), role: "user", text: q, docs: scope.length ? scope : undefined }]);
    setBusy(true);
    try {
      const r = await api.chat(q, sessionId, { mode, top_k: topK, doc_ids: scope.length ? scope.map((d) => d.doc_id) : undefined });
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
    setTagged([]);
    setMention(null);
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
              {g.questions.map((q) => {
                const item: CatalogItem = typeof q === "string" ? { label: q, prompt: q } : q;
                return (
                  <button
                    key={item.label}
                    className="dc-catalog-q"
                    disabled={busy}
                    onClick={() => {
                      if (!item.pickDocument) return send(item.prompt, []);
                      if (tagged.length) return send(item.prompt);
                      setInput(item.prompt);
                      setCatalogOpen(false);
                      setMention({ query: "", start: -1 });
                      setMentionIdx(0);
                      inputRef.current?.focus({ preventScroll: true });
                    }}
                  >
                    {item.label}
                    {item.pickDocument && <span className="dc-catalog-at">{tagged.length ? "@ selected" : "@ pick a document"}</span>}
                  </button>
                );
              })}
            </div>
          ))}
        </div>
      )}

      <div className="dc-log" ref={logRef} role="log" aria-live="polite">
        {messages.map((m) =>
          m.role === "user" ? (
            <div key={m.id} className="dc-msg dc-user">
              <div className="dc-bubble">
                {m.docs && m.docs.length > 0 && (
                  <div className="dc-msg-docs">
                    {m.docs.map((d) => <span key={d.doc_id} className="dc-msg-doc">@{d.title}</span>)}
                  </div>
                )}
                {m.text}
              </div>
            </div>
          ) : (
            <AssistantMessage key={m.id} m={m} onCite={(cite, group) => setSource({ cite, group })} />
          ),
        )}
        {busy && <Thinking />}
      </div>

      <div className="dc-compose-wrap">
        {mention && (
          <div className="dc-mention" role="listbox" aria-label="Documents">
            <div className="dc-mention-head">
              {mention.start < 0 ? "Pick a document for this question" : "Ask about a specific document"}
            </div>
            {docsError ? (
              <div className="dc-mention-empty">Could not load documents: {docsError}</div>
            ) : docs === null ? (
              <div className="dc-mention-empty">Loading documents…</div>
            ) : tagged.length >= MAX_DOCS ? (
              <div className="dc-mention-empty">Up to {MAX_DOCS} documents per question.</div>
            ) : matches.length === 0 ? (
              <div className="dc-mention-empty">{docs.length ? "No document matches." : "No documents are indexed yet."}</div>
            ) : (
              matches.map((d, i) => (
                <button
                  key={d.doc_id}
                  type="button"
                  role="option"
                  aria-selected={i === mentionIdx}
                  className={`dc-mention-item ${i === mentionIdx ? "dc-active" : ""}`}
                  onMouseEnter={() => setMentionIdx(i)}
                  onMouseDown={(e) => e.preventDefault() /* keep focus in the input */}
                  onClick={() => pickDoc(d)}
                >
                  <span className="dc-tag">{d.doc_type.toUpperCase()}</span>
                  <span className="dc-mention-title">{d.title}</span>
                </button>
              ))
            )}
          </div>
        )}

        {tagged.length > 0 && (
          <div className="dc-chips" aria-label="Questions are limited to these documents">
            <span className="dc-chips-label">Asking about</span>
            {tagged.map((d) => (
              <span key={d.doc_id} className="dc-chip" title={d.title}>
                <span className="dc-chip-text">@{d.title}</span>
                <button type="button" onClick={() => untag(d.doc_id)} aria-label={`Stop asking about ${d.title}`}>
                  <svg viewBox="0 0 24 24" width="12" height="12" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" /></svg>
                </button>
              </span>
            ))}
          </div>
        )}

        <form
          className="dc-compose"
          onSubmit={(e) => {
            e.preventDefault();
            send(input);
          }}
        >
          <button
            type="button"
            className="dc-at-btn"
            onClick={() => {
              setMention(mention ? null : { query: "", start: -1 });
              setMentionIdx(0);
              inputRef.current?.focus({ preventScroll: true });
            }}
            title="Ask about a specific document (@)"
            aria-label="Pick a document to ask about"
            aria-expanded={!!mention}
          >
            @
          </button>
          <textarea
            ref={inputRef}
            rows={1}
            value={input}
            maxLength={2000}
            placeholder={tagged.length ? "Ask about the selected document, or press Enter for a summary…" : "Ask about the documents… type @ for one document"}
            aria-label="Your question"
            onChange={(e) => {
              setInput(e.target.value);
              updateMention(e.target.value, e.target.selectionStart ?? e.target.value.length);
            }}
            onKeyDown={(e) => {
              if (mention && matches.length > 0) {
                if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                  e.preventDefault();
                  const n = matches.length;
                  setMentionIdx((i) => (i + (e.key === "ArrowDown" ? 1 : n - 1)) % n);
                  return;
                }
                if (e.key === "Enter" || e.key === "Tab") {
                  e.preventDefault();
                  pickDoc(matches[Math.min(mentionIdx, matches.length - 1)]);
                  return;
                }
              }
              if (e.key === "Backspace" && !input && tagged.length) {
                untag(tagged[tagged.length - 1].doc_id);
                return;
              }
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send(input);
              }
            }}
          />
          <button className="dc-send" type="submit" disabled={busy || (!input.trim() && !tagged.length)} aria-label="Send">
            <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M5 12h13M13 6l6 6-6 6" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" /></svg>
          </button>
        </form>
      </div>
      <div className="dc-foot">Answers use only the indexed documents. Check the sources before relying on them.</div>

      {source && (
        <SourceViewer api={api} source={source} onPick={(cite) => setSource({ cite, group: source.group })} onClose={() => setSource(null)} />
      )}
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
