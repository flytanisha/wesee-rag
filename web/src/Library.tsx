import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { ApiError, ChatApi, type DocPreview, type DocumentInfo, type UploadJob, type UploadStatus } from "./widget/api";

const TYPE_LABEL: Record<string, string> = { pdf: "PDF", docx: "Word", txt: "Text" };
const TOKEN_KEY = "gr-admin-token";

const extOf = (name: string) => (name.match(/\.[^.]+$/)?.[0] ?? "").toLowerCase();
const typeOf = (name: string) => extOf(name).slice(1);
const docIdOf = (name: string) => name.replace(/\.[^.]+$/, "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
const fmtSize = (n: number) => (n > 1024 * 1024 ? `${(n / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);

function loadToken() {
  try { return sessionStorage.getItem(TOKEN_KEY) ?? ""; } catch { return ""; }
}
function saveToken(t: string) {
  try { if (t) sessionStorage.setItem(TOKEN_KEY, t); else sessionStorage.removeItem(TOKEN_KEY); } catch { /* ignore */ }
}

function CloseIcon() {
  return <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" /></svg>;
}

function useEscape(onClose: () => void) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
}

function DocumentViewer({ api, doc, onClose }: { api: ChatApi; doc: DocumentInfo; onClose: () => void }) {
  const [preview, setPreview] = useState<DocPreview | null>(null);
  const [error, setError] = useState("");
  const isPdf = doc.doc_type === "pdf";

  useEffect(() => {
    if (isPdf) return; // the browser's own PDF viewer shows the file directly
    api.preview(doc.doc_id).then(setPreview).catch((e: Error) => setError(e.message));
  }, [api, doc.doc_id, isPdf]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="viewer-backdrop" onClick={onClose}>
      <div className="viewer" role="dialog" aria-modal="true" aria-label={doc.title} onClick={(e) => e.stopPropagation()}>
        <header className="viewer-head">
          <span className={`doc-type t-${doc.doc_type}`}>{TYPE_LABEL[doc.doc_type] ?? doc.doc_type.toUpperCase()}</span>
          <h2>{doc.title}</h2>
          {doc.doc_type !== "docx" && ( // browsers download .docx instead of showing it
            <a className="viewer-action" href={api.fileUrl(doc.doc_id)} target="_blank" rel="noreferrer">Open in new tab</a>
          )}
          <a className="viewer-action" href={api.fileUrl(doc.doc_id, true)}>Download</a>
          <button className="viewer-close" onClick={onClose} aria-label="Close document">
            <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" /></svg>
          </button>
        </header>
        <div className="viewer-body">
          {isPdf ? (
            <iframe className="viewer-pdf" src={api.fileUrl(doc.doc_id)} title={doc.title} />
          ) : error ? (
            <div className="notice">Could not load the document: {error}</div>
          ) : !preview ? (
            <p className="muted viewer-pad">Loading…</p>
          ) : preview.kind === "text" ? (
            <pre className="viewer-text">{preview.text}</pre>
          ) : preview.kind === "docx" ? (
            <article className="viewer-doc">
              {preview.blocks.map((b, i) =>
                b.type === "heading" ? (
                  b.level <= 1 ? <h2 key={i}>{b.text}</h2> : b.level === 2 ? <h3 key={i}>{b.text}</h3> : <h4 key={i}>{b.text}</h4>
                ) : b.type === "list_item" ? (
                  <p key={i} className="li">• {b.text}</p>
                ) : b.type === "table" ? (
                  <div key={i} className="table-wrap">
                    <table>
                      <tbody>
                        {b.rows.map((r, j) => (
                          <tr key={j}>{r.map((c, k) => (j === 0 ? <th key={k}>{c}</th> : <td key={k}>{c}</td>))}</tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p key={i}>{b.text}</p>
                ),
              )}
            </article>
          ) : null}
        </div>
      </div>
    </div>
  );
}


/* ---------------------------------------------------------------- upload dialog */

type ItemState = "ready" | "uploading" | "done" | "conflict" | "skipped" | "error";
interface Item { id: string; file: File; state: ItemState; progress: number; error?: string; existing?: string }

function UploadDialog({
  api, config, initialFiles, onClose, onUploaded,
}: {
  api: ChatApi;
  config: UploadStatus | null;
  initialFiles: File[];
  onClose: () => void;
  onUploaded: (job: UploadJob) => void;
}) {
  const maxMb = config?.max_mb ?? 50;
  const types = config?.types ?? [".docx", ".pdf", ".txt"];
  const validate = useCallback((f: File): string | undefined => {
    if (!types.includes(extOf(f.name))) return `Unsupported type. Use ${types.map((t) => t.slice(1).toUpperCase()).join(", ")}.`;
    if (f.size === 0) return "The file is empty.";
    if (f.size > maxMb * 1024 * 1024) return `Larger than ${maxMb} MB.`;
    if (!docIdOf(f.name)) return "The file name needs at least one letter or digit.";
  }, [types, maxMb]);
  const toItems = useCallback((files: File[]): Item[] => files.map((file) => {
    const error = validate(file);
    return { id: Math.random().toString(36).slice(2), file, state: error ? "error" : "ready", progress: 0, error };
  }), [validate]);

  const [items, setItems] = useState<Item[]>(() => toItems(initialFiles));
  const [title, setTitle] = useState("");
  const [token, setToken] = useState(loadToken);
  const [tokenError, setTokenError] = useState("");
  const [running, setRunning] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);
  useEscape(useCallback(() => { if (!running) onClose(); }, [running, onClose]));

  const patch = (id: string, p: Partial<Item>) => setItems((xs) => xs.map((x) => (x.id === id ? { ...x, ...p } : x)));
  const addFiles = (files: File[]) => setItems((xs) => [...xs, ...toItems(files)]);
  const single = items.length === 1;

  const uploadOne = async (it: Item, replace: boolean) => {
    patch(it.id, { state: "uploading", progress: 0, error: undefined });
    try {
      const job = await api.uploadDocument(it.file, {
        title: single ? title.trim() : undefined, replace, token: token || undefined,
        onProgress: (f) => patch(it.id, { progress: f }),
      });
      patch(it.id, { state: "done", progress: 1 });
      saveToken(token);
      onUploaded(job);
      return true;
    } catch (e) {
      const err = e as ApiError;
      if (err.status === 409 && err.detail?.code === "exists") {
        patch(it.id, { state: "conflict", existing: String(err.detail.existing_file ?? it.file.name) });
      } else if (err.status === 401) {
        patch(it.id, { state: "ready" });
        saveToken("");
        setTokenError(token ? "Incorrect admin password." : "This server needs the admin password to upload.");
        return false;
      } else {
        patch(it.id, { state: "error", error: err.message });
      }
      return true;
    }
  };

  const uploadAll = async () => {
    setRunning(true);
    setTokenError("");
    for (const it of items.filter((x) => x.state === "ready")) {
      if (!(await uploadOne(it, false))) break; // stop on auth failure
    }
    setRunning(false);
  };

  // close by itself once everything went through
  useEffect(() => {
    if (items.length && !running && items.every((x) => x.state === "done" || x.state === "skipped")) {
      const t = setTimeout(onClose, 700);
      return () => clearTimeout(t);
    }
  }, [items, running, onClose]);

  const pending = items.filter((x) => x.state === "ready").length;
  const needsToken = config?.requires_token || !!tokenError;

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    addFiles(Array.from(e.dataTransfer.files));
  };

  return (
    <div className="viewer-backdrop" onClick={() => !running && onClose()}>
      <div className="dialog" role="dialog" aria-modal="true" aria-label="Upload documents" onClick={(e) => e.stopPropagation()}>
        <header className="dialog-head">
          <h2>Upload documents</h2>
          <button className="viewer-close" onClick={onClose} disabled={running} aria-label="Close"><CloseIcon /></button>
        </header>

        <div className="dialog-body">
          <div
            className={`dropzone ${dragOver ? "over" : ""}`}
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={onDrop}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current?.click()}
          >
            <svg viewBox="0 0 24 24" width="26" height="26" aria-hidden="true"><path d="M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg>
            <strong>Drop files here or click to choose</strong>
            <span className="muted">PDF, Word (.docx) or text · up to {maxMb} MB each</span>
            <input
              ref={inputRef}
              type="file"
              multiple
              accept={types.join(",")}
              hidden
              onChange={(e) => { addFiles(Array.from(e.target.files ?? [])); e.target.value = ""; }}
            />
          </div>

          {items.length > 0 && (
            <ul className="upload-list">
              {items.map((it) => (
                <li key={it.id} className={`upload-item s-${it.state}`}>
                  <span className={`doc-type t-${typeOf(it.file.name)}`}>{TYPE_LABEL[typeOf(it.file.name)] ?? (typeOf(it.file.name).toUpperCase() || "?")}</span>
                  <div className="upload-main">
                    <div className="upload-name">{it.file.name} <span className="muted">· {fmtSize(it.file.size)}</span></div>
                    {it.state === "uploading" && <div className="bar"><i style={{ width: `${Math.round(it.progress * 100)}%` }} /></div>}
                    {it.state === "done" && <div className="ok-text">Uploaded. Indexing in the background…</div>}
                    {it.state === "skipped" && <div className="muted small">Skipped</div>}
                    {it.state === "error" && <div className="error-text">{it.error}</div>}
                    {it.state === "conflict" && (
                      <div className="conflict">
                        <span>“{it.existing}” is already in the library. Replace it with this file?</span>
                        <span className="conflict-actions">
                          <button className="btn-sm danger" disabled={running} onClick={async () => { setRunning(true); await uploadOne(it, true); setRunning(false); }}>Replace</button>
                          <button className="btn-sm" disabled={running} onClick={() => patch(it.id, { state: "skipped" })}>Skip</button>
                        </span>
                      </div>
                    )}
                  </div>
                  {(it.state === "ready" || it.state === "error") && !running && (
                    <button className="icon-sm" onClick={() => setItems((xs) => xs.filter((x) => x.id !== it.id))} aria-label={`Remove ${it.file.name}`}><CloseIcon /></button>
                  )}
                </li>
              ))}
            </ul>
          )}

          {single && items[0].state === "ready" && (
            <label className="field">
              <span>Display title <span className="muted">(optional, shown in the library and in citations)</span></span>
              <input value={title} maxLength={300} onChange={(e) => setTitle(e.target.value)} placeholder={items[0].file.name.replace(/\.[^.]+$/, "")} />
            </label>
          )}

          {needsToken && pending > 0 && (
            <label className="field">
              <span>Admin password</span>
              <input type="password" value={token} autoComplete="current-password" onChange={(e) => { setToken(e.target.value); setTokenError(""); }} />
              {tokenError && <span className="error-text">{tokenError}</span>}
            </label>
          )}

          <p className="muted small">
            Files are saved to the document bucket, then read, split into passages and indexed. Scanned PDFs without a
            text layer can't be read (OCR is off).
          </p>
        </div>

        <footer className="dialog-foot">
          <button className="btn-sm" onClick={onClose} disabled={running}>{items.some((x) => x.state === "done") ? "Close" : "Cancel"}</button>
          <button className="btn-sm primary" onClick={uploadAll} disabled={running || pending === 0 || (needsToken && !token)}>
            {running ? "Uploading…" : pending > 1 ? `Upload ${pending} files` : "Upload"}
          </button>
        </footer>
      </div>
    </div>
  );
}

/* ---------------------------------------------------------------- delete dialog */

function DeleteDialog({
  api, docId, title, requiresToken, onClose, onDeleted,
}: {
  api: ChatApi; docId: string; title: string; requiresToken: boolean; onClose: () => void; onDeleted: () => void;
}) {
  const [token, setToken] = useState(loadToken);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [askToken, setAskToken] = useState(requiresToken);
  useEscape(useCallback(() => { if (!busy) onClose(); }, [busy, onClose]));

  const confirm = async () => {
    setBusy(true);
    setError("");
    try {
      await api.deleteDocument(docId, token || undefined);
      saveToken(token);
      onDeleted();
    } catch (e) {
      const err = e as ApiError;
      if (err.status === 401) { setAskToken(true); saveToken(""); }
      setError(err.message);
      setBusy(false);
    }
  };

  return (
    <div className="viewer-backdrop" onClick={() => !busy && onClose()}>
      <div className="dialog dialog-sm" role="alertdialog" aria-modal="true" aria-label="Delete document" onClick={(e) => e.stopPropagation()}>
        <header className="dialog-head">
          <h2>Delete document?</h2>
          <button className="viewer-close" onClick={onClose} disabled={busy} aria-label="Close"><CloseIcon /></button>
        </header>
        <div className="dialog-body">
          <p><strong>{title}</strong></p>
          <p className="muted">
            This removes the file from the document bucket and from the chatbot's index. The chatbot will no longer
            answer from it. This can't be undone.
          </p>
          {askToken && (
            <label className="field">
              <span>Admin password</span>
              <input type="password" value={token} autoComplete="current-password" onChange={(e) => setToken(e.target.value)} />
            </label>
          )}
          {error && <p className="error-text">{error}</p>}
        </div>
        <footer className="dialog-foot">
          <button className="btn-sm" onClick={onClose} disabled={busy}>Cancel</button>
          <button className="btn-sm danger-solid" onClick={confirm} disabled={busy || (askToken && !token)}>
            {busy ? "Deleting…" : "Delete"}
          </button>
        </footer>
      </div>
    </div>
  );
}

/* ---------------------------------------------------------------- library */

const ACTIVE = new Set(["queued", "processing"]);

export default function DocumentLibrary({ apiUrl, onAsk }: { apiUrl: string; onAsk: (q: string) => void }) {
  const api = useMemo(() => new ChatApi(apiUrl), [apiUrl]);
  const [docs, setDocs] = useState<DocumentInfo[] | null>(null);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  const [viewing, setViewing] = useState<DocumentInfo | null>(null);
  const [status, setStatus] = useState<UploadStatus | null>(null);
  const [uploadFiles, setUploadFiles] = useState<File[] | null>(null);
  const [deleting, setDeleting] = useState<{ doc_id: string; title: string } | null>(null);
  const [pageDrag, setPageDrag] = useState(false);
  const [notice, setNotice] = useState("");
  const [refreshing, setRefreshing] = useState(false);

  const loadDocs = useCallback(() => api.documents().then((d) => { setDocs(d); setError(""); }).catch((e: Error) => setError(e.message)), [api]);
  const loadStatus = useCallback(() => api.uploads().then(setStatus).catch(() => {}), [api]);

  useEffect(() => { loadDocs(); loadStatus(); }, [loadDocs, loadStatus]);

  // poll while something is being indexed; refresh the list when a job finishes
  const activeIds = (status?.jobs ?? []).filter((j) => ACTIVE.has(j.status)).map((j) => j.doc_id).join(",");
  useEffect(() => {
    if (!activeIds) return;
    const t = setInterval(async () => {
      const s = await api.uploads().catch(() => null);
      if (!s) return;
      setStatus(s);
      const stillActive = s.jobs.filter((j) => ACTIVE.has(j.status)).map((j) => j.doc_id).join(",");
      if (stillActive !== activeIds) loadDocs();
    }, 2000);
    return () => clearInterval(t);
  }, [activeIds, api, loadDocs]);

  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(""), 4000);
    return () => clearTimeout(t);
  }, [notice]);

  const jobs = new Map((status?.jobs ?? []).map((j) => [j.doc_id, j]));
  const indexedIds = new Set((docs ?? []).map((d) => d.doc_id));
  const q = filter.toLowerCase();
  // uploads not (yet) in the index: queued, processing, or failed
  const pendingCards = (status?.jobs ?? [])
    .filter((j) => !indexedIds.has(j.doc_id) && j.status !== "ready")
    .filter((j) => (j.title || j.filename).toLowerCase().includes(q));
  const shown = (docs ?? []).filter((d) => d.title.toLowerCase().includes(q)).sort((a, b) => a.title.localeCompare(b.title));

  // pick up files added, changed or removed directly in the bucket (e.g. through the COS console), then reload
  const refresh = async () => {
    setRefreshing(true);
    try {
      const r = await api.syncDocuments();
      await Promise.all([loadDocs(), loadStatus()]);
      const parts = [
        r.added.length && `${r.added.length} new`,
        r.updated.length && `${r.updated.length} changed`,
      ].filter(Boolean);
      const msgs = [];
      if (parts.length) msgs.push(`Indexing ${parts.join(" and ")} file${r.added.length + r.updated.length > 1 ? "s" : ""} from the bucket…`);
      if (r.removed.length) msgs.push(`Removed ${r.removed.length} document${r.removed.length > 1 ? "s" : ""} no longer in the bucket.`);
      setNotice(msgs.length ? msgs.join(" ") : "The library is up to date.");
    } catch (e) {
      await loadDocs();
      setNotice(`Could not check the bucket: ${(e as Error).message}`);
    } finally {
      setRefreshing(false);
    }
  };

  const onUploaded = (job: UploadJob) => setStatus((s) => s && {
    ...s, jobs: [job, ...s.jobs.filter((j) => j.doc_id !== job.doc_id)],
  });

  const onPageDrop = (e: DragEvent) => {
    e.preventDefault();
    setPageDrag(false);
    const files = Array.from(e.dataTransfer.files);
    if (files.length) setUploadFiles(files);
  };

  return (
    <section
      className="library"
      onDragOver={(e) => { if (e.dataTransfer.types.includes("Files") && !uploadFiles) { e.preventDefault(); setPageDrag(true); } }}
      onDragLeave={(e) => { if (e.currentTarget === e.target) setPageDrag(false); }}
      onDrop={onPageDrop}
    >
      <div className="section-head">
        <div>
          <h2>Document library</h2>
          <p className="muted">{docs ? `${docs.length} documents indexed.` : error ? "" : "Loading…"}</p>
        </div>
        <div className="head-actions">
          {docs && docs.length > 0 && (
            <input className="filter" type="search" placeholder="Filter by title" aria-label="Filter documents by title"
              value={filter} onChange={(e) => setFilter(e.target.value)} />
          )}
          <button className="refresh-btn" onClick={refresh} disabled={refreshing}
            title="Check the bucket for new, changed or removed files" aria-label="Refresh from the bucket">
            <svg className={refreshing ? "spinning" : ""} viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M20 11a8 8 0 0 0-14.3-4.9L4 8M4 4v4h4M4 13a8 8 0 0 0 14.3 4.9L20 16m0 4v-4h-4" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
            {refreshing ? "Checking…" : "Refresh"}
          </button>
          <button className="upload-btn" onClick={() => setUploadFiles([])}>
            <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
            Upload
          </button>
        </div>
      </div>

      {error && (
        <div className="notice">
          Could not load the document list: {error}. Start the API with <code>make api</code> and check that{" "}
          <code>CORS_ORIGINS</code> includes <code>{window.location.origin}</code>.
        </div>
      )}
      {notice && <div className="toast" role="status">{notice}</div>}

      <div className="doc-grid">
        {pendingCards.map((j) => (
          <article key={`job-${j.doc_id}`} className={`doc-card pending ${j.status === "failed" ? "failed" : ""}`}>
            <span className={`doc-type t-${typeOf(j.filename)}`}>{TYPE_LABEL[typeOf(j.filename)] ?? "FILE"}</span>
            <h3>{j.title || j.filename}</h3>
            {j.status === "failed" ? (
              <>
                <p className="error-text">Could not index: {j.error}</p>
                <div className="card-actions">
                  <button className="view-btn" onClick={() => setDeleting({ doc_id: j.doc_id, title: j.title || j.filename })}>Remove file</button>
                </div>
              </>
            ) : (
              <div className="processing"><span className="spinner" aria-hidden="true" />{j.status === "queued" ? "Waiting to be indexed…" : "Reading and indexing…"}</div>
            )}
          </article>
        ))}

        {shown.map((d) => {
          const job = jobs.get(d.doc_id);
          const updating = job && ACTIVE.has(job.status);
          const failedUpdate = job?.status === "failed";
          const isNew = job?.status === "ready" && Date.now() - Date.parse(job.updated) < 30 * 60 * 1000;
          return (
            <article key={d.doc_id} className="doc-card">
              <div className="card-top">
                <span className={`doc-type t-${d.doc_type}`}>{TYPE_LABEL[d.doc_type] ?? d.doc_type.toUpperCase()}</span>
                {isNew && <span className="badge-new">{job?.replaced ? "Updated" : "New"}</span>}
                <button className="icon-sm delete-btn" onClick={() => setDeleting({ doc_id: d.doc_id, title: d.title })}
                  aria-label={`Delete ${d.title}`} title="Delete document" disabled={!!updating}>
                  <svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 12a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1l1-12M9 7V4h6v3" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg>
                </button>
              </div>
              <h3>{d.title}</h3>
              {updating && <div className="processing"><span className="spinner" aria-hidden="true" />Updating with the new file…</div>}
              {failedUpdate && <p className="error-text">The new file could not be indexed: {job?.error} The previous version is still searchable.</p>}
              <div className="card-actions">
                <button className="view-btn" onClick={() => setViewing(d)}>
                  <svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true"><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z" fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" /></svg>
                  View
                </button>
                <button className="link-btn" onClick={() => onAsk(`What is "${d.title}" about? Give the main topics.`)}>
                  Ask about this →
                </button>
              </div>
            </article>
          );
        })}
        {docs && shown.length === 0 && pendingCards.length === 0 && (
          <p className="muted">{filter ? `No documents match “${filter}”.` : "No documents yet. Upload one to get started."}</p>
        )}
      </div>

      {pageDrag && (
        <div className="page-drop" onDragOver={(e) => e.preventDefault()} onDragLeave={() => setPageDrag(false)} onDrop={onPageDrop}>
          <div>Drop files to upload</div>
        </div>
      )}
      {viewing && <DocumentViewer api={api} doc={viewing} onClose={() => setViewing(null)} />}
      {uploadFiles && (
        <UploadDialog api={api} config={status} initialFiles={uploadFiles} onUploaded={onUploaded}
          onClose={() => { setUploadFiles(null); loadStatus(); }} />
      )}
      {deleting && (
        <DeleteDialog api={api} docId={deleting.doc_id} title={deleting.title} requiresToken={!!status?.requires_token}
          onClose={() => setDeleting(null)}
          onDeleted={() => {
            setNotice(`Deleted “${deleting.title}”.`);
            setDeleting(null);
            setStatus((s) => s && { ...s, jobs: s.jobs.filter((j) => j.doc_id !== deleting.doc_id) });
            setDocs((ds) => ds && ds.filter((d) => d.doc_id !== deleting.doc_id)); // don't wait for the index
          }} />
      )}
    </section>
  );
}
