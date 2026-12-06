// Typed client for the FastAPI chatbot (app/api/main.py).

export type Mode = "dense" | "sparse" | "hybrid";

export interface Citation {
  n: number;
  chunk_id: string;
  doc_id: string;
  title: string;
  source_path: string;
  section?: string | null;
  page_start?: number | null;
  page_end?: number | null;
  text: string;
  retrieval_rank?: number | null;
  retrieval_score?: number | null;
}

export interface RetrievedChunk {
  rank: number;
  chunk_id: string;
  doc_id: string;
  title: string;
  page_start?: number | null;
  page_end?: number | null;
  score: number;
  dense_rank?: number | null;
  sparse_rank?: number | null;
}

export interface ChatResponse {
  request_id: string;
  session_id: string;
  question: string;
  standalone_question: string;
  answer: string;
  answered: boolean;
  citations: Citation[];
  validation: { invalid_citations: string[]; uncited_sentences: number };
  retrieval: { mode: string; rerank: boolean; top_k: number | null; chunks: RetrievedChunk[] };
  timings: Record<string, number>;
}

export interface DocumentInfo {
  doc_id: string;
  title: string;
  source_path: string;
  doc_type: string;
}

export type DocBlock =
  | { type: "heading"; level: number; text: string }
  | { type: "paragraph" | "list_item"; text: string }
  | { type: "table"; rows: string[][] };

export type DocPreview =
  | { doc_id: string; kind: "pdf" }
  | { doc_id: string; kind: "text"; text: string }
  | { doc_id: string; kind: "docx"; blocks: DocBlock[] };

export interface UploadJob {
  doc_id: string;
  filename: string;
  title?: string | null;
  status: "queued" | "processing" | "ready" | "failed";
  error?: string | null;
  chunks?: number | null;
  pages?: number | null;
  replaced?: boolean;
  updated: string;
}

export interface UploadStatus {
  requires_token: boolean;
  max_mb: number;
  types: string[];
  jobs: UploadJob[];
}

/** Error from the API, keeping the HTTP status and any structured detail (e.g. 409 "exists"). */
export class ApiError extends Error {
  constructor(message: string, public status: number, public detail?: { code?: string; [k: string]: unknown }) {
    super(message);
  }
}

async function toApiError(r: Response): Promise<ApiError> {
  let message = `${r.status} ${r.statusText}`;
  let detail: ApiError["detail"];
  try {
    const body = await r.json();
    if (typeof body.detail === "string") message = body.detail;
    else if (body.detail && typeof body.detail === "object" && !Array.isArray(body.detail)) {
      detail = body.detail;
      if (typeof body.detail.message === "string") message = body.detail.message;
    } else if (Array.isArray(body.detail) && body.detail[0]?.msg) message = body.detail[0].msg;
  } catch { /* not JSON */ }
  return new ApiError(message, r.status, detail);
}

export interface SyncResult {
  added: string[];
  updated: string[];
  removed: string[];
  skipped_failed: string[];
}

export class ChatApi {
  constructor(private base: string) {
    this.base = base.replace(/\/+$/, "");
  }

  private async req<T>(path: string, init?: RequestInit): Promise<T> {
    let r: Response;
    try {
      r = await fetch(this.base + path, {
        ...init,
        headers: {
          ...(typeof init?.body === "string" ? { "Content-Type": "application/json" } : {}),
          ...(init?.headers as Record<string, string> | undefined),
        },
      });
    } catch {
      throw new Error(`Cannot reach the chatbot service at ${this.base}.`);
    }
    if (!r.ok) throw await toApiError(r);
    return r.json() as Promise<T>;
  }

  /** doc_ids: answer only from these documents (the @ mentions). */
  chat(message: string, sessionId?: string, opts: { mode?: Mode; top_k?: number; doc_ids?: string[] } = {}) {
    return this.req<ChatResponse>("/chat", {
      method: "POST",
      body: JSON.stringify({ message, session_id: sessionId, ...opts }),
    });
  }

  reset(sessionId: string) {
    return this.req<{ cleared: boolean }>(`/chat/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
  }

  documents() {
    return this.req<DocumentInfo[]>("/documents");
  }

  /** URL of the original file served by the API (inline, or as a download). */
  fileUrl(docId: string, download = false) {
    return `${this.base}/documents/${encodeURIComponent(docId)}/file${download ? "?download=true" : ""}`;
  }

  preview(docId: string) {
    return this.req<DocPreview>(`/documents/${encodeURIComponent(docId)}/preview`);
  }

  uploads() {
    return this.req<UploadStatus>("/uploads");
  }

  /** Upload a file to the bucket; it is indexed in the background. Reports upload progress (0-1). */
  uploadDocument(
    file: File,
    opts: { title?: string; replace?: boolean; token?: string; onProgress?: (fraction: number) => void } = {},
  ): Promise<UploadJob> {
    const form = new FormData();
    form.append("file", file);
    if (opts.title) form.append("title", opts.title);
    form.append("replace", String(!!opts.replace));
    // XMLHttpRequest because fetch cannot report upload progress
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${this.base}/documents`);
      if (opts.token) xhr.setRequestHeader("X-Admin-Token", opts.token);
      xhr.upload.onprogress = (e) => e.lengthComputable && opts.onProgress?.(e.loaded / e.total);
      xhr.onerror = () => reject(new ApiError(`Cannot reach the chatbot service at ${this.base}.`, 0));
      xhr.onload = async () => {
        const r = new Response(xhr.responseText, { status: xhr.status, statusText: xhr.statusText });
        if (xhr.status >= 200 && xhr.status < 300) resolve(JSON.parse(xhr.responseText));
        else reject(await toApiError(r));
      };
      xhr.send(form);
    });
  }

  /** Index files added to / changed in the bucket outside the page, and drop ones removed from it. */
  syncDocuments() {
    return this.req<SyncResult>("/documents/sync", { method: "POST" });
  }

  deleteDocument(docId: string, token?: string) {
    return this.req<{ deleted: boolean }>(`/documents/${encodeURIComponent(docId)}`, {
      method: "DELETE",
      headers: token ? { "X-Admin-Token": token } : undefined,
    });
  }

  async documentLink(docId: string, page?: number | null) {
    const { url } = await this.req<{ url: string }>(`/documents/${encodeURIComponent(docId)}/link`);
    return page ? `${url}#page=${page}` : url;
  }
}
