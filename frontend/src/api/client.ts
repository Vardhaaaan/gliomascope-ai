import {
  AnalysisResult,
  ChatResponse,
  ChatTurn,
  HealthResponse,
  HistoryItem,
} from '../types/analysis';

const RAW_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || '';
const API_BASE = RAW_BASE.replace(/\/$/, '');

const SESSION_KEY = 'gliomascope_session_id';

export function getSessionId(): string {
  let sid = sessionStorage.getItem(SESSION_KEY);
  if (!sid) {
    sid =
      typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID()
        : `gs-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
    sessionStorage.setItem(SESSION_KEY, sid);
  }
  return sid;
}

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === 'string') return data.detail;
    if (data?.detail?.message) return data.detail.message;
    return JSON.stringify(data);
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function analyzeMriImage(file: File): Promise<AnalysisResult> {
  const form = new FormData();
  form.append('file', file);
  form.append('session_id', getSessionId());

  const res = await fetch(`${API_BASE}/api/analyze`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return res.json();
}

export async function fetchHistory(): Promise<HistoryItem[]> {
  const sid = encodeURIComponent(getSessionId());
  const res = await fetch(`${API_BASE}/api/history?session_id=${sid}`);
  if (!res.ok) throw new Error(await parseError(res));
  const data = await res.json();
  return data.items || [];
}

export async function fetchHistoryDetail(analysisId: string): Promise<AnalysisResult> {
  const sid = encodeURIComponent(getSessionId());
  const res = await fetch(`${API_BASE}/api/history/${encodeURIComponent(analysisId)}?session_id=${sid}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteHistoryItem(analysisId: string): Promise<void> {
  const sid = encodeURIComponent(getSessionId());
  const res = await fetch(`${API_BASE}/api/history/${encodeURIComponent(analysisId)}?session_id=${sid}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function sendChatMessage(params: {
  message: string;
  analysisId: string | null;
  history: ChatTurn[];
}): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      session_id: getSessionId(),
      message: params.message,
      analysis_id: params.analysisId,
      history: params.history.map((h) => ({ role: h.role, content: h.content })),
    }),
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return res.json();
}

export function getReportDownloadUrl(analysisId: string): string {
  const sid = encodeURIComponent(getSessionId());
  return `${API_BASE}/api/report/${encodeURIComponent(analysisId)}?session_id=${sid}`;
}
