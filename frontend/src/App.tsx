import React, { useState, useEffect, useRef } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  FileText,
  Upload,
  Send,
  Loader2,
  CheckCircle2,
  AlertCircle,
  Sparkles,
  BookOpen,
  Bot,
  User,
  Trash2,
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  PanelLeftClose,
  PanelLeftOpen,
  FileSearch,
  Quote,
  LogOut,
  MessageSquare,
  Plus,
  Copy,
  Check,
  Download,
  Globe,
} from 'lucide-react';
import { PdfHighlightViewer, BBoxData } from './PdfHighlightViewer';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';

interface UserInfo {
  id: number;
  email: string;
  full_name: string;
}

interface DocumentItem {
  id: number;
  filename: string;
  status: 'pending' | 'processing' | 'ready' | 'failed';
  error_message?: string;
  created_at: string;
}

interface ConversationItem {
  id: number;
  title: string;
  created_at: string;
}

interface Citation {
  chunk_id: number;
  page_number: number;
  bbox: BBoxData;
  text_snippet: string;
  source_type?: 'document' | 'web';
  url?: string;
  title?: string;
}

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  statusText?: string;
  citations?: Citation[];
  isStreaming?: boolean;
}

const SUGGESTED_PROMPTS = [
  'Tóm tắt những điểm chính của tài liệu này',
  'Các yêu cầu và kỹ năng quan trọng nhất là gì?',
  'Liệt kê các thông tin chi tiết và số liệu nổi bật',
];

export default function App() {
  const [token, setToken] = useState<string | null>(() =>
    localStorage.getItem('documind_token')
  );
  const [user, setUser] = useState<UserInfo | null>(null);
  const [authMode, setAuthMode] = useState<'login' | 'register'>('login');
  const [email, setEmail] = useState('');
  const [fullName, setFullName] = useState('');
  const [password, setPassword] = useState('');
  const [authError, setAuthError] = useState('');
  const [authLoading, setAuthLoading] = useState(false);

  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<number | null>(null);
  const [conversations, setConversations] = useState<ConversationItem[]>([]);
  const [selectedConvId, setSelectedConvId] = useState<number | null>(null);

  const [currentPage, setCurrentPage] = useState<number>(1);
  const [totalPages, setTotalPages] = useState<number>(0);
  const [highlightedChunkId, setHighlightedChunkId] = useState<number | null>(null);
  const [activeBBox, setActiveBBox] = useState<BBoxData | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(true);
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null);
  const [bannerError, setBannerError] = useState<string | null>(null);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [isSending, setIsSending] = useState(false);
  const [isUploading, setIsUploading] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  const authHeaders = (extra: Record<string, string> = {}) => ({
    Authorization: `Bearer ${token}`,
    ...extra,
  });

  const showError = (msg: string) => {
    setBannerError(msg);
    setTimeout(() => setBannerError(null), 5000);
  };

  const handleLogout = () => {
    localStorage.removeItem('documind_token');
    setToken(null);
    setUser(null);
    setDocuments([]);
    setSelectedDocId(null);
    setConversations([]);
    setSelectedConvId(null);
    setMessages([]);
    setActiveBBox(null);
    setTotalPages(0);
  };

  useEffect(() => {
    if (!token) return;
    fetch(`${API_BASE}/api/auth/me`, { headers: authHeaders() })
      .then((res) => {
        if (!res.ok) throw new Error('Unauthorized');
        return res.json();
      })
      .then((data) => setUser(data))
      .catch(() => handleLogout());
  }, [token]);

  const handleAuthSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError('');
    setAuthLoading(true);
    try {
      const endpoint =
        authMode === 'login' ? '/api/auth/login' : '/api/auth/register';
      const body =
        authMode === 'login'
          ? { email, password }
          : { email, full_name: fullName, password };

      const res = await fetch(`${API_BASE}${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) {
        const detail = Array.isArray(data.detail)
          ? data.detail[0]?.msg
          : data.detail;
        throw new Error(detail || 'Xác thực thất bại');
      }
      localStorage.setItem('documind_token', data.access_token);
      setToken(data.access_token);
      setUser(data.user);
    } catch (err: any) {
      setAuthError(err.message);
    } finally {
      setAuthLoading(false);
    }
  };

  const fetchDocuments = async () => {
    if (!token) return;
    try {
      const res = await fetch(`${API_BASE}/api/documents`, {
        headers: authHeaders(),
      });
      if (!res.ok) return;
      const data: DocumentItem[] = await res.json();
      setDocuments(data);

      if (!selectedDocId) {
        const firstReady = data.find((d) => d.status === 'ready') || data[0];
        if (firstReady) {
          setSelectedDocId(firstReady.id);
        }
      }
    } catch (err) {
      console.error('Lỗi tải danh sách tài liệu:', err);
    }
  };

  useEffect(() => {
    if (token) fetchDocuments();
  }, [token]);

  useEffect(() => {
    const hasInProgress = documents.some(
      (d) => d.status === 'pending' || d.status === 'processing'
    );
    if (!hasInProgress || !token) return;

    const timer = setInterval(fetchDocuments, 2500);
    return () => clearInterval(timer);
  }, [documents, token]);

  const fetchConversations = async (docId: number) => {
    if (!token) return;
    try {
      const res = await fetch(`${API_BASE}/api/documents/${docId}/conversations`, {
        headers: authHeaders(),
      });
      if (!res.ok) return;
      const data: ConversationItem[] = await res.json();
      setConversations(data);
      if (data.length > 0) {
        loadConversationMessages(data[0].id);
      } else {
        setSelectedConvId(null);
        setMessages([]);
      }
    } catch (err) {
      console.error('Lỗi tải lịch sử chat:', err);
    }
  };

  const loadConversationMessages = async (convId: number) => {
    if (!token) return;
    setSelectedConvId(convId);
    setActiveBBox(null);
    setHighlightedChunkId(null);
    try {
      const res = await fetch(`${API_BASE}/api/conversations/${convId}/messages`, {
        headers: authHeaders(),
      });
      if (!res.ok) return;
      const data: ChatMessage[] = await res.json();
      setMessages(data);
    } catch (err) {
      console.error('Lỗi tải tin nhắn:', err);
    }
  };

  const handleDeleteConversation = async (e: React.MouseEvent, convId: number) => {
    e.stopPropagation();
    if (!token) return;
    try {
      await fetch(`${API_BASE}/api/conversations/${convId}`, {
        method: 'DELETE',
        headers: authHeaders(),
      });
      const updated = conversations.filter((c) => c.id !== convId);
      setConversations(updated);
      if (selectedConvId === convId) {
        if (updated.length > 0) {
          loadConversationMessages(updated[0].id);
        } else {
          setSelectedConvId(null);
          setMessages([]);
        }
      }
    } catch {
      showError('Không thể xóa cuộc trò chuyện.');
    }
  };

  useEffect(() => {
    if (selectedDocId && token) {
      setCurrentPage(1);
      setTotalPages(0);
      setActiveBBox(null);
      setHighlightedChunkId(null);
      fetchConversations(selectedDocId);
    }
  }, [selectedDocId]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !token) return;

    setIsUploading(true);
    setBannerError(null);
    try {
      const formData = new FormData();
      formData.append('file', file);

      const res = await fetch(`${API_BASE}/api/documents/upload`, {
        method: 'POST',
        headers: authHeaders(),
        body: formData,
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Upload thất bại');

      await fetchDocuments();
      setSelectedDocId(data.doc_id);
      setSelectedConvId(null);
      setCurrentPage(1);
      setActiveBBox(null);
      setMessages([]);
    } catch (err: any) {
      showError(err.message || 'Không thể tải lên tài liệu.');
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleDeleteDocument = async (e: React.MouseEvent, docId: number) => {
    e.stopPropagation();
    if (!token) return;
    try {
      await fetch(`${API_BASE}/api/documents/${docId}`, {
        method: 'DELETE',
        headers: authHeaders(),
      });
      const updated = documents.filter((d) => d.id !== docId);
      setDocuments(updated);
      if (selectedDocId === docId) {
        const nextDoc = updated.find((d) => d.status === 'ready') || updated[0];
        setSelectedDocId(nextDoc ? nextDoc.id : null);
        setMessages([]);
        setActiveBBox(null);
      }
    } catch {
      showError('Lỗi khi xóa tài liệu.');
    }
  };

  const handleCopyMessage = (msgId: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedMsgId(msgId);
    setTimeout(() => setCopiedMsgId(null), 2000);
  };

  const handleExportMarkdown = () => {
    if (!selectedDoc || messages.length === 0) return;
    const lines = [
      `# Báo cáo phân tích tài liệu: ${selectedDoc.filename}`,
      `_Xuất từ DocuMind AI_`,
      '',
      ...messages.map(
        (m) =>
          `### ${m.role === 'user' ? 'Người dùng' : 'DocuMind AI'}\n\n${m.content}\n`
      ),
    ];
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${selectedDoc.filename.replace(/\.(pdf|docx)$/i, '')}_analysis.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const jumpToCitation = (
    page: number,
    chunkId?: number,
    bbox?: BBoxData,
    msgCitations?: Citation[]
  ) => {
    if (page <= 0) return;
    const targetPage =
      totalPages > 0 ? Math.min(Math.max(1, page), totalPages) : Math.max(1, page);
    setCurrentPage(targetPage);

    if (chunkId !== undefined) {
      setHighlightedChunkId(chunkId);
    }

    if (bbox && Object.keys(bbox).length > 0) {
      setActiveBBox(bbox);
    } else if (msgCitations && msgCitations.length > 0) {
      const matched = msgCitations.find(
        (c) => c.source_type !== 'web' && c.page_number === page
      );
      if (matched) {
        setHighlightedChunkId(matched.chunk_id);
        setActiveBBox(matched.bbox || null);
      } else {
        setActiveBBox(null);
      }
    } else {
      setActiveBBox(null);
    }
  };

  const sendQuery = async (queryText: string) => {
    if (!queryText.trim() || !selectedDocId || isSending || !token) return;

    const userQuery = queryText.trim();
    setInput('');
    setIsSending(true);
    setHighlightedChunkId(null);
    setActiveBBox(null);
    setBannerError(null);

    const userMsg: ChatMessage = {
      id: Date.now().toString(),
      role: 'user',
      content: userQuery,
    };

    const assistantId = (Date.now() + 1).toString();
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      statusText: 'Đang khởi tạo...',
      isStreaming: true,
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);

    try {
      const response = await fetch(`${API_BASE}/api/chat/stream`, {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          document_id: selectedDocId,
          query: userQuery,
          conversation_id: selectedConvId,
        }),
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || 'Server từ chối yêu cầu');
      }

      if (!response.body) throw new Error('Không nhận được stream từ server');

      const reader = response.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      let currentEvent = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line) continue;

          if (line.startsWith('event:')) {
            currentEvent = line.replace('event:', '').trim();
          } else if (line.startsWith('data:')) {
            const rawData = line.replace('data:', '').trim();
            try {
              const parsed = JSON.parse(rawData);

              if (currentEvent === 'conversation') {
                if (!selectedConvId) {
                  setSelectedConvId(parsed.conversation_id);
                  fetch(`${API_BASE}/api/documents/${selectedDocId}/conversations`, {
                    headers: authHeaders(),
                  })
                    .then((r) => r.json())
                    .then((cData) => setConversations(cData));
                }
              } else if (currentEvent === 'status') {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantId ? { ...m, statusText: parsed.message } : m
                  )
                );
              } else if (currentEvent === 'token') {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantId
                      ? {
                          ...m,
                          statusText: undefined,
                          content: m.content + parsed.content,
                        }
                      : m
                  )
                );
              } else if (currentEvent === 'citations') {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantId ? { ...m, citations: parsed.citations } : m
                  )
                );
              } else if (currentEvent === 'error') {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantId
                      ? {
                          ...m,
                          statusText: undefined,
                          content: `Lỗi xử lý: ${parsed.detail}`,
                          isStreaming: false,
                        }
                      : m
                  )
                );
              }
            } catch {
              // Bỏ qua chunk JSON chưa hoàn chỉnh
            }
          }
        }
      }
    } catch (err: any) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? {
                ...m,
                statusText: undefined,
                content: err.message || 'Mất kết nối tới DocuMind Backend.',
                isStreaming: false,
              }
            : m
        )
      );
    } finally {
      setIsSending(false);
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId ? { ...m, statusText: undefined, isStreaming: false } : m
        )
      );
    }
  };

  const getHostname = (url: string) => {
    try {
      return new URL(url).hostname;
    } catch {
      return url;
    }
  };

  if (!token) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#0B0F19] px-4 text-slate-100">
        <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-[#0F1523] p-8 shadow-2xl">
          <div className="mb-6 flex flex-col items-center text-center">
            <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-indigo-500 to-blue-600 text-white shadow-lg shadow-indigo-500/30">
              <Sparkles className="h-6 w-6" />
            </div>
            <h1 className="text-xl font-bold text-white">DocuMind AI</h1>
            <p className="mt-1 text-xs text-slate-400">
              {authMode === 'login'
                ? 'Đăng nhập vào không gian phân tích tài liệu của bạn'
                : 'Tạo tài khoản mới để lưu trữ tài liệu & lịch sử trò chuyện'}
            </p>
          </div>

          {authError && (
            <div className="mb-4 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-300">
              {authError}
            </div>
          )}

          <form onSubmit={handleAuthSubmit} className="space-y-4">
            {authMode === 'register' && (
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Họ và tên
                </label>
                <input
                  type="text"
                  required
                  minLength={2}
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Nguyễn Văn A"
                  className="w-full rounded-xl border border-slate-700 bg-[#0B0F19] px-3.5 py-2.5 text-sm text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
            )}

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Email
              </label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com"
                className="w-full rounded-xl border border-slate-700 bg-[#0B0F19] px-3.5 py-2.5 text-sm text-white focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Mật khẩu (tối thiểu 6 ký tự)
              </label>
              <input
                type="password"
                required
                minLength={6}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
                className="w-full rounded-xl border border-slate-700 bg-[#0B0F19] px-3.5 py-2.5 text-sm text-white focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <button
              type="submit"
              disabled={authLoading}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-600/25 transition hover:bg-indigo-500 disabled:opacity-50"
            >
              {authLoading && <Loader2 className="h-4 w-4 animate-spin" />}
              {authMode === 'login' ? 'Đăng nhập' : 'Đăng ký tài khoản'}
            </button>
          </form>

          <div className="mt-6 text-center text-xs text-slate-400">
            {authMode === 'login' ? (
              <>
                Chưa có tài khoản?{' '}
                <button
                  onClick={() => {
                    setAuthMode('register');
                    setAuthError('');
                  }}
                  className="font-semibold text-indigo-400 hover:underline"
                >
                  Đăng ký ngay
                </button>
              </>
            ) : (
              <>
                Đã có tài khoản?{' '}
                <button
                  onClick={() => {
                    setAuthMode('login');
                    setAuthError('');
                  }}
                  className="font-semibold text-indigo-400 hover:underline"
                >
                  Đăng nhập
                </button>
              </>
            )}
          </div>
        </div>
      </div>
    );
  }

  const renderFormattedContent = (text: string, msgCitations?: Citation[]) => {
    const parts = text.split(/(\[Trang\s+\d+\]|\[Web\s+\d+\])/gi);
    return parts.map((part, index) => {
      const pageMatch = part.match(/^\[Trang\s+(\d+)\]$/i);
      if (pageMatch) {
        const pageNum = parseInt(pageMatch[1], 10);
        return (
          <button
            key={index}
            onClick={() => jumpToCitation(pageNum, undefined, undefined, msgCitations)}
            className="mx-1 inline-flex items-center gap-1 rounded-md bg-indigo-500/20 px-2 py-0.5 text-xs font-semibold text-indigo-300 ring-1 ring-inset ring-indigo-400/40 transition hover:bg-indigo-500 hover:text-white"
            title={`Nhảy tới Trang ${pageNum} và tô sáng đoạn trích dẫn`}
          >
            <BookOpen className="h-3 w-3" />
            Trang {pageNum}
          </button>
        );
      }

      const webMatch = part.match(/^\[Web\s+(\d+)\]$/i);
      if (webMatch) {
        const webIdx = parseInt(webMatch[1], 10);
        const matchedWeb = msgCitations?.find(
          (c) => c.source_type === 'web' && c.chunk_id === 900000 + webIdx
        );
        if (matchedWeb?.url) {
          return (
            <a
              key={index}
              href={matchedWeb.url}
              target="_blank"
              rel="noreferrer"
              className="mx-1 inline-flex items-center gap-1 rounded-md bg-sky-500/20 px-2 py-0.5 text-xs font-semibold text-sky-300 ring-1 ring-inset ring-sky-400/40 transition hover:bg-sky-500 hover:text-white"
              title={matchedWeb.title || matchedWeb.url}
            >
              <Globe className="h-3 w-3" />
              Web {webIdx}
            </a>
          );
        }
      }

      return (
        <ReactMarkdown
          key={index}
          remarkPlugins={[remarkGfm]}
          components={{
            p: ({ children }) => <span className="whitespace-pre-wrap">{children}</span>,
            ul: ({ children }) => (
              <ul className="my-2.5 list-disc space-y-1.5 pl-5 text-slate-200">{children}</ul>
            ),
            ol: ({ children }) => (
              <ol className="my-2.5 list-decimal space-y-1.5 pl-5 text-slate-200">{children}</ol>
            ),
            li: ({ children }) => <li className="leading-relaxed">{children}</li>,
            strong: ({ children }) => (
              <strong className="font-semibold text-white">{children}</strong>
            ),
            a: ({ href, children }) => (
              <a
                href={href}
                target="_blank"
                rel="noreferrer"
                className="text-sky-400 underline hover:text-sky-300"
              >
                {children}
              </a>
            ),
            code: ({ children }) => (
              <code className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-xs text-emerald-300">
                {children}
              </code>
            ),
          }}
        >
          {part}
        </ReactMarkdown>
      );
    });
  };

  const selectedDoc = documents.find((d) => d.id === selectedDocId);

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#0B0F19] text-slate-100">
      {/* SIDEBAR TRÁI */}
      {sidebarOpen && (
        <aside className="flex w-72 flex-shrink-0 flex-col border-r border-slate-800/80 bg-[#0F1523]">
          <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-4">
            <div className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-blue-600 text-white shadow-lg shadow-indigo-500/25">
                <Sparkles className="h-4 w-4" />
              </div>
              <div>
                <h1 className="text-sm font-bold tracking-tight text-white">DocuMind AI</h1>
                <p className="text-[11px] font-medium text-indigo-400">Corrective RAG + Web</p>
              </div>
            </div>
            <button
              onClick={() => setSidebarOpen(false)}
              className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
            >
              <PanelLeftClose className="h-4 w-4" />
            </button>
          </div>

          <div className="p-3.5">
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
              onChange={handleFileUpload}
              className="hidden"
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              disabled={isUploading}
              className="group flex w-full items-center justify-center gap-2 rounded-xl border border-dashed border-indigo-500/40 bg-indigo-500/10 px-3 py-2.5 text-xs font-semibold text-indigo-300 transition hover:border-indigo-400 hover:bg-indigo-500/20 hover:text-white disabled:opacity-50"
            >
              {isUploading ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Upload className="h-4 w-4" />
              )}
              {isUploading ? 'Đang tải lên...' : 'Tải lên PDF / DOCX (tối đa 20MB)'}
            </button>
          </div>

          <div className="flex-1 space-y-4 overflow-y-auto px-3 py-2">
            <div>
              <div className="flex items-center justify-between px-1 pb-1.5">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  Tài liệu ({documents.length}/10)
                </span>
              </div>
              <div className="space-y-1">
                {documents.map((doc) => {
                  const isSelected = doc.id === selectedDocId;
                  return (
                    <div
                      key={doc.id}
                      onClick={() => setSelectedDocId(doc.id)}
                      title={doc.error_message || doc.filename}
                      className={`group flex cursor-pointer items-center justify-between rounded-xl px-3 py-2 text-xs transition ${
                        isSelected
                          ? 'bg-gradient-to-r from-indigo-600/20 to-blue-600/10 text-white ring-1 ring-indigo-500/40'
                          : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
                      }`}
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        <FileText className="h-3.5 w-3.5 flex-shrink-0 text-indigo-400" />
                        <span className="truncate font-medium">{doc.filename}</span>
                      </div>

                      <div className="ml-2 flex items-center gap-1">
                        {doc.status === 'ready' && (
                          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                        )}
                        {(doc.status === 'pending' || doc.status === 'processing') && (
                          <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
                        )}
                        {doc.status === 'failed' && (
                          <AlertCircle className="h-3.5 w-3.5 text-rose-400" />
                        )}
                        <button
                          onClick={(e) => handleDeleteDocument(e, doc.id)}
                          className="rounded p-1 text-slate-500 opacity-0 transition hover:bg-rose-500/20 hover:text-rose-400 group-hover:opacity-100"
                          title="Xóa tài liệu"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {selectedDoc && (
              <div className="border-t border-slate-800/80 pt-3">
                <div className="mb-1.5 flex items-center justify-between px-1">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                    Lịch sử hỏi đáp
                  </span>
                  <button
                    onClick={() => {
                      setSelectedConvId(null);
                      setMessages([]);
                      setActiveBBox(null);
                      setHighlightedChunkId(null);
                    }}
                    className="inline-flex items-center gap-1 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-indigo-300 hover:bg-indigo-600 hover:text-white"
                  >
                    <Plus className="h-2.5 w-2.5" />
                    Mới
                  </button>
                </div>
                <div className="space-y-1">
                  {conversations.map((conv) => (
                    <div
                      key={conv.id}
                      onClick={() => loadConversationMessages(conv.id)}
                      className={`group flex cursor-pointer items-center justify-between rounded-lg px-2.5 py-2 text-xs transition ${
                        selectedConvId === conv.id
                          ? 'bg-slate-800 text-white'
                          : 'text-slate-400 hover:bg-slate-800/40 hover:text-slate-200'
                      }`}
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        <MessageSquare className="h-3.5 w-3.5 flex-shrink-0 text-slate-500" />
                        <span className="truncate">{conv.title}</span>
                      </div>
                      <button
                        onClick={(e) => handleDeleteConversation(e, conv.id)}
                        className="rounded p-1 text-slate-500 opacity-0 transition hover:bg-rose-500/20 hover:text-rose-400 group-hover:opacity-100"
                        title="Xóa hội thoại"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="flex items-center justify-between border-t border-slate-800/80 bg-[#0B0F19]/60 px-4 py-3">
            <div className="min-w-0">
              <p className="truncate text-xs font-semibold text-white">
                {user?.full_name || 'Người dùng'}
              </p>
              <p className="truncate text-[10px] text-slate-400">{user?.email}</p>
            </div>
            <button
              onClick={handleLogout}
              className="rounded-lg p-2 text-slate-400 transition hover:bg-rose-500/15 hover:text-rose-400"
              title="Đăng xuất"
            >
              <LogOut className="h-4 w-4" />
            </button>
          </div>
        </aside>
      )}

      {/* KHUNG GIỮA: PDF HIGHLIGHT VIEWER */}
      <section className="flex w-[48%] flex-col border-r border-slate-800/80 bg-[#111827]">
        <div className="flex h-13 items-center justify-between border-b border-slate-800/80 bg-[#0F1523]/90 px-4 py-2.5">
          <div className="flex min-w-0 items-center gap-2.5">
            {!sidebarOpen && (
              <button
                onClick={() => setSidebarOpen(true)}
                className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
              >
                <PanelLeftOpen className="h-4 w-4" />
              </button>
            )}
            <FileSearch className="h-4 w-4 flex-shrink-0 text-indigo-400" />
            <span className="truncate text-xs font-semibold text-slate-200">
              {selectedDoc ? selectedDoc.filename : 'Chưa chọn tài liệu'}
            </span>
          </div>

          {selectedDoc && (
            <div className="flex items-center gap-2">
              {activeBBox && (
                <button
                  onClick={() => {
                    setActiveBBox(null);
                    setHighlightedChunkId(null);
                  }}
                  className="rounded-lg border border-amber-500/40 bg-amber-500/15 px-2 py-1 text-[10px] font-medium text-amber-300 transition hover:bg-amber-500/25"
                  title="Tắt khung tô sáng"
                >
                  Bỏ tô sáng
                </button>
              )}

              <div className="flex items-center rounded-lg border border-slate-700/80 bg-slate-900 p-0.5">
                <button
                  onClick={() => {
                    setCurrentPage((p) => Math.max(1, p - 1));
                    setActiveBBox(null);
                  }}
                  disabled={currentPage <= 1}
                  className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white disabled:opacity-40"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                </button>
                <span className="px-2 text-[11px] font-semibold text-indigo-300">
                  Trang {currentPage}
                  {totalPages > 0 ? ` / ${totalPages}` : ''}
                </span>
                <button
                  onClick={() => {
                    setCurrentPage((p) =>
                      totalPages > 0 ? Math.min(totalPages, p + 1) : p + 1
                    );
                    setActiveBBox(null);
                  }}
                  disabled={totalPages > 0 && currentPage >= totalPages}
                  className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white disabled:opacity-40"
                >
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
              <a
                href={`${API_BASE}/api/documents/${selectedDoc.id}/file?token=${token}#page=${currentPage}`}
                target="_blank"
                rel="noreferrer"
                className="rounded-lg border border-slate-700/80 bg-slate-900 p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
                title="Mở tài liệu ở tab mới"
              >
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>
          )}
        </div>

        <div className="relative flex-1 overflow-hidden bg-slate-900">
          {selectedDoc ? (
            selectedDoc.status === 'ready' ? (
              <PdfHighlightViewer
                fileUrl={`${API_BASE}/api/documents/${selectedDoc.id}/file?token=${token}`}
                currentPage={currentPage}
                onPageChange={(p) => setCurrentPage(p)}
                onNumPagesLoad={(total) => setTotalPages(total)}
                activeBBox={activeBBox}
              />
            ) : (
              <div className="flex h-full flex-col items-center justify-center text-slate-400">
                <Loader2 className="mb-3 h-8 w-8 animate-spin text-indigo-400" />
                <p className="text-xs font-medium">
                  {selectedDoc.status === 'failed'
                    ? `Lỗi xử lý file: ${selectedDoc.error_message || 'Không xác định'}`
                    : 'Đang chuyển đổi & lập chỉ mục tài liệu...'}
                </p>
              </div>
            )
          ) : (
            <div className="flex h-full flex-col items-center justify-center text-slate-500">
              <FileText className="mb-3 h-12 w-12 opacity-30" />
              <p className="text-sm font-medium text-slate-400">
                Tải lên file PDF hoặc DOCX để bắt đầu phiên làm việc
              </p>
            </div>
          )}
        </div>
      </section>

      {/* KHUNG PHẢI: AGENTIC CHAT */}
      <section className="flex flex-1 flex-col bg-[#0B0F19]">
        <div className="flex h-13 items-center justify-between border-b border-slate-800/80 bg-[#0F1523]/90 px-5 py-2.5">
          <div className="flex items-center gap-2.5">
            <span className="flex h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_8px_#34d399]" />
            <span className="text-xs font-semibold text-slate-200">
              Trợ lý Phân tích Tài liệu & Web
            </span>
          </div>
          <div className="flex items-center gap-2">
            {messages.length > 0 && (
              <button
                onClick={handleExportMarkdown}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-[11px] font-medium text-slate-300 transition hover:border-indigo-500/50 hover:text-white"
                title="Tải xuống toàn bộ hội thoại dạng Markdown"
              >
                <Download className="h-3 w-3" />
                Xuất .md
              </button>
            )}
          </div>
        </div>

        {bannerError && (
          <div className="border-b border-rose-500/30 bg-rose-500/15 px-5 py-2 text-xs text-rose-300">
            {bannerError}
          </div>
        )}

        <div className="flex-1 space-y-5 overflow-y-auto px-5 py-5">
          {messages.length === 0 && (
            <div className="flex h-full flex-col items-center justify-center text-center">
              <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-indigo-500/10 text-indigo-400 ring-1 ring-indigo-500/30">
                <Sparkles className="h-6 w-6" />
              </div>
              <h2 className="text-base font-semibold text-white">
                Xin chào {user?.full_name}, bạn cần phân tích gì?
              </h2>
              <p className="mt-1.5 max-w-sm text-xs leading-relaxed text-slate-400">
                Ưu tiên trích xuất chính xác từ file PDF/DOCX và tự động tìm kiếm Internet nếu thông tin nằm ngoài tài liệu.
              </p>

              {selectedDoc?.status === 'ready' && (
                <div className="mt-6 flex w-full max-w-md flex-col gap-2">
                  {SUGGESTED_PROMPTS.map((prompt, idx) => (
                    <button
                      key={idx}
                      onClick={() => sendQuery(prompt)}
                      className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-2.5 text-left text-xs text-slate-300 transition hover:border-indigo-500/50 hover:bg-slate-800/90 hover:text-white"
                    >
                      <span>{prompt}</span>
                      <Send className="h-3.5 w-3.5 text-indigo-400" />
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex gap-3.5 ${
                msg.role === 'user' ? 'justify-end' : 'justify-start'
              }`}
            >
              {msg.role === 'assistant' && (
                <div className="mt-0.5 flex h-8 w-8 flex-shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-500/20 to-teal-500/20 text-emerald-400 ring-1 ring-emerald-500/30">
                  <Bot className="h-4 w-4" />
                </div>
              )}

              <div
                className={`group relative max-w-[86%] rounded-2xl px-4 py-3.5 text-[13.5px] leading-relaxed shadow-sm ${
                  msg.role === 'user'
                    ? 'bg-gradient-to-r from-indigo-600 to-blue-600 text-white'
                    : 'border border-slate-800/90 bg-[#111827] text-slate-200'
                }`}
              >
                {msg.role === 'assistant' && !msg.isStreaming && msg.content && (
                  <button
                    onClick={() => handleCopyMessage(msg.id, msg.content)}
                    className="absolute right-2.5 top-2.5 rounded-lg border border-slate-700/70 bg-slate-900/90 p-1.5 text-slate-400 opacity-0 transition hover:text-white group-hover:opacity-100"
                    title="Sao chép nội dung"
                  >
                    {copiedMsgId === msg.id ? (
                      <Check className="h-3.5 w-3.5 text-emerald-400" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                  </button>
                )}

                {msg.statusText && (
                  <div className="mb-2.5 inline-flex items-center gap-2 rounded-lg bg-amber-500/10 px-3 py-1.5 text-xs font-medium text-amber-300 ring-1 ring-amber-500/30">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    {msg.statusText}
                  </div>
                )}

                <div className="space-y-2 pr-4">
                  {renderFormattedContent(msg.content, msg.citations)}
                </div>

                {msg.citations && msg.citations.length > 0 && (
                  <div className="mt-4 border-t border-slate-800/90 pt-3">
                    <div className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                      <Quote className="h-3 w-3 text-indigo-400" />
                      <span>Nguồn đối chiếu ({msg.citations.length})</span>
                    </div>
                    <div className="grid grid-cols-1 gap-2">
                      {msg.citations.map((cit) => {
                        if (cit.source_type === 'web' && cit.url) {
                          return (
                            <a
                              key={cit.chunk_id}
                              href={cit.url}
                              target="_blank"
                              rel="noreferrer"
                              className="flex flex-col rounded-xl border border-sky-500/30 bg-sky-500/10 p-2.5 text-left transition hover:border-sky-400 hover:bg-sky-500/20"
                            >
                              <div className="flex items-center justify-between">
                                <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-sky-400">
                                  <Globe className="h-3 w-3" />
                                  Nguồn Internet
                                </span>
                                <span className="truncate pl-2 text-[10px] text-slate-400">
                                  {getHostname(cit.url)}
                                </span>
                              </div>
                              <p className="mt-1.5 line-clamp-2 text-xs leading-relaxed text-slate-300">
                                {cit.text_snippet}
                              </p>
                            </a>
                          );
                        }

                        const isHighlighted = highlightedChunkId === cit.chunk_id;
                        return (
                          <button
                            key={cit.chunk_id}
                            onClick={() =>
                              jumpToCitation(cit.page_number, cit.chunk_id, cit.bbox)
                            }
                            className={`flex flex-col rounded-xl border p-2.5 text-left transition ${
                              isHighlighted
                                ? 'border-amber-400/80 bg-amber-500/15 shadow-sm'
                                : 'border-slate-800 bg-[#0B0F19]/80 hover:border-slate-700 hover:bg-slate-800/60'
                            }`}
                          >
                            <div className="flex items-center justify-between">
                              <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-indigo-400">
                                <BookOpen className="h-3 w-3" />
                                Trang {cit.page_number}
                              </span>
                              <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                                Chunk #{cit.chunk_id}
                              </span>
                            </div>
                            <p className="mt-1.5 line-clamp-2 text-xs leading-relaxed text-slate-400">
                              {cit.text_snippet}
                            </p>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>

              {msg.role === 'user' && (
                <div className="mt-0.5 flex h-8 w-8 flex-shrink-0 items-center justify-center rounded-xl bg-indigo-600/20 text-indigo-400 ring-1 ring-indigo-500/30">
                  <User className="h-4 w-4" />
                </div>
              )}
            </div>
          ))}
          <div ref={chatEndRef} />
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            sendQuery(input);
          }}
          className="border-t border-slate-800/80 bg-[#0F1523]/90 p-4"
        >
          <div className="flex items-center gap-2 rounded-2xl border border-slate-700/80 bg-[#0B0F19] px-4 py-2.5 shadow-inner transition focus-within:border-indigo-500 focus-within:ring-2 focus-within:ring-indigo-500/20">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={!selectedDoc || selectedDoc.status !== 'ready' || isSending}
              placeholder={
                !selectedDoc
                  ? 'Hãy chọn hoặc tải lên tài liệu trước...'
                  : selectedDoc.status !== 'ready'
                  ? 'Tài liệu đang được xử lý embedding...'
                  : 'Nhập câu hỏi về tài liệu hoặc tra cứu thêm từ Internet...'
              }
              className="flex-1 bg-transparent text-sm text-white placeholder-slate-500 focus:outline-none disabled:opacity-50"
            />
            <button
              type="submit"
              disabled={
                !input.trim() ||
                !selectedDoc ||
                selectedDoc.status !== 'ready' ||
                isSending
              }
              className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-md shadow-indigo-600/25 transition hover:bg-indigo-500 disabled:opacity-40"
            >
              {isSending ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Send className="h-4 w-4" />
              )}
            </button>
          </div>
        </form>
      </section>
    </div>
  );
}