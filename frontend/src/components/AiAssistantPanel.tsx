import React, { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  AlertCircle,
  BookOpen,
  Bot,
  Eraser,
  Send,
  Sparkles,
  User,
} from 'lucide-react';
import { sendChatMessage } from '../api/client';
import { AnalysisResult, ChatTurn, HealthResponse } from '../types/analysis';

interface AiAssistantPanelProps {
  activeAnalysis: AnalysisResult | null;
  health: HealthResponse | null;
  threads: Record<string, ChatTurn[]>;
  onUpdateThread: (threadKey: string, turns: ChatTurn[]) => void;
}

const GENERAL_SUGGESTIONS = [
  'How does GliomaScope AI analyze a brain MRI?',
  'What is the difference between glioma, meningioma, and pituitary tumors?',
  'What are Grad-CAM++ and Occlusion Sensitivity?',
  'What do T1, T2, FLAIR, and contrast MRI sequences show?',
];

export const AiAssistantPanel: React.FC<AiAssistantPanelProps> = ({
  activeAnalysis,
  health,
  threads,
  onUpdateThread,
}) => {
  const threadKey = activeAnalysis ? activeAnalysis.analysis_id : 'general';
  const messages = threads[threadKey] || [];

  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [suggestions, setSuggestions] = useState<string[]>(
    activeAnalysis?.suggested_questions?.length ? activeAnalysis.suggested_questions : GENERAL_SUGGESTIONS
  );
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setError(null);
    setSuggestions(
      activeAnalysis?.suggested_questions?.length ? activeAnalysis.suggested_questions : GENERAL_SUGGESTIONS
    );
  }, [threadKey, activeAnalysis]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length, sending]);

  const handleSend = async (promptText?: string) => {
    const text = (promptText ?? input).trim();
    if (!text || sending) return;

    setError(null);
    if (!promptText) setInput('');

    const userTurn: ChatTurn = {
      role: 'user',
      content: text,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };
    const nextTurns = [...messages, userTurn];
    onUpdateThread(threadKey, nextTurns);
    setSending(true);

    try {
      const res = await sendChatMessage({
        message: text,
        analysisId: activeAnalysis ? activeAnalysis.analysis_id : null,
        history: messages,
      });

      const assistantTurn: ChatTurn = {
        role: 'assistant',
        content: res.reply,
        retrieved_topics: res.retrieved_topics,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };
      onUpdateThread(threadKey, [...nextTurns, assistantTurn]);
      if (res.suggested_questions?.length) {
        setSuggestions(res.suggested_questions);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to reach GliomaScope Assistant.');
    } finally {
      setSending(false);
    }
  };

  const handleClear = () => {
    onUpdateThread(threadKey, []);
    setError(null);
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 flex items-center gap-2">
            <Bot className="w-6 h-6 text-cyan-600" />
            GliomaScope Educational AI Assistant
          </h1>
          <p className="text-xs sm:text-sm text-slate-500 mt-0.5">
            Gemini-powered medical &amp; XAI educator grounded in a curated neuro-oncology knowledge base (RAG)
          </p>
        </div>

        <button
          onClick={handleClear}
          disabled={messages.length === 0 || sending}
          className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border border-slate-200 bg-white hover:bg-slate-50 disabled:opacity-45 text-xs font-semibold text-slate-700 self-start sm:self-auto"
        >
          <Eraser className="w-3.5 h-3.5" />
          Clear Conversation
        </button>
      </div>

      {/* Active Analysis Context Pill */}
      <div
        className={`rounded-2xl border p-3.5 flex flex-wrap items-center justify-between gap-3 text-xs ${
          activeAnalysis
            ? 'border-cyan-200 bg-cyan-50/70 text-cyan-950'
            : 'border-slate-200 bg-white text-slate-600'
        }`}
      >
        {activeAnalysis ? (
          <>
            <div className="flex items-center gap-2.5">
              <img
                src={activeAnalysis.images.thumbnail}
                alt={activeAnalysis.filename}
                className="w-9 h-9 rounded-lg object-cover border border-cyan-200 bg-slate-950"
              />
              <div>
                <div className="font-semibold text-slate-900">
                  Linked MRI Context: {activeAnalysis.filename}{' '}
                  <span className="font-mono text-[11px] text-cyan-700">#{activeAnalysis.analysis_id}</span>
                </div>
                <div className="text-[11px] text-slate-600">
                  {activeAnalysis.verdict} • {(activeAnalysis.confidence * 100).toFixed(1)}% score •{' '}
                  {activeAnalysis.trust.status}
                </div>
              </div>
            </div>
            <span className="px-2.5 py-1 rounded-full bg-white border border-cyan-200 text-cyan-800 font-semibold text-[11px]">
              Context Isolated to This Scan
            </span>
          </>
        ) : (
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-cyan-600" />
            <span>
              <span className="font-semibold text-slate-800">General Educational Mode:</span> Ask about brain tumors,
              MRI sequences, or upload an MRI to ask scan-specific questions.
            </span>
          </div>
        )}
      </div>

      {/* Gemini API Key Warning if Unconfigured */}
      {health && !health.gemini_configured && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-900 flex items-start gap-2.5">
          <AlertCircle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold">Gemini API Key Not Configured:</span> Set{' '}
            <code className="font-mono bg-amber-100 px-1 rounded">GEMINI_API_KEY</code> inside{' '}
            <code className="font-mono bg-amber-100 px-1 rounded">backend/.env</code> and restart the backend server
            to activate live assistant responses.
          </div>
        </div>
      )}

      {/* Chat Container */}
      <div className="clinical-card flex flex-col h-[540px] overflow-hidden">
        {/* Messages */}
        <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-4 bg-slate-50/40">
          {messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-center max-w-lg mx-auto space-y-3">
              <div className="w-12 h-12 rounded-2xl bg-gradient-to-br from-cyan-600 to-teal-600 text-white flex items-center justify-center shadow-sm">
                <Bot className="w-6 h-6" />
              </div>
              <h2 className="text-base font-bold text-slate-900">
                {activeAnalysis
                  ? `Ask About "${activeAnalysis.filename}"`
                  : 'Welcome to GliomaScope Assistant'}
              </h2>
              <p className="text-xs sm:text-sm text-slate-600 leading-relaxed">
                I explain MRI predictions, Grad-CAM++ &amp; Occlusion heatmaps, uncertainty metrics, Trust Triage
                status, and general brain tumor education in plain language.
              </p>
            </div>
          ) : (
            messages.map((turn, idx) => (
              <div
                key={idx}
                className={`flex items-start gap-3 ${turn.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                {turn.role === 'assistant' && (
                  <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-cyan-600 to-teal-600 text-white flex items-center justify-center shrink-0 mt-0.5">
                    <Bot className="w-4 h-4" />
                  </div>
                )}

                <div
                  className={`max-w-[85%] sm:max-w-[75%] rounded-2xl px-4 py-3 text-xs sm:text-sm shadow-xs ${
                    turn.role === 'user'
                      ? 'bg-navy-900 text-white rounded-tr-sm'
                      : 'bg-white border border-slate-200 text-slate-800 rounded-tl-sm'
                  }`}
                >
                  {turn.role === 'assistant' ? (
                    <div className="prose-assistant">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>{turn.content}</ReactMarkdown>
                    </div>
                  ) : (
                    <p className="whitespace-pre-wrap leading-relaxed">{turn.content}</p>
                  )}

                  {turn.role === 'assistant' && turn.retrieved_topics && turn.retrieved_topics.length > 0 && (
                    <div className="mt-2.5 pt-2 border-t border-slate-100 flex flex-wrap items-center gap-1.5">
                      <span className="text-[10px] font-semibold text-slate-400 inline-flex items-center gap-1">
                        <BookOpen className="w-3 h-3" /> Sources:
                      </span>
                      {turn.retrieved_topics.map((topic) => (
                        <span
                          key={topic}
                          className="text-[10px] px-2 py-0.5 rounded-full bg-slate-100 text-slate-600 font-medium"
                        >
                          {topic}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                {turn.role === 'user' && (
                  <div className="w-8 h-8 rounded-xl bg-slate-200 text-slate-700 flex items-center justify-center shrink-0 mt-0.5">
                    <User className="w-4 h-4" />
                  </div>
                )}
              </div>
            ))
          )}

          {sending && (
            <div className="flex items-start gap-3">
              <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-cyan-600 to-teal-600 text-white flex items-center justify-center shrink-0">
                <Bot className="w-4 h-4" />
              </div>
              <div className="bg-white border border-slate-200 rounded-2xl rounded-tl-sm px-4 py-3 flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-full bg-cyan-500 animate-bounce" />
                <span className="w-2 h-2 rounded-full bg-cyan-500 animate-bounce [animation-delay:150ms]" />
                <span className="w-2 h-2 rounded-full bg-cyan-500 animate-bounce [animation-delay:300ms]" />
              </div>
            </div>
          )}

          {error && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800 flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          <div ref={bottomRef} />
        </div>

        {/* Suggested Prompts */}
        <div className="px-4 py-2.5 border-t border-slate-100 bg-white flex items-center gap-2 overflow-x-auto">
          <span className="text-[11px] font-semibold text-slate-400 shrink-0">Suggested:</span>
          {suggestions.map((q) => (
            <button
              key={q}
              disabled={sending}
              onClick={() => handleSend(q)}
              className="shrink-0 px-3 py-1.5 rounded-full bg-slate-100 hover:bg-cyan-50 hover:text-cyan-800 border border-slate-200 hover:border-cyan-200 text-xs font-medium text-slate-700 transition-colors"
            >
              {q}
            </button>
          ))}
        </div>

        {/* Input Form */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSend();
          }}
          className="p-3 sm:p-4 border-t border-slate-200 bg-white space-y-2"
        >
          <div className="flex items-center gap-2">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={
                activeAnalysis
                  ? `Ask about ${activeAnalysis.filename}, Grad-CAM++, trust status, or brain tumors…`
                  : 'Ask about Glioma, Meningioma, MRI sequences, or Explainable AI…'
              }
              className="flex-1 rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-cyan-500/30 focus:border-cyan-500"
            />
            <button
              type="submit"
              disabled={!input.trim() || sending}
              className="inline-flex items-center justify-center gap-1.5 px-4 py-2.5 rounded-xl bg-gradient-to-r from-cyan-600 to-teal-600 hover:from-cyan-500 hover:to-teal-500 disabled:opacity-45 text-white font-semibold text-sm transition-all"
            >
              <Send className="w-4 h-4" />
              <span className="hidden sm:inline">Send</span>
            </button>
          </div>
          <div className="text-[11px] text-slate-400 text-center">
            Educational AI assistant only — does not diagnose conditions, confirm cancer, or prescribe treatment.
          </div>
        </form>
      </div>
    </div>
  );
};
