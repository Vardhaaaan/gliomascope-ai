import React, { useCallback, useEffect, useState } from 'react';
import { Menu } from 'lucide-react';
import {
  deleteHistoryItem,
  fetchHealth,
  fetchHistory,
  fetchHistoryDetail,
} from './api/client';
import { AboutProject } from './components/AboutProject';
import { AiAssistantPanel } from './components/AiAssistantPanel';
import { ExplainableAiPanel } from './components/ExplainableAiPanel';
import { HistoryDashboard } from './components/HistoryDashboard';
import { LandingOverview } from './components/LandingOverview';
import { MriUploadSection } from './components/MriUploadSection';
import { ResultsDashboard } from './components/ResultsDashboard';
import { Sidebar } from './components/Sidebar';
import { TrustDashboard } from './components/TrustDashboard';
import {
  AnalysisResult,
  ChatTurn,
  HealthResponse,
  HistoryItem,
  NavSection,
} from './types/analysis';

export const App: React.FC = () => {
  const [section, setSection] = useState<NavSection>('overview');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [activeAnalysis, setActiveAnalysis] = useState<AnalysisResult | null>(null);
  const [historyItems, setHistoryItems] = useState<HistoryItem[]>([]);
  const [chatThreads, setChatThreads] = useState<Record<string, ChatTurn[]>>({});

  const refreshHealthAndHistory = useCallback(async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
    } catch {
      // Backend might still be starting up
    }
    try {
      const hist = await fetchHistory();
      setHistoryItems(hist);
    } catch {
      // Ignore if backend unavailable
    }
  }, []);

  useEffect(() => {
    refreshHealthAndHistory();
  }, [refreshHealthAndHistory]);

  const handleAnalysisComplete = async (result: AnalysisResult) => {
    setActiveAnalysis(result);
    setSection('results');
    try {
      const hist = await fetchHistory();
      setHistoryItems(hist);
    } catch {
      // Non-blocking
    }
  };

  const handleReopenAnalysis = async (analysisId: string) => {
    try {
      const detail = await fetchHistoryDetail(analysisId);
      setActiveAnalysis(detail);
      setSection('results');
    } catch (err) {
      console.error('Failed to reopen analysis:', err);
    }
  };

  const handleDeleteHistory = async (analysisId: string) => {
    try {
      await deleteHistoryItem(analysisId);
      setHistoryItems((prev) => prev.filter((item) => item.analysis_id !== analysisId));
      if (activeAnalysis?.analysis_id === analysisId) {
        setActiveAnalysis(null);
      }
      setChatThreads((prev) => {
        const copy = { ...prev };
        delete copy[analysisId];
        return copy;
      });
    } catch (err) {
      console.error('Failed to delete analysis:', err);
    }
  };

  const handleUpdateThread = (threadKey: string, turns: ChatTurn[]) => {
    setChatThreads((prev) => ({ ...prev, [threadKey]: turns }));
  };

  return (
    <div className="min-h-screen flex bg-[#F4F8FC] text-[#0F172A]">
      <Sidebar
        activeSection={section}
        onSelect={setSection}
        activeAnalysis={activeAnalysis}
        health={health}
        mobileOpen={mobileNavOpen}
        onCloseMobile={() => setMobileNavOpen(false)}
      />

      <div className="flex-1 flex flex-col min-w-0">
        {/* Mobile Top Bar */}
        <header className="lg:hidden sticky top-0 z-30 bg-white/90 backdrop-blur-md border-b border-slate-200 px-4 py-3 flex items-center justify-between">
          <button
            onClick={() => setMobileNavOpen(true)}
            className="p-2 -ml-2 rounded-lg text-slate-700 hover:bg-slate-100"
            aria-label="Open navigation menu"
          >
            <Menu className="w-5 h-5" />
          </button>
          <span className="font-bold text-slate-900 text-sm">
            GliomaScope <span className="text-cyan-600">AI</span>
          </span>
          <div className="w-8" />
        </header>

        {/* Main Workspace Canvas */}
        <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
          {section === 'overview' && <LandingOverview onNavigate={setSection} />}
          {section === 'analyze' && (
            <MriUploadSection health={health} onAnalysisComplete={handleAnalysisComplete} />
          )}
          {section === 'results' && (
            <ResultsDashboard analysis={activeAnalysis} onNavigate={setSection} />
          )}
          {section === 'xai' && (
            <ExplainableAiPanel analysis={activeAnalysis} onNavigate={setSection} />
          )}
          {section === 'trust' && (
            <TrustDashboard analysis={activeAnalysis} onNavigate={setSection} />
          )}
          {section === 'assistant' && (
            <AiAssistantPanel
              activeAnalysis={activeAnalysis}
              health={health}
              threads={chatThreads}
              onUpdateThread={handleUpdateThread}
            />
          )}
          {section === 'history' && (
            <HistoryDashboard
              items={historyItems}
              activeAnalysisId={activeAnalysis?.analysis_id ?? null}
              onReopen={handleReopenAnalysis}
              onDelete={handleDeleteHistory}
              onNavigate={setSection}
            />
          )}
          {section === 'about' && <AboutProject health={health} />}
        </main>
      </div>
    </div>
  );
};

export default App;
