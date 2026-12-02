import { useCallback, useEffect, useRef, useState } from "react";
import { fetchHealth, fetchHistory } from "./api/client";
import { Layout, type PageId } from "./components/Layout";
import { ToastContainer, type ToastKind, type ToastMessage } from "./components/Toast";
import { ComparePage } from "./pages/ComparePage";
import { DashboardPage } from "./pages/DashboardPage";
import { HistoryPage } from "./pages/HistoryPage";
import { InspectPage } from "./pages/InspectPage";
import { PerformancePage } from "./pages/PerformancePage";
import { SettingsPage } from "./pages/SettingsPage";
import type { HealthResponse, HistoryItem } from "./types/api";

export function App() {
  const [activePage, setActivePage] = useState<PageId>("dashboard");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [recentAlerts, setRecentAlerts] = useState<HistoryItem[]>([]);
  const [refreshKey, setRefreshKey] = useState(0);
  const [historySearch, setHistorySearch] = useState("");
  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const toastIdRef = useRef(1);

  const notify = useCallback((kind: ToastKind, title: string, description?: string) => {
    const id = toastIdRef.current++;
    setToasts((prev) => [...prev.slice(-3), { id, kind, title, description }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4200);
  }, []);

  const dismissToast = useCallback((id: number) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const pollStatus = useCallback(async () => {
    try {
      const [h, hist] = await Promise.all([fetchHealth(), fetchHistory({ limit: 10 })]);
      setHealth(h);
      setHealthError(null);
      setRecentAlerts(hist.items);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : "Backend unreachable");
    }
  }, []);

  useEffect(() => {
    pollStatus();
    const id = window.setInterval(pollStatus, 15000);
    return () => window.clearInterval(id);
  }, [pollStatus]);

  const handleGlobalRefresh = () => {
    setRefreshKey((k) => k + 1);
    pollStatus();
    notify("info", "Data refreshed", "Synced latest metrics and inspection history.");
  };

  const handleGlobalSearch = (query: string) => {
    setHistorySearch(query);
    setActivePage("history");
  };

  const handleInspectionDone = () => {
    setRefreshKey((k) => k + 1);
    pollStatus();
  };

  return (
    <>
      <Layout
        activePage={activePage}
        onNavigate={setActivePage}
        onGlobalSearch={handleGlobalSearch}
        onRefresh={handleGlobalRefresh}
        health={health}
        healthError={healthError}
        recentAlerts={recentAlerts}
      >
        {activePage === "dashboard" && (
          <DashboardPage refreshKey={refreshKey} onNavigate={setActivePage} />
        )}
        {activePage === "inspect" && (
          <InspectPage onNotify={notify} onInspectionComplete={handleInspectionDone} />
        )}
        {activePage === "compare" && (
          <ComparePage onNotify={notify} onComparisonComplete={handleInspectionDone} />
        )}
        {activePage === "history" && (
          <HistoryPage
            refreshKey={refreshKey}
            initialSearch={historySearch}
            onNotify={notify}
          />
        )}
        {activePage === "performance" && <PerformancePage refreshKey={refreshKey} />}
        {activePage === "settings" && <SettingsPage health={health} onNotify={notify} />}
      </Layout>

      <ToastContainer toasts={toasts} onDismiss={dismissToast} />
    </>
  );
}

export default App;
