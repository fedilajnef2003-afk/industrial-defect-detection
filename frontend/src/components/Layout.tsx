import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  Activity,
  BarChart3,
  Bell,
  ChevronLeft,
  ChevronRight,
  Cpu,
  GitCompare,
  History,
  LayoutDashboard,
  Menu,
  Plus,
  RefreshCw,
  ScanSearch,
  Search,
  Settings,
  X,
} from "lucide-react";
import type { HealthResponse, HistoryItem } from "../types/api";

export type PageId =
  | "dashboard"
  | "inspect"
  | "compare"
  | "history"
  | "performance"
  | "settings";

interface LayoutProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  onGlobalSearch: (query: string) => void;
  onRefresh: () => void;
  health: HealthResponse | null;
  healthError: string | null;
  recentAlerts: HistoryItem[];
  children: ReactNode;
}

const NAV_ITEMS: Array<{
  id: PageId;
  label: string;
  shortDesc: string;
  icon: typeof LayoutDashboard;
}> = [
  { id: "dashboard", label: "Dashboard", shortDesc: "Overview & live KPIs", icon: LayoutDashboard },
  { id: "inspect", label: "AI Inspection", shortDesc: "Single-part visual QC", icon: ScanSearch },
  { id: "compare", label: "Model Comparison", shortDesc: "3-way benchmark", icon: GitCompare },
  { id: "history", label: "Inspection History", shortDesc: "SQLite audit log", icon: History },
  { id: "performance", label: "Model Performance", shortDesc: "ML evaluation analytics", icon: BarChart3 },
  { id: "settings", label: "Settings", shortDesc: "System & preferences", icon: Settings },
];

const PAGE_TITLES: Record<PageId, string> = {
  dashboard: "Dashboard",
  inspect: "AI Inspection",
  compare: "Model Comparison",
  history: "Inspection History",
  performance: "Model Performance",
  settings: "Settings",
};

export function Layout({
  activePage,
  onNavigate,
  onGlobalSearch,
  onRefresh,
  health,
  healthError,
  recentAlerts,
  children,
}: LayoutProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [searchValue, setSearchValue] = useState("");
  const [notifOpen, setNotifOpen] = useState(false);
  const notifRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onClickOutside = (e: MouseEvent) => {
      if (notifRef.current && !notifRef.current.contains(e.target as Node)) {
        setNotifOpen(false);
      }
    };
    document.addEventListener("mousedown", onClickOutside);
    return () => document.removeEventListener("mousedown", onClickOutside);
  }, []);

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const q = searchValue.trim();
    if (!q) return;
    onGlobalSearch(q);
  };

  const defectiveAlerts = recentAlerts.filter((a) => a.is_defective).slice(0, 5);

  const renderSidebarContent = (isMobile = false) => (
    <div className="flex flex-col h-full bg-[#0B1120] text-slate-200 select-none">
      {/* Brand */}
      <div
        className={`h-16 px-4 border-b border-slate-800/80 flex items-center ${
          collapsed && !isMobile ? "justify-center" : "justify-between"
        }`}
      >
        <button
          type="button"
          onClick={() => {
            onNavigate("dashboard");
            setMobileOpen(false);
          }}
          className="flex items-center gap-3 min-w-0 cursor-pointer"
        >
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-blue-500 to-blue-700 flex items-center justify-center shrink-0 shadow-sm shadow-blue-900/50 ring-1 ring-white/15">
            <ScanSearch className="w-4.5 h-4.5 text-white" />
          </div>
          {(!collapsed || isMobile) && (
            <div className="text-left min-w-0">
              <div className="text-sm font-semibold tracking-tight text-white truncate">
                VisionQC AI
              </div>
              <div className="text-[11px] text-slate-400 truncate">
                Industrial Quality AI
              </div>
            </div>
          )}
        </button>

        {isMobile ? (
          <button
            type="button"
            onClick={() => setMobileOpen(false)}
            className="p-1.5 rounded-lg text-slate-400 hover:bg-slate-800 hover:text-white cursor-pointer"
            aria-label="Close navigation"
          >
            <X className="w-4 h-4" />
          </button>
        ) : !collapsed ? (
          <button
            type="button"
            onClick={() => setCollapsed(true)}
            className="p-1.5 rounded-lg text-slate-400 hover:bg-slate-800/80 hover:text-white transition-colors cursor-pointer"
            title="Collapse sidebar"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>
        ) : null}
      </div>

      {/* Navigation Links */}
      <div className="flex-1 overflow-y-auto px-3 py-4 space-y-1">
        {(!collapsed || isMobile) && (
          <div className="px-2.5 pb-1.5 text-[10px] font-semibold uppercase tracking-widest text-slate-500">
            Workspace
          </div>
        )}
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activePage === item.id;
          return (
            <button
              key={item.id}
              type="button"
              title={collapsed && !isMobile ? item.label : undefined}
              onClick={() => {
                onNavigate(item.id);
                setMobileOpen(false);
              }}
              className={`group relative w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-[13px] font-medium transition-all duration-150 cursor-pointer ${
                active
                  ? "bg-blue-600/15 text-white ring-1 ring-blue-500/30"
                  : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-100"
              } ${collapsed && !isMobile ? "justify-center px-2" : ""}`}
            >
              {active && (
                <span className="absolute left-0 top-2 bottom-2 w-0.5 rounded-r bg-blue-500" />
              )}
              <Icon
                className={`w-4 h-4 shrink-0 transition-colors ${
                  active ? "text-blue-400" : "text-slate-400 group-hover:text-slate-200"
                }`}
              />
              {(!collapsed || isMobile) && <span className="truncate">{item.label}</span>}
            </button>
          );
        })}

        {collapsed && !isMobile && (
          <button
            type="button"
            onClick={() => setCollapsed(false)}
            className="w-full mt-3 p-2 rounded-lg text-slate-400 hover:bg-slate-800/80 hover:text-white flex items-center justify-center cursor-pointer"
            title="Expand sidebar"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
        )}
      </div>

      {/* System Status & Operator Footer */}
      <div className="p-3 border-t border-slate-800/80 space-y-2.5">
        {(!collapsed || isMobile) ? (
          <>
            <div className="rounded-lg bg-slate-900/90 border border-slate-800 p-3 text-xs space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-slate-400 flex items-center gap-1.5 text-[11px]">
                  <Activity className="w-3.5 h-3.5" />
                  Inference Engine
                </span>
                {health ? (
                  <span className="inline-flex items-center gap-1.5 text-emerald-400 text-[11px] font-medium">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                    Online
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 text-rose-400 text-[11px] font-medium">
                    <span className="w-1.5 h-1.5 rounded-full bg-rose-400" />
                    Offline
                  </span>
                )}
              </div>
              {health ? (
                <div className="flex items-center justify-between text-[11px] text-slate-300">
                  <span className="text-slate-500 flex items-center gap-1">
                    <Cpu className="w-3 h-3" />
                    {health.cuda_available
                      ? health.gpu_name.replace("NVIDIA GeForce ", "")
                      : "CPU Mode"}
                  </span>
                  <span className="font-mono text-slate-400">
                    {health.loaded_models.length}/{health.available_checkpoints} RAM
                  </span>
                </div>
              ) : (
                <p className="text-[11px] text-rose-300/90 truncate" title={healthError ?? undefined}>
                  {healthError || "Start FastAPI on :8000"}
                </p>
              )}
            </div>

            <div className="flex items-center gap-2.5 px-2 py-1">
              <div className="w-8 h-8 rounded-full bg-gradient-to-br from-slate-700 to-slate-800 border border-slate-600/60 flex items-center justify-center text-xs font-semibold text-white shrink-0">
                QA
              </div>
              <div className="min-w-0 flex-1">
                <div className="text-xs font-medium text-slate-100 truncate">
                  Quality Engineer
                </div>
                <div className="text-[11px] text-slate-500 truncate">MVTec AD Station</div>
              </div>
            </div>
          </>
        ) : (
          <div className="flex flex-col items-center gap-2 py-1">
            <span
              className={`w-2.5 h-2.5 rounded-full ${
                health ? "bg-emerald-400" : "bg-rose-400"
              }`}
              title={health ? `Online (${health.gpu_name})` : "Backend Offline"}
            />
            <div className="w-8 h-8 rounded-full bg-slate-800 border border-slate-700 flex items-center justify-center text-[11px] font-semibold text-slate-200">
              QA
            </div>
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-[#F8FAFC] text-slate-900">
      {/* Desktop Sidebar */}
      <aside
        className={`hidden lg:block shrink-0 sticky top-0 h-screen transition-all duration-200 border-r border-slate-800/80 ${
          collapsed ? "w-[72px]" : "w-64"
        }`}
      >
        {renderSidebarContent(false)}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-50 lg:hidden bg-slate-950/60 backdrop-blur-xs flex"
          onClick={() => setMobileOpen(false)}
        >
          <div className="w-64 h-full shadow-2xl" onClick={(e) => e.stopPropagation()}>
            {renderSidebarContent(true)}
          </div>
        </div>
      )}

      {/* Right Main Shell */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Navigation Bar */}
        <header className="sticky top-0 z-30 h-16 bg-white/85 backdrop-blur-md border-b border-slate-200/90 px-4 sm:px-6 flex items-center justify-between gap-3">
          {/* Left: Mobile Menu + Breadcrumb */}
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="lg:hidden p-2 rounded-lg text-slate-600 hover:bg-slate-100 cursor-pointer"
              aria-label="Open navigation"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 text-xs text-slate-400">
                <span className="hidden sm:inline">VisionQC AI</span>
                <span className="hidden sm:inline">/</span>
                <span className="text-slate-900 font-semibold text-sm truncate">
                  {PAGE_TITLES[activePage]}
                </span>
              </div>
            </div>
          </div>

          {/* Right: Search + Refresh + Alerts + Primary CTA */}
          <div className="flex items-center gap-2 sm:gap-2.5">
            <form onSubmit={handleSearchSubmit} className="hidden md:block relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={searchValue}
                onChange={(e) => setSearchValue(e.target.value)}
                placeholder="Search history by filename..."
                className="w-52 lg:w-64 pl-8 pr-3 py-1.5 rounded-lg border border-slate-200 bg-slate-50/80 text-xs text-slate-800 placeholder:text-slate-400 focus:outline-none focus:bg-white focus:border-blue-500 focus:ring-2 focus:ring-blue-500/15 transition-all"
              />
            </form>

            <button
              type="button"
              onClick={onRefresh}
              className="p-2 rounded-lg border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 hover:text-slate-900 transition-colors cursor-pointer"
              title="Refresh live data"
              aria-label="Refresh live data"
            >
              <RefreshCw className="w-4 h-4" />
            </button>

            {/* Notifications Popover */}
            <div className="relative" ref={notifRef}>
              <button
                type="button"
                onClick={() => setNotifOpen((o) => !o)}
                className="relative p-2 rounded-lg border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 hover:text-slate-900 transition-colors cursor-pointer"
                title="Recent defect alerts"
                aria-label="Recent defect alerts"
              >
                <Bell className="w-4 h-4" />
                {defectiveAlerts.length > 0 && (
                  <span className="absolute top-1.5 right-1.5 w-2 h-2 rounded-full bg-rose-500 ring-2 ring-white" />
                )}
              </button>

              {notifOpen && (
                <div className="absolute right-0 mt-2 w-80 bg-white rounded-xl border border-slate-200 shadow-xl shadow-slate-900/10 overflow-hidden z-40">
                  <div className="px-4 py-3 border-b border-slate-100 flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-900">
                      Recent Defect Alerts
                    </span>
                    <span className="text-[11px] font-mono text-rose-600 bg-rose-50 px-2 py-0.5 rounded-full">
                      {defectiveAlerts.length} flagged
                    </span>
                  </div>
                  <div className="max-h-72 overflow-y-auto divide-y divide-slate-100">
                    {defectiveAlerts.length === 0 ? (
                      <div className="p-6 text-center text-xs text-slate-500">
                        No defective alerts in recent inspections.
                      </div>
                    ) : (
                      defectiveAlerts.map((a) => (
                        <button
                          key={a.id}
                          type="button"
                          onClick={() => {
                            setNotifOpen(false);
                            onNavigate("history");
                          }}
                          className="w-full px-4 py-2.5 text-left hover:bg-slate-50 flex items-center justify-between gap-2 cursor-pointer"
                        >
                          <div className="min-w-0">
                            <div className="text-xs font-medium text-slate-800 truncate">
                              {a.filename}
                            </div>
                            <div className="text-[11px] text-slate-500 capitalize">
                              {a.category.replace("_", " ")} • {a.model}
                            </div>
                          </div>
                          <span className="text-[11px] font-mono font-semibold text-rose-600 shrink-0">
                            {a.anomaly_score.toFixed(2)}
                          </span>
                        </button>
                      ))
                    )}
                  </div>
                </div>
              )}
            </div>

            {activePage !== "inspect" && (
              <button
                type="button"
                onClick={() => onNavigate("inspect")}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-blue-600 text-xs font-semibold text-white hover:bg-blue-700 shadow-xs shadow-blue-600/20 transition-colors cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">New Inspection</span>
              </button>
            )}
          </div>
        </header>

        {/* Page Content */}
        <main className="flex-1 min-w-0">
          <div
            key={activePage}
            className="animate-page-enter max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8 py-6"
          >
            {children}
          </div>
        </main>
      </div>
    </div>
  );
}
