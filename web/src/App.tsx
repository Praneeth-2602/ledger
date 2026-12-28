import { useEffect, useState } from "react";
import { MessageSquare, Database, BarChart3, Layers } from "lucide-react";
import { ChatView } from "./views/ChatView";
import { DataView } from "./views/DataView";
import { EvalsView } from "./views/EvalsView";
import type { HealthResponse } from "./types";

type Tab = "chat" | "data" | "evals";

export function App() {
  const [tab, setTab] = useState<Tab>("chat");
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    const check = () =>
      fetch("/api/health")
        .then((r) => r.json())
        .then(setHealth)
        .catch(() => setHealth(null));
    check();
    const id = setInterval(check, 10000);
    return () => clearInterval(id);
  }, []);

  const navItems: { id: Tab; label: string; icon: typeof MessageSquare }[] = [
    { id: "chat", label: "Co-Pilot", icon: MessageSquare },
    { id: "data", label: "Data & Upload", icon: Database },
    { id: "evals", label: "Evaluations", icon: BarChart3 },
  ];

  return (
    <div className="h-screen w-screen flex bg-[#0a0b0e] text-[#f4f5f7] overflow-hidden">
      {/* Sidebar */}
      <aside className="w-[228px] border-r border-[#1d2028] bg-[#0c0e13] flex flex-col shrink-0">
        <div className="h-14 px-4 border-b border-[#1d2028] flex items-center gap-2.5">
          <div className="w-7 h-7 rounded-lg bg-emerald-500/15 border border-emerald-500/30 flex items-center justify-center">
            <Layers className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="leading-tight">
            <div className="text-[13.5px] font-semibold tracking-tight">Ledger</div>
            <div className="text-[10.5px] text-[#6f7789]">Planner Co-Pilot</div>
          </div>
        </div>

        <nav className="p-2.5 space-y-1 flex-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setTab(item.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-[13px] font-medium transition-colors cursor-pointer ${
                  active
                    ? "bg-[#171b24] text-white border border-[#262c3a]"
                    : "text-[#8b93a5] hover:text-white hover:bg-[#12151c] border border-transparent"
                }`}
              >
                <Icon className={`w-4 h-4 ${active ? "text-emerald-400" : ""}`} />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="p-3.5 m-2.5 rounded-xl bg-[#11141c] border border-[#1d212b] text-[11px] space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[#7c8496]">API Status</span>
            <span className="inline-flex items-center gap-1.5 font-medium">
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  health?.status === "ok" ? "bg-emerald-400" : "bg-rose-400"
                }`}
              />
              {health?.status === "ok" ? "Online" : "Offline"}
            </span>
          </div>
          <div className="flex items-center justify-between text-[#6f7789]">
            <span>Adapter</span>
            <span className="font-mono text-[#a5adbf]">sft_v3</span>
          </div>
          <div className="flex items-center justify-between text-[#6f7789]">
            <span>Model</span>
            <span className="font-mono text-[#a5adbf]">
              {health?.model_loaded ? "Loaded" : "Lazy"}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 h-full overflow-hidden">
        {tab === "chat" && <ChatView />}
        {tab === "data" && <DataView />}
        {tab === "evals" && <EvalsView />}
      </main>
    </div>
  );
}
export default App;
