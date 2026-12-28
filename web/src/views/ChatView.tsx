import { useState, useRef, useEffect } from "react";
import {
  ArrowUp,
  CheckCircle2,
  AlertTriangle,
  Clock,
  Sparkles,
  Wrench,
  Code2,
  ShieldCheck,
  Loader2,
  ChevronRight,
} from "lucide-react";
import type { ChatResponse, TracedNumber } from "../types";
import { ProvenanceAnswer } from "../components/ProvenanceAnswer";

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  response?: ChatResponse;
  error?: boolean;
}

const SAMPLE_PROMPTS = [
  "What planner overrides are recorded for SKU-G-10 in 2026-02?",
  "List overrides for SKU-G-04 in 2026-01 and compare 2025-11-01 vs 2025-12-01 forecast over 8 weeks.",
  "Calculate 58 * 45.",
  "Show me real customer purchase history for SKU-G-01.",
];

export function ChatView() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [activeResp, setActiveResp] = useState<ChatResponse | null>(null);
  const [highlightedNum, setHighlightedNum] = useState<TracedNumber | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function sendQuestion(q: string) {
    const trimmed = q.trim();
    if (!trimmed || loading) return;
    setInput("");
    setMessages((prev) => [
      ...prev,
      { id: crypto.randomUUID(), role: "user", content: trimmed },
    ]);
    setLoading(true);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: trimmed }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Request failed");
      }
      const data: ChatResponse = await res.json();
      setMessages((prev) => [
        ...prev,
        {
          id: data.request_id,
          role: "assistant",
          content: data.answer,
          response: data,
        },
      ]);
      setActiveResp(data);
      setHighlightedNum(null);
    } catch (e: any) {
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: `Backend error: ${e.message}. Make sure the FastAPI server is running on port 8000.`,
          error: true,
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="flex h-full overflow-hidden">
      {/* Main Chat Column */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 px-6 border-b border-[#1d2028] flex items-center justify-between shrink-0">
          <div>
            <h1 className="text-[15px] font-semibold tracking-tight">Planner Co-Pilot</h1>
            <p className="text-[11.5px] text-[#7c8496]">
              Two-turn tool-grounded answers · Qwen2.5-3B-Instruct-4bit + SFT v3
            </p>
          </div>
          {messages.length > 0 && (
            <button
              onClick={() => {
                setMessages([]);
                setActiveResp(null);
                setHighlightedNum(null);
              }}
              className="text-xs text-[#8b93a5] hover:text-white px-2.5 py-1.5 rounded-md border border-[#232732] hover:border-[#343a4a] transition-colors cursor-pointer"
            >
              Clear chat
            </button>
          )}
        </header>

        {/* Scrollable Message Thread */}
        <div className="flex-1 overflow-y-auto px-6 py-6">
          {messages.length === 0 ? (
            <div className="max-w-2xl mx-auto pt-12">
              <div className="w-10 h-10 rounded-xl bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center mb-5">
                <Sparkles className="w-5 h-5 text-emerald-400" />
              </div>
              <h2 className="text-2xl font-semibold tracking-tight text-white mb-2">
                Ask anything about your planning data
              </h2>
              <p className="text-sm text-[#8b93a5] mb-8 leading-relaxed">
                Every number in a Co-Pilot answer is traced directly back to a validated
                DuckDB tool call. Click any highlighted number to inspect its source path.
              </p>

              <div className="grid sm:grid-cols-2 gap-3">
                {SAMPLE_PROMPTS.map((q) => (
                  <button
                    key={q}
                    onClick={() => sendQuestion(q)}
                    className="group text-left p-4 rounded-xl bg-[#111318] border border-[#1e222b] hover:border-[#323848] hover:bg-[#151820] transition-all cursor-pointer"
                  >
                    <p className="text-[13px] text-[#d5d9e2] leading-snug mb-2">{q}</p>
                    <span className="inline-flex items-center gap-1 text-[11px] font-medium text-[#6f7789] group-hover:text-emerald-400 transition-colors">
                      Run query <ChevronRight className="w-3 h-3" />
                    </span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="max-w-3xl mx-auto space-y-6">
              {messages.map((m) => (
                <div
                  key={m.id}
                  className={m.role === "user" ? "flex justify-end" : "flex justify-start"}
                >
                  {m.role === "user" ? (
                    <div className="max-w-[80%] px-4 py-2.5 rounded-2xl bg-[#1c202a] border border-[#282d3b] text-[14px] text-white">
                      {m.content}
                    </div>
                  ) : m.error ? (
                    <div className="w-full px-4 py-3 rounded-xl bg-rose-500/10 border border-rose-500/25 text-sm text-rose-200">
                      {m.content}
                    </div>
                  ) : (
                    <div
                      onClick={() => m.response && setActiveResp(m.response)}
                      className={`w-full p-4 rounded-2xl border transition-colors cursor-pointer ${
                        activeResp?.request_id === m.response?.request_id
                          ? "bg-[#12151c] border-[#2e3545]"
                          : "bg-[#0f1116] border-[#1d2028] hover:border-[#292f3d]"
                      }`}
                    >
                      <ProvenanceAnswer
                        text={m.content}
                        traced={m.response?.traced_numbers ?? []}
                        onSelectNumber={(t) => {
                          if (m.response) setActiveResp(m.response);
                          setHighlightedNum(t);
                        }}
                      />

                      {m.response && (
                        <div className="mt-3 pt-3 border-t border-[#1c2029] flex flex-wrap items-center gap-2 text-[11.5px]">
                          <span
                            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border ${
                              m.response.explain.ungrounded_numbers.length === 0
                                ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/25"
                                : "bg-rose-500/10 text-rose-300 border-rose-500/25"
                            }`}
                          >
                            {m.response.explain.ungrounded_numbers.length === 0 ? (
                              <CheckCircle2 className="w-3 h-3" />
                            ) : (
                              <AlertTriangle className="w-3 h-3" />
                            )}
                            {m.response.explain.ungrounded_numbers.length === 0
                              ? "Grounded"
                              : `${m.response.explain.ungrounded_numbers.length} ungrounded`}
                          </span>
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#171a22] text-[#a5adbf] border border-[#242936] tabular-nums">
                            <ShieldCheck className="w-3 h-3 text-sky-400" />
                            Quality {m.response.explain.score.toFixed(2)}/5
                          </span>
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#171a22] text-[#a5adbf] border border-[#242936]">
                            <Wrench className="w-3 h-3 text-[#7c8496]" />
                            {m.response.tool_calls.length} call
                            {m.response.tool_calls.length === 1 ? "" : "s"}
                          </span>
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#171a22] text-[#8b93a5] border border-[#242936] tabular-nums">
                            <Clock className="w-3 h-3" />
                            {m.response.latency_ms.toFixed(0)} ms
                          </span>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              ))}

              {loading && (
                <div className="flex items-center gap-2.5 text-sm text-[#8b93a5] px-2">
                  <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
                  Executing planning tools & verifying numeric provenance…
                </div>
              )}
              <div ref={endRef} />
            </div>
          )}
        </div>

        {/* Composer */}
        <div className="px-6 pb-5 pt-3 border-t border-[#1d2028] shrink-0">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendQuestion(input);
            }}
            className="max-w-3xl mx-auto relative flex items-center"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask about forecasts, version diffs, overrides, promos, inventory, or calc…"
              className="w-full h-12 pl-4 pr-12 rounded-xl bg-[#111318] border border-[#232732] focus:border-emerald-500/50 focus:outline-none text-[14px] text-white placeholder-[#5f6778] transition-colors"
            />
            <button
              type="submit"
              disabled={!input.trim() || loading}
              className="absolute right-2 w-8 h-8 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:bg-[#232732] disabled:text-[#5f6778] text-[#07120e] flex items-center justify-center transition-colors cursor-pointer disabled:cursor-not-allowed"
            >
              <ArrowUp className="w-4 h-4" />
            </button>
          </form>
        </div>
      </div>

      {/* Right Explainability Inspector */}
      <aside className="w-[380px] border-l border-[#1d2028] bg-[#0d0f14] flex flex-col shrink-0 overflow-hidden hidden lg:flex">
        <div className="h-14 px-5 border-b border-[#1d2028] flex items-center gap-2 shrink-0">
          <Code2 className="w-4 h-4 text-emerald-400" />
          <span className="text-[13px] font-semibold">Explainability Inspector</span>
        </div>

        {!activeResp ? (
          <div className="flex-1 flex items-center justify-center p-6 text-center text-[13px] text-[#6f7789]">
            Run a query or click an assistant response to inspect tool calls,
            rubric scores, and number-level provenance.
          </div>
        ) : (
          <div className="flex-1 overflow-y-auto p-5 space-y-5">
            {/* Score breakdown */}
            <section>
              <div className="flex items-baseline justify-between mb-2">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#7c8496]">
                  Explanation Quality
                </h3>
                <span className="font-mono text-sm font-semibold text-white tabular-nums">
                  {activeResp.explain.score.toFixed(2)} / 5.00
                </span>
              </div>
              <div className="space-y-2">
                {[
                  ["Grounding", activeResp.explain.breakdown.grounding, 2.0],
                  ["Tool fit", activeResp.explain.breakdown.tool_fit, 1.5],
                  ["Clarity", activeResp.explain.breakdown.clarity, 1.0],
                  ["Abstention fit", activeResp.explain.breakdown.abstention_fit, 0.5],
                ].map(([label, val, max]) => (
                  <div key={label as string}>
                    <div className="flex justify-between text-[11.5px] mb-1">
                      <span className="text-[#a5adbf]">{label}</span>
                      <span className="font-mono text-[#d5d9e2] tabular-nums">
                        {(val as number).toFixed(2)} / {(max as number).toFixed(1)}
                      </span>
                    </div>
                    <div className="h-1.5 rounded-full bg-[#1a1e28] overflow-hidden">
                      <div
                        className="h-full rounded-full bg-emerald-500 transition-all"
                        style={{
                          width: `${Math.min(100, ((val as number) / (max as number)) * 100)}%`,
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </section>

            {/* Number provenance */}
            <section>
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#7c8496] mb-2">
                Number Provenance ({activeResp.traced_numbers.length})
              </h3>
              {activeResp.traced_numbers.length === 0 ? (
                <p className="text-xs text-[#6f7789]">No numeric claims in this answer.</p>
              ) : (
                <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1">
                  {activeResp.traced_numbers.map((t, i) => {
                    const isActive =
                      highlightedNum?.token === t.token && highlightedNum?.value === t.value;
                    return (
                      <div
                        key={`${t.token}-${i}`}
                        className={`p-2 rounded-lg border text-[11.5px] ${
                          isActive
                            ? "border-emerald-500/60 bg-emerald-500/10"
                            : "border-[#1d212b] bg-[#12151c]"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono font-medium text-white tabular-nums">
                            {t.token}
                          </span>
                          <span
                            className={`text-[10.5px] font-medium ${
                              t.grounded ? "text-emerald-400" : "text-rose-400"
                            }`}
                          >
                            {t.grounded ? "Grounded" : "Ungrounded"}
                          </span>
                        </div>
                        {t.sources.length > 0 && (
                          <div className="mt-1 font-mono text-[10.5px] text-[#7c8496] break-all">
                            {t.sources[0]}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </section>

            {/* Tool calls */}
            <section>
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#7c8496] mb-2">
                Tool Calls ({activeResp.tool_calls.length})
              </h3>
              {activeResp.tool_calls.length === 0 ? (
                <div className="text-xs text-[#8b93a5] p-3 rounded-lg bg-[#12151c] border border-[#1d212b]">
                  No tool calls invoked (refusal / clarification).
                </div>
              ) : (
                <pre className="text-[11px] font-mono leading-relaxed text-[#cfd5e2] p-3 rounded-lg bg-[#12151c] border border-[#1d212b] overflow-x-auto">
                  {JSON.stringify(activeResp.tool_calls, null, 2)}
                </pre>
              )}
            </section>

            {/* Raw tool outputs */}
            {activeResp.tool_outputs.length > 0 && (
              <section>
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#7c8496] mb-2">
                  Executed Tool Outputs
                </h3>
                <pre className="text-[10.5px] font-mono leading-relaxed text-[#9ca4b7] p-3 rounded-lg bg-[#12151c] border border-[#1d212b] overflow-x-auto max-h-64">
                  {JSON.stringify(activeResp.tool_outputs, null, 2)}
                </pre>
              </section>
            )}
          </div>
        )}
      </aside>
    </div>
  );
}
