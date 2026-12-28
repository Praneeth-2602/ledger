import { useEffect, useState } from "react";
import { Database, UploadCloud, CheckCircle2, AlertCircle } from "lucide-react";
import type { TablePreview, TableSummary, UploadResponse } from "../types";

export function DataView() {
  const [tables, setTables] = useState<TableSummary[]>([]);
  const [selected, setSelected] = useState<string>("");
  const [preview, setPreview] = useState<TablePreview | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadMsg, setUploadMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [customTable, setCustomTable] = useState("");
  const [dragActive, setDragActive] = useState(false);

  async function refreshTables() {
    const res = await fetch("/api/tables");
    if (!res.ok) return;
    const data = await res.json();
    setTables(data.tables || []);
    if (!selected && data.tables?.length) {
      setSelected(data.tables[0].name);
    }
  }

  useEffect(() => {
    refreshTables();
  }, []);

  useEffect(() => {
    if (!selected) return;
    fetch(`/api/tables/${encodeURIComponent(selected)}?limit=50`)
      .then((r) => r.json())
      .then(setPreview)
      .catch(() => setPreview(null));
  }, [selected]);

  async function handleFile(file: File) {
    setUploading(true);
    setUploadMsg(null);
    const form = new FormData();
    form.append("file", file);
    if (customTable.trim()) {
      form.append("table_name", customTable.trim());
    }
    try {
      const res = await fetch("/api/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      const okData = data as UploadResponse;
      setUploadMsg({
        ok: true,
        text: `Loaded ${okData.filename} into DuckDB table "${okData.table_name}" (${okData.total_rows.toLocaleString()} rows).`,
      });
      setCustomTable("");
      await refreshTables();
      setSelected(okData.table_name);
    } catch (e: any) {
      setUploadMsg({ ok: false, text: e.message });
    } finally {
      setUploading(false);
    }
  }

  return (
    <div className="h-full overflow-y-auto px-8 py-6 space-y-6">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Data Explorer & Upload</h1>
          <p className="text-sm text-[#8b93a5] mt-0.5">
            Inspect DuckDB planning tables or stage new CSV / Parquet datasets safely.
          </p>
        </div>
      </div>

      {/* Upload Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragActive(false);
          const f = e.dataTransfer.files?.[0];
          if (f) handleFile(f);
        }}
        className={`rounded-2xl border border-dashed p-6 transition-colors ${
          dragActive
            ? "border-emerald-400 bg-emerald-500/5"
            : "border-[#2a2f3d] bg-[#101218]"
        }`}
      >
        <div className="flex flex-col sm:flex-row sm:items-center gap-4 justify-between">
          <div className="flex items-center gap-3.5">
            <div className="w-10 h-10 rounded-xl bg-[#181c26] border border-[#262b38] flex items-center justify-center shrink-0">
              <UploadCloud className="w-5 h-5 text-emerald-400" />
            </div>
            <div>
              <div className="text-sm font-medium text-white">
                Upload CSV or Parquet file
              </div>
              <div className="text-xs text-[#7c8496]">
                Saved to <code className="font-mono text-[#a5adbf]">data/uploads/</code> and staged as{" "}
                <code className="font-mono text-[#a5adbf]">uploaded_*</code> in DuckDB
              </div>
            </div>
          </div>
          <div className="flex items-center gap-2.5">
            <input
              type="text"
              value={customTable}
              onChange={(e) => setCustomTable(e.target.value)}
              placeholder="Optional table name"
              className="h-9 px-3 rounded-lg bg-[#0b0d12] border border-[#242936] text-xs text-white placeholder-[#5f6778] focus:outline-none focus:border-emerald-500/50"
            />
            <label className="h-9 px-4 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-[#07120e] text-xs font-semibold inline-flex items-center cursor-pointer transition-colors">
              {uploading ? "Uploading…" : "Choose file"}
              <input
                type="file"
                accept=".csv,.parquet"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleFile(f);
                  e.target.value = "";
                }}
              />
            </label>
          </div>
        </div>

        {uploadMsg && (
          <div
            className={`mt-4 flex items-center gap-2 text-xs px-3 py-2 rounded-lg border ${
              uploadMsg.ok
                ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-300"
                : "bg-rose-500/10 border-rose-500/25 text-rose-300"
            }`}
          >
            {uploadMsg.ok ? (
              <CheckCircle2 className="w-4 h-4 shrink-0" />
            ) : (
              <AlertCircle className="w-4 h-4 shrink-0" />
            )}
            {uploadMsg.text}
          </div>
        )}
      </div>

      {/* Tables grid */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        {tables.map((t) => (
          <button
            key={t.name}
            onClick={() => setSelected(t.name)}
            className={`text-left p-4 rounded-xl border transition-all cursor-pointer ${
              selected === t.name
                ? "bg-[#141821] border-emerald-500/40"
                : "bg-[#101218] border-[#1d212b] hover:border-[#2d3342]"
            }`}
          >
            <div className="flex items-center gap-2 text-xs text-[#8b93a5] mb-1.5">
              <Database className="w-3.5 h-3.5 text-emerald-400" />
              <span className="font-mono truncate text-[#e2e6ef]">{t.name}</span>
            </div>
            <div className="text-lg font-semibold tabular-nums text-white">
              {t.rows.toLocaleString()}
            </div>
            <div className="text-[11px] text-[#6f7789]">{t.columns.length} columns</div>
          </button>
        ))}
      </div>

      {/* Preview Table */}
      {preview && (
        <div className="rounded-2xl border border-[#1d212b] bg-[#0f1116] overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[#1d212b] flex items-center justify-between">
            <div className="font-mono text-sm text-white">{preview.name}</div>
            <div className="text-xs text-[#7c8496] tabular-nums">
              Showing {preview.rows.length} of {preview.total_rows.toLocaleString()} rows
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-[#1d212b] bg-[#13161f]">
                  {preview.columns.map((c) => (
                    <th
                      key={c}
                      className="px-4 py-2.5 text-[11px] font-semibold uppercase tracking-wider text-[#7c8496] whitespace-nowrap font-mono"
                    >
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {preview.rows.map((row, idx) => (
                  <tr
                    key={idx}
                    className="border-b border-[#171b24] hover:bg-[#141821] transition-colors"
                  >
                    {preview.columns.map((c) => (
                      <td
                        key={c}
                        className="px-4 py-2 text-xs text-[#d5d9e2] whitespace-nowrap font-mono tabular-nums"
                      >
                        {row[c] === null || row[c] === undefined ? (
                          <span className="text-[#4e5566]">null</span>
                        ) : (
                          String(row[c])
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
