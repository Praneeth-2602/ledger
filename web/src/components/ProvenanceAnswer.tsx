import React from "react";
import type { TracedNumber } from "../types";

const NUM_RE = /(-?\d[\d,]*(?:\.\d+)?(?:\s*%)?)/g;

interface Props {
  text: string;
  traced: TracedNumber[];
  onSelectNumber?: (t: TracedNumber) => void;
}

/**
 * Renders assistant text with subtle inline provenance chips on every number.
 * Green = grounded in tool output; Red = ungrounded.
 */
export function ProvenanceAnswer({ text, traced, onSelectNumber }: Props) {
  if (!traced.length) {
    return <p className="text-[14.5px] leading-relaxed text-[#e8eaee]">{text}</p>;
  }

  const parts: React.ReactNode[] = [];
  let lastIndex = 0;
  let traceIdx = 0;

  for (const match of text.matchAll(NUM_RE)) {
    const idx = match.index ?? 0;
    const token = match[0];
    if (idx > lastIndex) {
      parts.push(<span key={`t-${lastIndex}`}>{text.slice(lastIndex, idx)}</span>);
    }
    const entry = traced[traceIdx];
    traceIdx += 1;

    if (entry) {
      const grounded = entry.grounded;
      const tip = grounded
        ? `Grounded: ${entry.sources.join(", ")}`
        : "Ungrounded — not found in tool outputs";
      parts.push(
        <button
          key={`n-${idx}`}
          type="button"
          title={tip}
          onClick={() => onSelectNumber?.(entry)}
          className={`inline-flex items-baseline px-1.5 py-0.5 mx-0.5 rounded font-mono text-[13px] tabular-nums border transition-colors cursor-pointer ${
            grounded
              ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/25 hover:bg-emerald-500/20"
              : "bg-rose-500/10 text-rose-300 border-rose-500/30 hover:bg-rose-500/20"
          }`}
        >
          {token}
        </button>
      );
    } else {
      parts.push(<span key={`u-${idx}`}>{token}</span>);
    }
    lastIndex = idx + token.length;
  }

  if (lastIndex < text.length) {
    parts.push(<span key={`t-end`}>{text.slice(lastIndex)}</span>);
  }

  return <div className="text-[14.5px] leading-relaxed text-[#e8eaee]">{parts}</div>;
}
