import { useMemo, useState } from "react";
import { GitBranch, X } from "lucide-react";

const STATUS_STYLE = {
  EXECUTED: {
    accent: "bg-[#15803d]",
    badge: "border-[#bbf7d0] bg-[#f0fdf4] text-[#15803d]",
    stroke: "#15803d",
    label: "Executed",
  },
  CACHE_HIT: {
    accent: "bg-[#0071e3]",
    badge: "border-[#bfdbfe] bg-[#eff6ff] text-[#0071e3]",
    stroke: "#0071e3",
    label: "Cache Hit",
  },
  SKIPPED: {
    accent: "bg-[#d2d2d7]",
    badge: "border-[#d2d2d7] bg-[#f5f5f7] text-[#6e6e73]",
    stroke: "#aeaeb2",
    label: "Skipped",
  },
  SLOT_BLOCKED: {
    accent: "bg-[#b45309]",
    badge: "border-[#fde68a] bg-[#fffbeb] text-[#b45309]",
    stroke: "#b45309",
    label: "Slot Blocked",
  },
  ESCALATED: {
    accent: "bg-[#b91c1c]",
    badge: "border-[#fecaca] bg-[#fef2f2] text-[#b91c1c]",
    stroke: "#b91c1c",
    label: "Escalated",
  },
};

function resolveVisualStatus(node, trace, cacheLookup) {
  if (!trace) return "SKIPPED";
  if (trace.status === "SKIPPED") return "SKIPPED";
  if (trace.status === "ESCALATED" || node.id === "heavy_escalation") {
    return "ESCALATED";
  }
  if (node.node_type === "CACHE_LOOKUP") {
    if (cacheLookup?.hit) return "CACHE_HIT";
    if (cacheLookup?.blocked_by_slot_verifier) return "SLOT_BLOCKED";
  }
  if (trace.status === "FAILED") return "SLOT_BLOCKED";
  return "EXECUTED";
}

export default function DagVisualizer({ ir, nodeTraces, cacheLookup }) {
  const [selectedNodeId, setSelectedNodeId] = useState(null);

  const layout = useMemo(() => {
    if (!ir?.selected_plan?.nodes?.length) {
      return { nodes: [], edges: [], width: 760, height: 180 };
    }

    const traceMap = new Map((nodeTraces || []).map((t) => [t.node_id, t]));
    const baseNodes = [...ir.selected_plan.nodes];

    const existingIds = new Set(baseNodes.map((n) => n.id));
    let lastId = baseNodes[baseNodes.length - 1]?.id;
    for (const t of nodeTraces || []) {
      if (!existingIds.has(t.node_id)) {
        baseNodes.push({
          id: t.node_id,
          node_type: t.node_type,
          depends_on: lastId ? [lastId] : [],
          model_tier: t.metadata?.model_used || null,
          thinking_setting: t.metadata?.thinking_param_sent
            ? JSON.stringify(t.metadata.thinking_param_sent)
            : null,
          purpose: t.detail,
        });
        existingIds.add(t.node_id);
        lastId = t.node_id;
      }
    }

    const depthMap = new Map();
    for (const node of baseNodes) {
      if (!node.depends_on?.length) {
        depthMap.set(node.id, 0);
      } else {
        const maxParent = Math.max(...node.depends_on.map((d) => depthMap.get(d) ?? 0));
        depthMap.set(node.id, maxParent + 1);
      }
    }

    const colBuckets = new Map();
    for (const node of baseNodes) {
      const col = depthMap.get(node.id) ?? 0;
      if (!colBuckets.has(col)) colBuckets.set(col, []);
      colBuckets.get(col).push(node);
    }

    const maxCols = Math.max(...depthMap.values(), 0) + 1;
    const maxRows = Math.max(...[...colBuckets.values()].map((b) => b.length), 1);

    const cardW = 198;
    const cardH = 100;
    const gapX = 48;
    const gapY = 24;
    const padX = 24;
    const padY = 28;

    const positioned = [];
    const posMap = new Map();

    for (const [col, bucket] of colBuckets.entries()) {
      const colHeight = bucket.length * cardH + (bucket.length - 1) * gapY;
      const totalH = maxRows * cardH + (maxRows - 1) * gapY;
      const startY = padY + (totalH - colHeight) / 2;

      bucket.forEach((node, rowIdx) => {
        const x = padX + col * (cardW + gapX);
        const y = startY + rowIdx * (cardH + gapY);
        const trace = traceMap.get(node.id);
        const visualStatus = resolveVisualStatus(node, trace, cacheLookup);
        const item = { node, trace, visualStatus, x, y, w: cardW, h: cardH };
        positioned.push(item);
        posMap.set(node.id, item);
      });
    }

    const edges = [];
    for (const item of positioned) {
      for (const depId of item.node.depends_on || []) {
        const src = posMap.get(depId);
        if (!src) continue;
        const srcCol = depthMap.get(depId) ?? 0;
        const dstCol = depthMap.get(item.node.id) ?? 0;
        const skipsColumn = dstCol - srcCol > 1 && Math.abs(src.y - item.y) < 10;
        edges.push({
          id: `${depId}->${item.node.id}`,
          x1: src.x + src.w,
          y1: src.y + src.h / 2,
          x2: item.x,
          y2: item.y + item.h / 2,
          srcTop: src.y,
          skipsColumn,
          status: item.visualStatus,
        });
      }
    }

    return {
      nodes: positioned,
      edges,
      width: Math.max(760, padX * 2 + maxCols * cardW + Math.max(0, maxCols - 1) * gapX),
      height: Math.max(176, padY * 2 + maxRows * cardH + Math.max(0, maxRows - 1) * gapY),
    };
  }, [ir, nodeTraces, cacheLookup]);

  const activeDetail = useMemo(
    () => layout.nodes.find((n) => n.node.id === selectedNodeId) || null,
    [layout.nodes, selectedNodeId]
  );

  if (!ir) return null;

  return (
    <div className="rounded-2xl border border-[#d2d2d7] bg-white p-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <GitBranch className="h-4 w-4 text-[#0071e3]" strokeWidth={1.5} />
          <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-[#1d1d1f]">
            Compiled Execution Graph
          </h3>
          <span className="rounded-full border border-[#d2d2d7] bg-[#f5f5f7] px-2.5 py-0.5 font-mono text-[11px] font-medium text-[#1d1d1f]">
            {ir.selected_plan.plan_id}
          </span>
          <span className="font-mono text-xs text-[#6e6e73]">
            U(P) = {ir.selected_plan.utility_score.toFixed(4)}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          {["EXECUTED", "CACHE_HIT", "SLOT_BLOCKED", "ESCALATED", "SKIPPED"].map((k) => (
            <span
              key={k}
              className={`rounded-full border px-2 py-0.5 font-medium ${STATUS_STYLE[k].badge}`}
            >
              {STATUS_STYLE[k].label}
            </span>
          ))}
        </div>
      </div>

      <div className="overflow-x-auto rounded-xl border border-[#e5e5ea] bg-[#fafafa] p-2">
        <div className="relative" style={{ width: layout.width, height: layout.height }}>
          <svg
            width={layout.width}
            height={layout.height}
            className="pointer-events-none absolute inset-0"
          >
            <defs>
              <marker
                id="apple-arrow"
                markerWidth="7"
                markerHeight="7"
                refX="6"
                refY="3.5"
                orient="auto"
              >
                <path d="M0,1 L6,3.5 L0,6 Z" fill="#86868b" />
              </marker>
            </defs>
            {layout.edges.map((e) => {
              const stroke = e.status === "SKIPPED" ? "#d2d2d7" : "#86868b";
              let pathD;
              if (e.skipsColumn) {
                const midX = (e.x1 + e.x2) / 2;
                const arcY = Math.max(6, e.srcTop - 24);
                pathD = `M ${e.x1} ${e.y1 - 16} Q ${midX} ${arcY}, ${e.x2 - 3} ${e.y2 - 16}`;
              } else {
                const cx1 = e.x1 + (e.x2 - e.x1) * 0.45;
                const cx2 = e.x2 - (e.x2 - e.x1) * 0.45;
                pathD = `M ${e.x1} ${e.y1} C ${cx1} ${e.y1}, ${cx2} ${e.y2}, ${e.x2 - 3} ${e.y2}`;
              }
              return (
                <path
                  key={e.id}
                  d={pathD}
                  fill="none"
                  stroke={stroke}
                  strokeWidth={1.5}
                  strokeDasharray={e.status === "SKIPPED" ? "4 4" : undefined}
                  markerEnd="url(#apple-arrow)"
                />
              );
            })}
          </svg>

          {layout.nodes.map(({ node, trace, visualStatus, x, y, w, h }) => {
            const st = STATUS_STYLE[visualStatus];
            const isSelected = selectedNodeId === node.id;
            const thinkingDisplay = trace?.metadata?.thinking_param_sent
              ? Object.entries(trace.metadata.thinking_param_sent)
                  .map(([k, v]) => `${k}=${v}`)
                  .join(", ")
              : node.thinking_setting || null;

            return (
              <button
                key={node.id}
                type="button"
                onClick={() => setSelectedNodeId(isSelected ? null : node.id)}
                style={{ left: x, top: y, width: w, height: h }}
                className={`absolute overflow-hidden rounded-xl border bg-white text-left shadow-[0_1px_2px_rgba(0,0,0,0.04)] transition ${
                  visualStatus === "SKIPPED"
                    ? "border-dashed border-[#d2d2d7] opacity-65"
                    : "border-[#d2d2d7] hover:border-[#86868b]"
                } ${isSelected ? "ring-2 ring-[#0071e3]" : ""}`}
              >
                <div className={`h-full w-1 absolute left-0 top-0 ${st.accent}`} />
                <div className="flex h-full flex-col justify-between p-3 pl-3.5">
                  <div className="flex items-center justify-between gap-1">
                    <span className="truncate font-mono text-[11px] font-semibold text-[#1d1d1f]">
                      {node.node_type}
                    </span>
                    <span
                      className={`rounded-full border px-1.5 py-0.2 text-[9px] font-medium ${st.badge}`}
                    >
                      {st.label}
                    </span>
                  </div>

                  <div className="truncate font-mono text-[10px] text-[#6e6e73]">
                    {trace?.metadata?.model_used || node.model_tier || node.id}
                  </div>

                  <div className="flex items-center justify-between gap-1 font-mono text-[10px]">
                    <span className="text-[#1d1d1f]">
                      {trace ? `${trace.latency_ms.toFixed(1)} ms` : "0.0 ms"}
                    </span>
                    {thinkingDisplay && (
                      <span className="truncate rounded-md bg-[#f5f5f7] px-1.5 py-0.5 text-[9px] text-[#6e6e73]">
                        {thinkingDisplay}
                      </span>
                    )}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {activeDetail && (
        <div className="mt-3 rounded-xl border border-[#d2d2d7] bg-[#f5f5f7] p-3.5 text-xs">
          <div className="mb-1.5 flex items-center justify-between">
            <span className="font-mono font-semibold text-[#1d1d1f]">
              Node Trace · {activeDetail.node.id} ({activeDetail.node.node_type})
            </span>
            <button
              type="button"
              onClick={() => setSelectedNodeId(null)}
              className="rounded-full p-1 text-[#6e6e73] hover:bg-white hover:text-[#1d1d1f]"
            >
              <X className="h-3.5 w-3.5" strokeWidth={1.5} />
            </button>
          </div>
          <p className="text-[#1d1d1f]">{activeDetail.trace?.detail || activeDetail.node.purpose}</p>
          {activeDetail.trace?.metadata && Object.keys(activeDetail.trace.metadata).length > 0 && (
            <pre className="mt-2 max-h-40 overflow-auto rounded-lg border border-[#d2d2d7] bg-white p-2.5 font-mono text-[11px] text-[#1d1d1f]">
              {JSON.stringify(activeDetail.trace.metadata, null, 2)}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
