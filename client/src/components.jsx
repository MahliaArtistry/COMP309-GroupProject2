import React from "react";
import {
  ResponsiveContainer, BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, LabelList, ReferenceLine, ErrorBar, Cell,
} from "recharts";
import { useApi } from "./api.js";

export const fmt = (n, d = 0) =>
  n == null ? "-" : Number(n).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
export const pct = (v, d = 0) => (v == null ? "-" : `${fmt(v * 100, d)}%`);

// Loads an endpoint and shows a loading / error message until the data is ready.
export function Loader({ path, children }) {
  const { data, error } = useApi(path);
  if (error) return <div className="notice error">{error} (is the API running? cd pipeline, then uv run api/app.py)</div>;
  if (!data) return <div className="notice">Loading…</div>;
  return children(data);
}

export function Card({ title, note, children, wide }) {
  return (
    <section className={"card" + (wide ? " wide" : "")}>
      <h3>{title}</h3>
      {note && <p className="note">{note}</p>}
      {children}
    </section>
  );
}

export function Stat({ label, value, sub, tone }) {
  return (
    <div className={"stat" + (tone ? " " + tone : "")}>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}

const grid = <CartesianGrid strokeDasharray="3 3" stroke="var(--grid)" />;

// Bar chart. data = [{label, value}] as the API sends it. horizontal = long names go on the left.
// ci = the rows also have low / high (95% range), drawn as whiskers. highlight(row) = draw that bar in orange.
export function Bars({ data, horizontal, color = "var(--blue)", suffix = "", height, refLine, refLabel, labels,
  decimals, ci, highlight, labelWidth = 230 }) {
  const h = height ?? (horizontal ? Math.max(220, data.length * 28 + 40) : 300);
  const dp = decimals ?? (suffix ? 2 : 0);   // digits after the decimal point
  const rows = ci ? data.map((r) => ({ ...r, err: [r.value - r.low, r.high - r.value] })) : data;
  const tip = (v, _n, item) => {
    const r = item.payload;
    const range = ci ? ` (95%: ${fmt(r.low, dp)}–${fmt(r.high, dp)}${suffix})` : "";
    const count = r.n != null ? ` · ${fmt(r.k)} of ${fmt(r.n)}` : "";
    return [fmt(v, dp) + suffix + range + count, ""];
  };
  return (
    <ResponsiveContainer width="100%" height={h}>
      <BarChart data={rows} layout={horizontal ? "vertical" : "horizontal"}
                margin={{ top: 16, right: horizontal ? 56 : 12, left: horizontal ? 8 : 0, bottom: 4 }}>
        {grid}
        {horizontal ? (
          <>
            <XAxis type="number" tickFormatter={(v) => fmt(v, dp)} />
            <YAxis type="category" dataKey="label" width={labelWidth} tick={{ fontSize: 12 }} />
          </>
        ) : (
          <>
            <XAxis dataKey="label" tick={{ fontSize: 12 }} interval={0} angle={data.length > 8 ? -35 : 0}
                   textAnchor={data.length > 8 ? "end" : "middle"} height={data.length > 8 ? 70 : 30} />
            <YAxis tickFormatter={(v) => fmt(v, dp)} />
          </>
        )}
        <Tooltip formatter={tip} cursor={{ fill: "var(--hover)" }} />
        {refLine != null && (
          <ReferenceLine {...(horizontal ? { x: refLine } : { y: refLine })} stroke="var(--red)" strokeDasharray="5 4"
                         label={{ value: refLabel, fill: "var(--red)", fontSize: 12, position: "insideTopRight" }} />
        )}
        <Bar dataKey="value" fill={color} isAnimationActive={false} radius={horizontal ? [0, 4, 4, 0] : [4, 4, 0, 0]}>
          {highlight && rows.map((r, i) => <Cell key={i} fill={highlight(r) ? "var(--orange)" : color} />)}
          {ci && <ErrorBar dataKey="err" width={6} strokeWidth={1.5} stroke="var(--text)"
                           direction={horizontal ? "x" : "y"} />}
          {labels !== false && !ci && (
            <LabelList dataKey="value" position={horizontal ? "right" : "top"} fontSize={11}
                       formatter={(v) => fmt(v, dp) + suffix} />
          )}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function Trend({ data, color = "var(--blue)", name = "Thefts" }) {
  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={data} margin={{ top: 16, right: 16, left: 0, bottom: 4 }}>
        {grid}
        <XAxis dataKey="label" />
        <YAxis tickFormatter={(v) => fmt(v)} />
        <Tooltip formatter={(v) => [fmt(v), name]} />
        <Line isAnimationActive={false} type="monotone" dataKey="value" stroke={color} strokeWidth={2.5} dot={{ r: 3 }} />
      </LineChart>
    </ResponsiveContainer>
  );
}

// Numbers (1,234 · 0.632 · 22% · $800 · 1.8×) are right-aligned, text left-aligned
const isNumber = (v) => typeof v === "number" || (typeof v === "string" && /^[-\d$.,%×()–\s]+$/.test(v));

// Plain table. cols = [{name, get(row)}]; best(row) = highlight that row.
export function Table({ cols, rows, best }) {
  const align = cols.map((c) => (rows.length && isNumber(c.get(rows[0])) ? "num" : "text"));
  return (
    <div className="scroll">
      <table className="scores">
        <thead><tr>{cols.map((c, j) => <th key={c.name} className={align[j]}>{c.name}</th>)}</tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className={best?.(r) ? "best" : ""}>
              {cols.map((c, j) => <td key={c.name} className={align[j]}>{c.get(r)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// Day-of-week x hour heat map: {days, hours, values[day][hour]}
export function HeatMap({ days, hours, values }) {
  const max = Math.max(...values.flat());
  return (
    <div className="scroll">
      <table className="heat">
        <thead>
          <tr><th></th>{hours.map((h) => <th key={h}>{h}</th>)}</tr>
        </thead>
        <tbody>
          {days.map((d, i) => (
            <tr key={d}>
              <th>{d.slice(0, 3)}</th>
              {values[i].map((v, j) => (
                <td key={j} title={`${d} ${hours[j]}:00 - ${fmt(v)} thefts`}
                    style={{ background: `rgba(42, 120, 214, ${(0.08 + 0.92 * (v / max)).toFixed(3)})` }} />
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
