import React from "react";
import {
  ResponsiveContainer, BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, LabelList, ReferenceLine,
} from "recharts";
import { useApi } from "./api.js";

export const fmt = (n, d = 0) =>
  n == null ? "-" : Number(n).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });

// Loads an endpoint and shows a loading / error message until the data is ready.
export function Loader({ path, children }) {
  const { data, error } = useApi(path);
  if (error) return <div className="notice error">{error}</div>;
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

export function Stat({ label, value, sub }) {
  return (
    <div className="stat">
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}

const grid = <CartesianGrid strokeDasharray="3 3" stroke="var(--grid)" />;

// Bar chart. horizontal = long names go on the left. data = [{name, value}]
export function Bars({ data, horizontal, color = "var(--blue)", suffix = "", height, refLine, refLabel, labels, decimals }) {
  const h = height ?? (horizontal ? Math.max(220, data.length * 28 + 40) : 300);
  const dp = decimals ?? (suffix ? 2 : 0);   // digits after the decimal point
  const tip = (v) => [fmt(v, dp) + suffix, ""];
  return (
    <ResponsiveContainer width="100%" height={h}>
      <BarChart data={data} layout={horizontal ? "vertical" : "horizontal"}
                margin={{ top: 16, right: horizontal ? 56 : 12, left: horizontal ? 8 : 0, bottom: 4 }}>
        {grid}
        {horizontal ? (
          <>
            <XAxis type="number" tickFormatter={(v) => fmt(v, dp)} />
            <YAxis type="category" dataKey="name" width={230} tick={{ fontSize: 12 }} />
          </>
        ) : (
          <>
            <XAxis dataKey="name" tick={{ fontSize: 12 }} interval={0} angle={data.length > 8 ? -35 : 0}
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
          {labels !== false && (
            <LabelList dataKey="value" position={horizontal ? "right" : "top"} fontSize={11}
                       formatter={(v) => fmt(v, dp) + suffix} />
          )}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function Trend({ data, color = "var(--blue)" }) {
  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={data} margin={{ top: 16, right: 16, left: 0, bottom: 4 }}>
        {grid}
        <XAxis dataKey="name" />
        <YAxis tickFormatter={(v) => fmt(v)} />
        <Tooltip formatter={(v) => [fmt(v), "Thefts"]} />
        <Line isAnimationActive={false} type="monotone" dataKey="value" stroke={color} strokeWidth={2.5} dot={{ r: 3 }} />
      </LineChart>
    </ResponsiveContainer>
  );
}
