import React, { useState } from "react";
import { Loader, Card, Stat, Bars, Table, fmt, pct } from "./components.jsx";
import { dash } from "./api.js";

// Model B: next month's number of thefts per neighbourhood (clean/08_hotspots.py, Poisson regression)
function Forecast({ h }) {
  const [q, setQ] = useState("");
  const t = h.test;
  const rows = h.forecast.filter((r) => r.NEIGHBOURHOOD.toLowerCase().includes(q.toLowerCase()));
  const hotspots = h.forecast.filter((r) => r.risk_level.startsWith("Hotspot")).length;
  return (
    <>
      <div className="stats">
        <Stat label="Forecast month" value={h.month} sub={`${h.model} · ${fmt(h.forecast.length)} neighbourhoods`} />
        <Stat label="Thefts caught by the top 10%" value={pct(t["hotspot capture"])}
              sub={`best possible ${pct(t["best possible capture"])} · random 10%`} />
        <Stat label="Average error" value={`${fmt(t.MAE, 2)} thefts`} sub="per neighbourhood per month (test months)" />
        <Stat label="Rank correlation" value={fmt(t["rank correlation"], 2)} sub="forecast vs real order of neighbourhoods" />
      </div>
      <div className="grid">
        <Card title={`Top 15 neighbourhoods - forecast thefts in ${h.month}`}
              note={`Orange = flagged hotspot (top 10%, ${hotspots} neighbourhoods). A count of thefts: busy areas with many parked bikes rank high.`}>
          <Bars data={h.forecast.slice(0, 15).map((r) => ({ label: r.NEIGHBOURHOOD, value: r.forecast, hot: r.risk_level }))}
                horizontal decimals={1} color="var(--blue)" highlight={(r) => r.hot.startsWith("Hotspot")} labelWidth={280} />
        </Card>
        <Card title="How it was tested"
              note="Every feature uses only earlier months. Trained 2015-20, chosen on 2021-22, then the choice was frozen and tested once on Jan 2023 - Aug 2026 (44 months).">
          <Table rows={[
            ["Flagged 10% of neighbourhoods hold", pct(t["hotspot capture"], 1) + " of thefts"],
            ["Best possible (perfect forecast)", pct(t["best possible capture"], 1)],
            ["Random choice of 10%", "10%"],
            ["Average error (MAE)", fmt(t.MAE, 2) + " thefts"],
            ["Poisson deviance", fmt(t["Poisson deviance"], 3)],
          ]} cols={[{ name: "Test result", get: (r) => r[0] }, { name: "Value", get: (r) => r[1] }]} />
        </Card>
        <Card wide title="Every neighbourhood" note="Type to search.">
          <div className="toolbar">
            <input className="search" placeholder="Search neighbourhood…" value={q} onChange={(e) => setQ(e.target.value)} />
            <span className="small">{rows.length} shown</span>
          </div>
          <div className="tall">
            <Table rows={rows} best={(r) => r.risk_level.startsWith("Hotspot")} cols={[
              { name: "Rank", get: (r) => r.rank },
              { name: "Neighbourhood", get: (r) => r.NEIGHBOURHOOD },
              { name: "Forecast thefts", get: (r) => fmt(r.forecast, 1) },
              { name: "Avg last 12 months", get: (r) => fmt(r.avg_last_12_months, 1) },
              { name: "Same month last year", get: (r) => fmt(r.same_month_last_year) },
              { name: "Level", get: (r) => r.risk_level },
            ]} />
          </div>
        </Card>
      </div>
    </>
  );
}

export default function Hotspots() {
  return <Loader path={dash("hotspots")}>{(h) => <Forecast h={h} />}</Loader>;
}
