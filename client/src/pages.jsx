import React from "react";
import { Loader, Card, Stat, Bars, Trend, fmt } from "./components.jsx";

const EXP = "/api/exploration";

export function Overview() {
  return (
    <Loader path={EXP}>
      {(d) => {
        const s = d.summary;
        return (
          <>
            <div className="stats">
              <Stat label="Thefts analysed" value={fmt(s.rows)} sub={`${s.year_min}–${s.year_max}`} />
              <Stat label="Bikes recovered" value={fmt(s.recovered)} sub={`${fmt(s.recovery_rate, 2)}% of all thefts`} />
              <Stat label="Median bike cost" value={"$" + fmt(s.median_cost)} sub={`${fmt(s.missing_cost_pct, 1)}% of costs missing`} />
              <Stat label="Peak month / hour" value={`${s.peak_month} · ${s.peak_hour}:00`} />
              <Stat label="Top neighbourhood" value={s.top_hood} />
              <Stat label="Top premises" value={s.top_premises} sub={`${fmt(s.top_premises_pct, 0)}% of thefts`} />
            </div>
            <div className="grid">
              <Card title="Outcome of reported thefts"
                    note="Very few bikes are recovered, so the two classes are heavily imbalanced - the model must handle this.">
                <Bars data={d.status} color="var(--blue)" />
              </Card>
              <Card title="Correlation of number columns with recovery"
                    note="All values are close to 0: no single number column predicts recovery on its own.">
                <Bars data={d.correlation_with_recovered} horizontal color="var(--purple)" decimals={2} />
              </Card>
            </div>
          </>
        );
      }}
    </Loader>
  );
}

export function When() {
  return (
    <Loader path={EXP}>
      {(d) => (
        <div className="grid">
          <Card title="Thefts per year" note="Complete years only.">
            <Trend data={d.by_year} />
          </Card>
          <Card title="Thefts by month"><Bars data={d.by_month} color="var(--blue)" labels={false} /></Card>
          <Card title="Thefts by day of week"><Bars data={d.by_dow} color="var(--teal)" labels={false} /></Card>
          <Card title="Thefts by hour"><Bars data={d.by_hour} color="var(--purple)" labels={false} /></Card>
        </div>
      )}
    </Loader>
  );
}

export function Where() {
  return (
    <Loader path={EXP}>
      {(d) => (
        <div className="grid">
          <Card title="Top 15 neighbourhoods for bike theft">
            <Bars data={[...d.top_hoods].reverse()} horizontal color="var(--blue)" />
          </Card>
          <Card title="Where bikes are stolen (premises type)">
            <Bars data={[...d.premises].reverse()} horizontal color="var(--orange)" />
          </Card>
        </div>
      )}
    </Loader>
  );
}

export function Bikes() {
  return (
    <Loader path={EXP}>
      {(d) => (
        <div className="grid">
          <Card title="Bike type"><Bars data={[...d.bike_types].reverse()} horizontal color="var(--blue)" /></Card>
          <Card title="Bike cost" note="Number of thefts by cost (log scale bins, in dollars; $0 / unknown excluded).">
            <Bars data={d.cost_hist} color="var(--green)" labels={false} />
          </Card>
          <Card title="Top 12 bike makes"><Bars data={[...d.top_makes].reverse()} horizontal color="var(--purple)" /></Card>
          <Card title="Top 12 bike colours"><Bars data={[...d.top_colours].reverse()} horizontal color="var(--grey)" /></Card>
        </div>
      )}
    </Loader>
  );
}

export function Recovery() {
  return (
    <Loader path={EXP}>
      {(d) => {
        const r = d.recovery;
        const note = "Bars above the red line are recovered more often than average. Small groups (<20 thefts) are left out.";
        const props = { suffix: "%", color: "var(--green)", refLine: r.overall, refLabel: `overall ${fmt(r.overall, 2)}%` };
        return (
          <>
            <p className="note intro">{note}</p>
            <div className="grid">
              <Card title="Recovery rate by premises type"><Bars data={r.premises} {...props} /></Card>
              <Card title="Recovery rate by bike type"><Bars data={r.bike_type} {...props} /></Card>
              <Card title="Recovery rate by cost range"><Bars data={r.cost_band} {...props} /></Card>
              <Card title="Recovery rate by year"><Bars data={r.year} {...props} /></Card>
            </div>
          </>
        );
      }}
    </Loader>
  );
}
