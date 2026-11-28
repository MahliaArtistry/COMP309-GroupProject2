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
              <Stat label="Victim theft reports analysed" value={fmt(s.rows)}
                    sub={`of ${fmt(s.raw_rows)} police records, ${s.year_min}–${s.year_max}`} />
              <Stat label="Bikes recovered" value={fmt(s.recovered)} sub={`${fmt(s.recovery_rate, 2)}% of thefts`} />
              <Stat label="Leaky records removed" value={fmt(s.removed_leaky)}
                    sub="police already had the bike" />
              <Stat label="Median bike cost" value={"$" + fmt(s.median_cost)} sub={`${fmt(s.missing_cost_pct, 1)}% unknown or $0`} />
              <Stat label="Peak month / hour" value={`${s.peak_month} · ${s.peak_hour}:00`} sub="hour ignores default 00:00 / 12:00" />
              <Stat label="Top neighbourhood" value={s.top_hood} sub={`${s.top_premises}: ${fmt(s.top_premises_pct, 0)}% of thefts`} />
            </div>
            <div className="grid">
              <Card title="From the raw police file to the modelling data"
                    note="Each step removes rows that would mislead the model. See the Cleaning tab for why.">
                <Bars data={d.funnel} horizontal color="var(--teal)" />
              </Card>
              <Card title="Outcome of the theft reports we model"
                    note="Fewer than 1 in 100 bikes is recovered, so the two classes are heavily imbalanced.">
                <Bars data={d.status} color="var(--blue)" />
              </Card>
              <Card title="Correlation of each number column with recovery" wide
                    note="Training rows only. Every value is close to 0: no single column predicts recovery on its own.">
                <Bars data={d.correlation_with_recovered} horizontal color="var(--purple)" decimals={3} />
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
          <Card title="Thefts by hour"
                note="The spikes at 00:00 and 12:00 are default times entered when the real time was unknown; the model gets a flag for them.">
            <Bars data={d.by_hour} color="var(--purple)" labels={false} />
          </Card>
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
          <Card title="Bike cost" note="Cleaned cost: $0 and blank counted as unknown, values above $15,000 capped.">
            <Bars data={d.cost_hist} color="var(--green)" labels={false} />
          </Card>
          <Card title="Top 12 bike brands (after cleaning)"
                note="Brand spellings and codes were merged (e.g. GI and GIANT); 'Other' and unknown are left out.">
            <Bars data={[...d.top_makes].reverse()} horizontal color="var(--purple)" />
          </Card>
          <Card title="Top 12 main colours (after cleaning)" note="Colour codes turned into names; the main colour of two-colour bikes.">
            <Bars data={[...d.top_colours].reverse()} horizontal color="var(--grey)" />
          </Card>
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
        const note = "Bars to the right of the red line are recovered more often than average. Groups with fewer than 20 thefts are left out. Small groups move a lot by chance: the Statistics tab tests which differences are real.";
        const props = { suffix: "%", color: "var(--green)", refLine: r.overall, refLabel: `overall ${fmt(r.overall, 2)}%` };
        return (
          <>
            <p className="note intro">{note}</p>
            <div className="grid">
              <Card title="Recovery rate: reported the same day vs later"><Bars data={r.same_day} {...props} /></Card>
              <Card title="Recovery rate by cost range"><Bars data={r.cost_band} {...props} /></Card>
              <Card title="Recovery rate by premises type"><Bars data={r.premises} {...props} /></Card>
              <Card title="Recovery rate by bike type"><Bars data={r.bike_type} {...props} /></Card>
              <Card title="Recovery rate by year" wide><Bars data={r.year} {...props} /></Card>
            </div>
          </>
        );
      }}
    </Loader>
  );
}
