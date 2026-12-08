import React from "react";
import { Loader, Card, Stat, Bars, Trend, Table, HeatMap, fmt } from "./components.jsx";
import { dash } from "./api.js";


export function Overview() {
  return (
    <Loader path={dash("overview")}>
      {(d) => {
        const k = d.kpis;
        const funnel = d.funnel;
        return (
          <>
            <div className="stats">
              <Stat label="Victim theft reports analysed" value={fmt(k.theft_reports)}
                    sub={`${k.first_month} to ${k.last_month} · from ${fmt(k.raw_records)} police records`} />
              <Stat label="Bikes recovered" value={fmt(k.recovered)} sub={`${fmt(k["recovery_rate_%"], 2)}% of thefts`} />
              <Stat label="Median bike cost" value={"$" + fmt(k.median_cost)} />
              <Stat label="Peak month / hour" value={`${k.peak_month} · ${k.peak_hour}:00`} sub={`quietest: ${k.quietest_month}`} />
              <Stat label="Top neighbourhood" value={k.top_neighbourhood} sub={`${fmt(k.top_neighbourhood_thefts)} thefts`} />
              <Stat label="Top premises" value={k.top_premises} sub={`${fmt(k["top_premises_%"], 0)}% of thefts`} />
            </div>
            <div className="grid">
              <Card title="Outcome in the raw police file"
                    note="Very few bikes are recovered, so the classes are heavily imbalanced - the model must handle this.">
                <Bars data={d.status_raw} color="var(--blue)" />
              </Card>
              <Card title="From the raw file to the modelling data"
                    note="Rows left after each cleaning rule. Orange = rows removed because they leak the answer: the police already had the bike.">
                <Bars data={funnel.map((r) => ({ ...r, label: r.label.replace("removed: ", "− ") }))} horizontal
                      color="var(--blue)" highlight={(r) => r.label.includes("LEAK")} labelWidth={260} />
              </Card>
              <Card wide title="Every removed row has a written reason" note="Cleaning funnel from step 2 (pipeline/02_cleaning.py).">
                <Table rows={funnel} best={(r) => r.label.includes("LEAK")} cols={[
                  { name: "Step", get: (r) => r.label },
                  { name: "Removed", get: (r) => fmt(r.removed) },
                  { name: "Rows left", get: (r) => fmt(r.value) },
                  { name: "Recovered left", get: (r) => fmt(r.recovered) },
                  { name: "Why", get: (r) => r.why },
                ]} />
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
    <div className="grid">
      <Loader path={dash("when")}>
        {(d) => (
          <>
            <Card title="Thefts per year" note={`${d.by_year.at(-1).label} is a partial year (to August).`}>
              <Trend data={d.by_year} />
            </Card>
            <Card title="Thefts by month"><Bars data={d.by_month} color="var(--blue)" labels={false} /></Card>
            <Card title="Thefts by day of week"><Bars data={d.by_dow} color="var(--teal)" labels={false} /></Card>
            <Card title="Thefts by hour"
                  note="The spikes at 00:00 and 12:00 are default times entered when the owner did not know.">
              <Bars data={d.by_hour} color="var(--purple)" labels={false} />
            </Card>
            <Card wide title="Hour × day of week" note="Darker = more thefts. Hover a cell for the count.">
              <HeatMap {...d.hour_day} />
            </Card>
          </>
        )}
      </Loader>
      <Loader path="/api/when?top=10">
        {(w) => (
          <Card wide title="Riskiest hours of the week"
                note={`Times the average hour. Learned from ${w.learned_from}.`}>
            <Bars data={w.riskiest_hours.map((r) => ({ label: `${r.OCC_DOW} ${String(r.OCC_HOUR).padStart(2, "0")}:00`,
                                                      value: r.times_average }))}
                  horizontal color="var(--orange)" decimals={2} suffix="×" refLine={1} refLabel="average hour" />
          </Card>
        )}
      </Loader>
    </div>
  );
}

export function Where() {
  return (
    <Loader path={dash("where")}>
      {(d) => (
        <div className="grid">
          <Card title="Top 15 neighbourhoods for bike theft">
            <Bars data={d.top_neighbourhoods} horizontal color="var(--blue)" />
          </Card>
          <Card title="Where bikes are stolen (premises type)">
            <Bars data={d.premises} horizontal color="var(--orange)" />
          </Card>
          <Card wide title="Top 12 location types">
            <Bars data={d.location_types} horizontal color="var(--teal)" labelWidth={330} />
          </Card>
        </div>
      )}
    </Loader>
  );
}

export function Bikes() {
  return (
    <Loader path={dash("bikes")}>
      {(d) => (
        <div className="grid">
          <Card title="Bike type"><Bars data={d.types} horizontal color="var(--blue)" /></Card>
          <Card title="Bike cost" note={`Number of thefts by cost. ${fmt(d.cost_unknown)} bikes with $0 or blank cost are left out.`}>
            <Bars data={d.cost_bands} color="var(--green)" labels={false} />
          </Card>
          <Card title="Top 12 bike makes" note="After merging spellings (e.g. GI / GIANT). OTHER is the police code for an unlisted make.">
            <Bars data={d.makes} horizontal color="var(--purple)" />
          </Card>
          <Card title="Top 12 bike colours"><Bars data={d.colours} horizontal color="var(--grey)" /></Card>
        </div>
      )}
    </Loader>
  );
}

export function Recovery() {
  return (
    <Loader path={dash("recovery")}>
      {(r) => {
        const overall = r["overall_%"];
        const props = { suffix: "%", color: "var(--green)", ci: true, refLine: overall,
                        refLabel: `average ${fmt(overall, 2)}%` };
        return (
          <>
            <p className="note intro">
              Recovery rate of victim theft reports, with 95% ranges (whiskers). Bars above the red line are recovered
              more often than average. Hover a bar for the number of bikes.
            </p>
            <div className="grid">
              <Card title="Why some records were removed: they leak the answer"
                    note="Found / seized property and police-initiated records are 'recovered' far more often because the police already had the bike. A model trained on them learns the record type, not the theft.">
                <Bars data={r.by_record_type} {...props} decimals={1} refLine={null}
                      highlight={(x) => x.label !== "theft report"} />
              </Card>
              <Card title="Recovery rate by days until reported"
                    note={`Reported the same day: ${fmt(r.by_report_delay[0].value, 2)}% recovered, vs ${fmt(r.by_report_delay.at(-1).value, 2)}% when reported ${r.by_report_delay.at(-1).label}.`}>
                <Bars data={r.by_report_delay} {...props} />
              </Card>
              <Card title="Recovery rate by cost"><Bars data={r.by_cost} {...props} /></Card>
              <Card title="Recovery rate by premises type"><Bars data={r.by_premises} {...props} /></Card>
              <Card title="Recovery rate by bike type"><Bars data={r.by_bike_type} {...props} /></Card>
              <Card title="Recovery rate by year"><Bars data={r.by_year} {...props} /></Card>
            </div>
          </>
        );
      }}
    </Loader>
  );
}
