import React, { useState } from "react";
import { Loader, Card, fmt, pct } from "./components.jsx";
import { predict } from "./api.js";

const LABELS = {
  BIKE_TYPE: "Bike type", BIKE_MAKE: "Bike brand (police code)", BIKE_COLOUR: "Main colour (police code)",
  OCC_MONTH: "Month of the theft", OCC_DOW: "Day of the week",
  BIKE_COST: "Bike cost ($)", BIKE_SPEED: "Gears (or e-bike top speed, km/h)", OCC_HOUR: "Hour of the theft (0-23)",
  OCC_YEAR: "Year of the theft", REPORT_DELAY_DAYS: "Days until it was reported",
};
const TIER_CLASS = { "High priority": "yes", "Medium priority": "mid", "Low priority": "no" };

function Form({ options }) {
  const [values, setValues] = useState({});
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const set = (k, v) => setValues((s) => ({ ...s, [k]: v }));

  async function submit(e) {
    e.preventDefault();
    setBusy(true); setError(null);
    const body = Object.fromEntries(Object.entries(values).filter(([, v]) => v !== ""));
    try { setResult(await predict(body)); }
    catch (err) { setError(err.message); setResult(null); }
    finally { setBusy(false); }
  }

  return (
    <div className="grid">
      <Card title="Describe the stolen bike" note="Leave a field empty if you don't know it - the model treats it as unknown, as in training.">
        <form onSubmit={submit} className="form">
          {Object.entries(options.categorical).map(([col, choices]) => (
            <label key={col}>{LABELS[col] ?? col}
              <select value={values[col] ?? ""} onChange={(e) => set(col, e.target.value)}>
                <option value="">Unknown</option>
                {choices.map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}
              </select>
            </label>
          ))}
          {Object.entries(options.numeric).map(([col, r]) => (
            <label key={col}>{LABELS[col] ?? col}
              <input type="number" step={r.whole ? 1 : "any"} min={r.min} max={r.max}
                     placeholder={r.hint == null ? "unknown" : `typical: ${fmt(r.hint)}`}
                     value={values[col] ?? ""} onChange={(e) => set(col, e.target.value)} />
            </label>
          ))}
          <button disabled={busy}>{busy ? "Predicting…" : "Predict"}</button>
        </form>
      </Card>

      <Card title="Prediction">
        {error && <div className="notice error">{error}</div>}
        {!result && !error && <p className="note">Fill in the form and press Predict.</p>}
        {result && (
          <div className={"result " + (TIER_CLASS[result.tier] ?? "no")}>
            <div className="result-label">{result.tier}</div>
            <div className="result-prob">
              Chance of recovery: <b>{pct(result.probability, 2)}</b> - {fmt(result.times_average, 1)}× the average of {pct(result.base_rate, 2)}
            </div>
            <p className="small">
              Higher than {pct(result.percentile, 0)} of the {fmt(result.test_reports)} unseen test reports.
              High priority = top 10% of those reports, medium = the next 20%.
              {result.flagged
                ? ` Above the model's threshold (${pct(result.threshold, 2)}), so it counts as "likely recovered".`
                : ` Below the model's threshold (${pct(result.threshold, 2)}).`}
            </p>
            <p className="small">
              The {result.model} was trained without inflating the rare class, so this is close to a real chance
              (see calibration on the Experiments tab). Even the highest-ranked bikes are usually not recovered:
              use it to compare reports, not as a promise for one bike.
            </p>
          </div>
        )}
      </Card>
    </div>
  );
}

export default function Predict() {
  return <Loader path="/api/options">{(o) => <Form options={o} />}</Loader>;
}
