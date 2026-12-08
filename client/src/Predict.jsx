import React, { useState } from "react";
import { Loader, Card, fmt } from "./components.jsx";
import { predict } from "./api.js";

const LABELS = {
  BIKE_MAKE: "Bike make", BIKE_TYPE: "Bike type", BIKE_COLOUR: "Bike colour (police code)", BIKE_COST: "Bike cost ($)",
  BIKE_SPEED: "Gears (or km/h for e-bikes)", OCC_YEAR: "Year of theft", OCC_MONTH: "Month", OCC_DOW: "Day of week",
  OCC_HOUR: "Hour of day (0-23)", REPORT_DELAY_DAYS: "Days between theft and report", PREMISES_TYPE: "Premises type",
  LOCATION_TYPE: "Location type", DIVISION: "Police division", NEIGHBOURHOOD_158: "Neighbourhood",
  LAT_WGS84: "Latitude", LONG_WGS84: "Longitude",
};
const BIKE_TYPES = { MT: "Mountain", RG: "Regular", RC: "Racer", OT: "Other", EL: "Electric", BM: "BMX", FO: "Folding",
  TO: "Touring", SC: "Scooter", TR: "Tricycle", TA: "Tandem", UN: "Unicycle", RE: "Recumbent" };
const SHOW = { BIKE_TYPE: (c) => `${BIKE_TYPES[c] ?? c} (${c})` };
const FREE_TEXT = ["BIKE_MAKE"];        // any make is accepted; the list only suggests common ones
const EXAMPLE = { BIKE_TYPE: "RG", BIKE_MAKE: "GIANT", BIKE_COLOUR: "BLK", BIKE_COST: "800", BIKE_SPEED: "21",
  OCC_YEAR: "2026", OCC_MONTH: "June", OCC_DOW: "Monday", OCC_HOUR: "14", REPORT_DELAY_DAYS: "0",
  PREMISES_TYPE: "Outside", NEIGHBOURHOOD_158: "Yonge-Bay Corridor (170)" };
const TONE = { High: "yes", Medium: "mid", Low: "no" };

function Field({ col, options, value, set }) {
  const label = LABELS[col] ?? col;
  const range = options.numbers[col];
  const choices = options.choices[col];
  if (range) {
    return (
      <label>{label}
        <input type="number" step="any" min={range[0]} max={range[1]} placeholder={`${range[0]} to ${range[1]}`}
               value={value ?? ""} onChange={(e) => set(col, e.target.value)} />
      </label>
    );
  }
  if (FREE_TEXT.includes(col)) {
    return (
      <label>{label}
        <input list={`list-${col}`} value={value ?? ""} placeholder="e.g. TREK" onChange={(e) => set(col, e.target.value)} />
        <datalist id={`list-${col}`}>{choices.map((c) => <option key={c} value={c} />)}</datalist>
      </label>
    );
  }
  return (
    <label>{label}
      <select value={value ?? ""} onChange={(e) => set(col, e.target.value)}>
        <option value="">Unknown</option>
        {(choices ?? []).map((c) => <option key={c} value={c}>{SHOW[col]?.(c) ?? c}</option>)}
      </select>
    </label>
  );
}

function Form({ options }) {
  const [values, setValues] = useState({});
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const set = (k, v) => setValues((s) => ({ ...s, [k]: v }));

  async function submit(e) {
    e.preventDefault();
    setBusy(true); setError(null);
    // send only the fields that were filled in; numbers as numbers
    const report = Object.fromEntries(Object.entries(values).filter(([, v]) => v !== "")
      .map(([k, v]) => [k, options.numbers[k] ? Number(v) : v]));
    try { setResult(await predict(report)); }
    catch (err) { setError(err.message); setResult(null); }
    finally { setBusy(false); }
  }

  return (
    <div className="grid">
      <Card title="Describe the stolen bike" note="Every field is optional - leave it empty if you don't know it.">
        <div className="toolbar">
          <button type="button" className="chip" onClick={() => { setValues(EXAMPLE); setResult(null); }}>Fill an example</button>
          <button type="button" className="chip" onClick={() => { setValues({}); setResult(null); setError(null); }}>Clear</button>
        </div>
        <form onSubmit={submit} className="form">
          {options.fields.map((col) => <Field key={col} col={col} options={options} value={values[col]} set={set} />)}
          <button disabled={busy}>{busy ? "Predicting…" : "Predict"}</button>
        </form>
      </Card>

      <Card title="Prediction" note="POST /api/predict - the calibrated Logistic Regression model, trained on the training bikes only.">
        {error && <div className="notice error">{error}</div>}
        {!result && !error && <p className="note">Fill in the form and press Predict.</p>}
        {result && (
          <div className={"result " + TONE[result.priority_tier]}>
            <div className="result-label">{result.priority_tier} priority</div>
            <div className="result-prob">
              Chance of recovery: <b>{fmt(result["chance_of_recovery_%"], 2)}%</b> · {fmt(result.times_the_average_bike, 1)}×
              the average stolen bike ({fmt(result["average_stolen_bike_%"], 2)}%)
            </div>
            <p className="small">{result.tier_track_record}.</p>
            <p className="small">
              Most stolen bikes are never recovered, so even "High" is a low chance. Use the tier to compare
              reports and decide which to follow up first, not as a promise.
            </p>
            <p className="small">
              Used {result.fields_used.length} of {result.fields_used.length + result.fields_missing.length} fields
              {result.fields_missing.length > 0 && <> (treated as unknown: {result.fields_missing.map((f) => LABELS[f] ?? f).join(", ")})</>}.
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
