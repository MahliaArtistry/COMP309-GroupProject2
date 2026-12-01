import React, { useState } from "react";
import { Loader, Card, fmt } from "./components.jsx";
import { predict } from "./api.js";

const LABELS = {
  OCC_YEAR: "Year of theft", OCC_HOUR: "Hour of day (0-23)", BIKE_SPEED: "Bike speed (gears or km/h)",
  BIKE_COST: "Bike cost ($)", LAT_WGS84: "Latitude", LONG_WGS84: "Longitude",
  OCC_MONTH: "Month", OCC_DOW: "Day of week", PREMISES_TYPE: "Premises type", BIKE_TYPE: "Bike type (code)",
  BIKE_MAKE: "Bike make", BIKE_COLOUR: "Bike colour (code)", NEIGHBOURHOOD_158: "Neighbourhood",
  DIVISION: "Police division", REPORT_DELAY_DAYS: "Days between theft and report",
};

function Form({ options }) {
  const [values, setValues] = useState({});
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const set = (k, v) => setValues((s) => ({ ...s, [k]: v }));

  async function submit(e) {
    e.preventDefault();
    setBusy(true); setError(null);
    try { setResult(await predict(values)); }
    catch (err) { setError(err.message); setResult(null); }
    finally { setBusy(false); }
  }

  return (
    <div className="grid">
      <Card title="Describe the stolen bike" note="Leave a field empty if you don't know it - the model treats it as unknown.">
        <form onSubmit={submit} className="form">
          {Object.entries(options.categorical).map(([col, choices]) => (
            <label key={col}>{LABELS[col] ?? col}
              <select value={values[col] ?? ""} onChange={(e) => set(col, e.target.value)}>
                <option value="">Unknown</option>
                {choices.filter((c) => c !== "MISSING").map((c) => <option key={c}>{c}</option>)}
              </select>
            </label>
          ))}
          {Object.entries(options.numeric).map(([col, r]) => (
            <label key={col}>{LABELS[col] ?? col}
              <input type="number" step="any" min={r.min} max={r.max} placeholder={`e.g. ${Number(r.median.toFixed(2))}`}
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
          <div className={"result " + (result.recovered ? "yes" : "no")}>
            <div className="result-label">{result.prediction}</div>
            <div className="result-prob">Model score: {fmt(result.probability * 100, 1)}%</div>
            <p className="small">
              "Likely" means the score is above {fmt(result.threshold * 100, 1)}%, the level reached by the 10% of thefts
              the model ranks highest. The score is not the real chance of recovery: the model was trained on
              balanced data (SMOTE) so it notices the rare recovered bikes, which inflates its scores. Only about 1%
              of stolen bikes are recovered, so use the score to compare situations, not as a promise.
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
