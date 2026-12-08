import React from "react";
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ReferenceLine,
  ScatterChart, Scatter, ZAxis,
} from "recharts";
import { Loader, Card, Bars, Table, fmt, pct } from "./components.jsx";
import { dash } from "./api.js";

const COLOURS = { "Logistic Regression": "#2a78d6", "Random Forest": "#1e9e57", "Decision Tree": "#eb6834" };
const BASELINE = "always 'not recovered'";

function Confusion({ c }) {
  const total = c.tn + c.fp + c.fn + c.tp;
  const cell = (v, cls) => (
    <td className={cls}><b>{fmt(v)}</b><span>{fmt((v / total) * 100, 1)}%</span></td>
  );
  return (
    <table className="cm">
      <thead>
        <tr><th></th><th>Predicted: not recovered</th><th>Predicted: recovered (flagged)</th></tr>
      </thead>
      <tbody>
        <tr><th>Actually not recovered</th>{cell(c.tn, "good")}{cell(c.fp, "bad")}</tr>
        <tr><th>Actually recovered</th>{cell(c.fn, "bad")}{cell(c.tp, "good")}</tr>
      </tbody>
    </table>
  );
}

function RocChart({ roc, auc }) {
  // One shared x axis: merge all curves into one table (each curve has its own fpr values)
  const rows = [];
  Object.entries(roc).forEach(([name, c]) => c.fpr.forEach((f, i) => rows.push({ fpr: f, [name]: c.tpr[i] })));
  rows.sort((a, b) => a.fpr - b.fpr);
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1];
  return (
    <ResponsiveContainer width="100%" height={400}>
      <LineChart data={rows} margin={{ top: 12, right: 20, left: 4, bottom: 24 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--grid)" />
        <XAxis type="number" dataKey="fpr" domain={[0, 1]} ticks={ticks} tickFormatter={(v) => v.toFixed(1)}
               label={{ value: "False positive rate", position: "insideBottom", offset: -14 }} />
        <YAxis domain={[0, 1]} ticks={ticks} tickFormatter={(v) => v.toFixed(1)}
               label={{ value: "True positive rate", angle: -90, position: "insideLeft" }} />
        <Tooltip formatter={(v) => (v == null ? "" : Number(v).toFixed(3))} labelFormatter={(v) => `FPR ${Number(v).toFixed(3)}`} />
        <Legend verticalAlign="top" wrapperStyle={{ fontSize: 12 }} />
        <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#888" strokeDasharray="4 4" />
        {Object.keys(roc).map((name) => (
          <Line key={name} isAnimationActive={false} dataKey={name} type="linear" stroke={COLOURS[name]} strokeWidth={2.5}
                dot={false} connectNulls name={`${name} (AUC ${fmt(auc[name], 3)})`} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

// Predicted chance vs what really happened, in 5 groups of test bikes. On the diagonal = honest percentages.
function Calibration({ rows }) {
  const max = Math.ceil(Math.max(...rows.flatMap((r) => [r.predicted, r.actual])) * 4) / 4;   // next 0.25%
  const ticks = Array.from({ length: Math.round(max / 0.25) + 1 }, (_, i) => i * 0.25);
  return (
    <ResponsiveContainer width="100%" height={300}>
      <ScatterChart margin={{ top: 12, right: 20, left: 4, bottom: 24 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--grid)" />
        <XAxis type="number" dataKey="predicted" domain={[0, max]} ticks={ticks} unit="%" name="Predicted"
               label={{ value: "Predicted chance (%)", position: "insideBottom", offset: -14 }} />
        <YAxis type="number" dataKey="actual" domain={[0, max]} ticks={ticks} unit="%" name="Actually recovered" />
        <ZAxis range={[90, 90]} />
        <Tooltip formatter={(v) => `${fmt(v, 2)}%`} />
        <ReferenceLine segment={[{ x: 0, y: 0 }, { x: max, y: max }]} stroke="#888" strokeDasharray="4 4" />
        <Scatter data={rows} fill="var(--blue)" isAnimationActive={false} />
      </ScatterChart>
    </ResponsiveContainer>
  );
}

export default function Models() {
  return (
    <Loader path={dash("models")}>
      {(m) => {
        const test = Object.fromEntries(m.test.map((t) => [t.model, t]));
        const best = test[m.chosen];
        const base = test[BASELINE];
        const fwd = Object.fromEntries(m.forward.map((f) => [f.model, f]));
        const cv = Object.fromEntries(m.cv.map((c) => [c.label, c]));
        const high = m.tiers.find((t) => t.tier === "High");
        const auc = Object.fromEntries(m.test.map((t) => [t.model, t.roc_auc]));
        const real = m.test.filter((t) => t.model !== BASELINE);
        const strategies = [...new Set(m.imbalance_table.map((r) => r.strategy))];
        const imb = (s, model) => m.imbalance_table.find((r) => r.strategy === s && r.model === model);
        return (
          <>
            <div className="recommend">
              <div className="badge">Final model (chosen before the test set was opened)</div>
              <h2>{m.chosen} <span className="small">calibrated, {m.imbalance} for the rare recovered class</span></h2>
              <p>
                <b>How it was chosen:</b> {m.rule}. Random Forest had the best cross-validated score ({fmt(cv["Random Forest"].value, 3)}),
                but Logistic Regression ({fmt(cv[m.chosen].value, 3)}) was within one standard error, so the simpler model won.
              </p>
              <p>
                On the {fmt(m.split.test)} sealed test bikes it scores <b>ROC AUC {fmt(best.roc_auc, 3)}</b> (95%: {fmt(best.low, 3)}–{fmt(best.high, 3)}),
                and <b>{fmt(fwd[m.chosen].roc_auc, 3)}</b> when trained on 2014–22 and tested on 2023–26. High-priority bikes
                (top 10%) were recovered <b>{fmt(high.times_average, 1)}× more often</b> than average.
              </p>
              <p className="small">
                Train {fmt(m.split.train)} bikes ({fmt(m.split.train_recovered)} recovered) · test {fmt(m.split.test)} bikes ({fmt(m.split.test_recovered)} recovered).
                Split grouped by police report, so no report has bikes on both sides. Accuracy is misleading here: always
                answering "not recovered" scores {pct(base.accuracy, 1)} and finds none of the {fmt(m.split.test_recovered)} recovered bikes.
              </p>
            </div>

            <div className="grid">
              <Card wide title="Test scores (sealed test set, opened once)"
                    note="Precision, recall and F1 flag the top 10% of bikes with the cut-off frozen before the test. ★ = final model.">
                <Table rows={m.test} best={(r) => r.model === m.chosen} cols={[
                  { name: "Model", get: (r) => <><i className="dot" style={{ background: COLOURS[r.model] ?? "#888" }} />{r.model}{r.model === m.chosen && " ★"}</> },
                  { name: "ROC AUC (95%)", get: (r) => `${fmt(r.roc_auc, 3)} (${fmt(r.low, 3)}–${fmt(r.high, 3)})` },
                  { name: "Forward in time", get: (r) => fmt(fwd[r.model]?.roc_auc, 3) },
                  { name: "Avg precision", get: (r) => fmt(r.avg_precision, 3) },
                  { name: "Recovered in top 10%", get: (r) => pct(r.top10) },
                  { name: "Accuracy", get: (r) => pct(r.accuracy, 1) },
                  { name: "Precision", get: (r) => pct(r.precision, 1) },
                  { name: "Recall", get: (r) => pct(r.recall) },
                  { name: "F1", get: (r) => fmt(r.f1, 3) },
                ]} />
              </Card>

              <Card title="Cross-validated ROC AUC (training data only)"
                    note="Grouped 5-fold cross-validation, repeated 3 times. Whiskers = ± one standard error. The test set is not used here.">
                <Bars data={m.cv} horizontal ci color="var(--blue)" decimals={3} refLine={0.5} refLabel="guessing"
                      highlight={(r) => r.label === m.chosen} labelWidth={160} />
              </Card>
              <Card title="ROC curves on the test data" note="Higher and further left is better. The dashed diagonal is random guessing.">
                <RocChart roc={m.roc} auc={auc} />
              </Card>

              {real.map((t) => (
                <Card key={t.model} title={`Confusion matrix - ${t.model}${t.model === m.chosen ? " ★" : ""}`}
                      note={`Found ${t.cm.tp} of ${t.cm.tp + t.cm.fn} recovered bikes, with ${fmt(t.cm.fp)} false alarms.`}>
                  <Confusion c={t.cm} />
                </Card>
              ))}

              <Card title="Priority tiers on the test bikes (what a user sees)"
                    note="High = top 10% of reports, Medium = next 20%, Low = the rest. The tiers are the useful output, not the exact percentage.">
                <Table rows={m.tiers} best={(r) => r.tier === "High"} cols={[
                  { name: "Tier", get: (r) => r.tier },
                  { name: "Bikes", get: (r) => fmt(r.bikes) },
                  { name: "Recovered", get: (r) => fmt(r.recovered) },
                  { name: "Rate (95%)", get: (r) => `${fmt(r["rate_%"], 2)}% (${fmt(r["low_%"], 2)}–${fmt(r["high_%"], 2)})` },
                  { name: "vs average", get: (r) => `${fmt(r.times_average, 1)}×` },
                  { name: "Share of recovered", get: (r) => `${fmt(r["share_of_recovered_%"], 0)}%` },
                ]} />
              </Card>
              <Card title="Calibration: is '1%' really 1%?"
                    note="Test bikes in 5 equal groups by predicted chance. Points near the dashed line = honest percentages.">
                <Calibration rows={m.calibration} />
              </Card>

              <Card title="What drives the predictions"
                    note="Permutation importance on the test set: how much ROC AUC drops when a feature is shuffled.">
                <Bars data={m.importance} horizontal color="var(--purple)" decimals={3} labelWidth={170} />
              </Card>
              {m.learning_curve && (
                <Card title="Would more data help?" note="Cross-validated ROC AUC when training on part of the training data.">
                  <Bars data={m.learning_curve.map((r) => ({ label: `${fmt(r.fraction * 100)}% (${fmt(r.train_recovered)} recovered)`,
                                                             value: r.roc_auc, low: r.roc_auc - r.se, high: r.roc_auc + r.se }))}
                        ci color="var(--teal)" decimals={3} />
                </Card>
              )}

              <Card wide title="Handling the imbalance (training data only)"
                    note={`Only 0.73% of bikes are recovered. With no handling the models flag 0% of bikes at the usual 0.5 cut-off. Chosen: ${m.imbalance}.`}>
                <Table rows={strategies} best={(s) => s === m.imbalance} cols={[
                  { name: "Strategy", get: (s) => s },
                  { name: "LR ROC AUC", get: (s) => fmt(imb(s, "Logistic Regression")?.roc_auc, 3) },
                  { name: "RF ROC AUC", get: (s) => fmt(imb(s, "Random Forest")?.roc_auc, 3) },
                  { name: "LR recall at 0.5", get: (s) => pct(imb(s, "Logistic Regression")?.["recall_at_0.5"]) },
                  { name: "RF recall at 0.5", get: (s) => pct(imb(s, "Random Forest")?.["recall_at_0.5"]) },
                ]} />
              </Card>
            </div>
          </>
        );
      }}
    </Loader>
  );
}
