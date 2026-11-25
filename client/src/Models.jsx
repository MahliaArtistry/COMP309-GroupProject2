import React from "react";
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ReferenceLine,
} from "recharts";
import { Loader, Card, Bars, fmt } from "./components.jsx";

const COLORS = { "Logistic Regression": "#2a78d6", "Decision Tree": "#eb6834" };
const SCORES = ["Precision", "Recall", "F1", "ROC AUC", "PR AUC"];

function Confusion({ c }) {
  const total = c.tn + c.fp + c.fn + c.tp;
  const cell = (v, cls) => (
    <td className={cls}><b>{fmt(v)}</b><span>{fmt((v / total) * 100, 1)}%</span></td>
  );
  return (
    <table className="cm">
      <thead>
        <tr><th></th><th>Predicted: not recovered</th><th>Predicted: recovered</th></tr>
      </thead>
      <tbody>
        <tr><th>Actually not recovered</th>{cell(c.tn, "good")}{cell(c.fp, "bad")}</tr>
        <tr><th>Actually recovered</th>{cell(c.fn, "bad")}{cell(c.tp, "good")}</tr>
      </tbody>
    </table>
  );
}

function RocChart({ models }) {
  // One shared x axis: merge both curves into one table (each curve has its own fpr values)
  const rows = [];
  Object.entries(models).forEach(([name, m]) =>
    m.roc.forEach((p) => rows.push({ fpr: p.fpr, [name]: p.tpr })));
  rows.sort((a, b) => a.fpr - b.fpr);
  return (
    <ResponsiveContainer width="100%" height={380}>
      <LineChart data={rows} margin={{ top: 12, right: 20, left: 4, bottom: 24 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--grid)" />
        <XAxis type="number" dataKey="fpr" domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={(v) => v.toFixed(1)}
               label={{ value: "False positive rate", position: "insideBottom", offset: -14 }} />
        <YAxis domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={(v) => v.toFixed(1)}
               label={{ value: "True positive rate", angle: -90, position: "insideLeft" }} />
        <Tooltip formatter={(v) => (v == null ? "" : Number(v).toFixed(3))} labelFormatter={(v) => `FPR ${Number(v).toFixed(3)}`} />
        <Legend verticalAlign="top" />
        <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#888" strokeDasharray="4 4" />
        {Object.keys(models).map((name) => (
          <Line key={name} isAnimationActive={false} dataKey={name} type="monotone" stroke={COLORS[name]} strokeWidth={2.5}
                dot={false} connectNulls name={`${name} (AUC ${fmt(models[name].scores["ROC AUC"], 3)})`} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

export default function Models() {
  return (
    <Loader path="/api/model">
      {(r) => {
        const names = Object.keys(r.models);
        const best = r.best_model;
        const other = names.find((n) => n !== best);
        const b = r.models[best].scores;
        const o = r.models[other].scores;
        return (
          <>
            <div className="recommend">
              <div className="badge">Recommended model</div>
              <h2>{best}</h2>
              <p>
                It has the higher ROC AUC on the test data ({fmt(b["ROC AUC"], 3)} vs {fmt(o["ROC AUC"], 3)} for {other}).
                It finds {fmt(b.Recall * 100, 0)}% of recovered bikes, but precision is only {fmt(b.Precision * 100, 1)}%
                because just {fmt((1 - r.baseline_accuracy) * 100, 1)}% of bikes are recovered.
                Accuracy is misleading here: always answering "not recovered" would score {fmt(r.baseline_accuracy * 100, 1)}%.
              </p>
              <p className="small">
                Trained on {fmt(r.split.train_rows)} thefts ({fmt(r.split.train_recovered)} recovered),
                tested on {fmt(r.split.test_rows)} unseen thefts ({fmt(r.split.test_recovered)} recovered).
              </p>
            </div>

            <div className="grid">
              <Card title="Scores on the test data" wide>
                <table className="scores">
                  <thead>
                    <tr><th>Model</th>{["Accuracy", ...SCORES].map((s) => <th key={s}>{s}</th>)}</tr>
                  </thead>
                  <tbody>
                    {names.map((n) => (
                      <tr key={n} className={n === best ? "best" : ""}>
                        <td>{n}{n === best && " ★"}</td>
                        {["Accuracy", ...SCORES].map((s) => <td key={s}>{fmt(r.models[n].scores[s], 3)}</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Card>

              {names.map((n) => (
                <Card key={n} title={`Confusion matrix - ${n}`}
                      note={`Found ${r.models[n].confusion.tp} of ${r.models[n].confusion.tp + r.models[n].confusion.fn} recovered bikes, with ${fmt(r.models[n].confusion.fp)} false alarms.`}>
                  <Confusion c={r.models[n].confusion} />
                </Card>
              ))}

              <Card title="ROC curves" note="Higher and further left is better. The dashed diagonal is random guessing.">
                <RocChart models={r.models} />
              </Card>
              <Card title="Scores compared">
                <Bars data={SCORES.map((s) => ({ name: s, value: b[s] }))} color="#2a78d6" height={380} decimals={2} />
                <p className="note">Bars show the recommended model ({best}).</p>
              </Card>

              {names.map((n) => (
                <Card key={n} title={`Strongest features - ${n}`}
                      note={n === "Logistic Regression" ? "Coefficient: positive = more likely recovered, negative = less likely." : "Importance: how much each feature is used by the tree."}>
                  <Bars data={[...r.models[n].top_features].reverse()} horizontal color={COLORS[n]} labels={false} decimals={2} />
                </Card>
              ))}
            </div>
          </>
        );
      }}
    </Loader>
  );
}
