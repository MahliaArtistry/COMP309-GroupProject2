import React from "react";
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ReferenceLine,
} from "recharts";
import { Loader, Card, Bars, fmt } from "./components.jsx";
import { useApi } from "./api.js";

// One colour per model, in the order the model-building script lists them
const PALETTE = ["#2a78d6", "#eb6834", "#1e9e57", "#7e57c2", "#d6453d", "#8895a3"];
const SCORES = ["Precision", "Recall", "F1", "ROC AUC", "PR AUC", "Top-10% found"];
const pct = (v, d = 0) => `${fmt(v * 100, d)}%`;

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

function RocChart({ models, colours }) {
  // One shared x axis: merge all curves into one table (each curve has its own fpr values)
  const rows = [];
  Object.entries(models).forEach(([name, m]) =>
    m.roc.forEach((p) => rows.push({ fpr: p.fpr, [name]: p.tpr })));
  rows.sort((a, b) => a.fpr - b.fpr);
  return (
    <ResponsiveContainer width="100%" height={400}>
      <LineChart data={rows} margin={{ top: 12, right: 20, left: 4, bottom: 24 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--grid)" />
        <XAxis type="number" dataKey="fpr" domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={(v) => v.toFixed(1)}
               label={{ value: "False positive rate", position: "insideBottom", offset: -14 }} />
        <YAxis domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={(v) => v.toFixed(1)}
               label={{ value: "True positive rate", angle: -90, position: "insideLeft" }} />
        <Tooltip formatter={(v) => (v == null ? "" : Number(v).toFixed(3))} labelFormatter={(v) => `FPR ${Number(v).toFixed(3)}`} />
        <Legend verticalAlign="top" wrapperStyle={{ fontSize: 12 }} />
        <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#888" strokeDasharray="4 4" />
        {Object.keys(models).map((name) => (
          <Line key={name} isAnimationActive={false} dataKey={name} type="monotone" stroke={colours[name]} strokeWidth={2.5}
                dot={false} connectNulls name={`${name} (AUC ${fmt(models[name].scores["ROC AUC"], 3)})`} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

// Results of Bicycle_Theft_Feature_and_Balancing_Tests.py (shown only if that script was run)
function ModellingTests() {
  const { data } = useApi("/api/tests");
  if (!data) return null;
  const table = (rows, withRecall) => {
    const tests = [...new Set(rows.map((r) => r.test))];
    const get = (t, m, k) => rows.find((r) => r.test === t && r.model === m)?.[k];
    return (
      <div className="scroll">
        <table className="scores">
          <thead>
            <tr><th>Test</th><th>Logistic Regression ROC AUC</th><th>Random Forest ROC AUC</th>
              {withRecall && <><th>LR recall</th><th>RF recall</th></>}</tr>
          </thead>
          <tbody>
            {tests.map((t) => (
              <tr key={t} className={t.includes("our choice") ? "best" : ""}>
                <td>{t}</td>
                <td>{fmt(get(t, "Logistic Regression", "roc_auc"), 3)}</td>
                <td>{fmt(get(t, "Random Forest", "roc_auc"), 3)}</td>
                {withRecall && <><td>{pct(get(t, "Logistic Regression", "recall"))}</td>
                  <td>{pct(get(t, "Random Forest", "recall"))}</td></>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  };
  return (
    <>
      <Card title="Data modelling check 1 - feature combinations" wide
            note={`5-fold cross-validation on ${fmt(data.rows)} train + validation thefts (test set not used). If removing a group lowers the score, that group helps.`}>
        {table(data.feature_tests, false)}
      </Card>
      <Card title="Data modelling check 2 - balancing methods" wide
            note="Without balancing the models almost never say 'recovered' (recall 0%). Recall is at the default 0.5 cut-off. SMOTE is used because the project asks for a balanced training set.">
        {table(data.balancing_tests, true)}
      </Card>
    </>
  );
}

export default function Models() {
  return (
    <Loader path="/api/model">
      {(r) => {
        const names = Object.keys(r.models);
        const colours = Object.fromEntries(names.map((n, i) => [n, PALETTE[i % PALETTE.length]]));
        const best = r.best_model;
        const b = r.models[best];
        const ru = r.models[r.runner_up];
        const base = 1 - r.baseline_accuracy;
        const lift = b.scores.Precision / base;
        return (
          <>
            <div className="recommend">
              <div className="badge">{r.chosen_by === "team" ? "Final model (team's choice)" : "Recommended model"}</div>
              <h2>{best} <span className="small">built by {b.owner}</span></h2>
              {r.chosen_by === "team" ? (
                <p>
                  The team chose this model for the app and the API. Cross-validated ROC AUC {fmt(b.scores["CV ROC AUC"], 3)} ±{" "}
                  {fmt(b.scores["CV std"], 3)}; on the {fmt(r.split.test_rows)} test thefts it scores ROC AUC {fmt(b.scores["ROC AUC"], 3)}.
                  {r.cv_best !== best && <> The highest cross-validated score was {r.cv_best} ({fmt(r.models[r.cv_best].scores["CV ROC AUC"], 3)}) - see the table below.</>}
                </p>
              ) : (
                <p>
                  Chosen by 5-fold cross-validation on the training + validation data (ROC AUC {fmt(b.scores["CV ROC AUC"], 3)} ±{" "}
                  {fmt(b.scores["CV std"], 3)}, next best {r.runner_up} {fmt(ru.scores["CV ROC AUC"], 3)}), so the test set stayed unseen.
                  On the {fmt(r.split.test_rows)} test thefts it scores ROC AUC {fmt(b.scores["ROC AUC"], 3)}.
                </p>
              )}
              <p>
                It flags the 10% of thefts it thinks are most likely to be recovered, and that 10% contains{" "}
                <b>{pct(b.scores["Top-10% found"])} of all recovered bikes</b>. A flagged bike is about <b>{fmt(lift, 1)}× more likely</b> to
                be recovered than average ({pct(b.scores.Precision, 1)} vs {pct(base, 1)}). Accuracy is misleading here: always
                answering "not recovered" would score {pct(r.baseline_accuracy, 1)}.
              </p>
              <p className="small">
                Train {fmt(r.split.train_rows)} thefts ({fmt(r.split.train_recovered)} recovered, balanced with SMOTE to{" "}
                {fmt(r.split.balanced_train_rows)} rows) · validation {fmt(r.split.validation_rows)} ({fmt(r.split.validation_recovered)}){" "}
                · test {fmt(r.split.test_rows)} ({fmt(r.split.test_recovered)}). Each theft event is in only one part.
              </p>
            </div>

            <div className="grid">
              <Card title="Every team member's model, scored on the same test data" wide
                    note="Precision, recall and F1 use each model's cut-off, set so it flags 10% of the validation thefts. ★ = final model.">
                <div className="scroll">
                  <table className="scores">
                    <thead>
                      <tr><th>Model</th><th>Built by</th>{SCORES.map((s) => <th key={s}>{s}</th>)}<th>CV ROC AUC</th></tr>
                    </thead>
                    <tbody>
                      {names.map((n) => (
                        <tr key={n} className={n === best ? "best" : ""}>
                          <td><i className="dot" style={{ background: colours[n] }} />{n}{n === best && " ★"}</td>
                          <td>{r.models[n].owner}</td>
                          {SCORES.map((s) => (
                            <td key={s}>{["Recall", "Top-10% found", "Precision"].includes(s)
                              ? pct(r.models[n].scores[s], s === "Precision" ? 1 : 0) : fmt(r.models[n].scores[s], 3)}</td>
                          ))}
                          <td>{fmt(r.models[n].scores["CV ROC AUC"], 3)} ± {fmt(r.models[n].scores["CV std"], 3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>

              <Card title="Cross-validated comparison" note="ROC AUC over 5 folds of the train + validation data. The test set is not used here.">
                <Bars data={names.map((n) => ({ name: n, value: r.models[n].scores["CV ROC AUC"] }))}
                      horizontal color="var(--blue)" decimals={3} refLine={0.5} refLabel="guessing" />
              </Card>
              <Card title="ROC curves on the test data" note="Higher and further left is better. The dashed diagonal is random guessing.">
                <RocChart models={r.models} colours={colours} />
              </Card>

              {names.map((n) => (
                <Card key={n} title={`Confusion matrix - ${n}`}
                      note={`Found ${r.models[n].confusion.tp} of ${r.models[n].confusion.tp + r.models[n].confusion.fn} recovered bikes, with ${fmt(r.models[n].confusion.fp)} false alarms.`}>
                  <Confusion c={r.models[n].confusion} />
                </Card>
              ))}

              {names.filter((n) => r.models[n].top_features?.length).map((n) => (
                <Card key={`f-${n}`} title={`Strongest features - ${n}`}
                      note={n === "Logistic Regression" ? "Coefficient: positive = more likely recovered, negative = less likely." : "Importance: how much the model relies on each feature."}>
                  <Bars data={[...r.models[n].top_features].reverse()} horizontal color={colours[n]} labels={false} decimals={2} />
                </Card>
              ))}

              <ModellingTests />
            </div>
          </>
        );
      }}
    </Loader>
  );
}
