import React from "react";
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ReferenceLine,
} from "recharts";
import { Loader, Card, Bars, CiBars, Table, fmt, pct } from "./components.jsx";

const settings = (s) => Object.entries(s ?? {}).map(([k, v]) => `${k}=${v}`).join(", ");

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

function RocChart({ roc, name, auc }) {
  return (
    <ResponsiveContainer width="100%" height={380}>
      <LineChart data={roc} margin={{ top: 12, right: 20, left: 4, bottom: 24 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--grid)" />
        <XAxis type="number" dataKey="fpr" domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={(v) => v.toFixed(1)}
               label={{ value: "False positive rate", position: "insideBottom", offset: -14 }} />
        <YAxis domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={(v) => v.toFixed(1)}
               label={{ value: "True positive rate", angle: -90, position: "insideLeft" }} />
        <Tooltip formatter={(v) => Number(v).toFixed(3)} labelFormatter={(v) => `FPR ${Number(v).toFixed(3)}`} />
        <Legend verticalAlign="top" />
        <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#888" strokeDasharray="4 4" />
        <Line isAnimationActive={false} dataKey="tpr" type="stepAfter" stroke="var(--blue)" strokeWidth={2.5}
              dot={false} name={`${name} (AUC ${fmt(auc, 3)})`} />
      </LineChart>
    </ResponsiveContainer>
  );
}

export default function Models() {
  return (
    <Loader path="/api/model">
      {(r) => {
        const live = r.live;
        const tested = r.test.filter((m) => !m.model.startsWith("Baseline"));
        const baseline = r.test.find((m) => m.model.startsWith("Baseline"));
        const best = tested.find((m) => m.model === r.best);
        const bestCv = r.cv.find((m) => m.model === r.best);
        const fullBest = r.full_evaluation.results.find((m) => m.model === r.best);
        const p = r.paired;
        return (
          <>
            <div className="recommend">
              <div className="badge">Chosen model</div>
              <h2>{r.best}</h2>
              <p>
                Chosen by a rule fixed <b>before</b> looking at the test reports: the best average precision in grouped
                cross-validation on the training data ({fmt(bestCv.cv_ap, 4)}). On the {fmt(r.data.test)} unseen test reports it
                scores ROC-AUC <b>{fmt(best.roc_auc, 3)}</b> (95% CI {fmt(best.roc_lo, 3)} - {fmt(best.roc_hi, 3)}); predicted
                out-of-fold on all {fmt(r.full_evaluation.bikes)} bikes it scores <b>{fmt(fullBest.roc_auc, 3)}</b>.
              </p>
              <p>
                Honest reading: it ranks bikes better than guessing (0.5), but the gap to the {p.b} ({p.diff >= 0 ? "+" : ""}
                {fmt(p.diff, 3)}, 95% CI {fmt(p.lo, 3)} to {fmt(p.hi, 3)}) is {p.significant ? "" : "not "}statistically clear.
                Accuracy is misleading: always answering "not recovered" scores {pct(baseline.accuracy, 1)} and finds none.
              </p>
              <p className="small">
                Trained on {fmt(r.data.train)} reports ({fmt(r.data.train_recovered)} recovered), tested on {fmt(r.data.test)} unseen
                reports ({fmt(r.data.test_recovered)} recovered). Reports from the same theft event never appear on both sides.
              </p>
            </div>

            <div className="grid">
              <Card title="Step 1 - choosing on the training data (grouped 5-fold cross-validation)" wide
                    note="Each model was tuned with a grid search inside the folds. Average precision is the main measure because recovered bikes are rare.">
                <Table rows={r.cv} best={(m) => m.model === r.best} cols={[
                  ["Model", (m) => m.model + (m.model === r.best ? " ★" : "")],
                  ["CV average precision", (m) => fmt(m.cv_ap, 4)],
                  ["CV ROC-AUC", (m) => `${fmt(m.cv_roc_auc, 3)} ± ${fmt(m.cv_roc_auc_std, 3)}`],
                  ["Best settings", (m) => settings(m.settings)],
                ]} />
              </Card>

              <Card title="Step 2 - one look at the unseen test reports" wide
                    note="Each model at its own threshold, set on the training folds (best F1). Top 10% = recovered bikes among the 10% of reports the model ranks highest.">
                <Table rows={r.test} best={(m) => m.model === r.best} cols={[
                  ["Model", (m) => m.model + (m.model === r.best ? " ★" : "")],
                  ["ROC-AUC", (m) => fmt(m.roc_auc, 3)], ["95% CI", (m) => (m.roc_lo == null ? "-" : `${fmt(m.roc_lo, 3)} - ${fmt(m.roc_hi, 3)}`)],
                  ["Avg precision", (m) => fmt(m.average_precision, 4)], ["Recall", (m) => fmt(m.recall, 3)],
                  ["Precision", (m) => fmt(m.precision, 3)], ["Accuracy", (m) => fmt(m.accuracy, 3)],
                  ["Found in top 10%", (m) => (m.top10_found == null ? "-" : `${m.top10_found} of ${r.data.test_recovered}`)],
                ]} />
              </Card>

              <Card title="Test ROC-AUC with 95% confidence intervals" note="The intervals overlap: with 48 recovered test bikes the models are hard to separate.">
                <CiBars data={tested.map((m) => ({ name: m.model, value: m.roc_auc, lo: m.roc_lo, hi: m.roc_hi }))}
                        refLine={0.5} refLabel="guessing" domain={[0.4, 0.8]} />
              </Card>
              <Card title="All 40,270 bikes, predicted out-of-fold" note={`Every bike is predicted by a model that never saw it (5-fold, repeated ${r.full_evaluation.repeats} times).`}>
                <CiBars data={r.full_evaluation.results.map((m) => ({ name: `${m.model} · ${m.variant}`, value: m.roc_auc, lo: m.roc_lo, hi: m.roc_hi }))}
                        refLine={0.5} refLabel="guessing" domain={[0.4, 0.8]} color="var(--teal)" />
              </Card>

              {tested.map((m) => (
                <Card key={m.model} title={`Confusion matrix - ${m.model}`}
                      note={`Threshold ${pct(m.threshold, 2)}: found ${m.TP} of ${m.TP + m.FN} recovered bikes, with ${fmt(m.FP)} false alarms.`}>
                  <Confusion c={{ tn: m.TN, fp: m.FP, fn: m.FN, tp: m.TP }} />
                </Card>
              ))}

              <Card title={`ROC curve - ${live.model} (live from the loaded model)`}
                    note="Higher and further left is better. The dashed diagonal is random guessing.">
                <RocChart roc={live.roc} name={live.model} auc={live.roc_auc} />
              </Card>
              <Card title="What ROC-AUC means in practice (cumulative gains)"
                    note="Sort the test reports from highest to lowest score and check the top of the list.">
                <Table rows={live.gains} cols={[
                  ["Top of the list", (g) => pct(g.share, 0)], ["Reports", (g) => fmt(g.reports)],
                  ["Recovered found", (g) => `${g.found} (${pct(g.found_pct, 0)})`],
                  ["Recovery rate", (g) => pct(g.rate, 2)], ["Lift vs average", (g) => fmt(g.lift, 2) + "×"],
                ]} />
              </Card>

              <Card title={`What the ${live.model} relies on (feature importance, %)`}
                    note="Importance shows what the forest uses, not whether a value raises or lowers the chance.">
                <Bars data={[...live.importance].reverse()} horizontal color="var(--blue)" decimals={1} suffix="%" />
              </Card>
              <Card title="Priority tiers (all bikes, out-of-fold)"
                    note="A practical use: rank reports and give the top 10% the most attention.">
                <Table rows={r.tiers.rows} cols={[
                  ["Tier", (t) => t.tier], ["Share of reports", (t) => pct(t.share, 0)], ["Reports", (t) => fmt(t.reports)],
                  ["Recovered", (t) => `${t.recovered} (${pct(t.found_share, 0)})`],
                  ["Recovery rate", (t) => `${pct(t.rate, 2)} (${pct(t.rate_lo, 2)} - ${pct(t.rate_hi, 2)})`],
                  ["Lift", (t) => fmt(t.lift, 2) + "×"],
                ]} />
                <p className="note">Average recovery rate: {pct(r.tiers.base_rate, 2)}.</p>
              </Card>
            </div>
          </>
        );
      }}
    </Loader>
  );
}
