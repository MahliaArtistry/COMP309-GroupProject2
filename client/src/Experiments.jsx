import React from "react";
import {
  ResponsiveContainer, ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine,
} from "recharts";
import { Loader, Card, Stat, Bars, CiBars, Table, fmt, pct } from "./components.jsx";

const NAMES = {
  OCC_YEAR: "Year of the theft", LOG_BIKE_COST: "Cost of the bike", BIKE_TYPE: "Type of bike", BIKE_GEARS: "Number of gears",
  LOG_REPORT_DELAY: "Days until reported", OCC_DOW: "Day of the week", OCC_MONTH: "Month", BIKE_MAKE: "Brand",
  BIKE_COLOUR: "Colour", HOUR_IS_DEFAULT: "Time 00:00 / 12:00", HOUR_SIN: "Hour (sine)", HOUR_COS: "Hour (cosine)",
  OCC_HOUR: "Hour", SPEED_IS_KMH: "E-bike speed given", MULTI_COLOUR: "Two colours",
};

const diffCell =(m) => (m.ap_diff === 0 && m.ap_diff_lo === 0 ? "reference"
  : `${m.ap_diff >= 0 ? "+" : ""}${fmt(m.ap_diff, 4)} (${fmt(m.ap_diff_lo, 4)} to ${fmt(m.ap_diff_hi, 4)})`);

function Calibration({ bins }) {
  const rows = bins.map((b) => ({ x: b.predicted * 100, y: b.observed * 100, n: b.n }));
  const top = Math.max(...rows.map((r) => Math.max(r.x, r.y))) * 1.1;
  return (
    <ResponsiveContainer width="100%" height={320}>
      <ScatterChart margin={{ top: 12, right: 20, left: 4, bottom: 24 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--grid)" />
        <XAxis type="number" dataKey="x" domain={[0, top]} tickFormatter={(v) => fmt(v, 1) + "%"}
               label={{ value: "Predicted chance", position: "insideBottom", offset: -14 }} />
        <YAxis type="number" dataKey="y" domain={[0, top]} tickFormatter={(v) => fmt(v, 1) + "%"}
               label={{ value: "Actually recovered", angle: -90, position: "insideLeft" }} />
        <Tooltip formatter={(v, n) => [fmt(v, 2) + "%", n === "x" ? "predicted" : "observed"]} />
        <ReferenceLine segment={[{ x: 0, y: 0 }, { x: top, y: top }]} stroke="#888" strokeDasharray="4 4" />
        <Scatter data={rows} fill="var(--orange)" isAnimationActive={false} />
      </ScatterChart>
    </ResponsiveContainer>
  );
}

export default function Experiments() {
  return (
    <Loader path="/api/model">
      {(r) => {
        const r1 = r.round1, r2 = r.round2, tv = r.time_validation, cal = r.calibration, ck = r.checks;
        return (
          <>
            <p className="note intro">
              Everything we tried to beat the chosen model, scored on the training data with repeated grouped
              cross-validation ({r1.cv[0].splits} splits). A change only counts if its gain in average precision has a
              95% interval above 0. None did, so the plain {r.best} stayed.
            </p>
            <div className="stats">
              <Stat label="Model versions tried" value={fmt(r.cv.length + r1.cv.length + r2.cv.length + r.logit_cv.length)}
                    sub="main comparison, 2 improvement rounds, statistical models" />
              <Stat label="Clear improvement found" value={r1.selection.clear_gain || r2.selection.clear_gain ? "Yes" : "No"}
                    sub={`final: ${r.best}`} />
              <Stat label="Train 2014-22, test 2023-26" value={fmt(tv.rows[0].roc_auc, 3)} sub={`${tv.rows[0].model} ROC-AUC on later years`} />
              <Stat label="Brier score" value={fmt(cal.brier_raw, 5)} sub={`always-average ${fmt(cal.brier_base_rate, 5)}`} />
            </div>
            <div className="grid">
              <Card title="Improvement round 1 - 3 model types × 5 variants" wide note={r1.note}>
                <Table rows={r1.cv} best={(m) => m.ap_diff === 0 && m.ap_diff_lo === 0} cols={[
                  ["Model", (m) => m.model], ["Variant", (m) => m.variant],
                  ["ROC-AUC", (m) => `${fmt(m.roc_auc, 3)} ± ${fmt(m.roc_auc_sd, 3)}`],
                  ["Avg precision", (m) => `${fmt(m.ap, 4)} ± ${fmt(m.ap_sd, 4)}`],
                  ["Gain vs chosen (95% CI)", diffCell], ["Splits won", (m) => `${m.wins} / ${m.splits}`],
                ]} />
              </Card>
              <Card title="Improvement round 2 - 10 more candidates" wide
                    note="Combined models and extra information (bike-model text, location). Higher ROC-AUC alone does not count: the measure was fixed in advance.">
                <Table rows={r2.cv} best={(m) => m.ap_diff === 0 && m.ap_diff_lo === 0} cols={[
                  ["Candidate", (m) => m.candidate], ["ROC-AUC", (m) => fmt(m.roc_auc, 3)],
                  ["Avg precision", (m) => `${fmt(m.ap, 4)} ± ${fmt(m.ap_sd, 4)}`],
                  ["Gain vs chosen (95% CI)", diffCell], ["Splits won", (m) => `${m.wins} / ${m.splits}`],
                ]} />
              </Card>

              <Card title="Average precision of every round-1 version" note="The red line is the chosen model.">
                <Bars data={r1.cv.map((m) => ({ name: `${m.model} · ${m.variant}`, value: m.ap })).sort((a, b) => a.value - b.value)}
                      horizontal decimals={4} color="var(--purple)"
                      refLine={r1.cv.find((m) => m.ap_diff === 0 && m.ap_diff_lo === 0)?.ap} refLabel="chosen" />
              </Card>
              <Card title="Average precision of every round-2 candidate" note="The red line is the chosen model.">
                <Bars data={r2.cv.map((m) => ({ name: m.candidate, value: m.ap })).sort((a, b) => a.value - b.value)}
                      horizontal decimals={4} color="var(--teal)"
                      refLine={r2.cv.find((m) => m.ap_diff === 0 && m.ap_diff_lo === 0)?.ap} refLabel="chosen" />
              </Card>

              <Card title="Does it still work on later years?"
                    note={`Trained on ${fmt(tv.train_rows)} reports from 2014-22 (${pct(tv.train_rate, 2)} recovered), tested on ${fmt(tv.test_rows)} from 2023-26 (${pct(tv.test_rate, 2)}).`}>
                <CiBars data={tv.rows.map((m) => ({ name: `${m.model} · ${m.variant}`, value: m.roc_auc, lo: m.lo, hi: m.hi }))}
                        refLine={0.5} refLabel="guessing" domain={[0.4, 0.8]} color="var(--orange)" />
              </Card>
              <Card title="Test ROC-AUC by period" note="Same chosen model, test reports split by year of theft.">
                <Table rows={r.by_period} cols={[
                  ["Period", (m) => m.period], ["Bikes", (m) => fmt(m.bikes)], ["Recovered", (m) => fmt(m.recovered)],
                  ["ROC-AUC", (m) => fmt(m.roc_auc, 3)],
                ]} />
              </Card>

              <Card title="Are the chances realistic? (calibration on the test reports)"
                    note={`Mean predicted ${pct(cal.mean_pred_raw, 2)} vs actual ${pct(cal.actual_rate, 2)}. Points on the dashed line are perfectly calibrated.`}>
                <Calibration bins={cal.calibration} />
              </Card>
              <Card title="Permutation importance (test reports)"
                    note="How much average precision drops when one column is shuffled. Bigger drop = the model really needs it.">
                <Bars data={[...r.permutation_importance].sort((a, b) => a.drop - b.drop).map((m) => ({ name: NAMES[m.feature] ?? m.feature, value: m.drop }))}
                      horizontal decimals={4} color="var(--blue)" />
              </Card>

              <Card title="Statistical logistic regression (cross-validated)" note="The explanatory models from the Statistics tab, scored the same way.">
                <Table rows={r.logit_cv} cols={[
                  ["Model", (m) => m.model], ["Coefficients", (m) => m.coefficients],
                  ["CV ROC-AUC", (m) => `${fmt(m.cv_roc_auc, 3)} ± ${fmt(m.cv_std, 3)}`],
                ]} />
              </Card>
              <Card title="Sensitivity checks on the chosen model" note="What would change with a different cleaning decision.">
                <Table rows={[
                  { name: "As cleaned (final)", auc: ck.unknown_sensitivity.baseline_roc_auc, note: "-" },
                  { name: `UNKNOWN status counted as 'not recovered' (+${ck.unknown_sensitivity.added_rows} rows)`,
                    auc: ck.unknown_sensitivity.roc_auc, note: "almost no change" },
                  { name: "Blank-cost flag added back", auc: ck.cost_flag.roc_auc_with_flag,
                    note: `higher, but leaks: blank cost ${fmt(ck.cost_flag.test_blank_recovery_pct, 1)}% recovered vs ${fmt(ck.cost_flag.test_given_recovery_pct, 1)}%` },
                ]} cols={[["Version", (m) => m.name], ["Test ROC-AUC", (m) => fmt(m.auc, 3)], ["Reading", (m) => m.note]]} />
              </Card>
            </div>
          </>
        );
      }}
    </Loader>
  );
}
