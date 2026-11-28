import React from "react";
import { Loader, Card, Stat, Bars, CiBars, Table, fmt, pct, pval } from "./components.jsx";

const TYPE_NOTE = {
  "theft report": "a victim reported the bike stolen - the rows we model",
  "police-initiated record": "another offence (probation, drugs, trespass...) - police already had the bike",
  "found / possession record": "police found or seized the bike",
};

export function Cleaning() {
  return (
    <Loader path="/api/cleaning">
      {(c) => {
        const t = Object.fromEntries(c.by_type.map((r) => [r.name, r]));
        const theft = t["theft report"], police = t["police-initiated record"], found = t["found / possession record"];
        return (
          <>
            <div className="stats">
              <Stat label="Rows kept for modelling" value={fmt(theft.bikes)} sub={`${fmt(theft.recovered)} recovered (${fmt(theft.rate, 2)}%)`} />
              <Stat label="Police-initiated records removed" value={fmt(police.bikes)} sub={`${fmt(police.rate, 1)}% "recovered": answer leaks`} />
              <Stat label="Found / seized records removed" value={fmt(found.bikes)} sub={`${fmt(found.rate, 1)}% "recovered"`} />
              <Stat label="UNKNOWN status removed" value={fmt(c.unknown.found + c.unknown.real)}
                    sub={`${fmt(c.unknown.found)} found-property, ${fmt(c.unknown.real)} real thefts`} />
              <Stat label="Test reports affected" value={fmt(c.test_removed)} sub="removed from the same fixed test set" />
            </div>
            <div className="grid">
              <Card title="Leakage check: recovery rate by kind of record" wide
                    note="A record the police created after they already had the bike is 'recovered' by definition. Keeping those rows would teach the model the answer, so only victim theft reports are modelled.">
                <Table rows={c.by_type} best={(r) => r.name === "theft report"} cols={[
                  ["Kind of record", (r) => r.name], ["What it means", (r) => TYPE_NOTE[r.name] ?? ""],
                  ["Bikes", (r) => fmt(r.bikes)], ["Recovered", (r) => fmt(r.recovered)], ["Recovery rate", (r) => fmt(r.rate, 2) + "%"],
                ]} />
              </Card>
              <Card title="Police-initiated offences with recovered bikes" note="The offences behind the removed police-initiated records.">
                <Table rows={c.top_police} cols={[
                  ["Offence", (r) => r.offence], ["Bikes", (r) => fmt(r.bikes)], ["Recovered", (r) => fmt(r.recovered)],
                ]} />
              </Card>
              <Card title="Blank cost is a warning sign, not a feature"
                    note="Blank-cost reports are recovered far more often. A 'cost missing' flag raised the score, but it most likely reflects how recovered bikes are recorded, so we left it out.">
                <Table rows={Object.entries(c.cost_states).map(([k, v]) => ({ name: k, ...v }))} cols={[
                  ["Cost field", (r) => r.name], ["Bikes", (r) => fmt(r.bikes)], ["Recovered", (r) => fmt(r.recovered)],
                  ["Recovery rate", (r) => fmt(r.rate, 2) + "%"],
                ]} />
              </Card>
              <Card title="Brand cleaning: what happened to each report's brand"
                    note="Codes and spellings were merged only when they matched one brand; ambiguous codes were not guessed.">
                <Bars data={c.make_outcome} horizontal color="var(--purple)" />
              </Card>
              <Card title="Largest brand merges">
                <Table rows={c.merges} cols={[
                  ["Raw code", (r) => r.raw], ["Cleaned brand", (r) => r.clean], ["Reports", (r) => fmt(r.rows)],
                ]} />
              </Card>
              <Card title="Are the UNKNOWN-status theft reports different?"
                    note="Tests on the real theft reports with UNKNOWN status vs those with a known outcome.">
                <Table rows={c.unknown.tests} cols={[
                  ["Column", (r) => r.feature], ["Test", (r) => r.test], ["p-value", (r) => pval(r.p_value)],
                  ["Different?", (r) => r["different? (p < 0.05)"]],
                ]} />
              </Card>
              <Card title="Number columns after cleaning (training rows)" wide>
                <Table rows={c.describe} cols={[
                  ["Column", (r) => r.feature], ["Known", (r) => fmt(r.count)], ["Missing", (r) => fmt(r.missing_pct, 1) + "%"],
                  ["Mean", (r) => fmt(r.mean, 2)], ["Median", (r) => fmt(r.median, 2)], ["Min", (r) => fmt(r.min, 2)],
                  ["Max", (r) => fmt(r.max, 2)], ["Skew", (r) => fmt(r.skew, 2)],
                ]} />
              </Card>
            </div>
          </>
        );
      }}
    </Loader>
  );
}

export function Statistics() {
  return (
    <Loader path="/api/statistics">
      {(s) => {
        const b = s.bootstrap, lg = s.logit;
        const yes = (v) => (v ? "yes" : "no");
        return (
          <>
            <p className="note intro">
              All tests use the {fmt(s.n)} training reports only ({fmt(s.recovered)} recovered), so the test reports stay unseen.
              "Significant" means p &lt; 0.05.
            </p>
            <div className="stats">
              <Stat label="Recovery rate (bootstrap)" value={pct(b.rate, 2)} sub={`95% CI ${pct(b.lo, 2)} - ${pct(b.hi, 2)}`} />
              <Stat label="Logistic regression: LR test" value={`χ² ${fmt(lg.full.lr, 1)}`} sub={`df ${lg.full.lr_df}, p ${pval(lg.full.lr_p)}`} />
              <Stat label="Pseudo R²" value={fmt(lg.full.pseudo_r2, 3)} sub="weak, but real, signal" />
              <Stat label="Entropy of the outcome" value={fmt(s.entropy.root, 4)} sub="bits: very little uncertainty to explain" />
            </div>
            <div className="grid">
              <Card title="Two-group comparisons (odds ratios with 95% CI)" wide
                    note="Odds ratio above 1 = that group is recovered more often. If the interval crosses 1, the difference could be chance.">
                <CiBars data={s.ztests.map((r) => ({ name: r.comparison, value: r.odds_ratio, lo: r.or_lo, hi: r.or_hi }))}
                        refLine={1} refLabel="no difference" decimals={2} color="var(--teal)" domain={[0, "auto"]} />
                <Table rows={s.ztests} cols={[
                  ["Comparison", (r) => r.comparison], ["Rate (group)", (r) => pct(r.rate1)], ["Rate (others)", (r) => pct(r.rate0)],
                  ["z", (r) => fmt(r.z, 2)], ["p-value", (r) => pval(r.p)], ["Significant", (r) => yes(r.significant)],
                ]} />
              </Card>
              <Card title="Number columns: recovered vs not recovered" wide
                    note="Welch t-test and Mann-Whitney U (no normality assumption). Cohen's d shows the size of the difference.">
                <Table rows={s.ttests} cols={[
                  ["Column", (r) => r.feature], ["Mean (recovered)", (r) => fmt(r.mean_recovered, 2)], ["Mean (not)", (r) => fmt(r.mean_not, 2)],
                  ["t", (r) => fmt(r.t, 2)], ["p (t-test)", (r) => pval(r.p_t)], ["p (Mann-Whitney)", (r) => pval(r.p_mw)],
                  ["Cohen's d", (r) => fmt(r.cohens_d, 2)], ["Significant", (r) => yes(r.significant)],
                ]} />
              </Card>
              <Card title={`Chi-square: ${s.chisquare.feature} vs recovery`}
                    note={`χ² ${fmt(s.chisquare.chi2, 1)}, df ${s.chisquare.dof}, p ${pval(s.chisquare.p)}. Residuals above +2 or below -2 stand out.`}>
                <Bars data={s.chisquare.rows.map((r) => ({ name: r.group, value: r.residual }))} horizontal color="var(--orange)" decimals={2} />
              </Card>
              <Card title="Information gain (entropy)" note="How much each column reduces uncertainty about recovery. Gain ratio corrects for columns with many values.">
                <Table rows={s.entropy.rows} cols={[
                  ["Column", (r) => r.feature], ["Values", (r) => fmt(r.values)],
                  ["Info gain", (r) => fmt(r.info_gain, 5)], ["Gain ratio", (r) => fmt(r.gain_ratio, 5)],
                ]} />
              </Card>
              <Card title="Statistical logistic regression: which groups of columns matter" wide
                    note="Likelihood-ratio test for each group of columns (does the model get worse without it?).">
                <Table rows={lg.lr_groups} cols={[
                  ["Group", (r) => r.group], ["df", (r) => r.df], ["LR χ²", (r) => fmt(r.lr, 2)],
                  ["p-value", (r) => pval(r.p)], ["Significant", (r) => yes(r.significant)],
                ]} />
              </Card>
              {Array.isArray(lg.backward_kept) && (
                <Card title="Final logistic regression (after backward selection): odds ratios" wide
                      note="Above 1 = more likely recovered. Numbers are per 1 standard deviation; categories are compared with their reference group.">
                  <CiBars data={lg.backward_kept.map((r) => ({ name: r.term, value: r.or, lo: r.or_lo, hi: r.or_hi }))}
                          refLine={1} refLabel="no effect" decimals={2} color="var(--purple)" domain={[0, "auto"]} />
                </Card>
              )}
            </div>
          </>
        );
      }}
    </Loader>
  );
}
