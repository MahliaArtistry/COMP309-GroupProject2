import React from "react";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
} from "recharts";
import { Loader, Card, Stat, Bars, Table, fmt } from "./components.jsx";
import { dash } from "./api.js";

// Honest (leaky rows removed) vs leaky (all rows) ROC AUC for every model in the team's shared benchmark
function HonestVsLeaky({ rows }) {
  const data = rows.map((r) => ({ label: `${r.person} · ${r.model}`, honest: r.honest, leaky: r.all_rows }));
  return (
    <ResponsiveContainer width="100%" height={Math.max(260, data.length * 46 + 60)}>
      <BarChart data={data} layout="vertical" margin={{ top: 8, right: 40, left: 8, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--grid)" />
        <XAxis type="number" domain={[0.5, 0.75]} tickFormatter={(v) => v.toFixed(2)} />
        <YAxis type="category" dataKey="label" width={220} tick={{ fontSize: 12 }} />
        <Tooltip formatter={(v) => fmt(v, 3)} cursor={{ fill: "var(--hover)" }} />
        <Legend verticalAlign="top" wrapperStyle={{ fontSize: 12 }} />
        <Bar dataKey="leaky" name="All rows (leaky)" fill="var(--orange)" isAnimationActive={false} />
        <Bar dataKey="honest" name="Theft reports only (honest)" fill="var(--blue)" isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export default function Team() {
  return (
    <Loader path={dash("team")}>
      {(t) => {
        const lt = Object.fromEntries(t.our_leak_test.map((r) => [r.model, r]));
        const rf = lt["Random Forest"];
        const team = t.pipelines[0];
        const both = t.benchmark.filter((r) => r.honest != null);
        return (
          <>
            <p className="note intro">
              A <b>leak</b> is information the model would not have in real use that gives away the answer. The police
              file contains found / seized bikes and police-initiated records: the police already had those bikes, so
              they are "recovered" far more often. Our earlier models kept them, and they inflated the scores.
            </p>
            <div className="stats">
              <Stat label="Leaky rows in the team pipeline" value={fmt(team.found_rows + team.police_rows)}
                    sub={`${fmt(team.found_recovered + team.police_recovered)} of its ${fmt(team.recovered)} recovered bikes (${fmt((team.found_recovered + team.police_recovered) / team.recovered * 100, 0)}%)`} />
              <Stat label="Our leak test (Random Forest)" value={`${fmt(rf.clean, 3)} → ${fmt(rf.with_leak, 3)}`}
                    sub="ROC AUC on clean data → after adding the leaky rows back" />
              <Stat label="Scored on real thefts only" value={fmt(rf.with_leak_real_thefts, 3)}
                    sub="most of the 'gain' disappears: it came from the leak" />
              <Stat label="Best honest score (team benchmark)" value={fmt(Math.max(...both.map((r) => r.honest)), 3)}
                    sub="Logistic Regression, theft reports only" />
            </div>
            <div className="grid">
              <Card title="Same models, with and without the leaky rows"
                    note={t.sources.benchmark}>
                <HonestVsLeaky rows={both} />
              </Card>
              <Card title="Proof: our own model with and without the leaky rows"
                    note="clean/extra_leak_check.py adds the found / police rows back to our training data.">
                <Bars data={t.our_leak_test.flatMap((r) => [
                  { label: `${r.model} · clean data`, value: r.clean },
                  { label: `${r.model} · + leaky rows`, value: r.with_leak },
                  { label: `${r.model} · + leaky, scored on real thefts`, value: r.with_leak_real_thefts },
                ])} horizontal decimals={3} color="var(--blue)" highlight={(x) => x.label.endsWith("+ leaky rows")}
                      refLine={0.5} refLabel="guessing" labelWidth={290} />
              </Card>
              <Card wide title="Every team member's models"
                    note={`'Own folder' is what each person reported from their own code; ${t.sources.drop}`}>
                <Table rows={t.benchmark} best={(r) => r.person === "Mahlia" && r.model === "Logistic Regression"} cols={[
                  { name: "Person", get: (r) => r.person },
                  { name: "Model", get: (r) => r.model },
                  { name: "Own folder", get: (r) => fmt(r.own, 3) },
                  { name: "All rows (leaky)", get: (r) => fmt(r.all_rows, 3) },
                  { name: "Honest", get: (r) => fmt(r.honest, 3) },
                  { name: "AUC drop without leak", get: (r) => fmt(r.drop, 3) },
                ]} />
              </Card>
              <Card wide title="Types of leakage in each person's code" note={t.sources.leak_types}>
                <Table rows={[...t.leak_types.rows.map((r) => [r.type, ...r.values]), ["Leakage left", ...t.leak_types.left]]}
                       cols={[{ name: "Check", get: (r) => r[0] },
                              ...t.leak_types.people.map((p, i) => ({ name: p, get: (r) => r[i + 1] }))]} />
              </Card>
              <Card title="Rows each pipeline keeps">
                <Table rows={t.pipelines} cols={[
                  { name: "Pipeline", get: (r) => r.pipeline },
                  { name: "Rows", get: (r) => fmt(r.rows) },
                  { name: "Recovered", get: (r) => `${fmt(r.recovered)} (${fmt(r["rate_%"], 2)}%)` },
                  { name: "Found rows (recovered)", get: (r) => `${fmt(r.found_rows)} (${fmt(r.found_recovered)})` },
                  { name: "Police rows (recovered)", get: (r) => `${fmt(r.police_rows)} (${fmt(r.police_recovered)})` },
                ]} />
              </Card>
              <Card title="Who contributed what" note={`Team results as of ${t.as_of}.`}>
                <Table rows={t.credits} cols={[
                  { name: "Person", get: (r) => r.person },
                  { name: "Contribution", get: (r) => r.idea },
                ]} />
              </Card>
            </div>
          </>
        );
      }}
    </Loader>
  );
}
