"""Draw comparison figures and write descriptive audit tables."""

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from study_data import CAT, EVENT, NUM, features

COLORS = ("#185985", "#b54527", "#50804a", "#805a9a", "#bf7621", "#007f83")


def finish(fig, path):
    fig.savefig(path, dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def model_comparison_figure(metrics, destination):
    ranked = metrics.loc[metrics.cohort.eq("primary")].sort_values("ap", ascending=False)
    contributor_colors = dict(zip(("Reinaldo", "Anthony", "Sahil", "Mahlia", "Baseline"),
                                  (*COLORS[:4], "#767676")))
    estimators = ranked.estimator.str.replace("Histogram gradient boosting", "Histogram boosting")
    labels = estimators.where(ranked.author.eq("Baseline"), ranked.author + " · " + estimators)
    positions = np.arange(len(ranked))
    colors = ranked.author.map(contributor_colors)
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(13, max(7.6, len(ranked) * .42)), layout="constrained")
    for ax, (metric, title, baseline, fmt) in zip(axes, (
        ("ap", "Average precision", ranked.prevalence.iloc[0], "{:.4f}"),
        ("roc_auc", "ROC-AUC", .5, "{:.3f}"),
        ("top_recall", "Top 10% recall", .10, "{:.1%}"),
    )):
        bars = ax.barh(positions, ranked[metric], color=colors, height=.65)
        ax.bar_label(bars, labels=[fmt.format(value) for value in ranked[metric]], padding=3, fontsize=8,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": .6})
        ax.axvline(baseline, color="#393d40", linestyle=":", lw=1.15)
        limit = max(baseline, ranked[metric].max()) * 1.25
        ax.set(title=title, xlim=(0, limit))
        ax.xaxis.grid(True, alpha=.18)
        ax.set_axisbelow(True)
    axes[0].set_yticks(positions, labels, fontsize=9)
    axes[0].invert_yaxis()
    axes[2].xaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("Primary holdout results by model", fontsize=15)
    finish(fig, destination)


def dataset_cleaning_figure(exclusions, destination):
    stage_labels = {
        "Raw snapshot": "Original export",
        "Occurrence year 2014 onward": "Occurrence year 2014 onward",
        "Known outcome": "Known outcomes only",
        "Full known-outcome cohort after exact deduplication": "Deduplicated full cohort",
        "Primary theft-report proxy": "Cleaned primary cohort",
    }
    stages = exclusions.set_index("step").loc[list(stage_labels)].rename(index=stage_labels)
    stages_for_classes = stages.loc[["Original export", "Deduplicated full cohort", "Cleaned primary cohort"]]
    fig, (counts, classes) = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained")
    bars = counts.barh(stages.index, stages.rows, height=.57, color=COLORS[0])
    counts.bar_label(bars, fmt="{:,.0f}", padding=4)
    counts.invert_yaxis()
    counts.set(title="Rows retained after each step", xlabel="Bicycle rows", xlim=(0, stages.rows.max() * 1.22))
    counts.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    counts.xaxis.grid(True, alpha=.18)
    counts.set_axisbelow(True)

    positions = np.arange(len(stages_for_classes))
    for index, (label, color) in enumerate(zip(("Stolen", "Recovered", "Unknown"), COLORS[:3])):
        values = stages_for_classes[label.lower()].to_numpy()
        x = positions + (index - 1) * .23
        bars = classes.bar(x, values, width=.20, label=label, color=color)
        classes.bar_label(bars, [f"{value:,}" if value else "" for value in values], padding=3, fontsize=8)
        for zero in x[values == 0]:
            classes.text(zero, 1.4, "0", ha="center", va="bottom", fontsize=8)
    classes.set(title="Outcome counts before and after cleaning", ylabel="Bicycle rows (log scale)",
                xticks=positions, xticklabels=["Original\nexport", "Deduplicated\nfull cohort", "Cleaned\nprimary cohort"],
                yscale="log", ylim=(1, 180000))
    classes.legend(loc="upper center", ncols=3, fontsize=8, frameon=False)
    classes.yaxis.grid(True, alpha=.18)
    classes.set_axisbelow(True)
    fig.suptitle("Original and cleaned Toronto bicycle theft data", fontsize=15)
    finish(fig, destination)


def render_summary_figures(results_dir):
    """Build the report's new charts directly from the saved study tables."""
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    metrics = pd.read_csv(results_dir / "test_metrics.csv", float_precision="round_trip")
    exclusions = pd.read_csv(results_dir / "cohort_exclusions.csv")
    model_comparison_figure(metrics, fig_dir / "model_comparison.png")
    dataset_cleaning_figure(exclusions, fig_dir / "dataset_cleaning.png")


def curve_figure(metrics, predictions, kind, destination):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    y = predictions.recovered
    metric = "ap" if kind == "pr" else "roc_auc"
    for ax, (author, models) in zip(axes.flat, metrics.loc[metrics.author.ne("Baseline")].groupby("author")):
        for i, row in enumerate(models.itertuples()):
            s = predictions[f"{row.model}_score"]
            style = "-" if i < len(COLORS) else "--"
            if kind == "pr":
                precision, recall, _ = precision_recall_curve(y, s)
                ax.step(recall, precision, where="post", color=COLORS[i % len(COLORS)], ls=style, lw=1.35,
                        label=f"{row.estimator} ({getattr(row, metric):.3f})")
            else:
                fpr, tpr, _ = roc_curve(y, s)
                ax.plot(fpr, tpr, color=COLORS[i % len(COLORS)], ls=style, lw=1.35,
                        label=f"{row.estimator} ({getattr(row, metric):.3f})")
        if kind == "pr":
            ax.axhline(y.mean(), linestyle=":", color="#474747", label="Prevalence baseline")
            ax.set_yscale("symlog", linthresh=0.01)
            ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.01))
            ticks = [0, .005, .01, .02, .05, .10, .25, .50, 1]
            ax.set_yticks(ticks, [f"{value:g}" for value in ticks])
        else:
            ax.plot([0, 1], [0, 1], linestyle=":", color="#474747", label="Chance reference")
            ax.set(xlabel="False positive rate", ylabel="True positive rate", ylim=(0, 1.01))
        ax.set(title=author, xlim=(0, 1))
        ax.grid(alpha=.18)
        ax.legend(fontsize=7.6)
    fig.suptitle("Primary holdout | Precision–recall (AP)" if kind == "pr" else "Primary holdout | ROC (AUC)")
    finish(fig, destination)


def confusion_figure(metrics, destination):
    fig, axes = plt.subplots(math.ceil(len(metrics) / 4), 4, figsize=(12, 15), layout="constrained")
    for ax, row in zip(axes.flat, metrics.itertuples()):
        counts = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        by_class = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(by_class, vmin=0, vmax=1, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{counts[i, j]:,}", ha="center", va="center",
                        color="white" if by_class[i, j] > .55 else "#17212d")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Not recovered", "Recovered"],
               yticklabels=["Not recovered", "Recovered"])
        ax.tick_params(labelsize=6.8)
        heading = row.estimator.replace("Histogram gradient boosting", "Histogram boosting")
        owner = "" if row.author == "Baseline" else row.author + "\n"
        ax.set_title(owner + heading, fontsize=8.7)
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_axis_off()
    fig.supxlabel("Predicted class")
    fig.supylabel("Observed class")
    fig.suptitle("Primary holdout | Validation-frozen threshold")
    finish(fig, destination)


def audit_tables(raw, full, primary, exclusions, out, save):
    save(exclusions, out / "cohort_exclusions.csv")
    summary = pd.crosstab(raw.PRIMARY_OFFENCE.fillna("Missing"), raw.STATUS).reset_index()
    save(summary, out / "offence_status_audit.csv")
    detailed = (full.groupby(["theft_proxy", "PRIMARY_OFFENCE", "STATUS"], dropna=False)
                     .size().rename("rows").reset_index())
    save(detailed, out / "cohort_offence_counts.csv")
    x = features(primary)
    missing = [{"feature": col, "missing": x[col].isna().sum(),
                "missing_fraction": x[col].isna().mean()} for col in x]
    save(pd.DataFrame(missing), out / "feature_missingness_primary.csv")
    raw_missing = pd.DataFrame({"column": raw.columns, "missing": raw.isna().sum().to_numpy(),
                                "missing_fraction": raw.isna().mean().to_numpy(),
                                "distinct_nonmissing": raw.nunique().to_numpy()})
    save(raw_missing, out / "raw_column_quality.csv")
    use = {col: "Report-available feature with possible record revisions" for col in CAT + ["OCC_YEAR", "OCC_HOUR"]}
    use.update({"BIKE_COST": "Positive values log-transformed; nonpositive values treated as missing",
                "OCC_DATE": "Only used to derive report-time delay in the main analyses",
                "REPORT_DATE": "Only used to derive report-time delay in the main analyses",
                "STATUS": "Binary target only; UNKNOWN excluded",
                "PRIMARY_OFFENCE": "Cohort proxy and leakage audit only; possible post-outcome label",
                EVENT: "Grouping and audit only", "OBJECTID": "Deduplication and label-independent tie handling only",
                "BIKE_SPEED": "Excluded: mixed units", "BIKE_MODEL": "Excluded: sparse free text and uncertain availability",
                "BIKE_COLOUR": "Excluded: sparse high-cardinality codes and possible later detail entry"})
    save(pd.DataFrame([{"column": c, "decision": use.get(c, "Excluded: redundant, administrative, or location code")}
                       for c in raw]), out / "feature_decisions.csv")
    years = []
    for name, df in (("Primary theft-report proxy", primary), ("Full known outcome", full)):
        yy = df.groupby("OCC_YEAR")["recovered"].agg(rows="size", recovered="sum").reset_index()
        yy["prevalence"] = yy.recovered / yy.rows
        yy.insert(0, "cohort", name)
        years.append(yy)
    annual = pd.concat(years, ignore_index=True)
    save(annual, out / "annual_outcomes.csv")
    q = (x.assign(recovered=primary.recovered).groupby("recovered")[NUM]
           .quantile([0, .25, .5, .75, .95, 1]).rename_axis(index=["recovered", "quantile"]).reset_index())
    save(q, out / "numeric_distributions_primary.csv")
    cat_counts = pd.concat([x[col].fillna("Missing").value_counts().rename("rows")
                            .rename_axis("value").reset_index().assign(feature=col) for col in CAT])
    save(cat_counts[["feature", "value", "rows"]], out / "category_distributions_primary.csv")
    size = full.groupby(EVENT).recovered.agg(rows="size", recoveries="sum")
    event_summary = pd.DataFrame([{
        "cohort": "full", "events": len(size), "multi_row_events": size.rows.gt(1).sum(),
        "mixed_status_events": (size.recoveries.gt(0) & size.recoveries.lt(size.rows)).sum()
    }])
    save(event_summary, out / "event_quality.csv")
    return x, annual


def audit_figure(raw, primary, x, annual, destination):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), layout="constrained")
    counts = raw.STATUS.value_counts().reindex(["STOLEN", "RECOVERED", "UNKNOWN"])
    ax = axes[0, 0]
    bars = ax.bar(counts.index.str.title(), counts, color="#185985")
    ax.bar_label(bars, fmt="{:,.0f}", fontsize=8)
    ax.set(title="Raw outcome labels", ylabel="Rows (log scale)", yscale="log", ylim=(100, 110000))
    ax = axes[0, 1]
    for i, (name, yy) in enumerate(annual.groupby("cohort")):
        ax.plot(yy.OCC_YEAR, 100 * yy.prevalence, "o-", markersize=3, label=name, color=COLORS[i])
    ax.set(title="Observed recovery by occurrence year", ylabel="Recovered (%)", xlabel="Occurrence year")
    ax.legend(fontsize=7)
    ax = axes[1, 0]
    missing = 100 * x.isna().mean().sort_values()
    ax.barh(missing.index.str.replace("_", " ").str.title(), missing, color="#50804a")
    ax.set(title="Primary feature missingness after cleaning", xlabel="Missing before imputation (%)")
    ax.tick_params(axis="y", labelsize=7)
    ax = axes[1, 1]
    for i, (value, name) in enumerate(((0, "Stolen"), (1, "Recovered"))):
        delay = np.expm1(x.loc[primary.recovered.eq(value), "LOG_REPORT_DELAY"])
        edges = [0, np.nextafter(0., 1.), 1, 2, 7, 30, np.inf]
        frac = np.histogram(delay.dropna(), bins=edges)[0] / delay.notna().sum()
        ax.bar(np.arange(len(frac)) + .36 * i, 100 * frac, width=.35, label=name, color=COLORS[i])
    ax.set(title="Primary report delay by outcome", ylabel="Within-outcome rows (%)",
           xticks=np.arange(6) + .18, xticklabels=["Zero", ">0–<1", "1–<2", "2–<7", "7–<30", "30+"], xlabel="Days")
    ax.legend(fontsize=8)
    finish(fig, destination)


def build_figures(raw, full, primary, exclusions, metrics, bootstrap, importance, out, save):
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    source_features, annual = audit_tables(raw, full, primary, exclusions, out, save)
    audit_figure(raw, primary, source_features, annual, fig_dir / "data_quality.png")

    ranked = metrics.loc[metrics.cohort.eq("primary")]
    predictions = pd.read_csv(out / "test_predictions_primary.csv.gz", float_precision="round_trip")
    curve_figure(ranked, predictions, "pr", fig_dir / "precision_recall.png")
    curve_figure(ranked, predictions, "roc", fig_dir / "roc.png")
    confusion_figure(ranked, fig_dir / "confusion_matrices.png")

    chosen = ranked.loc[ranked.selected_on_validation].iloc[0]
    important = importance.loc[importance.model.eq(chosen.model)].sort_values("mean_ap_drop")
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ax.barh(important.feature.str.replace("_", " ").str.title(), important.mean_ap_drop,
            color=np.where(important.mean_ap_drop >= 0, "#185985", "#b54527"))
    ax.axvline(0, color="#444444", linewidth=.8)
    ax.set(title=f"Validation permutation importance | {chosen.author} {chosen.estimator}",
           xlabel="Mean decrease in average precision")
    finish(fig, fig_dir / "validation_importance.png")

    top = ranked.loc[ranked.author.ne("Baseline"), ["model", "author", "estimator", "ap"]]
    col = bootstrap.loc[bootstrap.cohort.eq("primary") & bootstrap.metric.eq("ap")]
    diffs = top.merge(col, on="model").sort_values("ap")
    fig, ax = plt.subplots(figsize=(9.5, max(7, len(diffs) * .38)), layout="constrained")
    ax.hlines(np.arange(len(diffs)), diffs.difference_ci_low, diffs.difference_ci_high, color="#185985")
    ax.plot(diffs.ap - chosen.ap, np.arange(len(diffs)), "o", color="#185985", markersize=4)
    ax.axvline(0, color="#666666", linestyle=":")
    ax.set(yticks=np.arange(len(diffs)), yticklabels=diffs.author + " " + diffs.estimator,
           xlabel="Holdout AP difference with 95% paired event-cluster interval",
           title=f"Compared with the validation-selected {chosen.author} {chosen.estimator}")
    ax.tick_params(axis="y", labelsize=8)
    finish(fig, fig_dir / "paired_ap.png")
    render_summary_figures(out)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=render_summary_figures.__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the saved study tables")
    render_summary_figures(parser.parse_args().results)
