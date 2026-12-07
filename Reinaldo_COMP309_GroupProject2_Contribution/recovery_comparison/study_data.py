"""Load the pinned Toronto Police snapshot and enforce event-level partitions."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

HERE = Path(__file__).resolve().parent
DATA_SHA256 = "0f3f225bf9407b23063bf4e59a11389e82b3809c3626f999f16a3fe623e7f988"
SPLIT_SHA256 = "30a88a4777d303fd940b8cad5b8b73e161d273f66e48fdbc6e9e607a1c25e985"
EVENT = "EVENT_UNIQUE_ID"
SPLIT_FILE = HERE / "event_splits.csv"
CAT = ["OCC_MONTH", "OCC_DOW", "BIKE_TYPE", "BIKE_MAKE", "LOCATION_TYPE", "PREMISES_TYPE"]
NUM = ["OCC_YEAR", "OCC_HOUR", "LOG_BIKE_COST", "LOG_REPORT_DELAY"]
PARTITIONS = ("train", "validation", "test")
FOLDS = 4
SEED = 20261207


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_snapshot(path):
    actual = sha256(path)
    if actual != DATA_SHA256:
        raise ValueError(f"Unexpected dataset SHA-256 {actual}. See README.md for the pinned CSV.")
    raw = pd.read_csv(path, low_memory=False)
    if not raw.OBJECTID.is_unique:
        raise ValueError("Expected unique raw OBJECTID values.")
    status = raw.STATUS.str.strip().str.upper()
    data = raw.assign(STATUS=status).sort_values("OBJECTID")
    steps = []

    def audit_step(label, df):
        steps.append({"step": label, "rows": len(df), "events": df[EVENT].nunique(),
                      "recovered": int(df.STATUS.eq("RECOVERED").sum()),
                      "stolen": int(df.STATUS.eq("STOLEN").sum()),
                      "unknown": int(df.STATUS.eq("UNKNOWN").sum())})

    audit_step("Raw snapshot", data)
    data = data.loc[data.OCC_YEAR.ge(2014)]
    audit_step("Occurrence year 2014 onward", data)
    data = data.loc[data.STATUS.isin(["STOLEN", "RECOVERED"])]
    audit_step("Known outcome", data)
    data = data.loc[data[EVENT].notna() & data[EVENT].str.strip().ne("")]
    audit_step("Nonblank event ID", data)
    data = data.drop_duplicates(subset=data.columns.drop("OBJECTID")).copy()
    audit_step("Full known-outcome cohort after exact deduplication", data)
    offence = data.PRIMARY_OFFENCE.str.strip().str.upper()
    data["theft_proxy"] = offence.str.match(r"^(?:THEFT\b|B&E\b|ROBBERY\b)", na=False)
    data["recovered"] = data.STATUS.eq("RECOVERED").astype("int8")
    audit_step("Primary theft-report proxy", data.loc[data.theft_proxy])
    return raw, data, pd.DataFrame(steps)


def make_assignments(data):
    """One-time split generation. Stratify event IDs by both cohorts' membership and outcome."""
    events = data.assign(primary_recovery=data.theft_proxy & data.recovered.eq(1)).groupby(EVENT).agg(
        primary=("theft_proxy", "max"), primary_recovery=("primary_recovery", "max"),
        full_recovery=("recovered", "max")
    )
    strata = events.astype(int).astype(str).agg("".join, axis=1)
    development, test = train_test_split(events.index, test_size=0.20, random_state=SEED,
                                         stratify=strata)
    train, validation = train_test_split(development, test_size=0.25, random_state=SEED + 1,
                                         stratify=strata.loc[development])
    assignment = pd.DataFrame(index=events.index, columns=["partition", "train_cv_fold"])
    for label, ids in zip(PARTITIONS, (train, validation, test)):
        assignment.loc[ids, "partition"] = label
    train = train.sort_values()
    splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + 2)
    for fold, (_, held) in enumerate(splitter.split(train, strata.loc[train]), start=1):
        assignment.loc[train[held], "train_cv_fold"] = fold
    return assignment.reset_index()


def attach_assignments(data):
    # Canonicalize CRLF so the same manifest is accepted on Windows and Linux checkouts.
    manifest = SPLIT_FILE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(manifest).hexdigest() != SPLIT_SHA256:
        raise ValueError("event_splits.csv differs from the frozen manifest.")
    assignment = pd.read_csv(SPLIT_FILE, dtype={"train_cv_fold": "Int64"})
    if set(data[EVENT]) != set(assignment[EVENT]):
        raise ValueError("Dataset and frozen manifest have different event sets.")
    valid = (assignment.partition.isin(PARTITIONS).all()
             and assignment.loc[assignment.partition.eq("train"), "train_cv_fold"].isin(range(1, FOLDS + 1)).all()
             and assignment.loc[~assignment.partition.eq("train"), "train_cv_fold"].isna().all())
    if not valid:
        raise ValueError("Invalid partition or CV fold in the frozen manifest.")
    return data.merge(assignment, on=EVENT, how="left", validate="many_to_one")


def features(data):
    """Deterministic row-wise cleaning, with learned transforms fitted separately."""
    x = data[CAT + ["OCC_YEAR", "OCC_HOUR"]].copy()
    for name in CAT:
        category = x[name].astype("string").str.strip().str.upper()
        category = category.mask(category.isin(["", "UNKNOWN", "UNKNOWN MAKE", "UNK", "N/A"]))
        x[name] = category.astype(object).where(category.notna(), np.nan)
    x["OCC_HOUR"] = x.OCC_HOUR.where(x.OCC_HOUR.between(0, 23))
    x["LOG_BIKE_COST"] = np.log1p(data.BIKE_COST.where(data.BIKE_COST.gt(0)))
    occured = pd.to_datetime(data.OCC_DATE, format="%m/%d/%Y %I:%M:%S %p", errors="coerce", utc=True)
    reported = pd.to_datetime(data.REPORT_DATE, format="%m/%d/%Y %I:%M:%S %p", errors="coerce", utc=True)
    delay = (reported - occured).dt.total_seconds() / 86400
    x["LOG_REPORT_DELAY"] = np.log1p(delay.where(delay.ge(0)))
    return x
