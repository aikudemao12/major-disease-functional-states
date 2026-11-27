#!/usr/bin/env python3
"""Prepare the verified harmonised risk sets and household linkage for analysis."""

from pathlib import Path
import csv, json, hashlib, shutil, argparse, os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "raw_rebuild"
from input_paths import source_files

_inputs = source_files()
FILES = {
    "HRS": (_inputs["RAND"], "hhidpn", range(1, 16)),
    "ELSA": (_inputs["ELSA"], "idauniq", range(1, 10)),
    "SHARE": (_inputs["SHARE"], "mergeid", (1, 2, 4, 5, 6, 7, 8)),
}
HRS_GW = _inputs["HRS_GW"]


def clean_id(s):
    return s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def selected(path, idcol, wanted):
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    cols = [x for x in wanted if x in header]
    d = pd.read_csv(
        path, usecols=[idcol] + cols, dtype={idcol: "string"}, low_memory=False
    )
    d[idcol] = clean_id(d[idcol])
    return d.drop_duplicates(idcol).set_index(idcol)


def get(raw, col, ids):
    return (
        pd.to_numeric(raw[col].reindex(ids), errors="coerce").to_numpy(float)
        if col in raw
        else np.full(len(ids), np.nan)
    )


def components(d):
    ids = d.id.unique()
    mapping = {x: i for i, x in enumerate(ids)}
    parent = list(range(len(ids)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        x, y = find(x), find(y)
        if x != y:
            parent[max(x, y)] = min(x, y)

    parts = []
    for role, wcol in [("pre", "pre_wave"), ("index", "wave"), ("post", "post_wave")]:
        s = d.loc[
            d[f"{role}_household"].notna() & d[f"{role}_household"].ne(""),
            ["id", "country", wcol, f"{role}_household"],
        ].copy()
        s.columns = ["id", "country", "hhwave", "household"]
        s.country = s.country.fillna(-1)
        parts.append(s)
    t = pd.concat(parts).drop_duplicates()
    for a in t.groupby(["country", "hhwave", "household"]).id.unique():
        for x in a[1:]:
            union(mapping[a[0]], mapping[x])
    cm = {x: f"hhc_{find(i)}" for x, i in mapping.items()}
    d["household_component"] = d.id.map(cm)
    t["component"] = t.id.map(cm)
    assert t.groupby(["country", "hhwave", "household"]).component.nunique().max() == 1
    assert d.groupby("id").household_component.nunique().max() == 1
    return {
        "persons": len(ids),
        "components": d.household_component.nunique(),
        "household_wave_keys": len(t.groupby(["country", "hhwave", "household"])),
        "unlinked_keys": 0,
    }


def main(source_cache=None, output_root=None):
    outroot = ROOT if output_root is None else Path(output_root)
    outroot.mkdir(parents=True, exist_ok=True)
    incache = SOURCE / "cache" if source_cache is None else Path(source_cache)
    for f in ("cache", "results", "logs", "checkpoint"):
        (outroot / f).mkdir(exist_ok=True)
    audit = {}
    for cohort, (path, idcol, waves) in FILES.items():
        d = pd.read_parquet(incache / f"{cohort.lower()}_enriched.parquet")
        d.id = clean_id(d.id)
        wanted = [
            f"r{w}{s}"
            for w in waves
            for s in ("mstat", "adlfivem", "rcaany", "rfaany", "rcaany_e", "rfaany_e")
        ] + [f"h{w}rcaany" for w in waves]
        raw = selected(path, idcol, wanted)
        if cohort == "HRS":
            gw = selected(HRS_GW, idcol, wanted)
            raw = raw.join(gw[[x for x in gw if x not in raw]], how="left")
        old = d.married_partnered.copy()
        mstat = np.full(len(d), np.nan)
        for w in waves:
            m = d.pre_wave.eq(w)
            mstat[m] = get(raw, f"r{w}mstat", d.loc[m, "id"])
        d["married_partnered"] = np.where(
            np.isfinite(mstat), np.isin(mstat, [1, 2, 3]).astype(float), np.nan
        )
        for role, wcol in [("pre", "pre_wave"), ("post", "post_wave")]:
            flag = np.full(len(d), np.nan)
            care_exp = np.full(len(d), np.nan)
            for w in waves:
                m = d[wcol].eq(w)
                ids = d.loc[m, "id"]
                flag[m] = get(raw, f"r{w}adlfivem", ids)
                ic = (
                    f"h{w}rcaany"
                    if cohort == "SHARE"
                    else (f"r{w}rcaany_e" if cohort == "ELSA" else f"r{w}rcaany")
                )
                fc = f"r{w}rfaany_e" if cohort == "ELSA" else f"r{w}rfaany"
                a, b = get(raw, ic, ids), get(raw, fc, ids)
                valid = np.isin(a, [0, 1]) & np.isin(b, [0, 1])
                care_exp[m] = np.where(
                    valid, ((a == 1) | (b == 1)).astype(float), np.nan
                )
            if role == "post":
                interviewed = d.post_status.eq("alive_interviewed").to_numpy()
                flag[~interviewed] = np.nan
                care_exp[~interviewed] = np.nan
            d[f"{role}_adl_items_missing"] = flag
            d[f"{role}_care_explicit"] = care_exp
        hh = components(d)
        d.to_parquet(
            outroot / "cache" / f"{cohort.lower()}_verified.parquet", index=False
        )
        changed = (~np.isclose(old, d.married_partnered, equal_nan=True)).sum()
        audit[cohort] = {
            "rows": len(d),
            "marital_rows_corrected": int(changed),
            "marital_missing": int(d.married_partnered.isna().sum()),
            "households": hh,
            "pre_adl_flag_available": int(d.pre_adl_items_missing.notna().sum()),
            "post_explicit_care_available": int(d.post_care_explicit.notna().sum()),
        }
        print(cohort, json.dumps(audit[cohort]), flush=True)
    (outroot / "results" / "cache_preparation_audit.json").write_text(
        json.dumps(audit, indent=2)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-cache")
    ap.add_argument("--output-root")
    a = ap.parse_args()
    main(a.source_cache, a.output_root)
