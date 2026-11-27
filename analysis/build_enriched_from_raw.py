#!/usr/bin/env python3
"""Extract wave-aligned harmonised risk sets from four provider-derived CSV files."""

from __future__ import annotations
import argparse, csv, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from input_paths import source_files

OUT_ROOT = Path(__file__).resolve().parent / "raw_rebuild"
CACHE_DIR = OUT_ROOT / "cache"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

FILES = source_files()

DISEASES = ("stroke", "heart", "cancer")


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


def clean_id(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "<NA>": pd.NA})
    )


def read_selected(
    path: Path, requested: Iterable[str], id_col: str
) -> tuple[pd.DataFrame, list[str]]:
    hdr = read_header(path)
    hdr_set = set(hdr)
    # Handle BOM on first header if present
    bom_map = {h.lstrip("\ufeff"): h for h in hdr}
    req_u = list(dict.fromkeys(requested))
    actual_cols = []
    rename_map = {}
    missing = []
    for c in req_u:
        if c in hdr_set:
            actual_cols.append(c)
        elif c in bom_map:
            actual_cols.append(bom_map[c])
            rename_map[bom_map[c]] = c
        else:
            missing.append(c)
    id_actual = id_col if id_col in hdr_set else bom_map.get(id_col, id_col)
    df = pd.read_csv(
        path, usecols=actual_cols, dtype={id_actual: "string"}, low_memory=False
    )
    if rename_map:
        df = df.rename(columns=rename_map)
    if id_col in df.columns:
        df[id_col] = clean_id(df[id_col])
    return df, missing


def snum(df: pd.DataFrame, col: str | None) -> pd.Series:
    if not col or col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").astype("float64")


def sstr(df: pd.DataFrame, col: str | None) -> pd.Series:
    if not col or col not in df.columns:
        return pd.Series("", index=df.index, dtype="string")
    return df[col].astype("string").str.strip().fillna("")


def status_category(series: pd.Series) -> pd.Series:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64")
    out = np.full(len(arr), "missing", dtype=object)
    out[arr == 1] = "alive_interviewed"
    out[arr == 4] = "alive_nonresponse"
    out[np.isin(arr, [2, 3, 5, 6])] = "died"
    out[arr == 7] = "dropped"
    out[arr == 9] = "unknown"
    out[arr == 0] = "not_in_wave_or_inapplicable"
    return pd.Series(out, index=series.index, dtype="string")


def first_yes_wave(df: pd.DataFrame, wave_to_col: dict[int, str]) -> pd.Series:
    out = pd.Series(pd.NA, index=df.index, dtype="Int64")
    for w, col in sorted(wave_to_col.items()):
        if col not in df.columns:
            continue
        v = snum(df, col)
        m = out.isna() & v.eq(1)
        out.loc[m] = w
    return out


def clean_first_incident_wave(
    df: pd.DataFrame,
    core_waves: tuple[int, ...],
    event_waves: tuple[int, ...],
    ever_cols: dict[int, str],
    first_reported: pd.Series,
) -> pd.Series:
    out = pd.Series(pd.NA, index=df.index, dtype="Int64")
    for w in event_waves:
        prevs = [cw for cw in core_waves if cw < w]
        if not prevs:
            continue
        p = prevs[-1]
        pcol = ever_cols.get(p)
        if not pcol or pcol not in df.columns:
            continue
        pv = snum(df, pcol)
        m = first_reported.eq(w) & pv.eq(0)
        out.loc[m] = w
    return out


def conservative_care(inf: pd.Series, frm: pd.Series) -> np.ndarray:
    a = inf.to_numpy(dtype="float64")
    b = frm.to_numpy(dtype="float64")
    out = np.full(len(a), np.nan, dtype="float64")
    out[(a == 1) | (b == 1)] = 1.0
    out[(a == 0) & (b == 0)] = 0.0
    return out


def smoking_3level(smokev: pd.Series, smoken: pd.Series) -> np.ndarray:
    ev = smokev.to_numpy(dtype="float64")
    nw = smoken.to_numpy(dtype="float64")
    out = np.full(len(ev), np.nan, dtype="float64")
    # 0=never, 1=former, 2=current
    out[(nw == 1)] = 2.0
    out[(ev == 1) & (nw == 0)] = 1.0
    out[(ev == 0) & ((nw == 0) | np.isnan(nw))] = 0.0
    return out


def connected_household_components(df):
    """Link all country-wave-household-person records across wave roles."""
    from prepare_verified_cache import components

    components(df)
    return df["household_component"].to_numpy()


def build_cohort(cohort: str) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    log(f"Loading raw source CSVs for {cohort}...")

    if cohort == "HRS":
        id_col = "hhidpn"
        core_waves = tuple(range(1, 16))
        event_waves = tuple(range(2, 16))
        event_cols = {
            "stroke": {w: f"r{w}stroks" for w in event_waves},
            "heart": {w: f"r{w}hrtatt" for w in event_waves},
            "cancer": {w: f"r{w}cancrs" for w in event_waves},
        }
        ever_cols = {
            "stroke": {w: f"r{w}stroke" for w in core_waves},
            "heart": {
                **{w: f"r{w}hrtatte" for w in (1, 2, 10, 11, 12, 13, 14, 15)},
                **{w: f"r{w}hearte" for w in (3, 4, 5, 6, 7, 8, 9)},
            },
            "cancer": {w: f"r{w}cancre" for w in core_waves},
        }
        broad_heart_cols = {w: f"r{w}hearte" for w in core_waves}
        status_cols = {w: f"r{w}iwstat" for w in core_waves}
        adl_cols = {w: f"r{w}adlfive" for w in core_waves}
        iadl_cols = {w: f"r{w}iadlfour" for w in range(2, 16)}
        mobil_cols = {w: f"r{w}mobilsev" for w in core_waves}
        wealth_cols = {w: f"h{w}atotb" for w in core_waves}
        fin_wealth_cols = {w: f"h{w}atotf" for w in core_waves}
        inf_care = {w: f"r{w}rcaany" for w in event_waves}
        frm_care = {w: f"r{w}rfaany" for w in event_waves}
        age_cols = {w: f"r{w}agey_e" for w in core_waves}
        mstat_cols = {w: f"r{w}mstat" for w in core_waves}
        hhsize_cols = {w: f"h{w}hhres" for w in core_waves}
        hhid_cols = {w: f"h{w}hhid" for w in core_waves}
        hosp_cols = {w: f"r{w}hosp" for w in core_waves}
        doc_cols = {w: f"r{w}doctor" for w in core_waves}
        proxy_cols = {w: f"r{w}proxy" for w in core_waves}
        shlt_cols = {w: f"r{w}shlt" for w in core_waves}
        dep_cols = {w: f"r{w}cesd" for w in range(2, 16)}
        bmi_cols = {w: f"r{w}bmi" for w in core_waves}
        smokev_cols = {w: f"r{w}smokev" for w in core_waves}
        smoken_cols = {w: f"r{w}smoken" for w in core_waves}
        nhm_cols = {w: f"r{w}nhmliv" for w in core_waves}
        wt_cols = {w: f"r{w}wtresp" for w in core_waves}
        comorb_cols = {
            c: {w: f"r{w}{c}" for w in core_waves}
            for c in ("hibpe", "diabe", "lunge", "arthre", "psyche")
        }
        cog_cols_main = {w: f"r{w}tr20" for w in range(3, 14)}
        cog_cols_extra = ["r14tr20p", "r14tr20w", "r15tr20p", "r15tr20w"]
        date_y = {w: f"r{w}iwendy" for w in core_waves}
        date_m = {w: f"r{w}iwendm" for w in core_waves}
        date_f = {w: f"r{w}iwendf" for w in core_waves}

        rand_req = (
            [id_col, "ragender", "raeduc"]
            + list(event_cols["stroke"].values())
            + list(event_cols["cancer"].values())
            + list(ever_cols["stroke"].values())
            + list(ever_cols["cancer"].values())
            + list(broad_heart_cols.values())
            + list(status_cols.values())
            + list(wealth_cols.values())
            + list(fin_wealth_cols.values())
            + list(age_cols.values())
            + list(mstat_cols.values())
            + list(hhsize_cols.values())
            + list(hhid_cols.values())
            + list(hosp_cols.values())
            + list(doc_cols.values())
            + list(proxy_cols.values())
            + list(shlt_cols.values())
            + list(dep_cols.values())
            + list(bmi_cols.values())
            + list(smokev_cols.values())
            + list(smoken_cols.values())
            + list(nhm_cols.values())
            + list(wt_cols.values())
            + [c for m in comorb_cols.values() for c in m.values()]
            + list(cog_cols_main.values())
            + cog_cols_extra
            + list(date_y.values())
            + list(date_m.values())
            + list(date_f.values())
        )
        gw_req = (
            [id_col, "raeducl"]
            + list(event_cols["heart"].values())
            + [v for v in ever_cols["heart"].values() if v.endswith("hrtatte")]
            + list(adl_cols.values())
            + list(iadl_cols.values())
            + list(mobil_cols.values())
            + list(inf_care.values())
            + list(frm_care.values())
        )
        rand_df, m1 = read_selected(FILES["RAND"], rand_req, id_col)
        gw_df, m2 = read_selected(FILES["HRS_GW"], gw_req, id_col)
        rand_df = rand_df.drop_duplicates(id_col, keep="first")
        gw_df = gw_df.drop_duplicates(id_col, keep="first")
        df = rand_df.merge(gw_df, on=id_col, how="left", validate="one_to_one")
        # Construct r14tr20 / r15tr20 combining ftf/tel and web
        for w in (14, 15):
            pcol, wcol = f"r{w}tr20p", f"r{w}tr20w"
            df[f"r{w}tr20"] = snum(df, pcol).combine_first(snum(df, wcol))
            cog_cols_main[w] = f"r{w}tr20"
        educ_orig_col = "raeduc"
        educ_harm_col = "raeducl"
        country_col = None
        missing_cols = m1 + m2

    elif cohort == "ELSA":
        id_col = "idauniq"
        core_waves = tuple(range(1, 10))
        event_waves = tuple(range(2, 10))
        event_cols = {
            "stroke": {w: f"r{w}stroks" for w in event_waves},
            "heart": {w: f"r{w}hrtatt" for w in event_waves},
            "cancer": {w: f"r{w}cancrs" for w in event_waves},
        }
        ever_cols = {
            "stroke": {w: f"r{w}stroke" for w in core_waves},
            "heart": {w: f"r{w}hrtatte" for w in core_waves},
            "cancer": {w: f"r{w}cancre" for w in core_waves},
        }
        broad_heart_cols = {w: f"r{w}hearte" for w in core_waves}
        status_cols = {w: f"r{w}iwstat" for w in core_waves}
        adl_cols = {w: f"r{w}adlfive" for w in core_waves}
        iadl_cols = {w: f"r{w}iadlfour" for w in core_waves}
        mobil_cols = {w: f"r{w}mobilsev" for w in core_waves}
        wealth_cols = {w: f"h{w}atotb" for w in core_waves}
        fin_wealth_cols = {w: f"h{w}atotf" for w in core_waves}
        inf_care = {w: f"r{w}rcaany_e" for w in core_waves}
        frm_care = {w: f"r{w}rfaany_e" for w in core_waves}
        age_cols = {w: f"r{w}agey" for w in core_waves}
        mstat_cols = {w: f"r{w}mstat" for w in core_waves}
        hhsize_cols = {w: f"h{w}hhres" for w in core_waves}
        hhid_cols = {w: f"hh{w}hhid" for w in core_waves}
        hosp_cols = {}
        doc_cols = {}
        proxy_cols = {w: f"r{w}proxy" for w in core_waves}
        shlt_cols = {w: f"r{w}shlt" for w in core_waves}
        dep_cols = {w: f"r{w}cesd" for w in core_waves}
        bmi_cols = {w: f"r{w}mbmi" for w in core_waves}
        smokev_cols = {w: f"r{w}smokev" for w in core_waves}
        smoken_cols = {w: f"r{w}smoken" for w in core_waves}
        nhm_cols = {w: f"r{w}nhmliv" for w in core_waves}
        wt_cols = {w: f"r{w}cwtresp" for w in core_waves}
        comorb_cols = {
            c: {w: f"r{w}{c}" for w in core_waves}
            for c in ("hibpe", "diabe", "lunge", "arthre", "psyche")
        }
        cog_cols_main = {w: f"r{w}tr20" for w in core_waves}
        date_y = {w: f"r{w}iwindy" for w in core_waves}
        date_m = {w: f"r{w}iwindm" for w in core_waves}
        date_f = {w: f"r{w}iwindf" for w in core_waves}

        req = (
            [id_col, "ragender", "raeducl"]
            + [c for m in event_cols.values() for c in m.values()]
            + [c for m in ever_cols.values() for c in m.values()]
            + list(broad_heart_cols.values())
            + list(status_cols.values())
            + list(adl_cols.values())
            + list(iadl_cols.values())
            + list(mobil_cols.values())
            + list(wealth_cols.values())
            + list(fin_wealth_cols.values())
            + list(inf_care.values())
            + list(frm_care.values())
            + list(age_cols.values())
            + list(mstat_cols.values())
            + list(hhsize_cols.values())
            + list(hhid_cols.values())
            + list(proxy_cols.values())
            + list(shlt_cols.values())
            + list(dep_cols.values())
            + list(bmi_cols.values())
            + list(smokev_cols.values())
            + list(smoken_cols.values())
            + list(nhm_cols.values())
            + list(wt_cols.values())
            + [c for m in comorb_cols.values() for c in m.values()]
            + list(cog_cols_main.values())
            + list(date_y.values())
            + list(date_m.values())
            + list(date_f.values())
        )
        df, missing_cols = read_selected(FILES["ELSA"], req, id_col)
        df = df.drop_duplicates(id_col, keep="first")
        educ_orig_col = "raeducl"
        educ_harm_col = "raeducl"
        country_col = None

    elif cohort == "SHARE":
        id_col = "mergeid"
        core_waves = (1, 2, 4, 5, 6, 7, 8)
        status_waves = tuple(range(1, 9))
        event_waves = (2, 4, 5, 6, 7, 8)
        event_cols = {
            "stroke": {w: f"r{w}strok" for w in event_waves},
            "heart": {w: f"r{w}hrtatt" for w in event_waves},
            "cancer": {w: f"r{w}cancr" for w in event_waves},
        }
        ever_cols = {
            "stroke": {w: f"r{w}stroke" for w in core_waves},
            "heart": {w: f"r{w}hearte" for w in core_waves},
            "cancer": {w: f"r{w}cancre" for w in core_waves},
        }
        broad_heart_cols = {w: f"r{w}hearte" for w in core_waves}
        status_cols = {w: f"r{w}iwstat" for w in status_waves}
        adl_cols = {w: f"r{w}adlfive" for w in core_waves}
        iadl_cols = {w: f"r{w}iadlfour" for w in core_waves}
        mobil_cols = {w: f"r{w}mobilsev" for w in core_waves}
        wealth_cols = {w: f"h{w}atotb" for w in core_waves}
        fin_wealth_cols = {w: f"h{w}atotf" for w in core_waves}
        inf_care = {w: f"h{w}rcaany" for w in core_waves}
        frm_care = {w: f"r{w}rfaany" for w in (1, 2, 5, 6, 7, 8)}
        age_cols = {w: f"r{w}agey" for w in core_waves}
        mstat_cols = {w: f"r{w}mstat" for w in core_waves}
        hhsize_cols = {w: f"hh{w}hhres" for w in core_waves}
        hhid_cols = {w: f"hh{w}hhid" for w in core_waves}
        hosp_cols = {w: f"r{w}hosp1y" for w in core_waves}
        doc_cols = {w: f"r{w}doctor1y" for w in core_waves}
        proxy_cols = {w: f"r{w}proxy" for w in core_waves}
        shlt_cols = {w: f"r{w}shlt" for w in core_waves}
        dep_cols = {w: f"r{w}eurod" for w in core_waves}
        bmi_cols = {w: f"r{w}bmi" for w in core_waves}
        smokev_cols = {w: f"r{w}smokev" for w in core_waves}
        smoken_cols = {w: f"r{w}smoken" for w in core_waves}
        nhm_cols = {w: f"r{w}nhmliv" for w in core_waves}
        wt_cols = {w: f"r{w}wtresp" for w in core_waves}
        comorb_cols = {
            c: {w: f"r{w}{c}" for w in core_waves}
            for c in ("hibpe", "diabe", "lunge", "arthre", "psyche")
        }
        cog_cols_main = {w: f"r{w}tr20" for w in core_waves}
        date_y = {w: f"r{w}iwy" for w in core_waves}
        date_m = {w: f"r{w}iwm" for w in core_waves}
        date_f = {}

        req = (
            [id_col, "ragender", "raeducl", "country"]
            + [c for m in event_cols.values() for c in m.values()]
            + [c for m in ever_cols.values() for c in m.values()]
            + list(status_cols.values())
            + list(adl_cols.values())
            + list(iadl_cols.values())
            + list(mobil_cols.values())
            + list(wealth_cols.values())
            + list(fin_wealth_cols.values())
            + list(inf_care.values())
            + list(frm_care.values())
            + list(age_cols.values())
            + list(mstat_cols.values())
            + list(hhsize_cols.values())
            + list(hhid_cols.values())
            + list(hosp_cols.values())
            + list(doc_cols.values())
            + list(proxy_cols.values())
            + list(shlt_cols.values())
            + list(dep_cols.values())
            + list(bmi_cols.values())
            + list(smokev_cols.values())
            + list(smoken_cols.values())
            + list(nhm_cols.values())
            + list(wt_cols.values())
            + [c for m in comorb_cols.values() for c in m.values()]
            + list(cog_cols_main.values())
            + list(date_y.values())
            + list(date_m.values())
        )
        df, missing_cols = read_selected(FILES["SHARE"], req, id_col)
        df = df.drop_duplicates(id_col, keep="first")
        educ_orig_col = "raeducl"
        educ_harm_col = "raeducl"
        country_col = "country"
    else:
        raise ValueError(cohort)

    log(
        f"  {cohort}: loaded {len(df):,} raw participants ({time.time()-t0:.1f}s); building wave-aligned risk set..."
    )

    # Identify first reported waves and preceding same-domain history checks.
    first_rep = {d: first_yes_wave(df, event_cols[d]) for d in DISEASES}
    clean_inc = {
        d: clean_first_incident_wave(
            df, core_waves, event_waves, ever_cols[d], first_rep[d]
        )
        for d in DISEASES
    }
    composite_first = (
        pd.concat(list(first_rep.values()), axis=1)
        .min(axis=1, skipna=True)
        .astype("Int64")
    )
    composite_clean = (
        pd.concat(list(clean_inc.values()), axis=1)
        .min(axis=1, skipna=True)
        .astype("Int64")
    )

    gender = snum(df, "ragender")
    female_all = gender.eq(2).astype(float).where(gender.isin([1, 2]))
    educ_orig_all = snum(df, educ_orig_col)
    educ_harm_all = snum(df, educ_harm_col)
    country_all = (
        snum(df, country_col) if country_col else pd.Series(np.nan, index=df.index)
    )

    records = []
    for w in event_waves:
        prevs = [cw for cw in core_waves if cw < w]
        nexts = [cw for cw in core_waves if cw > w]
        if not prevs or not nexts:
            continue
        pre1 = prevs[-1]
        pre2 = prevs[-2] if len(prevs) >= 2 else None
        post = nexts[0]

        pre_st = snum(df, status_cols.get(pre1))
        idx_st = snum(df, status_cols.get(w))
        post_st = snum(df, status_cols.get(post))

        exposed = composite_clean.eq(w).fillna(False)
        unexposed = (composite_first.isna() | composite_first.gt(w)).fillna(False)
        elig = (exposed | unexposed) & pre_st.eq(1) & idx_st.eq(1)
        if not elig.any():
            continue
        ix = df.index[elig]

        # Event item completeness at index wave w
        ev_mat = pd.concat(
            [snum(df.loc[ix], event_cols[d][w]) for d in DISEASES], axis=1
        )
        ev_obs_cnt = ev_mat.isin([0, 1]).sum(axis=1).to_numpy(dtype=int)
        all_ev_no = ev_mat.eq(0).all(axis=1).to_numpy(dtype=int)

        # Disease flags & domain
        eflags = {
            d: clean_inc[d].eq(w).loc[ix].fillna(False).to_numpy(dtype=int)
            for d in DISEASES
        }
        exp_arr = exposed.loc[ix].to_numpy(dtype=int)
        ecnt = eflags["stroke"] + eflags["heart"] + eflags["cancer"]
        dom = np.where(
            exp_arr == 0,
            "control",
            np.where(
                ecnt > 1,
                "multiple",
                np.where(
                    eflags["stroke"] == 1,
                    "stroke",
                    np.where(
                        eflags["heart"] == 1,
                        "heart",
                        np.where(eflags["cancer"] == 1, "cancer", "unknown"),
                    ),
                ),
            ),
        )

        # Outcomes at post wave
        post_cat = status_category(post_st.loc[ix])
        alive_iw = post_cat.eq("alive_interviewed").to_numpy()
        alive_nr = post_cat.eq("alive_nonresponse").to_numpy()
        died_arr = np.where(
            post_cat.eq("died"), 1.0, np.where(alive_iw | alive_nr, 0.0, np.nan)
        )

        pre_adl = snum(df.loc[ix], adl_cols.get(pre1)).to_numpy()
        pre2_adl = (
            snum(df.loc[ix], adl_cols.get(pre2)).to_numpy()
            if pre2
            else np.full(len(ix), np.nan)
        )
        post_adl = np.where(
            alive_iw, snum(df.loc[ix], adl_cols.get(post)).to_numpy(), np.nan
        )

        pre_iadl = snum(df.loc[ix], iadl_cols.get(pre1)).to_numpy()
        pre2_iadl = (
            snum(df.loc[ix], iadl_cols.get(pre2)).to_numpy()
            if pre2
            else np.full(len(ix), np.nan)
        )
        post_iadl = np.where(
            alive_iw, snum(df.loc[ix], iadl_cols.get(post)).to_numpy(), np.nan
        )

        # Observed binary next-wave DFS indicator, before missing-outcome completion.
        dfs_next = np.full(len(ix), np.nan)
        dfs_next[died_arr == 1.0] = 0.0
        obs_adl_surv = alive_iw & np.isfinite(post_adl)
        dfs_next[obs_adl_surv] = (post_adl[obs_adl_surv] == 0).astype(float)

        # Harmonised household total net worth and financial wealth fields.
        pre_w = snum(df.loc[ix], wealth_cols.get(pre1)).to_numpy()
        pre2_w = (
            snum(df.loc[ix], wealth_cols.get(pre2)).to_numpy()
            if pre2
            else np.full(len(ix), np.nan)
        )
        post_w = np.where(
            alive_iw, snum(df.loc[ix], wealth_cols.get(post)).to_numpy(), np.nan
        )

        # Covariates at pre1
        age_v = snum(df.loc[ix], age_cols.get(pre1)).to_numpy()
        mstat_v = snum(df.loc[ix], mstat_cols.get(pre1))
        married_v = (
            mstat_v.isin([1, 2, 3]).astype(float).where(mstat_v.notna()).to_numpy()
        )
        hhsize_v = snum(df.loc[ix], hhsize_cols.get(pre1)).to_numpy()
        hosp_v = snum(df.loc[ix], hosp_cols.get(pre1)).to_numpy()
        doc_v = snum(df.loc[ix], doc_cols.get(pre1)).to_numpy()

        pre_care = conservative_care(
            snum(df.loc[ix], inf_care.get(pre1)), snum(df.loc[ix], frm_care.get(pre1))
        )
        post_care = np.where(
            alive_iw,
            conservative_care(
                snum(df.loc[ix], inf_care.get(post)),
                snum(df.loc[ix], frm_care.get(post)),
            ),
            np.nan,
        )

        # Prior disease histories at pre1
        p_stroke = (
            snum(df.loc[ix], ever_cols["stroke"].get(pre1))
            .where(lambda s: s.isin([0, 1]))
            .to_numpy()
        )
        p_heart = (
            snum(df.loc[ix], ever_cols["heart"].get(pre1))
            .where(lambda s: s.isin([0, 1]))
            .to_numpy()
        )
        p_heart_broad = (
            snum(df.loc[ix], broad_heart_cols.get(pre1))
            .where(lambda s: s.isin([0, 1]))
            .to_numpy()
        )
        p_cancer = (
            snum(df.loc[ix], ever_cols["cancer"].get(pre1))
            .where(lambda s: s.isin([0, 1]))
            .to_numpy()
        )

        # New geriatric & clinical confounders at pre1
        pre_mobil = snum(df.loc[ix], mobil_cols.get(pre1)).to_numpy()
        pre_shlt = (
            snum(df.loc[ix], shlt_cols.get(pre1))
            .where(lambda s: s.isin([1, 2, 3, 4, 5]))
            .to_numpy()
        )
        pre_dep = snum(df.loc[ix], dep_cols.get(pre1)).to_numpy()
        pre_cog = snum(df.loc[ix], cog_cols_main.get(pre1)).to_numpy()
        pre_bmi = (
            snum(df.loc[ix], bmi_cols.get(pre1))
            .where(lambda s: s.between(10, 80))
            .to_numpy()
        )
        pre_smoke = smoking_3level(
            snum(df.loc[ix], smokev_cols.get(pre1)),
            snum(df.loc[ix], smoken_cols.get(pre1)),
        )
        pre_nhm = (
            snum(df.loc[ix], nhm_cols.get(pre1))
            .where(lambda s: s.isin([0, 1]))
            .to_numpy()
        )
        base_wt = snum(df.loc[ix], wt_cols.get(pre1)).where(lambda s: s > 0).to_numpy()
        idx_wt = snum(df.loc[ix], wt_cols.get(w)).where(lambda s: s > 0).to_numpy()

        comorbs = {
            f"pre_{c}": snum(df.loc[ix], comorb_cols[c].get(pre1))
            .where(lambda s: s.isin([0, 1]))
            .to_numpy()
            for c in ("hibpe", "diabe", "lunge", "arthre", "psyche")
        }

        # Proxy at pre, index, post
        pre_proxy = (
            snum(df.loc[ix], proxy_cols.get(pre1))
            .where(lambda s: s.isin([0, 1, 2]))
            .to_numpy()
        )
        idx_proxy = (
            snum(df.loc[ix], proxy_cols.get(w))
            .where(lambda s: s.isin([0, 1, 2]))
            .to_numpy()
        )
        post_proxy = np.where(
            alive_iw,
            snum(df.loc[ix], proxy_cols.get(post))
            .where(lambda s: s.isin([0, 1, 2]))
            .to_numpy(),
            np.nan,
        )

        # Household IDs
        def clean_hh(col):
            s = sstr(df.loc[ix], col)
            num_ok = pd.to_numeric(s, errors="coerce").gt(0)
            return s.where(num_ok, "").to_numpy()

        pre_hh = clean_hh(hhid_cols.get(pre1))
        idx_hh = clean_hh(hhid_cols.get(w))
        post_hh = clean_hh(hhid_cols.get(post))

        # Interview dates & interval
        iy = snum(df.loc[ix], date_y.get(w)).to_numpy()
        im = snum(df.loc[ix], date_m.get(w)).to_numpy()
        py = snum(df.loc[ix], date_y.get(post)).to_numpy()
        pm = snum(df.loc[ix], date_m.get(post)).to_numpy()
        if cohort == "ELSA":
            dok = (
                snum(df.loc[ix], date_f.get(w)).eq(0).to_numpy()
                & snum(df.loc[ix], date_f.get(post)).eq(0).to_numpy()
            )
        elif cohort == "HRS" and w in (2, 3):
            dok = snum(df.loc[ix], date_f.get(w)).isin([0, 1]).to_numpy()
        else:
            dok = np.ones(len(ix), dtype=bool)
        interval_m = np.where(
            alive_iw
            & dok
            & (iy >= 1990)
            & (iy <= 2030)
            & (py >= 1990)
            & (py <= 2030)
            & (im >= 1)
            & (im <= 12)
            & (pm >= 1)
            & (pm <= 12),
            (py - iy) * 12.0 + (pm - im),
            np.nan,
        )

        rec = pd.DataFrame(
            {
                "cohort": cohort,
                "id": df.loc[ix, id_col].astype(str).to_numpy(),
                "wave": int(w),
                "pre_wave": int(pre1),
                "pre2_wave": float(pre2) if pre2 is not None else np.nan,
                "post_wave": int(post),
                "exposed": exp_arr,
                "event_domain": dom,
                "event_stroke": eflags["stroke"],
                "event_heart": eflags["heart"],
                "event_cancer": eflags["cancer"],
                "event_observed_count": ev_obs_cnt,
                "all_events_explicit_no": all_ev_no,
                "country": country_all.loc[ix].to_numpy(),
                "age": age_v,
                "female": female_all.loc[ix].to_numpy(),
                "education_orig": educ_orig_all.loc[ix].to_numpy(),
                "education_harm": educ_harm_all.loc[ix].to_numpy(),
                "married_partnered": married_v,
                "household_size": hhsize_v,
                "hospital_use": hosp_v,
                "doctor_visit": doc_v,
                "pre_adl": pre_adl,
                "pre2_adl": pre2_adl,
                "post_adl": post_adl,
                "pre_iadl": pre_iadl,
                "pre2_iadl": pre2_iadl,
                "post_iadl": post_iadl,
                "pre_mobil": pre_mobil,
                "pre_shlt": pre_shlt,
                "pre_depress": pre_dep,
                "pre_cog": pre_cog,
                "pre_bmi": pre_bmi,
                "pre_smoke": pre_smoke,
                "pre_nhmliv": pre_nhm,
                "pre_care_conservative": pre_care,
                "post_care_conservative": post_care,
                "prior_stroke": p_stroke,
                "prior_heart": p_heart,
                "prior_heart_broad": p_heart_broad,
                "prior_cancer": p_cancer,
                "pre_proxy": pre_proxy,
                "index_proxy": idx_proxy,
                "post_proxy": post_proxy,
                "pre_wealth": pre_w,
                "pre2_wealth": pre2_w,
                "post_wealth": post_w,
                "asinh_pre_wealth": np.arcsinh(pre_w),
                "asinh_pre2_wealth": np.arcsinh(pre2_w),
                "asinh_post_wealth": np.arcsinh(post_w),
                "post_status": post_cat.to_numpy(),
                "died_next": died_arr,
                "disability_free_next": dfs_next,
                "pre_household": pre_hh,
                "index_household": idx_hh,
                "post_household": post_hh,
                "index_year": iy,
                "actual_interval_months": interval_m,
                "base_weight_pre": base_wt,
                "base_weight_idx": idx_wt,
                **comorbs,
            }
        )
        records.append(rec)

    risk = pd.concat(records, ignore_index=True)
    risk["opportunity_cell"] = (
        risk["country"].fillna(-1).astype(int).astype(str)
        + ":"
        + risk["wave"].astype(int).astype(str)
        if cohort == "SHARE"
        else risk["wave"].astype(int).astype(str)
    )
    risk["all_prior_domains_no"] = (
        risk["prior_stroke"].eq(0)
        & risk["prior_heart"].eq(0)
        & risk["prior_cancer"].eq(0)
    )
    risk["all_prior_broad_no"] = (
        risk["prior_stroke"].eq(0)
        & risk["prior_heart_broad"].eq(0)
        & risk["prior_cancer"].eq(0)
    )
    risk["comorb_count"] = (
        risk[["pre_hibpe", "pre_diabe", "pre_lunge", "pre_arthre", "pre_psyche"]]
        .eq(1)
        .sum(axis=1)
    )
    risk["adl_change"] = risk["post_adl"] - risk["pre_adl"]
    risk["iadl_change"] = risk["post_iadl"] - risk["pre_iadl"]
    risk["pretrend_adl_change"] = risk["pre_adl"] - risk["pre2_adl"]
    risk["pretrend_iadl_change"] = risk["pre_iadl"] - risk["pre2_iadl"]
    risk["asinh_wealth_change"] = risk["asinh_post_wealth"] - risk["asinh_pre_wealth"]
    risk["asinh_pretrend_wealth_change"] = (
        risk["asinh_pre_wealth"] - risk["asinh_pre2_wealth"]
    )

    # Connected household cluster ID across all risk-set rows of the cohort
    risk["household_component"] = connected_household_components(risk)

    out_path = CACHE_DIR / f"{cohort.lower()}_enriched.parquet"
    risk.to_parquet(out_path, index=False)
    log(
        f"  {cohort}: saved {len(risk):,} raw risk-set person-waves ({risk['id'].nunique():,} unique persons) -> {out_path.name} ({time.time()-t0:.1f}s)"
    )

    meta = {
        "cohort": cohort,
        "raw_participants": int(len(df)),
        "risk_set_rows": int(len(risk)),
        "risk_set_unique_persons": int(risk["id"].nunique()),
        "missing_requested_columns_count": len(missing_cols),
        "missing_requested_columns_sample": missing_cols[:20],
    }
    return risk, meta


def main():
    metadata = []
    for cohort in ("HRS", "ELSA", "SHARE"):
        risk, meta = build_cohort(cohort)
        metadata.append(meta)
    (OUT_ROOT / "build_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
