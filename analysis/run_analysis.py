#!/usr/bin/env python3
"""Estimate joint next-wave states using overlap weights and conditional MAR completion."""

import os

for _k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_k] = "1"
from pathlib import Path
import argparse, json, time, hashlib, warnings, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from design_helpers import build_design, kish_ess, max_abs_smd, SPECS

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "results"
CACHE = ROOT / "cache"
CHECK = ROOT / "checkpoint"
LOG = ROOT / "logs"
for _p in (RESULT, CACHE, CHECK, LOG):
    _p.mkdir(exist_ok=True)
COHORTS = tuple(
    x.strip()
    for x in os.environ.get("AA_COHORTS", "HRS,ELSA,SHARE").split(",")
    if x.strip()
)
SPEC = "main_baseline"
TARGET = "eligible covariate-overlap population, restricted to common opportunity/observation support"
METHOD = "overlap-weighted fractional regression completion under conditional MAR"


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=True))
    tmp.replace(path)


def info(s):
    print(time.strftime("%H:%M:%S"), s, flush=True)


def fit_prob(X, y, f, mask=None, C=10.0, name="model"):
    y = np.asarray(y, float)
    f = np.asarray(f, float)
    m = np.isfinite(y) & (f > 0)
    if mask is not None:
        m &= mask
    if m.sum() < 5:
        raise ValueError(f"{name}: fewer than five observed positive-frequency rows")
    values = np.unique(y[m])
    if len(values) == 1:
        return np.full(len(y), values[0]), {"name": name, "constant": float(values[0])}
    last = None
    for maxiter in (150, 500):
        model = LogisticRegression(
            C=C, solver="newton-cholesky", tol=1e-7, max_iter=maxiter
        )
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            with threadpool_limits(limits=1):
                model.fit(X[m], y[m].astype(int), sample_weight=f[m])
        last = [
            str(w.message) for w in ws if issubclass(w.category, ConvergenceWarning)
        ]
        if model.n_iter_[0] < maxiter and not last:
            p = model.predict_proba(X)[:, 1]
            if not np.isfinite(p).all():
                raise ValueError(f"{name}: nonfinite predictions")
            return p, {
                "name": name,
                "iterations": int(model.n_iter_[0]),
                "C": C,
                "n_fit": int(m.sum()),
            }
    raise RuntimeError(f"{name}: convergence failure after 500 iterations: {last}")


def support_filter(d, statevar="adl", paired=False):
    parts = []
    report = []
    layers = (
        [("none", d.pre_adl.eq(0)), ("limited", d.pre_adl.ge(1))]
        if paired
        else [("all", np.ones(len(d), bool))]
    )
    common = set(d.opportunity_cell.unique())
    for label, sm in layers:
        sub = d[sm]
        valid = []
        for cell, z in sub.groupby("opportunity_cell"):
            reason = []
            for a in (0, 1):
                x = z[z.exposed.eq(a)]
                if x.empty:
                    reason.append(f"group{a}_absent")
                elif x.died_next.notna().sum() == 0:
                    reason.append(f"group{a}_no_vital_observation")
                elif (x.died_next.eq(0) & x[f"post_{statevar}"].notna()).sum() == 0:
                    reason.append(f"group{a}_no_observed_alive_function")
            if reason:
                report.append(
                    {
                        "stratum": label,
                        "opportunity_cell": str(cell),
                        "reasons": reason,
                        "n_report": int(z.exposed.eq(1).sum()),
                        "n_control": int(z.exposed.eq(0).sum()),
                    }
                )
            else:
                valid.append(cell)
        common &= set(valid)
    out = d[d.opportunity_cell.isin(common)].copy()
    if out.exposed.nunique() != 2:
        raise ValueError("No common supported target with both exposure groups")
    return out.reset_index(drop=True), report


def analysis_window(risk, scenario="primary"):
    # Outcome-source coverage, fixed before age, exposure, and observation support.
    # No requirement for an observed death in a cell is introduced.
    d = risk.copy()
    elsa = d.cohort.eq("ELSA")
    last_post = 6 if scenario == "elsa_post6_extension" else 5
    return d[(~elsa) | (d.wave.ge(2) & d.post_wave.le(last_post))].copy()


def make_eligible(
    risk, pop, domain="composite", scenario="primary", paired=False, statevar="adl"
):
    d = analysis_window(risk, scenario)
    flow = []

    def rec(stage, before=None):
        row = {
            "stage": stage,
            "n_report": int(d.exposed.eq(1).sum()),
            "n_control": int(d.exposed.eq(0).sum()),
            "n_unique": int(d.id.nunique()),
            "n_unique_report": int(d.loc[d.exposed.eq(1), "id"].nunique()),
            "n_unique_control": int(d.loc[d.exposed.eq(0), "id"].nunique()),
        }
        row["excluded_report"] = (
            0 if before is None else int(before.exposed.eq(1).sum()) - row["n_report"]
        )
        row["excluded_control"] = (
            0 if before is None else int(before.exposed.eq(0).sum()) - row["n_control"]
        )
        flow.append(row)

    rec("raw_risk_set")
    prev = d
    age = {"ge65": 65, "ge50": 50, "allages": -np.inf}[pop]
    d = d[d.age.ge(age)]
    rec("age_excluded", prev)
    prev = d
    d = d.dropna(subset=["age", "pre_adl", "asinh_pre_wealth"])
    rec("covariate_excluded", prev)
    prev = d
    d = d[d.event_observed_count.eq(3)]
    rec("event_item_excluded", prev)
    prev = d
    d = d[d.exposed.eq(1) | d.all_events_explicit_no.eq(1)]
    rec("explicit_controls_excluded", prev)
    if domain != "composite":
        prev = d
        d = d[
            d.event_domain.eq(domain)
            | (
                d.exposed.eq(0)
                & (d[f"prior_{domain}"].eq(0) if domain != "multiple" else True)
            )
        ]
        rec("domain_risk_set", prev)
    prev = d
    if scenario == "all_prior_negative":
        d = d[d.all_prior_domains_no]
    elif scenario == "broad_prior_negative":
        d = d[d.all_prior_broad_no]
    elif scenario == "exclude_proxy":
        d = d[d.index_proxy.eq(0) & (~d.post_proxy.ge(1))]
    elif scenario == "exclude_share_2to4" and (d.cohort == "SHARE").all():
        d = d[d.wave.ne(2)]
    elif scenario == "complete_item_adl":
        d = d[d.pre_adl_items_missing.eq(0)].copy()
        # Do not select on follow-up: treat an incomplete next-wave composite as missing.
        d.loc[~d.post_adl_items_missing.eq(0), "post_adl"] = np.nan
    elif scenario == "survey_base_weight":
        d = d[d.base_weight_pre.gt(0)]
    rec("scenario_eligibility", prev)
    prev = d
    ct = pd.crosstab(d.opportunity_cell, d.exposed)
    common = ct.index[(ct.get(0, 0) > 0) & (ct.get(1, 0) > 0)]
    d = d[d.opportunity_cell.isin(common)]
    rec("common_opportunity_excluded", prev)
    prev = d
    d = d[~((d.cohort == "SHARE") & d.country.eq(25) & d.wave.eq(2))]
    rec("structural_zero_excluded", prev)
    prev = d
    d, support = support_filter(d, statevar, paired)
    rec("support_excluded", prev)
    rec("analytic")
    for name, mask in [
        ("known_vital", d.died_next.notna()),
        ("unknown_vital", d.died_next.isna()),
        (
            "joint_state",
            d.died_next.eq(1) | (d.died_next.eq(0) & d[f"post_{statevar}"].notna()),
        ),
        ("adl_missing", d.died_next.eq(0) & d[f"post_{statevar}"].isna()),
        ("survivor_adl", d.died_next.eq(0) & d.post_adl.notna()),
        ("wealth", d.died_next.eq(0) & d.asinh_wealth_change.notna()),
        ("care", d.died_next.eq(0) & d.post_care_conservative.notna()),
    ]:
        z = d[mask]
        flow.append(
            {
                "stage": name,
                "n_report": int(z.exposed.eq(1).sum()),
                "n_control": int(z.exposed.eq(0).sum()),
                "n_unique": int(z.id.nunique()),
                "n_unique_report": int(z.loc[z.exposed.eq(1), "id"].nunique()),
                "n_unique_control": int(z.loc[z.exposed.eq(0), "id"].nunique()),
                "excluded_report": 0,
                "excluded_control": 0,
            }
        )
    return d.reset_index(drop=True), flow, support


def augment(X, d):
    a = d.exposed.to_numpy(float)
    s = d.pre_adl.ge(1).to_numpy(float)
    added = np.column_stack([a, a * s]) if np.unique(s).size > 1 else a[:, None]
    return sparse.hstack([X, sparse.csr_matrix(added)], format="csr")


def coherent_probabilities(d, X, f, statevar="adl"):
    y = d.died_next.to_numpy(float)
    v = np.isfinite(y)
    alive = y == 0
    function = d[f"post_{statevar}"].to_numpy(float)
    Z = augment(X, d)
    pdth, md = fit_prob(Z, y, f, name="death outcome")
    nofun = np.where(
        alive & np.isfinite(function), (function == 0).astype(float), np.nan
    )
    q, mq = fit_prob(Z, nofun, f, name=f"{statevar} outcome")
    pdead = np.where(v, y, pdth)
    qfull = np.where(alive & np.isfinite(function), (function == 0).astype(float), q)
    probs = np.column_stack([pdead, (1 - pdead) * qfull, (1 - pdead) * (1 - qfull)])
    if not np.isfinite(probs).all() or probs.min() < -1e-10 or probs.max() > 1 + 1e-10:
        raise ValueError("Invalid completed state probabilities")
    if np.max(np.abs(probs.sum(axis=1) - 1)) > 1e-8:
        raise ValueError("Completed state closure failed")
    return probs, Z, {"death": md, "function": mq}


def metric_key(prior, outcome, group, timepoint=""):
    return "|".join([prior, outcome, group, timepoint])


def evaluate(d, cfg, f=None, extra=True, point=False):
    n = len(d)
    f = np.ones(n) if f is None else np.asarray(f, float)
    if cfg["paired"]:
        vals = {}
        metadata = {}
        diagnostics = {}
        for prior, sm in [
            ("none", d.pre_adl.eq(0).to_numpy()),
            ("limited", d.pre_adl.ge(1).to_numpy()),
        ]:
            subcfg = {
                **cfg,
                "paired": False,
                "secondary": False,
                "plot_data": False,
                "extra": False,
            }
            ret = evaluate(
                d.loc[sm].reset_index(drop=True),
                subcfg,
                f[sm],
                extra=False,
                point=point,
            )
            sv, mm, _ = ret if point else (ret, {}, None)
            for k, v in sv.items():
                _, out, group, tp = k.split("|")
                nk = metric_key(prior, out, group, tp)
                vals[nk] = v
                if point:
                    metadata[nk] = mm.get(k, {})
            if point:
                diagnostics[prior] = mm["_diagnostics"]
        for outcome in ["death", "dfs", "alive_limited"]:
            key = metric_key("limited_minus_none", outcome, "difference")
            vals[key] = (
                vals[metric_key("limited", outcome, "difference")]
                - vals[metric_key("none", outcome, "difference")]
            )
            if point:
                metadata[key] = {"unit": "pp", "n_obs": n, "n_missing": 0}
        if point:
            metadata["_diagnostics"] = {
                "n": n,
                "n_report": int(d.exposed.eq(1).sum()),
                "n_control": int(d.exposed.eq(0).sum()),
                "clusters": int(d.household_component.nunique()),
                "strata": diagnostics,
                "propensity_specification": "separate eligible baseline propensity fits within prior-ADL strata; paired household resampling",
                "target": "stratum-specific covariate-overlap populations within shared supported opportunity cells",
            }
            return vals, metadata, {}
        return vals
    base = f.copy()
    if cfg["scenario"] == "survey_base_weight":
        base = base * d.base_weight_pre.to_numpy(float) / d.base_weight_pre.mean()
    exclude = (
        {f"prior_{cfg['domain']}"}
        if cfg["domain"] in ("stroke", "heart", "cancer")
        else set()
    )
    X, names = build_design(d, base, SPEC, exclude_cols=exclude)
    p, mp = fit_prob(X, d.exposed.to_numpy(float), base, C=1e6, name="propensity")
    p = np.clip(p, 1e-6, 1 - 1e-6)
    a = d.exposed.to_numpy(int)
    ow = np.where(a == 1, 1 - p, p)
    w = ow * base
    probs, Z, models = coherent_probabilities(d, X, base, cfg["statevar"])
    y = d.died_next.to_numpy(float)
    v = np.isfinite(y)
    alive = y == 0
    fun = d[f"post_{cfg['statevar']}"].to_numpy(float)
    fo = alive & np.isfinite(fun)
    results = {}
    meta = {}
    conditional = {}
    strata = [("all", np.ones(n, bool))]
    if cfg["paired"]:
        strata = [
            ("none", d.pre_adl.eq(0).to_numpy()),
            ("limited", d.pre_adl.ge(1).to_numpy()),
        ]
    outcomes = (
        ["death", "dfs", "alive_limited"]
        if cfg["statevar"] == "adl"
        else ["death", "iadl_dfs", "iadl_limited"]
    )

    def output(
        outcome,
        yy,
        mask,
        prior="all",
        unit="probability_pct",
        weights=None,
        timepoint="",
    ):
        ww = w if weights is None else weights
        vals = {}
        for g, gn in [(1, "report"), (0, "control")]:
            m = mask & (a == g) & np.isfinite(yy) & np.isfinite(ww) & (ww > 0)
            if not m.any():
                raise ValueError(f"No measurement {outcome}/{prior}/{gn}")
            val = float(np.average(yy[m], weights=ww[m]))
            vals[gn] = val
            k = metric_key(prior, outcome, gn, timepoint)
            results[k] = val
            if point:
                allg = (a == g) & (
                    d.pre_adl.eq(0).to_numpy()
                    if prior == "none"
                    else d.pre_adl.ge(1).to_numpy() if prior == "limited" else True
                )
                meta[k] = {
                    "unit": unit,
                    "n_obs": int(m.sum()),
                    "n_missing": int(allg.sum() - m.sum()),
                }
        k = metric_key(prior, outcome, "difference", timepoint)
        results[k] = vals["report"] - vals["control"]
        if point:
            meta[k] = {
                "unit": "pp" if unit == "probability_pct" else unit,
                "n_obs": int((mask & np.isfinite(yy)).sum()),
                "n_missing": int((~mask | ~np.isfinite(yy)).sum()),
            }
        return vals

    for prior, sm in strata:
        for j, outcome in enumerate(outcomes):
            output(outcome, 100 * probs[:, j], sm, prior)
        if cfg["statevar"] == "adl" and cfg.get("secondary", False):
            output(
                "adl_change",
                d.adl_change.to_numpy(float),
                sm & alive & d.post_adl.notna().to_numpy(),
                prior,
                "ADL_items",
            )
            output(
                "wealth_change",
                d.asinh_wealth_change.to_numpy(float),
                sm & alive,
                prior,
                "IHS_units",
            )
            output(
                "care",
                100 * d.post_care_conservative.to_numpy(float),
                sm & alive,
                prior,
            )
            output(
                "care_explicit",
                100 * d.post_care_explicit.to_numpy(float),
                sm & alive,
                prior,
            )
        if cfg.get("plot_data", False):
            for tp, col in [
                ("pre2", "pre2_adl"),
                ("pre", "pre_adl"),
                ("post", "post_adl"),
            ]:
                output(
                    "adl_mean",
                    d[col].to_numpy(float),
                    sm & (alive if tp == "post" else True),
                    prior,
                    "ADL_items",
                    timepoint=tp,
                )
            for out, col, unit in [
                ("pretrend_adl", "pretrend_adl_change", "ADL_items"),
                ("pretrend_wealth", "asinh_pretrend_wealth_change", "IHS_units"),
            ]:
                output(out, d[col].to_numpy(float), sm, prior, unit)
            for st, yy in [
                ("unknown_vital", ~v),
                ("alive_adl_missing", alive & ~np.isfinite(fun)),
            ]:
                output(st, 100 * yy.astype(float), sm, prior)
    if cfg["paired"]:
        for out in outcomes:
            k = metric_key("limited_minus_none", out, "difference")
            results[k] = (
                results[metric_key("limited", out, "difference")]
                - results[metric_key("none", out, "difference")]
            )
            if point:
                meta[k] = {"unit": "pp", "n_obs": n, "n_missing": 0}
    if extra and cfg.get("extra", False):
        # Missingness sensitivity uses the same eligible target and two observation stages.
        pv, _ = fit_prob(Z, v.astype(float), base, name="vital observation")
        pa_y = np.where(alive, np.isfinite(fun).astype(float), np.nan)
        pa, _ = fit_prob(Z, pa_y, base, name="function observation among survivors")
        for floor in (0.005, 0.01, 0.02):
            vv = np.maximum(pv, floor)
            aa = np.maximum(pa, floor)
            wv = w / vv
            wf = wv / aa
            ps = np.zeros((n, 3))
            for g in (0, 1):
                gm = a == g
                m = gm & v & (wv > 0)
                dead = float(np.average(y[m], weights=wv[m]))
                m = gm & fo & (wf > 0)
                q = float(np.average((fun[m] == 0).astype(float), weights=wf[m]))
                ps[gm] = np.array([dead, (1 - dead) * q, (1 - dead) * (1 - q)])
            for j, out in enumerate(outcomes):
                output(f"seqIPW_{floor:g}_{out}", 100 * ps[:, j], np.ones(n, bool))
            if point:
                for g, gn in [(1, "report"), (0, "control")]:
                    m = (a == g) & fo
                    meta[f"IPW_diag_{floor:g}_{gn}"] = {
                        "ess": kish_ess(wf[m]),
                        "maximum_weight": float(wf[m].max()),
                        "min_pv": float(pv[a == g].min()),
                        "min_pa_alive": float(pa[(a == g) & alive].min()),
                    }
        # Binary identification bounds respect known vital status and observed function.
        for out, j in zip(outcomes, range(3)):
            if j == 0:
                lo = np.where(v, y, 0)
                hi = np.where(v, y, 1)
            else:
                obs = (y == 1) | fo
                vvv = (fun == 0).astype(float) if j == 1 else (fun >= 1).astype(float)
                vvv = np.where(y == 1, 0, vvv)
                lo = np.where(obs, vvv, 0)
                hi = np.where(obs, vvv, 1)
            lower = []
            upper = []
            for g in (1, 0):
                gm = (a == g) & (w > 0)
                lower.append(float(np.average(lo[gm], weights=w[gm])) * 100)
                upper.append(float(np.average(hi[gm], weights=w[gm])) * 100)
            results[metric_key("all", f"bound_lower_{out}", "difference")] = (
                lower[0] - upper[1]
            )
            results[metric_key("all", f"bound_upper_{out}", "difference")] = (
                upper[0] - lower[1]
            )
        prev = float(np.average(a, weights=base))
        iw = np.where(a == 1, prev / p, (1 - prev) / (1 - p))
        pos = base > 0
        # Weighted quantiles of treatment weights; truncation declared for this alternative target.
        from design_helpers import weighted_percentiles

        lim = weighted_percentiles(iw, [0.5, 99.5], base)
        alt = np.clip(iw, *lim) * base
        for j, out in enumerate(outcomes):
            output(
                f"alternativeIPTW_{out}",
                100 * probs[:, j],
                np.ones(n, bool),
                weights=alt,
            )
    if point:
        # Fixed-fit cluster sandwich is diagnostic only; bootstrap remains primary inference.
        cc, _ = pd.factorize(d.household_component, sort=True)
        nc = int(cc.max() + 1)
        for prior, sm in strata:
            for j, out in enumerate(outcomes):
                score = np.zeros(nc)
                for g, sign in [(1, 1), (0, -1)]:
                    gm = sm & (a == g)
                    mu = np.average(100 * probs[gm, j], weights=w[gm])
                    si = np.where(
                        gm, sign * w * (100 * probs[:, j] - mu) / w[gm].sum(), 0
                    )
                    score += np.bincount(cc, weights=si, minlength=nc)
                se = float(np.sqrt((score @ score) * nc / max(1, nc - 1)))
                key = metric_key(prior, out, "difference")
                conditional[key] = {
                    "ci_low": results[key] - 1.95996398454 * se,
                    "ci_high": results[key] + 1.95996398454 * se,
                    "method": "fixed fitted quantities connected-household sandwich diagnostic",
                }
        smd, balance = max_abs_smd(d, w, SPEC, exclude_cols=exclude)
        meta["_diagnostics"] = {
            "n": n,
            "n_report": int((a == 1).sum()),
            "n_control": int((a == 0).sum()),
            "clusters": int(d.household_component.nunique()),
            "max_smd": smd,
            "ESS_report": kish_ess(w[a == 1]),
            "ESS_control": kish_ess(w[a == 0]),
            "PS_model": mp,
            "outcome_models": models,
            "conditional": conditional,
        }
        return (
            results,
            meta,
            {"p": p, "ow": ow, "w": w, "balance": balance, "X_names": names},
        )
    return results


_D = None
_CFG = None
_CC = None
_NC = None


def initialize(taskid):
    global _D, _CFG, _CC, _NC
    _CFG = json.loads((CACHE / f"{taskid}.json").read_text())
    _D = pd.read_parquet(CACHE / f"{taskid}.parquet")
    _CC, _ = pd.factorize(_D.household_component, sort=True)
    _NC = int(_CC.max() + 1)


def bootstrap_one(job):
    rep, seed, do_extra = job
    t = time.time()
    try:
        rng = np.random.default_rng(seed)
        cnt = rng.multinomial(_NC, np.full(_NC, 1 / _NC))
        f = cnt[_CC].astype(float)
        rr = evaluate(_D, _CFG, f, extra=do_extra)
        if not all(np.isfinite(v) for v in rr.values()):
            raise ValueError("Nonfinite bootstrap metric")
        return {
            "replicate": rep,
            "seed": seed,
            "success": True,
            "seconds": time.time() - t,
            "values": rr,
        }
    except Exception as e:
        return {
            "replicate": rep,
            "seed": seed,
            "success": False,
            "seconds": time.time() - t,
            "error": str(e),
            "trace": traceback.format_exc()[-1800:],
        }


def flat_point(taskid, cfg, d, values, meta):
    rows = []
    for key, est in values.items():
        prior, outcome, group, tp = key.split("|")
        sm = (
            d.pre_adl.eq(0)
            if prior == "none"
            else (
                d.pre_adl.ge(1)
                if prior == "limited"
                else pd.Series(True, index=d.index)
            )
        )
        z = d[sm]
        mm = meta.get(key, {})
        statevar = cfg["statevar"]
        status = (
            d.died_next.notna()
            if outcome.endswith("death")
            else d.died_next.eq(1) | (d.died_next.eq(0) & d[f"post_{statevar}"].notna())
        )
        if outcome in ["adl_change", "adl_mean"]:
            status = (
                d.post_adl.notna()
                if tp in ("post", "")
                else d["pre2_adl" if tp == "pre2" else "pre_adl"].notna()
            )
        elif outcome.startswith("wealth"):
            status = d.asinh_wealth_change.notna()
        elif outcome == "care":
            status = d.post_care_conservative.notna()
        elif outcome == "care_explicit":
            status = d.post_care_explicit.notna()
        elif outcome == "pretrend_adl":
            status = d.pretrend_adl_change.notna()
        elif outcome == "pretrend_wealth":
            status = d.asinh_pretrend_wealth_change.notna()
        elif outcome in ("unknown_vital", "alive_adl_missing"):
            status = pd.Series(True, index=d.index)
        counts = {}
        for g, gn in [(1, "report"), (0, "control")]:
            gg = sm & d.exposed.eq(g)
            secondary = outcome in (
                "adl_change",
                "wealth_change",
                "care",
                "care_explicit",
            ) or (outcome == "adl_mean" and tp == "post")
            counts[f"n_{gn}"] = int(gg.sum())
            counts[f"n_unique_{gn}"] = int(d.loc[gg, "id"].nunique())
            counts[f"n_obs_{gn}"] = int((gg & status).sum())
            counts[f"n_missing_{gn}"] = int(
                (gg & ~status & (d.died_next.eq(0) if secondary else True)).sum()
            )
            counts[f"n_not_applicable_death_{gn}"] = (
                int((gg & d.died_next.eq(1)).sum()) if secondary else 0
            )
            counts[f"n_unknown_vital_{gn}"] = int((gg & d.died_next.isna()).sum())
        unit = mm.get("unit", "pp" if group == "difference" else "probability_pct")
        target = TARGET
        if cfg["paired"]:
            target = "stratum-specific eligible covariate-overlap populations within shared observation-supported opportunity cells; marginal difference-of-differences for paired contrast"
        if cfg["scenario"] == "survey_base_weight":
            target = "provider baseline-weight-adjusted overlap population among eligible supported rows with positive baseline design weights; point-estimate sensitivity only, no full design variance"
        if outcome in (
            "adl_change",
            "wealth_change",
            "care",
            "care_explicit",
            "adl_mean",
            "pretrend_adl",
            "pretrend_wealth",
        ):
            target += (
                "; conditional on observations required for this secondary measure"
            )
        if outcome.startswith("alternativeIPTW"):
            target = "0.5th/99.5th percentile truncated stabilized-IPTW target; same eligible support, different weighting target"
        method = METHOD
        if outcome.startswith("seqIPW"):
            method = "sequential inverse observation-probability weighted coherent states under conditional MAR"
        if outcome.startswith("bound_"):
            method = (
                "binary missing-outcome identification bound, not a confidence interval"
            )
        if outcome.startswith("alternativeIPTW"):
            method = "fractional regression completion with truncated stabilized IPTW"
        requested = (
            0
            if outcome.startswith("bound_")
            else (
                min(cfg["B"], 1000)
                if outcome.startswith(("seqIPW_", "alternativeIPTW_"))
                else cfg["B"]
            )
        )
        rows.append(
            dict(
                task_id=taskid,
                cohort=cfg["cohort"],
                population=cfg["population"],
                domain=cfg["domain"],
                prior_adl=prior,
                analysis=cfg["scenario"],
                outcome=outcome,
                group=group,
                timepoint=tp,
                estimate=est,
                ci_low=np.nan,
                ci_high=np.nan,
                p_value=np.nan,
                unit=unit,
                target=target,
                method=method,
                B_requested=requested,
                B_valid=0,
                **counts,
            )
        )
    return rows


def point_task(taskid, cfg, d, flow, support):
    d.to_parquet(CACHE / f"{taskid}.parquet", index=False)
    atomic_json(CACHE / f"{taskid}.json", cfg)
    t = time.time()
    val, meta, extra = evaluate(d, cfg, point=True)
    atomic_json(RESULT / f"{taskid}_point_meta.json", meta)
    rows = flat_point(taskid, cfg, d, val, meta)
    pd.DataFrame(rows).to_csv(RESULT / f"{taskid}_point.csv", index=False)
    atomic_json(
        RESULT / f"{taskid}_target.json",
        {
            "config": cfg,
            "flow": flow,
            "support_exclusions": support,
            "point_seconds": time.time() - t,
        },
    )
    if (
        cfg["scenario"] == "primary"
        and not cfg["paired"]
        and cfg["domain"] == "composite"
        and cfg["population"] == "ge65"
    ):
        ds = []
        a = d.exposed.to_numpy()
        w = extra["w"]
        p = extra["p"]
        for g, gn in [(1, "report"), (0, "control")]:
            gm = a == g
            for left, right in zip(
                np.linspace(0, 1, 41)[:-1], np.linspace(0, 1, 41)[1:]
            ):
                m = gm & (p >= left) & ((p < right) if right < 1 else p <= right)
                ds.append(
                    dict(
                        cohort=cfg["cohort"],
                        group=gn,
                        left=left,
                        right=right,
                        n=int(m.sum()),
                        weighted_count=float(w[m].sum()),
                    )
                )
        pd.DataFrame(ds).to_csv(RESULT / f"{taskid}_propensity_hist.csv", index=False)
        balances = []
        for scheme, ww in [("unweighted", np.ones(len(d))), ("overlap", w)]:
            _, bb = max_abs_smd(d, ww, SPEC)
            balances.extend(
                [dict(cohort=cfg["cohort"], scheme=scheme, **x) for x in bb]
            )
        pd.DataFrame(balances).to_csv(RESULT / f"{taskid}_balance.csv", index=False)
        t1 = []
        for var in SPECS[SPEC]["num"] + SPECS[SPEC]["cat"]:
            if var not in d:
                continue
            vals = (
                [None]
                if var in SPECS[SPEC]["num"]
                else sorted(d[var].astype("string").fillna("__missing__").unique())
            )
            for level in vals:
                for g, gn in [(1, "report"), (0, "control")]:
                    raw = (
                        d[var].to_numpy(float)
                        if level is None
                        else d[var]
                        .astype("string")
                        .fillna("__missing__")
                        .eq(level)
                        .to_numpy(float)
                    )
                    m = (a == g) & np.isfinite(raw)
                    t1.append(
                        dict(
                            cohort=cfg["cohort"],
                            variable=var,
                            level=level,
                            group=gn,
                            n=int((a == g).sum()),
                            n_observed=int(m.sum()),
                            unweighted=float(np.mean(raw[m])) if m.any() else np.nan,
                            weighted=(
                                float(np.average(raw[m], weights=w[m]))
                                if m.any()
                                else np.nan
                            ),
                            kind="mean" if level is None else "proportion",
                        )
                    )
        pd.DataFrame(t1).to_csv(RESULT / f"{taskid}_table1.csv", index=False)
        st = np.where(
            d.died_next.eq(1),
            "death",
            np.where(
                d.died_next.isna(),
                "unknown_vital",
                np.where(
                    d.post_adl.isna(),
                    "alive_adl_missing",
                    np.where(d.post_adl.eq(0), "alive_no_adl", "alive_limited"),
                ),
            ),
        )
        tmp = d[["exposed"]].copy()
        tmp["status"] = st
        status = tmp.groupby(["exposed", "status"]).size().reset_index(name="n")
        status["group"] = status.exposed.map({0: "control", 1: "report"})
        status["cohort"] = cfg["cohort"]
        status["pct"] = status.n / status.groupby("exposed").n.transform("sum") * 100
        status.to_csv(RESULT / f"{taskid}_unweighted_status.csv", index=False)
    return rows, time.time() - t


def setup_tasks():
    tasks = []
    allrows = []
    allflows = []
    for cohort in COHORTS:
        risk = pd.read_parquet(CACHE / f"{cohort.lower()}_verified.parquet")
        cases = [
            ("ge65", dom, "primary", False, "adl", 2000)
            for dom in ("composite", "stroke", "heart", "cancer", "multiple")
        ]
        cases += [
            ("ge65", dom, "prior_adl_support", True, "adl", 2000)
            for dom in ("composite", "stroke", "cancer")
        ]
        cases += [
            (pop, "composite", "age_sensitivity", False, "adl", 1000)
            for pop in ("ge50", "allages")
        ]
        cases += [
            ("ge65", "composite", sc, False, "adl", 1000)
            for sc in (
                "all_prior_negative",
                "broad_prior_negative",
                "exclude_proxy",
                "complete_item_adl",
            )
        ]
        if cohort == "SHARE":
            cases.append(
                ("ge65", "composite", "exclude_share_2to4", False, "adl", 1000)
            )
        cases += [
            ("ge65", "composite", "iadl_supplement", False, "iadl", 1000),
            ("ge65", "composite", "survey_base_weight", False, "adl", 0),
        ]
        if cohort == "ELSA":
            cases.append(
                ("ge65", "composite", "elsa_post6_extension", False, "adl", 1000)
            )
        for pop, domain, scenario, paired, statevar, B in cases:
            tid = "_".join([cohort, pop, domain, scenario])
            cfg = dict(
                task_id=tid,
                cohort=cohort,
                population=pop,
                domain=domain,
                scenario=scenario,
                paired=paired,
                statevar=statevar,
                B=B,
                secondary=domain == "composite" and not paired,
                plot_data=pop == "ge65"
                and domain == "composite"
                and scenario == "primary",
                extra=pop == "ge65" and domain == "composite" and scenario == "primary",
            )
            if cohort == "ELSA":
                end = 6 if scenario == "elsa_post6_extension" else 5
                cfg["outcome_source_window"] = {
                    "core_waves": list(range(1, end + 1)),
                    "qualifying_report_waves": list(range(2, end + 1)),
                    "index_waves": list(range(2, end)),
                    "post_waves": list(range(3, end + 1)),
                    "complete_death_ascertainment_claimed": False,
                }
            d, flow, support = make_eligible(
                risk, pop, domain, scenario, paired, statevar
            )
            rows, sec = point_task(tid, cfg, d, flow, support)
            allrows.extend(rows)
            allflows.extend(
                [
                    dict(
                        cohort=cohort,
                        population=pop,
                        domain=domain,
                        analysis=scenario,
                        **x,
                    )
                    for x in flow
                ]
            )
            tasks.append(cfg)
            info(f"POINT {tid} n={len(d)} seconds={sec:.2f}")
            pd.DataFrame(allrows).to_csv(RESULT / "point_flat.csv", index=False)
            pd.DataFrame(allflows).to_csv(RESULT / "eligibility_flow.csv", index=False)
            atomic_json(RESULT / "task_manifest.json", tasks)
    atomic_json(
        RESULT / "schema.json",
        {
            "numeric_source": "frozen_flat.csv after all bootstrap and QA; point_flat.csv is preliminary",
            "columns": list(allrows[0]),
            "groups": ["report", "control", "difference"],
            "populations": {
                "ge65": "preceding-wave age >=65",
                "ge50": "preceding-wave age >=50",
                "allages": "provider cohort age ranges",
            },
            "prior_adl": ["all", "none", "limited", "limited_minus_none"],
            "bootstrap_primary": 2000,
            "bootstrap_sensitivity": 1000,
            "confidence_interval": "connected-household bootstrap percentile 95% CI",
            "p_value": "only paired marginal contrast: two-sided centered-bootstrap null tail probability; no multiplicity correction",
        },
    )


def run_task(taskid, jobs=12, smoke=0):
    cfg = json.loads((CACHE / f"{taskid}.json").read_text())
    B = smoke or cfg["B"]
    if not B:
        return
    folder = CHECK / (taskid + ("_smoke" if smoke else ""))
    folder.mkdir(exist_ok=True)
    existing = []
    for path in sorted(folder.glob("batch_*.json")):
        existing += json.loads(path.read_text())
    good = [x for x in existing if x["success"]]
    attempts = len(existing)
    base_seed = 20261122 + int(hashlib.sha256(taskid.encode()).hexdigest()[:8], 16)
    seeds = np.random.SeedSequence(base_seed).generate_state(
        max(B * 2, 100), dtype=np.uint64
    )
    start = time.time()
    info(f"BOOT {taskid} target={B} existing={len(good)} workers={jobs}")
    with ProcessPoolExecutor(
        max_workers=jobs, initializer=initialize, initargs=(taskid,)
    ) as pool:
        while len(good) < B:
            count = min(max(jobs * 3, 50), B - len(good))
            extra_good = (
                sum(any("seqIPW_" in k for k in b["values"]) for b in good)
                if cfg.get("extra")
                else 1000
            )
            extra_needed = max(0, min(B, 1000) - extra_good)
            work = [
                (i, int(seeds[i]), offset < extra_needed)
                for offset, i in enumerate(range(attempts, attempts + count))
            ]
            res = []
            futs = [pool.submit(bootstrap_one, x) for x in work]
            for f in as_completed(futs):
                res.append(f.result())
            atomic_json(folder / f"batch_{attempts:06d}.json", res)
            existing += res
            attempts += count
            good = [x for x in existing if x["success"]]
            fail = [x for x in existing if not x["success"]]
            status = dict(
                task_id=taskid,
                B_requested=B,
                B_valid=len(good),
                attempts=attempts,
                failures=len(fail),
                elapsed_seconds=time.time() - start,
                seconds_per_valid=(time.time() - start) / max(1, len(good)),
                complete=len(good) >= B,
                errors=[x.get("error") for x in fail],
            )
            atomic_json(folder / "status.json", status)
            info(
                f'PROGRESS {taskid} {len(good)}/{B} failures={len(fail)} elapsed={status["elapsed_seconds"]:.1f}'
            )
            if fail and len(fail) / attempts > 0.01:
                raise RuntimeError(
                    f'{taskid}: failure rate >1%; stopped for diagnosis: {status["errors"][:3]}'
                )
    finalize_task(taskid, good[:B], smoke=smoke)


def finalize_task(taskid, good, smoke=0):
    point = pd.read_csv(RESULT / f"{taskid}_point.csv").fillna({"timepoint": ""})
    records = []
    for _, r in point.iterrows():
        key = metric_key(r.prior_adl, r.outcome, r.group, r.timepoint)
        arr = np.array([b["values"].get(key, np.nan) for b in good])
        arr = arr[np.isfinite(arr)]
        row = r.to_dict()
        row["B_valid"] = len(arr)
        if len(arr):
            row["ci_low"], row["ci_high"] = np.percentile(arr, [2.5, 97.5])
        if r.prior_adl == "limited_minus_none" and len(arr):
            row["p_value"] = (
                1 + np.sum(np.abs(arr - r.estimate) >= abs(r.estimate))
            ) / (len(arr) + 1)
        if r.outcome.startswith("bound_"):
            row["ci_low"] = np.nan
            row["ci_high"] = np.nan
            row["B_valid"] = 0
        records.append(row)
    pd.DataFrame(records).to_csv(
        RESULT / f'{taskid}_{"smoke" if smoke else "final"}.csv', index=False
    )


def assemble():
    tasks = json.loads((RESULT / "task_manifest.json").read_text())
    frames = []
    pending = []
    for cfg in tasks:
        tid = cfg["task_id"]
        path = RESULT / f"{tid}_final.csv"
        if cfg["B"] == 0:
            path = RESULT / f"{tid}_point.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
        else:
            pending.append(tid)
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(
            RESULT / "available_results.csv", index=False
        )
    if pending:
        atomic_json(RESULT / "pending.json", pending)
        return pending
    flat = pd.concat(frames, ignore_index=True)
    flat.to_csv(RESULT / "frozen_flat.csv", index=False)
    import sys, sklearn, scipy

    obj = {
        "analysis": "Major-disease reports: age >=65 eligible-overlap coherent conditional-MAR regression completion",
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "runtime": {
            "python": sys.version,
            "executable": sys.executable,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "outcome_model_fit": "known-vital rows for death; known-alive observed function rows for ADL; baseline covariates plus exposure and exposure x prior-ADL binary; unweighted fits except household bootstrap frequencies (and survey design weight for that point sensitivity); fractional completion preserves observed outcomes",
        "records": json.loads(flat.to_json(orient="records")),
        "task_manifest": tasks,
    }
    supporting = [
        "eligibility_flow.csv",
        "contextual_tables.csv",
        "covariate_availability.csv",
        "included_excluded_profiles.csv",
        "prior_stratum_balance.csv",
        "interview_status.csv",
        "support_exclusions.csv",
        "essential_missing_patterns.csv",
        "unweighted_observed_descriptives.csv",
        "numeric_descriptive_profiles.csv",
    ]
    supporting += [
        p.name
        for pattern in (
            "*_primary_table1.csv",
            "*_primary_balance.csv",
            "*_primary_propensity_hist.csv",
            "*_primary_unweighted_status.csv",
        )
        for p in RESULT.glob(pattern)
    ]
    obj["supporting_tables"] = {
        name: json.loads(pd.read_csv(RESULT / name).to_json(orient="records"))
        for name in supporting
        if (RESULT / name).exists()
    }
    obj["supporting_table_sha256"] = {
        name: hashlib.sha256((RESULT / name).read_bytes()).hexdigest()
        for name in obj["supporting_tables"]
    }
    obj["primary_diagnostics"] = {
        c: json.loads(
            (RESULT / f"{c}_ge65_composite_primary_point_meta.json").read_text()
        )
        for c in ("HRS", "ELSA", "SHARE")
    }
    obj["cache_preparation_audit"] = json.loads(
        (RESULT / "cache_preparation_audit.json").read_text()
    )
    obj["prior_ADL_model_fit"] = (
        "separate eligible baseline propensity and outcome fits within each prior-ADL stratum; exposure enters once when stratum status is constant; shared support-cell intersection and paired connected-household draws; stratum-specific overlap targets"
    )
    obj["secondary_observation_counts"] = (
        "Observed secondary outcomes are conditional summaries among known survivors with required measurements. Missing counts refer to known-survivor measurement missingness; deaths are not applicable and unknown vital status is shown separately."
    )
    obj["reference_execution_code_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob("*.py")
    }
    source_manifest = ROOT / "SOURCE_MANIFEST.json"
    if not source_manifest.exists():
        source_manifest = ROOT / "archive_sources" / "SOURCE_MANIFEST.json"
    if source_manifest.exists():
        obj["portable_source_manifest"] = json.loads(source_manifest.read_text())
    atomic_json(RESULT / "frozen_results.json", obj)
    atomic_json(RESULT / "pending.json", [])
    return []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["points", "run", "smoke", "assemble"])
    ap.add_argument("--task")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--smoke-b", type=int, default=8)
    args = ap.parse_args()
    if args.mode == "points":
        setup_tasks()
    elif args.mode in ("run", "smoke"):
        if args.task:
            tasks = [args.task]
        else:
            manifest = json.loads((RESULT / "task_manifest.json").read_text())

            def priority(x):
                if x["scenario"] == "primary" and x["domain"] == "composite":
                    return 0
                if x["scenario"] == "prior_adl_support" and x["domain"] == "composite":
                    return 1
                if x["scenario"] == "primary" and x["domain"] != "multiple":
                    return 2
                if x["scenario"] == "prior_adl_support":
                    return 3
                if x["scenario"] == "primary":
                    return 4
                return 5

            tasks = [x["task_id"] for x in sorted(manifest, key=priority)]
        for task in tasks:
            run_task(task, args.jobs, args.smoke_b if args.mode == "smoke" else 0)
        if args.mode == "run":
            assemble()
    else:
        print(assemble())
