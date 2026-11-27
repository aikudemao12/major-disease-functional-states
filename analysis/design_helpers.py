import numpy as np
import pandas as pd
from scipy import sparse
import math

SPECS = {
    "main_baseline": {
        "num": [
            "age",
            "asinh_pre_wealth",
            "household_size",
            "hospital_use",
            "doctor_visit",
            "pre_mobil",
            "pre_depress",
            "pre_cog",
            "pre_bmi",
        ],
        "cat": [
            "opportunity_cell",
            "education_harm",
            "female",
            "married_partnered",
            "pre_adl",
            "pre_iadl",
            "pre_shlt",
            "pre_smoke",
            "pre_hibpe",
            "pre_diabe",
            "pre_lunge",
            "pre_arthre",
            "pre_psyche",
            "prior_stroke",
            "prior_heart",
            "prior_cancer",
            "pre_proxy",
        ],
    }
}


def weighted_percentiles(x: np.ndarray, qs: list[float], w: np.ndarray) -> np.ndarray:
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not m.any():
        return np.array([np.nan] * len(qs))
    xs, ws = x[m], w[m]
    order = np.argsort(xs)
    xs, ws = xs[order], ws[order]
    cdf = np.cumsum(ws) / np.sum(ws)
    return np.interp([q / 100.0 for q in qs], cdf, xs)


def rcs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    k = np.asarray(knots, dtype=float)
    out = [x]
    denom = (k[-1] - k[0]) ** 2
    if denom <= 0:
        return x[:, None]
    for v in k[:-2]:
        term = (
            np.maximum(x - v, 0.0) ** 3
            - np.maximum(x - k[-2], 0.0) ** 3 * (k[-1] - v) / (k[-1] - k[-2])
            + np.maximum(x - k[-1], 0.0) ** 3 * (k[-2] - v) / (k[-1] - k[-2])
        ) / denom
        out.append(term)
    return np.column_stack(out)


def build_design(
    d: pd.DataFrame,
    freq: np.ndarray,
    spec_name: str,
    exclude_cols: set[str] | None = None,
) -> tuple[sparse.csr_matrix, list[str]]:
    spec = SPECS[spec_name]
    excl = exclude_cols or set()
    f = np.asarray(freq, dtype=float)
    pos = f > 0
    pieces = []
    names = []

    for col in spec["num"]:
        if col in excl or col not in d.columns:
            continue
        x = d[col].to_numpy(dtype=float)
        if not np.isfinite(x[pos]).any():
            continue
        med = weighted_percentiles(x, [50.0], f)[0]
        miss = ~np.isfinite(x)
        xf = np.where(miss, med, x)
        if col == "age":
            knots = weighted_percentiles(xf, [5.0, 27.5, 50.0, 72.5, 95.0], f)
            if len(np.unique(knots)) < 5 or (knots[-1] - knots[-2]) <= 0:
                # Fallback to 3 knots or linear if tight age band
                k3 = weighted_percentiles(xf, [10.0, 50.0, 90.0], f)
                if len(np.unique(k3)) == 3 and (k3[-1] - k3[-2]) > 0:
                    arr = rcs_basis(xf, k3)
                else:
                    arr = xf[:, None]
            else:
                arr = rcs_basis(xf, knots)
        else:
            arr = xf[:, None]
        mean = np.average(arr[pos], weights=f[pos], axis=0)
        sd = np.sqrt(np.average((arr[pos] - mean) ** 2, weights=f[pos], axis=0))
        sd = np.where(sd > 1e-10, sd, 1.0)
        pieces.append((arr - mean) / sd)
        names.extend(
            [col if arr.shape[1] == 1 else f"{col}_rcs{j}" for j in range(arr.shape[1])]
        )
        if miss[pos].any() and (~miss[pos]).any():
            pieces.append(miss.astype(float)[:, None])
            names.append(f"{col}_missing")

    for col in spec["cat"]:
        if col in excl or col not in d.columns:
            continue
        raw_s = d[col]
        if raw_s.isna().all():
            continue
        s = raw_s.astype("string").fillna("__missing__")
        vals = sorted(s[pos].unique())
        if len(vals) <= 1:
            continue
        arr_s = s.to_numpy()
        for v in vals[1:]:
            pieces.append((arr_s == v).astype(float)[:, None])
            names.append(f"{col}={v}")

    X = sparse.hstack([sparse.csr_matrix(p) for p in pieces], format="csr")
    return X, names


def kish_ess(w: np.ndarray) -> float:
    w = w[np.isfinite(w) & (w > 0)]
    if len(w) == 0:
        return 0.0
    s = np.sum(w)
    return float((s * s) / np.sum(w * w))


def max_abs_smd(
    d: pd.DataFrame, w: np.ndarray, spec_name: str, exclude_cols: set[str] | None = None
) -> tuple[float, list[dict]]:
    spec = SPECS[spec_name]
    excl = exclude_cols or set()
    a = d["exposed"].to_numpy(dtype=int)
    w = np.asarray(w, dtype=float)
    rows = []
    mx = 0.0

    def calc_smd(vals: np.ndarray) -> float:
        ok = np.isfinite(vals) & np.isfinite(w) & (w > 0)
        m1 = ok & (a == 1)
        m0 = ok & (a == 0)
        if not m1.any() or not m0.any():
            return np.nan
        mu1 = np.average(vals[m1], weights=w[m1])
        mu0 = np.average(vals[m0], weights=w[m0])
        v1 = np.average((vals[m1] - mu1) ** 2, weights=w[m1])
        v0 = np.average((vals[m0] - mu0) ** 2, weights=w[m0])
        sd = math.sqrt(0.5 * (v1 + v0))
        return float((mu1 - mu0) / sd) if sd > 1e-12 else 0.0

    for col in spec["num"]:
        if col in excl or col not in d.columns or d[col].isna().all():
            continue
        x = d[col].to_numpy(dtype=float)
        s = calc_smd(x)
        if np.isfinite(s):
            mx = max(mx, abs(s))
            rows.append({"var": col, "level": "", "smd": s})
        if np.isnan(x).any():
            sm = calc_smd(np.isnan(x).astype(float))
            if np.isfinite(sm):
                mx = max(mx, abs(sm))
                rows.append({"var": col, "level": "missing", "smd": sm})

    for col in spec["cat"]:
        if col in excl or col not in d.columns or d[col].isna().all():
            continue
        s_col = d[col].astype("string").fillna("__missing__").to_numpy()
        for lv in sorted(set(s_col)):
            smd_v = calc_smd((s_col == lv).astype(float))
            if np.isfinite(smd_v):
                mx = max(mx, abs(smd_v))
                rows.append({"var": col, "level": str(lv), "smd": smd_v})

    return float(mx), rows
