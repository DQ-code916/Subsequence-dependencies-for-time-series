# -*- coding: utf-8 -*-
""""""
import os
import pickle
from math import comb, log

import numpy as np
import pandas as pd
from numba import njit


# Detection stems -> TRAIN/TEST under the parent folder.
# wave also drops non-numeric cols and linearly interpolates listed columns (same as old source/detect).
_DETECTION_CSV = {
    "wave_train": {
        "folder": "wave",
        "file": "wave_TRAIN.csv",
        "columns": ["latitude", "longitude", "mean_wave_period"],
        "interp_cols": ["mean_wave_period"],
    },
    "wave_test": {
        "folder": "wave",
        "file": "wave_TEST.csv",
        "columns": ["latitude", "longitude", "mean_wave_period"],
        "interp_cols": ["mean_wave_period"],
    },
    "VALVE_train": {"folder": "VALVE", "file": "VALVE_TRAIN.csv"},
    "VALVE_test": {"folder": "VALVE", "file": "VALVE_TEST.csv"},
    "SMAP_train": {"folder": "SMAP", "file": "SMAP_TRAIN.csv"},
    "SMAP_test": {"folder": "SMAP", "file": "SMAP_TEST.csv"},
    "SMAP_enhanced_test": {
        "folder": "SMAP_enhanced",
        "file": "SMAP_TEST.csv",
        "columns": [f"v{i}" for i in range(11)],
    },
}


def dataset_folder_name(stem):
    """Map a CSV stem to data/{folder}/.

    - *_missing* stems share the source folder (e.g. glucose_T1_missing -> glucose_T1)
    - detection train/test stems share wave / VALVE / SMAP / ...
    """
    s = os.path.splitext(str(stem))[0]
    if s in _DETECTION_CSV:
        return _DETECTION_CSV[s]["folder"]
    i = s.find("_missing")
    if i > 0:
        return s[:i]
    return s


def resolve_dataset_csv(dataname, data_dir):
    """Resolve data/{dataset}/... for a dataset, missing-mask, or detection stem."""
    stem = os.path.splitext(str(dataname))[0]
    if stem in _DETECTION_CSV:
        cfg = _DETECTION_CSV[stem]
        return os.path.join(data_dir, cfg["folder"], cfg["file"])
    folder = dataset_folder_name(stem)
    return os.path.join(data_dir, folder, stem + ".csv")


def select_numeric_dataframe(df):
    """Keep columns that are numeric (or all-numeric strings). Drop bool / text flags."""
    keep = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_numeric_dtype(s):
            keep.append(col)
            continue
        converted = pd.to_numeric(s, errors="coerce")
        as_str = s.astype(str).str.strip()
        nonempty = s.notna() & as_str.ne("") & as_str.str.lower().ne("nan")
        if not bool(nonempty.any()):
            continue
        if bool(converted[nonempty].isna().any()):
            continue
        keep.append(col)
    if not keep:
        raise ValueError("no numeric columns found")
    return df.loc[:, keep].copy()


def _fill_numeric_columns(arr, interp_mask):
    """Linear-interpolate flagged columns, then fill remaining NaNs with column median."""
    out = np.asarray(arr, dtype=np.float64).copy()
    n, m = out.shape
    for j in range(m):
        col = out[:, j]
        if interp_mask is not None and bool(interp_mask[j]):
            idx = np.arange(n)
            good = np.isfinite(col)
            if good.any() and not good.all():
                col = col.copy()
                col[~good] = np.interp(idx[~good], idx[good], col[good])
        good = np.isfinite(col)
        if not good.all():
            fill = float(np.nanmedian(col)) if good.any() else 0.0
            col = np.where(good, col, fill)
        out[:, j] = col
    return out


def load_subd_dataframe(dataname, data_dir):
    """Load a SubD series matrix. Detection stems read TRAIN/TEST with the same prep as before."""
    stem = os.path.splitext(str(dataname))[0]
    path = resolve_dataset_csv(stem, data_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if stem in _DETECTION_CSV:
        cfg = _DETECTION_CSV[stem]
        cols = cfg.get("columns")
        if cols:
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise ValueError(f"{stem}: missing columns {missing}")
            df = df.loc[:, cols].copy()
        else:
            df = select_numeric_dataframe(df)
        arr = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        interp_set = set(cfg.get("interp_cols") or [])
        interp_mask = np.array([c in interp_set for c in df.columns], dtype=bool)
        arr = _fill_numeric_columns(arr, interp_mask)
        return list(df.columns), arr, path
    df = select_numeric_dataframe(df)
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return list(df.columns), df.to_numpy(dtype=np.float64), path


def linear_predict(x, para):
    (a, b) = para
    x_np = np.asarray(x)
    result = a * x_np + b
    if np.isscalar(x):
        return float(result)
    return result

def multi_linear_predict(X, coef):
    y = coef[0]
    for i in range(len(X)):
        y += X[i] * coef[i + 1]
    return y

def _safe_zscore(a):
    a = np.asarray(a, dtype=float)
    std = float(a.std())
    if std <= 1e-12:
        return np.zeros_like(a)
    return (a - float(a.mean())) / std

def _unique_breaks(candidates, lo, hi, min_gap=1e-12):
    """"""
    lo = float(lo)
    hi = float(hi)
    if hi <= lo:
        return [lo, lo + 1.0]
    vals = [lo]
    for v in sorted(float(x) for x in candidates):
        if v <= lo + min_gap or v >= hi - min_gap:
            continue
        if v - vals[-1] > min_gap:
            vals.append(v)
    if hi - vals[-1] > min_gap:
        vals.append(hi)
    else:
        vals[-1] = hi
    if len(vals) < 2:
        vals = [lo, hi]
    return vals

def _continuous_pwl_lstsq(x, y, breaks, pin_start=True):
    """"""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    b = np.asarray(breaks, dtype=float).ravel()
    n_knots = len(b)
    n_seg = n_knots - 1
    H = np.zeros((len(x), n_knots), dtype=float)
    for i, t in enumerate(x):
        if t <= b[0]:
            H[i, 0] = 1.0
            continue
        if t >= b[-1]:
            H[i, -1] = 1.0
            continue
        j = int(np.searchsorted(b, t, side="right") - 1)
        j = min(max(j, 0), n_seg - 1)
        denom = b[j + 1] - b[j]
        w = 0.0 if denom == 0.0 else (t - b[j]) / denom
        H[i, j] = 1.0 - w
        H[i, j + 1] = w
    if pin_start:
        y0 = float(y[int(np.argmin(np.abs(x - b[0])))])
        coef_rest, *_ = np.linalg.lstsq(H[:, 1:], y - H[:, 0] * y0, rcond=None)
        knot_y = np.concatenate(([y0], coef_rest))
    else:
        knot_y, *_ = np.linalg.lstsq(H, y, rcond=None)
    slopes_out = []
    intercepts_out = []
    for j in range(n_seg):
        dx = b[j + 1] - b[j]
        slope = 0.0 if dx == 0.0 else (knot_y[j + 1] - knot_y[j]) / dx
        slopes_out.append(float(slope))
        intercepts_out.append(float(knot_y[j] - slope * b[j]))
    return slopes_out, intercepts_out

def piecewise_regression(x, y, n_segments=10, window=5):
    """"""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = len(x)
    if n <= 2:
        A = np.vstack([x, np.ones_like(x)]).T
        (m, b0) = np.linalg.lstsq(A, y, rcond=None)[0]
        breaks = [float(x.min()), float(x.max())]
        slopes_out = [float(m)]
        intercepts_out = [float(b0)]

        def f(t):
            return piecewise_predict(t, breaks, slopes_out, intercepts_out)

        return (({"breaks": breaks, "slopes": slopes_out, "intercepts": intercepts_out}, "piecewise"), f)

    n_segments = max(1, min(int(n_segments), n - 1))
    local_slopes = np.zeros(n)
    for i in range(n):
        left = max(0, i - window)
        right = min(n, i + window)
        xi = x[left:right]
        yi = y[left:right]
        A = np.vstack([xi, np.ones_like(xi)]).T
        (m, _b) = np.linalg.lstsq(A, yi, rcond=None)[0]
        local_slopes[i] = m
    F = np.vstack([_safe_zscore(x), _safe_zscore(y), _safe_zscore(local_slopes)]).T
    cost = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            block = F[i:j + 1]
            center = block.mean(axis=0)
            cost[i, j] = ((block - center) ** 2).sum()
    DP = np.full((n_segments + 1, n + 1), np.inf)
    back = np.zeros((n_segments + 1, n + 1), dtype=int)
    DP[0, 0] = 0
    for k in range(1, n_segments + 1):
        for j in range(1, n + 1):
            for i in range(j):
                new_cost = DP[k - 1, i] + cost[i, j - 1]
                if new_cost < DP[k, j]:
                    DP[k, j] = new_cost
                    back[k, j] = i
    segments_idx = []
    cur = n
    for k in range(n_segments, 0, -1):
        prev = int(back[k, cur])
        segments_idx.append((prev, cur))
        cur = prev
    segments_idx.reverse()
    knot_idx = [0, n - 1]
    for _left, right in segments_idx:
        if 0 < right < n:
            knot_idx.append(int(right))
    knot_x = [x[i] for i in sorted(set(knot_idx))]
    breaks = _unique_breaks(knot_x, x[0], x[-1])
    slopes_out, intercepts_out = _continuous_pwl_lstsq(x, y, breaks, pin_start=True)

    def f(t):
        return piecewise_predict(t, breaks, slopes_out, intercepts_out)

    return (({"breaks": breaks, "slopes": slopes_out, "intercepts": intercepts_out}, "piecewise"), f)

def piecewise_regression2(x, y, n_segments=10, window=5):
    """"""
    x = np.asarray(x)
    y = np.asarray(y)
    N = len(x)
    min_required = n_segments + 1
    if N <= 2:
        breaks = _unique_breaks([], float(x.min()), float(x.max()))
        slopes_out, intercepts_out = _continuous_pwl_lstsq(x, y, breaks, pin_start=True)

        def f(t):
            return piecewise_predict(t, breaks, slopes_out, intercepts_out)

        return (({"breaks": breaks, "slopes": slopes_out, "intercepts": intercepts_out}, "piecewise"), f)
    if N < min_required:
        n_segments = max(1, N - 1)
        min_required = N
    if N == min_required:
        breaks = _unique_breaks(x.tolist(), float(x.min()), float(x.max()))
        slopes_out, intercepts_out = _continuous_pwl_lstsq(x, y, breaks, pin_start=True)

        def f(t):
            return piecewise_predict(t, breaks, slopes_out, intercepts_out)

        return (({"breaks": breaks, "slopes": slopes_out, "intercepts": intercepts_out}, "piecewise"), f)
    return piecewise_regression(x, y, n_segments=n_segments, window=window)

def piecewise_predict(x, breaks, slopes, intercepts):
    """"""
    x_np = np.asarray(x, dtype=float)
    breaks = np.asarray(breaks, dtype=float)
    slopes = np.asarray(slopes, dtype=float)
    intercepts = np.asarray(intercepts, dtype=float)
    scalar = np.isscalar(x) or x_np.ndim == 0
    x_np = np.atleast_1d(x_np)
    y = np.empty(x_np.shape, dtype=float)
    k = len(slopes)
    for i, xx in enumerate(x_np):
        if k <= 1 or xx >= breaks[-1]:
            j = k - 1
        elif xx <= breaks[0]:
            j = 0
        else:
            j = int(np.searchsorted(breaks, xx, side="right") - 1)
            j = min(max(j, 0), k - 1)
        y[i] = xx * slopes[j] + intercepts[j]
    if scalar:
        return float(y[0])
    return y

def normalize_shift_scale(arr, scale=1):
    """"""
    arr = np.asarray(arr, dtype=float)
    shifted = arr - arr[0]
    rng = shifted.max() - shifted.min()
    if rng == 0:
        return shifted * 0
    return shifted / rng * scale

@njit
def linear_predict_nb(x, para):
    a = para[0]
    b = para[1]
    n = x.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = a * x[i] + b
    return out

@njit
def poly_predict_nb(x, para):
    n = x.shape[0]
    m = para.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        xx = x[i]
        v = 0.0
        p = 1.0
        for j in range(m):
            v += para[j] * p
            p *= xx
        out[i] = v
    return out

@njit
def trig_predict_nb(x, para):
    a = para[0]
    b = para[1]
    c = para[2]
    d = para[3]
    n = x.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = a * np.sin(b * x[i] + c) + d
    return out

@njit
def log_predict_nb(x, para):
    a = para[0]
    b = para[1]
    c = para[2]
    d = para[3]
    n = x.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        v = b * x[i] + c
        if v <= 0.0:
            out[i] = d
        else:
            out[i] = a * np.log(v) + d
    return out

@njit
def exp_predict_nb(x, para):
    a = para[0]
    b = para[1]
    c = para[2]
    d = para[3]
    n = x.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = a * np.exp(b * x[i] + c) + d
    return out

@njit
def inverse_predict_nb(x, para):
    a = para[0]
    b = para[1]
    c = para[2]
    n = x.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        denom = a * x[i] + b
        if np.abs(denom) < 1e-12:
            out[i] = c
        else:
            out[i] = 1.0 / denom + c
    return out

@njit
def piecewise_predict_nb(x, breaks, slopes, intercepts, is_check=False):
    n = x.shape[0]
    k = slopes.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        xx = x[i]
        if k <= 1 or xx >= breaks[-1]:
            j = k - 1
        elif xx <= breaks[0]:
            j = 0
        else:
            j = 0
            for u in range(1, k + 1):
                if u == k or xx < breaks[u]:
                    j = u - 1
                    break
            if j < 0:
                j = 0
            if j >= k:
                j = k - 1
        out[i] = xx * slopes[j] + intercepts[j]
    return out

@njit
def lam_of(S):
    m1 = S[0]
    m2 = S[0]
    for v in S:
        if v < m1:
            m1 = v
        if v > m2:
            m2 = v
    return m2 - m1

def _resample_shape(y, n):
    y = np.asarray(y, dtype=float).ravel()
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=float)
    if y.size == 0:
        return np.zeros(n, dtype=float)
    if y.size == n:
        return y.astype(float, copy=False)
    if y.size == 1:
        return np.full(n, float(y[0]))
    return np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, y.size), y)

def group_shape_median(ys, n=None):
    """"""
    arrays = [np.asarray(y, dtype=float).ravel() for y in ys]
    arrays = [a for a in arrays if a.size]
    if not arrays:
        x = np.linspace(0.0, 1.0, 2)
        return x, np.zeros(2), np.zeros((0, 2))
    n = int(n) if n is not None else max(len(a) for a in arrays)
    n = max(n, 2)
    mat = np.stack([_resample_shape(a, n) for a in arrays], axis=0)
    y_med = np.median(mat, axis=0)
    x = np.linspace(0.0, 1.0, n)
    return x, y_med, mat

def piecewise_regression_group(ys, n=None):
    """"""
    x, y_med, mat = group_shape_median(ys, n=n)
    para, _expr = piecewise_regression2(x, y_med)
    breaks = para[0]["breaks"]
    if mat.size == 0:
        return para, _expr
    x_all = np.tile(x, mat.shape[0])
    y_all = mat.ravel()
    slopes_out, intercepts_out = _continuous_pwl_lstsq(x_all, y_all, breaks, pin_start=True)
    return (({"breaks": list(breaks), "slopes": slopes_out, "intercepts": intercepts_out}, "piecewise"), _expr)

def shape_predict(x, para):
    """"""
    y = np.asarray(para, dtype=np.float64).ravel()
    x_np = np.asarray(x, dtype=np.float64)
    scalar = np.isscalar(x) or x_np.ndim == 0
    x_np = np.atleast_1d(x_np).astype(np.float64, copy=False)
    if y.size == 0:
        out = np.zeros_like(x_np)
    elif y.size == 1:
        out = np.full_like(x_np, y[0])
    else:
        out = np.interp(x_np, np.linspace(0.0, 1.0, y.size), y)
    if scalar:
        return float(out[0])
    return out

def select_predict_nb(kind):
    if kind == "linear":
        return linear_predict_nb
    if kind == "poly":
        return poly_predict_nb
    if kind == "trig":
        return trig_predict_nb
    if kind == "log":
        return log_predict_nb
    if kind == "exp":
        return exp_predict_nb
    if kind == "inverse":
        return inverse_predict_nb
    if kind == "piecewise":
        return piecewise_predict_nb
    if kind == "shape":
        return shape_predict
    raise ValueError("unknown kind")

def alignment_window(length, window_rate=0.0, min_window=2):
    """"""
    n = int(length)
    if n <= 1:
        return 0
    rate = 0.0 if window_rate is None else float(window_rate)
    w_min = 0 if min_window is None else int(min_window)
    if w_min < 0:
        w_min = 0
    w = int(n * rate)
    if w < w_min:
        w = w_min
    max_w = n - 1
    if w > max_w:
        w = max_w
    return w

def overlap_error_penalty(overlap_ratio, alpha=0.5):
    """"""
    ov = float(overlap_ratio)
    if ov < 0.0:
        ov = 0.0
    elif ov > 1.0:
        ov = 1.0
    return 1.0 + float(alpha) * (1.0 - ov) ** 2

@njit
def calc_error_local_alignment(S1, S2, window=5, gamma_penalty=0):
    """"""
    n1 = len(S1)
    n2 = len(S2)
    if n1 == 0 or n2 == 0:
        return None
    min_len = n1 if n1 < n2 else n2
    if min_len == 0:
        return None
    if window < 0:
        window = 0
    window = int(window)
    if min_len > 1:
        if window > min_len - 1:
            window = min_len - 1
    else:
        window = 0
    error = np.empty(min_len, dtype=np.float64)
    for i in range(min_len):
        min_val1 = np.inf
        min_val2 = np.inf
        s2_i = S2[i]
        s1_i = S1[i]
        left = i - window
        if left < 0:
            left = 0
        right = i + window + 1
        if right > min_len:
            right = min_len
        for j in range(left, right):
            diff = S1[j] - s2_i
            if diff < 0:
                diff = -diff
            if diff < min_val1:
                min_val1 = diff
        for j in range(left, right):
            diff = s1_i - S2[j]
            if diff < 0:
                diff = -diff
            if diff < min_val2:
                min_val2 = diff
        if min_val1 > min_val2:
            error[i] = min_val1
        else:
            error[i] = min_val2
    return error

def filter_motif_sets(motif_sets, motif_length, minimum_interval):
    """"""
    motif_sets = sorted(motif_sets)
    threshold = int(motif_length * minimum_interval)
    result = []
    for a in motif_sets:
        if result and a < result[-1] + threshold:
            continue
        result.append(a)
    return result

class _ModuleRemapUnpickler(pickle.Unpickler):
    """"""

    def find_class(self, module, name):
        if module == "__main__":
            try:
                return super().find_class("rule_discovery", name)
            except (AttributeError, ModuleNotFoundError):
                pass
        return super().find_class(module, name)

def save_instance(obj, filename):
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    with open(filename, "wb") as f:
        pickle.dump(obj, f)

def load_instance(filename):
    with open(filename, "rb") as f:
        return _ModuleRemapUnpickler(f).load()

def Calc_max_turns(confidence_threshold, degree, current_best_score, m1, m2):
    """"""
    P = comb(current_best_score, degree) / (comb(m1, degree) * comb(m2, 1))
    if P <= 0 or P >= 1:
        return 5000
    max_turns = round(log(1 - confidence_threshold) / log(1 - P))
    return max_turns

@njit
def t1_col_fit_ab_from_X_nb(X_t1):
    """"""
    (d, k) = X_t1.shape
    n_col_fit = max(0, k - 1)
    a_all = np.zeros(n_col_fit, dtype=np.float64)
    b_all = np.zeros(n_col_fit, dtype=np.float64)
    if n_col_fit <= 0:
        return (a_all, b_all)
    x_col0 = X_t1[:, 0]
    mean_x = x_col0.mean()
    var_x = ((x_col0 - mean_x) ** 2).mean()
    if var_x < 1e-10:
        for j in range(n_col_fit):
            b_all[j] = X_t1[:, j + 1].mean()
    else:
        centered_x = x_col0 - mean_x
        dot_xx = np.dot(centered_x, centered_x)
        for j in range(n_col_fit):
            y_col = X_t1[:, j + 1]
            mean_y = y_col.mean()
            a_all[j] = np.dot(centered_x, y_col - mean_y) / dot_xx
            b_all[j] = mean_y - a_all[j] * mean_x
    return (a_all, b_all)

def get_min_regression_samples(n_lhs, use_t1_only=False):
    """"""
    if use_t1_only:
        return n_lhs + 1
    return 4 if n_lhs == 1 else 3 * n_lhs + 1

