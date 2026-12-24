# -*- coding: utf-8 -*-
"""Impute an existing missing CSV with Motiflets-SubD scheme 2.

Does not create missing values. Mines task9 rules when the pickle is absent,
applies scheme 2, and writes the imputed CSV under results/.
"""
from __future__ import annotations

import csv
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
from numba import njit

_EXPR_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_EXPR_DIR)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
CURRENT_DIR = _ROOT

from utils import (
    calc_error_local_alignment,
    overlap_error_penalty,
    resolve_dataset_csv,
)

DATA_DIR = os.path.join(_ROOT, "data")
RESULTS_DIR = os.path.join(_ROOT, "results")

_md_missing = None
_missing_cfg = None
_md_complete = None
_complete_cfg = None


def _column_is_numeric(rows, col_idx):
    """True if every non-empty cell in the column parses as float."""
    saw = False
    for row in rows:
        raw = row[col_idx].strip() if col_idx < len(row) else ""
        if raw == "":
            continue
        saw = True
        try:
            float(raw)
        except ValueError:
            return False
    return saw


def load_numeric_csv(path):
    """Load CSV and keep only numeric columns (empty cell = missing)."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError(f"empty csv: {path}")
        text = []
        for row in reader:
            if not row or (len(row) == 1 and row[0].strip() == ""):
                continue
            text.append(row)
    keep = [j for j in range(len(header)) if _column_is_numeric(text, j)]
    if not keep:
        raise ValueError(f"no numeric columns in {path}")
    header = [header[j] for j in keep]
    m = len(header)
    n = len(text)
    data = np.empty((n, m), dtype=np.float64)
    norm = [[""] * m for _ in range(n)]
    for i, row in enumerate(text):
        for out_j, src_j in enumerate(keep):
            raw = row[src_j].strip() if src_j < len(row) else ""
            norm[i][out_j] = raw
            data[i, out_j] = np.nan if raw == "" else float(raw)
    return header, data, norm

def _within_missing_cap(n_miss, length, max_missing_ratio):
    if n_miss <= 0:
        return True
    return (float(n_miss) / float(length)) < float(max_missing_ratio)

@njit
def masked_alignment_error(S1, S2, observed, window):
    """Imputation helper."""
    n = len(S1)
    if n == 0 or len(S2) == 0 or len(observed) == 0:
        return None
    n_obs = 0
    for i in range(n):
        if observed[i]:
            n_obs += 1
    if n_obs == 0:
        return None
    if window < 0:
        window = 0
    window = int(window)
    if n > 1:
        if window > n - 1:
            window = n - 1
    else:
        window = 0
    error = np.empty(n_obs, dtype=np.float64)
    ei = 0
    for i in range(n):
        if not observed[i]:
            continue
        min_val1 = np.inf
        min_val2 = np.inf
        s2_i = S2[i]
        s1_i = S1[i]
        left = i - window
        if left < 0:
            left = 0
        right = i + window + 1
        if right > n:
            right = n
        for j in range(left, right):
            if not observed[j]:
                continue
            diff = S1[j] - s2_i
            if diff < 0.0:
                diff = -diff
            if diff < min_val1:
                min_val1 = diff
        for j in range(left, right):
            if not observed[j]:
                continue
            diff = s1_i - S2[j]
            if diff < 0.0:
                diff = -diff
            if diff < min_val2:
                min_val2 = diff
        if min_val1 > min_val2:
            error[ei] = min_val1
        else:
            error[ei] = min_val2
        ei += 1
    return error

def _segment_match_error(S, pred, observed, window):
    if observed.all():
        return calc_error_local_alignment(S, pred, window)
    return masked_alignment_error(
        np.ascontiguousarray(S, dtype=np.float64),
        np.ascontiguousarray(pred, dtype=np.float64),
        np.ascontiguousarray(observed),
        int(window),
    )

def scan_lhs_hits_missing(
    md,
    c_id,
    class_id,
    epsilon_rate,
    max_missing_ratio,
    missing_penalty,
    use_amp_floor=None,
):
    """Imputation helper."""
    from rule_apply import _group_epsilon_rate, _template_shape

    if c_id not in md.G or class_id >= len(md.G[c_id]):
        raise KeyError(f"missing motif group c={c_id} class={class_id}")
    if use_amp_floor is None:
        use_amp_floor = bool(getattr(md, "motif_amp_floor", False))
    max_missing_ratio = float(max_missing_ratio)
    missing_penalty = float(missing_penalty)
    if not 0.0 <= max_missing_ratio <= 1.0:
        raise ValueError(f"max_missing_ratio must be in [0, 1], got {max_missing_ratio}")
    if missing_penalty < 0.0:
        raise ValueError("missing_penalty must be >= 0")
    sss = md.G[c_id][class_id]
    data = np.asarray(md.db[:, c_id], dtype=np.float64)
    n = len(data)
    delta_range = sss.delta_range
    gamma_ref = sss.gamma
    rate = _group_epsilon_rate(sss, epsilon_rate)
    step = int(getattr(md, "double_step", 1) or 1)
    delta_list = list(range(int(delta_range[1]), int(delta_range[0]) - 1, -step))
    f_cache = {d: _template_shape(md, sss, d) for d in delta_list}
    window_cache = {d: md._alignment_window(d) for d in delta_list}
    forbidden = set()
    hits = []
    min_delta = int(delta_range[0])
    epsM = float(getattr(md, "epsilonM", 0.0) or 0.0)
    for t1 in range(n):
        if t1 in forbidden:
            continue
        for delta in delta_list:
            if t1 + delta > n:
                continue
            if delta < min_delta:
                continue
            seg = data[t1:t1 + delta]
            observed = np.isfinite(seg)
            n_obs = int(observed.sum())
            n_miss = int(delta - n_obs)
            if n_obs == 0 or not _within_missing_cap(n_miss, delta, max_missing_ratio):
                continue
            if n_miss > 0 and n_obs < 2:
                continue
            pred_shape = f_cache[delta]
            vals = seg[observed]
            lam = float(vals.max() - vals.min())
            if lam < 0.0:
                continue
            if lam <= 1e-12:
                both_zero = (float(np.max(np.abs(vals))) <= 1e-12) and (
                    float(np.max(np.abs(pred_shape))) <= 1e-12
                )
                if not both_zero:
                    continue
            else:
                pred = pred_shape * lam
                S = np.zeros(delta, dtype=np.float64)
                if np.isfinite(seg[0]):
                    S[observed] = seg[observed] - seg[0]
                else:
                    i0 = int(np.flatnonzero(observed)[0])
                    S[observed] = seg[observed] - seg[i0]
                    pred = pred - pred[i0]
                error = _segment_match_error(S, pred, observed, window_cache[delta])
                if error is None:
                    continue
                err_agg = md._error_aggregate(error)
                gamma = lam / delta if delta else 0.0
                if gamma <= 0.0 or gamma_ref is None or gamma_ref <= 0.0:
                    continue
                r = gamma / gamma_ref
                if r < 1.0:
                    r = 1.0 / r
                pen = 1.0 + ((r - 1.0) / 45.0) ** 5
                if pen > r:
                    pen = r
                lam_scale = lam
                if use_amp_floor and lam <= epsM:
                    lam_scale = epsM
                if err_agg * pen > rate * lam_scale:
                    continue
            hits.append({
                "t1": int(t1),
                "delta": int(delta),
                "lam": float(lam),
                "c_id": int(c_id),
                "class_id": int(class_id),
                "missing_ratio": float(n_miss) / float(delta),
            })
            forbid_end = t1 + int(delta * getattr(md, "minimum_interval", 1)) + 1
            forbidden.update(range(t1, min(n, forbid_end)))
            break
    return hits

def _needed_eps_masked(md, t2, delta2, S_pred, actual, rhs_hits, use_amp_floor, max_missing_ratio):
    """Imputation helper."""
    if S_pred is None or not rhs_hits:
        return float("inf"), None, None, None
    rhs_t1 = np.array([h["t1"] for h in rhs_hits], dtype=np.float64)
    rhs_delta = np.array([h["delta"] for h in rhs_hits], dtype=np.float64)
    o_len = np.minimum(t2 + delta2, rhs_t1 + rhs_delta) - np.maximum(t2, rhs_t1)
    best_k = int(np.argmax(o_len))
    best_overlap = float(o_len[best_k])
    inst_delta = float(rhs_delta[best_k])
    tau = float(getattr(md, "overlap_tau", 0.5) or 0.0)
    denom = min(float(delta2), inst_delta) if inst_delta > 0 else 0.0
    if best_overlap <= 0 or denom <= 0 or best_overlap / denom < tau:
        return float("inf"), None, None, best_overlap
    o_start = int(max(t2, rhs_t1[best_k]))
    o_end = int(min(t2 + delta2, rhs_t1[best_k] + rhs_delta[best_k]))
    if o_end <= o_start:
        return float("inf"), None, None, best_overlap
    rel0 = o_start - int(t2)
    rel1 = o_end - int(t2)
    S_pred_o = np.asarray(S_pred[rel0:rel1], dtype=np.float64)
    S_actual_o = np.asarray(actual[rel0:rel1], dtype=np.float64)
    min_len = min(len(S_pred_o), len(S_actual_o))
    if min_len <= 0:
        return float("inf"), None, None, best_overlap
    S_pred_o = S_pred_o[:min_len]
    S_actual_o = S_actual_o[:min_len]
    observed = np.isfinite(S_actual_o) & np.isfinite(S_pred_o)
    n_obs = int(observed.sum())
    n_miss = int(min_len - n_obs)
    if n_obs <= 0 or not _within_missing_cap(n_miss, min_len, max_missing_ratio):
        return float("inf"), None, None, best_overlap
    window = md._alignment_window(min_len)
    err_vec = _segment_match_error(S_actual_o, S_pred_o, observed, window)
    if err_vec is None:
        return float("inf"), None, None, best_overlap
    err_agg = md._error_aggregate(err_vec)
    ov = best_overlap / denom
    alpha = float(getattr(md, "overlap_pen_alpha", 0.5) or 0.0)
    err_agg = float(err_agg) * overlap_error_penalty(ov, alpha)
    observed_vals = S_actual_o[observed]
    M_seg = float(np.max(observed_vals) - np.min(observed_vals))
    floor = float(getattr(md, "epsilonM", 0.0) or 0.0) if use_amp_floor else 0.0
    scale = M_seg if M_seg > floor else floor
    if err_agg is not None and np.isfinite(err_agg) and scale > 1e-12:
        needed_eps = float(err_agg / scale)
    else:
        needed_eps = float("inf")
    return needed_eps, float(err_agg) if err_agg is not None and np.isfinite(err_agg) else None, M_seg, best_overlap

def _shape_lam(md, c_r, k_r, t2, delta2, lambda2):
    """Imputation helper."""
    from rule_apply import _predict_rhs_curve

    saved_db = md.db
    saved_trend = getattr(md, "db_trend", None)
    tmp = np.array(saved_db, dtype=np.float64, copy=True)
    tmp[int(t2), int(c_r)] = 0.0
    md.db = tmp
    md.db_trend = None
    try:
        return _predict_rhs_curve(md, c_r, k_r, t2, delta2, lambda2)
    finally:
        md.db = saved_db
        md.db_trend = saved_trend

def _rhs_level(series, t2, shape_lam):
    """Imputation helper."""
    t2 = int(t2)
    window = np.asarray(series[t2:t2 + len(shape_lam)], dtype=np.float64)
    if window.size == 0:
        return None, None
    if np.isfinite(window[0]):
        return float(window[0]), "t2"
    inside = np.flatnonzero(np.isfinite(window))
    if inside.size:
        i0 = int(inside[0])
        return float(window[i0] - shape_lam[i0]), "inside"
    return None, None

def _rescore_scheme_observed(md, rule, pred, epsilon_rate, max_missing_ratio, use_amp_floor):
    """Imputation helper."""
    import rule_apply as ra

    t2 = int(pred["t2"])
    delta2 = int(pred["delta2"])
    c_r, k_r = int(rule.RHS[0]), int(rule.RHS[1])
    _x, shape_lam = _shape_lam(md, c_r, k_r, t2, delta2, pred["lambda2"])
    pred["overlap_t2"] = None
    pred["overlap_end"] = None
    pred["mae_overlap"] = float("inf")
    if shape_lam is None:
        pred["S_pred"] = None
        pred["needed_eps"] = float("inf")
        pred["mae"] = float("inf")
        return pred
    missing_col = np.asarray(md.db[:, c_r], dtype=np.float64)
    level, anchor = _rhs_level(missing_col, t2, shape_lam)
    pred["anchor"] = anchor
    if level is None:
        pred["S_pred"] = None
        pred["needed_eps"] = float("inf")
        pred["mae"] = float("inf")
        return pred
    S_pred = np.asarray(shape_lam, dtype=np.float64) + float(level)
    pred["S_pred"] = S_pred
    cache = getattr(md, "_scheme_rhs_cache", None)
    if cache is None:
        cache = {}
        md._scheme_rhs_cache = cache
    key = (c_r, k_r, float(epsilon_rate))
    if key not in cache:
        cache[key] = ra.scan_lhs_hits(
            md, c_r, k_r, epsilon_rate,
            use_amp_floor=bool(getattr(md, "motif_amp_floor", False)),
        )
    rhs_hits = cache[key]
    actual = missing_col[t2:t2 + len(S_pred)]
    needed, err_agg, M_seg, _overlap_len = _needed_eps_masked(
        md, t2, len(S_pred), S_pred, actual, rhs_hits, use_amp_floor, max_missing_ratio,
    )
    pred["needed_eps"] = needed
    pred["err_agg"] = err_agg
    pred["M_seg"] = M_seg
    observed = np.isfinite(actual) & np.isfinite(S_pred)
    if np.any(observed):
        pred["mae"] = float(np.mean(np.abs(S_pred[observed] - actual[observed])))
    else:
        pred["mae"] = float("inf")
    tau = float(getattr(md, "overlap_tau", 0.5) or 0.5)
    span = ra.rhs_overlap_span(t2, len(S_pred), rhs_hits, tau)
    if span is None:
        return pred
    o0, o1 = span
    i0, i1 = o0 - t2, o1 - t2
    if i0 < 0 or i1 > len(S_pred) or i1 - i0 < 2:
        return pred
    seg_obs = np.isfinite(actual[i0:i1]) & np.isfinite(S_pred[i0:i1])
    if int(seg_obs.sum()) < 2:
        return pred
    pred["overlap_t2"] = int(o0)
    pred["overlap_end"] = int(o1)
    pred["mae_overlap"] = float(np.mean(np.abs(S_pred[i0:i1][seg_obs] - actual[i0:i1][seg_obs])))
    return pred

def apply_rule_scheme(
    md, rule, epsilon_rate, max_missing_ratio, missing_penalty,
    use_amp_floor=None, complete_db=None,
):
    """Imputation helper."""
    import rule_apply as ra

    if use_amp_floor is None:
        use_amp_floor = bool(getattr(md, "use_amp_floor", False))

    def _scan(motif, c_id, class_id, rate, use_amp_floor=None, **_ignored):
        return scan_lhs_hits_missing(
            motif, c_id, class_id, rate, max_missing_ratio, missing_penalty, use_amp_floor,
        )

    def _predict(motif, one_rule, lhs_hits, use_amp_floor=None, rhs_hits=None):
        out = orig_predict(
            motif, one_rule, lhs_hits, use_amp_floor=use_amp_floor, rhs_hits=rhs_hits,
        )
        if out is None:
            return None
        return _rescore_scheme_observed(
            motif, one_rule, out, epsilon_rate, max_missing_ratio, use_amp_floor,
        )

    orig_predict = ra._predict_rhs_from_lhs
    orig_scan = ra.scan_lhs_hits
    ra.scan_lhs_hits = _scan
    ra._predict_rhs_from_lhs = _predict
    try:
        hits = ra.apply_rule(md, rule, epsilon_rate, use_amp_floor=use_amp_floor)
    finally:
        ra.scan_lhs_hits = orig_scan
        ra._predict_rhs_from_lhs = orig_predict
    for rec in hits:
        group = rec.get("lhs_hits") or []
        rec["lhs_missing_ratio"] = [float(h.get("missing_ratio", 0.0)) for h in group]
    return hits

def _write_missing_hits_txt(path, hits, rule, detect_dataset, epsilon_rate, max_missing_ratio, missing_penalty):
    n_groups = hits[0].get("n_groups", len(hits)) if hits else 0
    n_pass = hits[0].get("n_pass", 0) if hits else 0
    support = hits[0].get("support", 0.0) if hits else 0.0
    lines = [
        f"detect={detect_dataset}",
        f"LHS={getattr(rule, 'LHS', None)} RHS={getattr(rule, 'RHS', None)}",
        f"epsilon_rate={epsilon_rate} max_missing_ratio={max_missing_ratio} "
        f"missing_penalty={missing_penalty}",
        f"n_hits={len(hits)} n_pass={n_pass} n_groups={n_groups} support={support:.6g}",
        "",
    ]
    for h in hits:
        passed = "pass" if h.get("passed") else "fail"
        lines.append(
            f"#{h['id']} {passed} lhs={h['lhs_spans']} rhs={h.get('rhs_span')} "
            f"lhs_miss={h.get('lhs_missing_ratio')} rhs_miss={h.get('rhs_missing_ratio')} "
            f"needed_eps={h.get('needed_eps')} mae={h.get('mae')} "
            f"err={h.get('err_agg')} M_seg={h.get('M_seg')}"
            + (f" anchor={h['anchor']}" if h.get("anchor") else "")
        )
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path

def _bind_missing_frame(md, detect_dataset, detect_path=None):
    path = detect_path or resolve_dataset_csv(detect_dataset, DATA_DIR)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    header, data, _text = load_numeric_csv(path)
    mined_m = int(getattr(md, "m", 0) or (md.db.shape[1] if getattr(md, "db", None) is not None else 0))
    if mined_m and data.shape[1] != mined_m:
        raise ValueError(f"detect dataset has {data.shape[1]} cols, mined motif has {mined_m}")
    md.dataname = detect_dataset
    md.data_path = path
    md.columns = header
    md.db = data
    md.n, md.m = data.shape
    md.id_col = {i: header[i] for i in range(len(header))}
    md.col_id = {header[i]: i for i in range(len(header))}
    md.db_trend = None
    md.noise = None
    return md

def _init_missing_worker(md, cfg):
    global _md_missing, _missing_cfg
    _md_missing = md
    _missing_cfg = cfg

def _apply_one_missing(task):
    import rule_apply as ra

    rule_id, rule = task
    cfg = _missing_cfg
    md = _md_missing
    rate = ra._default_epsilon_rate(md, rule, cfg["detect_dataset"], cfg["epsilon_rate"])
    log_prefix = cfg.get("log_prefix", "task2")
    print(
        f"[{log_prefix}] rule[{rule_id}] LHS={rule.LHS} RHS={rule.RHS} epsilon_rate={rate:g} "
        f"max_missing_ratio={cfg['max_missing_ratio']} missing_penalty={cfg['missing_penalty']}",
        flush=True,
    )
    apply_fn = cfg.get("apply_fn") or apply_rule_scheme
    hits = apply_fn(
        md, rule, rate, cfg["max_missing_ratio"], cfg["missing_penalty"], cfg["use_amp_floor"],
        complete_db=cfg["complete_db"],
    )
    ra._label_hits(hits, rule_id)
    n_pass = hits[0].get("n_pass", 0) if hits else 0
    n_groups = hits[0].get("n_groups", len(hits)) if hits else 0
    support = hits[0].get("support", 0.0) if hits else 0.0
    txt_path = os.path.join(
        cfg["out_dir"],
        f"hits_r{rule_id}_lhs{'_'.join(f'{c}-{k}' for c, k in rule.LHS)}_rhs({rule.RHS[0]}-{rule.RHS[1]}).txt",
    )
    _write_missing_hits_txt(
        txt_path, hits, rule, cfg["detect_dataset"], rate,
        cfg["max_missing_ratio"], cfg["missing_penalty"],
    )
    print(
        f"[{log_prefix}] rule[{rule_id}] hits={len(hits)} pass={n_pass}/{n_groups} "
        f"support={support:.3g}  {txt_path}",
        flush=True,
    )
    fig_path = None
    return {
        "rule_id": rule_id,
        "rule": rule,
        "hits": hits,
        "fig_path": fig_path,
        "rate": rate,
        "n_pass": n_pass,
        "n_groups": n_groups,
        "support": support,
        "txt_path": txt_path,
    }

def _timed_missing(task):
    t0 = time.perf_counter()
    out = _apply_one_missing(task)
    return out, time.perf_counter() - t0

def run_apply_missing(
    source_dataset,
    task_tag,
    detect_dataset,
    max_missing_ratio=0.3,
    missing_penalty=0.0,
    rule_rhs=None,
    rule_index=None,
    epsilon_rate=None,
    use_amp_floor=None,
    visualize=False,
    n_workers=4,
    detect_path=None,
    out_subdir=None,
    log_prefix="task2",
    apply_fn=None,
):
    """Imputation helper."""
    import rule_apply as ra

    tag = str(task_tag)
    if not tag.startswith("task"):
        tag = f"task{tag}"
    motif_pkl = ra._resolve_motif_pkl(source_dataset, tag)
    rules_pkl = ra._resolve_rules_pkl(source_dataset, tag)
    if not os.path.isfile(rules_pkl):
        raise FileNotFoundError(f"rules pickle not found: {rules_pkl}")
    if not os.path.isfile(motif_pkl):
        raise FileNotFoundError(f"motif pickle not found: {motif_pkl}")
    rules = ra.load_instance(rules_pkl)
    rows = ra.print_rule_catalog(rules)
    selected = ra.select_rules(rules, rule_rhs=rule_rhs, rule_index=rule_index)
    print(f"[{log_prefix}] selected {len(selected)}/{len(rows)} rules", flush=True)
    md = ra.load_instance(motif_pkl)
    _bind_missing_frame(md, detect_dataset, detect_path=detect_path)
    n_missing = int(np.isnan(md.db).sum())
    print(
        f"[{log_prefix}] detect={detect_dataset}  n={md.n} m={md.m}  "
        f"missing_cells={n_missing}  max_missing_ratio={max_missing_ratio}  "
        f"missing_penalty={missing_penalty}",
        flush=True,
    )
    out_dir = os.path.join(ra._result_task_dir(source_dataset, tag), out_subdir or "rule_apply_missing")
    os.makedirs(out_dir, exist_ok=True)
    complete_path = resolve_dataset_csv(source_dataset, DATA_DIR)
    if not os.path.isfile(complete_path):
        raise FileNotFoundError(complete_path)
    _header, complete_db, _text = load_numeric_csv(complete_path)
    if complete_db.shape != md.db.shape:
        raise ValueError(
            f"complete {source_dataset} shape {complete_db.shape} "
            f"!= missing {detect_dataset} shape {md.db.shape}"
        )
    cfg = {
        "detect_dataset": detect_dataset,
        "out_dir": out_dir,
        "epsilon_rate": epsilon_rate,
        "use_amp_floor": use_amp_floor,
        "visualize": visualize,
        "max_missing_ratio": float(max_missing_ratio),
        "missing_penalty": float(missing_penalty),
        "complete_db": complete_db,
        "log_prefix": log_prefix,
        "apply_fn": apply_fn,
    }
    n_total = len(selected)
    n_workers = max(1, int(n_workers or 1))
    if n_total > 0:
        n_workers = min(n_workers, n_total)
    print(f"[{log_prefix}] start  {n_total} rules  workers={n_workers}", flush=True)
    t_run = time.perf_counter()
    results_by_id = {}
    if n_workers <= 1 or n_total <= 1:
        global _md_missing, _missing_cfg
        _md_missing = md
        _missing_cfg = cfg
        for done, (i, rule) in enumerate(selected, start=1):
            t0 = time.perf_counter()
            out = _apply_one_missing((i, rule))
            results_by_id[i] = out
            print(
                f"[{log_prefix}] {done}/{n_total}  done rule[{i}]  "
                f"took {ra._fmt_sec(time.perf_counter() - t0)}",
                flush=True,
            )
    else:
        with Pool(processes=n_workers, initializer=_init_missing_worker, initargs=(md, cfg)) as pool:
            done = 0
            for out, item_sec in pool.imap_unordered(_timed_missing, selected):
                results_by_id[out["rule_id"]] = out
                done += 1
                print(
                    f"[{log_prefix}] {done}/{n_total}  done rule[{out['rule_id']}]  "
                    f"took {ra._fmt_sec(item_sec)}",
                    flush=True,
                )
    print(f"[{log_prefix}] all done  {n_total} rules  {ra._fmt_sec(time.perf_counter() - t_run)}", flush=True)
    print(f"[{log_prefix}] results {out_dir}", flush=True)
    return md, results_by_id, out_dir

def _write_imputed(path, header, text, original, filled):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        n, m = original.shape
        for i in range(n):
            row = []
            for j in range(m):
                if np.isfinite(original[i, j]):
                    row.append(text[i][j])
                elif np.isfinite(filled[i, j]):
                    row.append(f"{float(filled[i, j]):.8g}")
                else:
                    row.append("")
            writer.writerow(row)
    return path

def _task_tag_name(task_tag):
    tag = str(task_tag)
    if not tag.startswith("task"):
        tag = f"task{tag}"
    return tag

def _robust_scale(col):
    """Imputation helper."""
    col = np.asarray(col, dtype=np.float64)
    col = col[np.isfinite(col)]
    if col.size == 0:
        return 1.0
    q1, q3 = np.quantile(col, [0.25, 0.75])
    iqr = float(q3 - q1)
    if iqr > 1e-12:
        return iqr
    p10, p90 = np.quantile(col, [0.10, 0.90])
    robust = float(p90 - p10)
    return robust if robust > 1e-12 else 1.0

def _best_cluster_span(vals, accs, width, use_accuracy):
    """Imputation helper."""
    n = int(vals.size)
    if n == 0:
        return None
    order = np.argsort(vals, kind="mergesort")
    v = vals[order]
    a = accs[order]
    best_key = None
    best = None
    right = 0
    for left in range(n):
        if right < left:
            right = left
        while right + 1 < n and float(v[right + 1] - v[left]) <= width:
            right += 1
        count = right - left + 1
        spread = float(v[right] - v[left])
        med_acc = float(np.median(a[left:right + 1]))
        if use_accuracy:
            key = (count, -med_acc, -spread, -left)
        else:
            key = (count, -spread, -left)
        if best_key is None or key > best_key:
            best_key = key
            best = (v[left:right + 1].copy(), a[left:right + 1].copy())
    return best

def _predictions_by_column(results):
    """Imputation helper."""
    by_col = {}
    for rule_id, out in results.items():
        accuracy = out.get("accuracy", np.inf)
        try:
            accuracy = float(accuracy)
        except (TypeError, ValueError):
            accuracy = float("inf")
        rule = out.get("rule")
        rhs_default = int(rule.RHS[0]) if rule is not None else None
        for hit in out.get("hits") or []:
            S = hit.get("S_pred")
            if S is None or hit.get("t2") is None:
                continue
            c_r = hit.get("rhs_c", rhs_default)
            if c_r is None:
                continue
            mae = hit.get("mae", float("nan"))
            needed = hit.get("needed_eps", float("inf"))
            try:
                mae = float(mae)
            except (TypeError, ValueError):
                mae = float("nan")
            try:
                needed = float(needed)
            except (TypeError, ValueError):
                needed = float("inf")
            by_col.setdefault(int(c_r), []).append({
                "t2": int(hit["t2"]),
                "S_pred": np.asarray(S, dtype=np.float64),
                "accuracy": accuracy,
                "rule_id": int(rule_id),
                "mae": mae,
                "passed": bool(hit.get("passed")),
                "needed_eps": needed if np.isfinite(needed) else float("inf"),
                "overlap_t2": hit.get("overlap_t2"),
                "overlap_end": hit.get("overlap_end"),
                "mae_overlap": hit.get("mae_overlap", float("nan")),
            })
    return by_col

def save_complete_rule_predictions(path, dataset, task_tag, header, results):
    """Imputation helper."""
    rules = []
    n_hits = 0
    for rule_id in sorted(results):
        out = results[rule_id]
        rule = out.get("rule")
        lhs = [(int(c), int(k)) for c, k in rule.LHS] if rule is not None else []
        rhs = (int(rule.RHS[0]), int(rule.RHS[1])) if rule is not None else None
        compact_hits = []
        for hit in out.get("hits") or []:
            S = hit.get("S_pred")
            if S is None or hit.get("t2") is None:
                continue
            rhs_c = hit.get("rhs_c")
            if rhs_c is None and rhs is not None:
                rhs_c = rhs[0]
            if rhs_c is None:
                continue
            needed = hit.get("needed_eps", float("inf"))
            try:
                needed = float(needed)
            except (TypeError, ValueError):
                needed = float("inf")
            if not np.isfinite(needed):
                needed = float("inf")
            mae = hit.get("mae", float("nan"))
            try:
                mae = float(mae)
            except (TypeError, ValueError):
                mae = float("nan")
            compact_hits.append({
                "id": int(hit.get("id", 0) or 0),
                "t2": int(hit["t2"]),
                "rhs_c": int(rhs_c),
                "S_pred": np.asarray(S, dtype=np.float64),
                "passed": bool(hit.get("passed")),
                "mae": mae,
                "needed_eps": needed,
                "overlap_t2": None if hit.get("overlap_t2") is None else int(hit["overlap_t2"]),
                "overlap_end": None if hit.get("overlap_end") is None else int(hit["overlap_end"]),
                "mae_overlap": float(hit["mae_overlap"]) if hit.get("mae_overlap") is not None else float("nan"),
            })
        n_hits += len(compact_hits)
        accuracy = out.get("accuracy", float("inf"))
        try:
            accuracy = float(accuracy)
        except (TypeError, ValueError):
            accuracy = float("inf")
        rules.append({
            "rule_id": int(rule_id),
            "accuracy": accuracy,
            "LHS": lhs,
            "RHS": rhs,
            "hits": compact_hits,
        })
    payload = {
        "dataset": str(dataset),
        "task_tag": str(task_tag),
        "header": list(header),
        "n_rules": len(rules),
        "n_hits": int(n_hits),
        "rules": rules,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path, n_hits

def _dedup_curves(preds, rank_key="mae"):
    """Imputation helper."""
    groups = {}
    for pred in preds:
        S = np.asarray(pred["S_pred"], dtype=np.float64)
        key = (int(pred["t2"]), int(S.size), np.round(S, 5).tobytes())
        groups.setdefault(key, []).append(pred)
    unique = []
    for group in groups.values():
        best = min(group, key=lambda item: item.get(rank_key, float("inf")))
        unique.append(best)
    return unique

def _error_is_large(pred, mae_limit, rel_limit=None):
    """Imputation helper."""
    if not pred.get("passed"):
        return True
    needed = pred.get("needed_eps", float("inf"))
    try:
        needed = float(needed)
    except (TypeError, ValueError):
        needed = float("inf")
    if rel_limit is not None:
        return (not np.isfinite(needed)) or needed > float(rel_limit)
    mae = pred.get("mae", float("inf"))
    if not np.isfinite(mae) or mae > mae_limit:
        return True
    return not np.isfinite(needed)

def _combine_column_scheme2(n, preds, conflict_ratio, col_scale, rel_limit=None):
    """Imputation helper."""
    out = np.full(int(n), np.nan, dtype=np.float64)
    width = float(conflict_ratio) * float(col_scale)
    if not np.isfinite(width) or width <= 1e-12:
        width = float(col_scale) if col_scale > 1e-12 else 1.0
    mae_limit = 0.35 * float(col_scale)
    rank_key = "needed_eps" if rel_limit is not None else "mae"
    unique = _dedup_curves(preds, rank_key)
    buckets = [[] for _ in range(int(n))]
    for pred in unique:
        S = np.asarray(pred["S_pred"], dtype=np.float64)
        t2 = int(pred["t2"])
        end = min(int(n), t2 + int(S.size))
        for t in range(max(0, t2), end):
            val = float(S[t - t2])
            if np.isfinite(val):
                buckets[t].append((val, pred))
    for t, items in enumerate(buckets):
        if not items:
            continue
        vals = np.asarray([val for val, _pred in items], dtype=np.float64)
        accs = np.zeros(vals.size, dtype=np.float64)
        picked = _best_cluster_span(vals, accs, width, False)
        survivors = []
        if picked is not None:
            chosen_vals = picked[0]
            lo = float(np.min(chosen_vals)) - 1e-8
            hi = float(np.max(chosen_vals)) + 1e-8
            for val, pred in items:
                if lo <= val <= hi and not _error_is_large(pred, mae_limit, rel_limit):
                    survivors.append(val)
        if survivors:
            out[t] = float(np.median(np.asarray(survivors, dtype=np.float64)))
            continue
        usable = [(val, pred) for val, pred in items if not _error_is_large(pred, mae_limit, rel_limit)]
        if not usable:
            continue
        usable.sort(key=lambda item: item[1].get(rank_key, float("inf")))
        out[t] = float(usable[0][0])
    return out

def combine_complete_predictions(data, results, conflict_ratio=0.5, mode="cluster_accuracy", min_votes=2):
    """Imputation helper."""
    by_col = _predictions_by_column(results)
    data = np.asarray(data, dtype=np.float64)
    n, m = data.shape
    combined = np.full((n, m), np.nan, dtype=np.float64)
    mode = str(mode or "cluster_accuracy")
    if mode != "cluster_accuracy":
        raise ValueError(f"unknown combine mode: {mode}")
    for j in range(m):
        preds = by_col.get(j, [])
        combined[:, j] = _combine_column_scheme2(
            n, preds, conflict_ratio, _robust_scale(data[:, j]), rel_limit=0.35,
        )
    return combined


def _observed_eps(md, hit, missing_col, use_amp_floor):
    """needed-eps of one prediction on still-observed RHS points."""
    S = hit.get("S_pred")
    if S is None or hit.get("t2") is None:
        return None
    S = np.asarray(S, dtype=np.float64)
    t2 = int(hit["t2"])
    n = len(S)
    if n == 0 or t2 < 0 or t2 + n > len(missing_col):
        return None
    actual = np.asarray(missing_col[t2:t2 + n], dtype=np.float64)
    observed = np.isfinite(actual) & np.isfinite(S)
    if int(observed.sum()) < 2:
        return None
    err_vec = _segment_match_error(S, actual, observed, md._alignment_window(n))
    if err_vec is None:
        return None
    err_agg = md._error_aggregate(err_vec)
    vals = actual[observed]
    M_seg = float(np.max(vals) - np.min(vals))
    floor = float(getattr(md, "epsilonM", 0.0) or 0.0) if use_amp_floor else 0.0
    scale = M_seg if M_seg > floor else floor
    if err_agg is None or not np.isfinite(err_agg) or scale <= 1e-12:
        return None
    return float(err_agg / scale)


def _rule_accuracy(md, hits, missing_col, use_amp_floor):
    """Median needed-eps of a rule on observed RHS points."""
    scores = []
    for hit in hits:
        score = _observed_eps(md, hit, missing_col, use_amp_floor)
        if score is not None:
            scores.append(score)
    if not scores:
        return float("inf")
    return float(np.median(np.asarray(scores, dtype=np.float64)))


def score_complete_rules(md, results, use_amp_floor):
    """Attach per-rule accuracy and return the bound series."""
    data = np.asarray(md.db, dtype=np.float64)
    for out in results.values():
        rule = out.get("rule")
        if rule is None:
            continue
        c_r = int(rule.RHS[0])
        out["accuracy"] = _rule_accuracy(md, out["hits"], data[:, c_r], use_amp_floor)
    return data


def _init_complete_worker(md, cfg):
    global _md_complete, _complete_cfg
    _md_complete = md
    _complete_cfg = cfg


def _apply_one_complete(task):
    import rule_apply as ra

    rule_id, rule = task
    cfg = _complete_cfg
    md = _md_complete
    rate = ra._default_epsilon_rate(md, rule, cfg["dataset"], cfg["epsilon_rate"])
    print(f"[complete] rule[{rule_id}] LHS={rule.LHS} RHS={rule.RHS} epsilon_rate={rate:g}", flush=True)
    hits = ra.apply_rule(md, rule, rate, use_amp_floor=cfg["use_amp_floor"])
    ra._label_hits(hits, rule_id)
    n_pass = hits[0].get("n_pass", 0) if hits else 0
    n_groups = hits[0].get("n_groups", len(hits)) if hits else 0
    print(
        f"[complete] rule[{rule_id}] hits={len(hits)} pass={n_pass}/{n_groups}",
        flush=True,
    )
    return {
        "rule_id": rule_id,
        "rule": rule,
        "hits": hits,
        "rate": rate,
        "n_pass": n_pass,
        "n_groups": n_groups,
    }


def _timed_complete(task):
    t0 = time.perf_counter()
    return _apply_one_complete(task), time.perf_counter() - t0


def _release_len_pool(_worker_slot):
    from rule_discovery import _close_len_pool
    _close_len_pool()
    return True


def apply_complete_rules(md, selected, cfg, n_workers):
    """Apply rules on a complete series (used by anomaly detection)."""
    import rule_apply as ra
    from rule_discovery import _attribute_pool, _close_len_pool

    global _md_complete, _complete_cfg
    n_workers = max(1, int(n_workers or 1))
    n_total = len(selected)
    results = {}
    t_run = time.perf_counter()
    if n_workers <= 1 or n_total <= 1:
        _md_complete = md
        _complete_cfg = cfg
        for done, item in enumerate(selected, start=1):
            out = _apply_one_complete(item)
            results[out["rule_id"]] = out
            print(f"[complete] {done}/{n_total} done rule[{out['rule_id']}]", flush=True)
    else:
        pool = _attribute_pool(
            n_workers,
            int(getattr(md, "n_len_workers", 1) or 1),
            initializer=_init_complete_worker,
            initargs=(md, cfg),
        )
        try:
            done = 0
            for out, item_sec in pool.imap_unordered(_timed_complete, selected):
                results[out["rule_id"]] = out
                done += 1
                print(
                    f"[complete] {done}/{n_total} done rule[{out['rule_id']}] "
                    f"{ra._fmt_sec(item_sec)}",
                    flush=True,
                )
            pool.map(_release_len_pool, list(range(n_workers)))
        finally:
            pool.terminate()
            pool.join()
    _close_len_pool()
    return {"by_id": results, "seconds": time.perf_counter() - t_run}


def impute_subd_schemes(dataset, missing_stem, task_tag=9, n_workers=4, max_missing_ratio=0.3):
    """Imputation helper."""
    detect_path = resolve_dataset_csv(missing_stem, DATA_DIR)
    if not os.path.isfile(detect_path):
        raise FileNotFoundError(detect_path)
    out_subdir = f"rule_apply_missing_{missing_stem}"
    md, results, out_dir = run_apply_missing(
        dataset, task_tag, missing_stem,
        max_missing_ratio=max_missing_ratio, missing_penalty=0.0,
        n_workers=n_workers, detect_path=detect_path,
        out_subdir=out_subdir, log_prefix="scheme",
        apply_fn=apply_rule_scheme, visualize=False,
    )
    header, missing, text = load_numeric_csv(detect_path)
    store = os.path.join(out_dir, "rule_predictions.pkl")
    save_complete_rule_predictions(store, dataset, _task_tag_name(task_tag), header, results)
    hole = ~np.isfinite(missing)
    pred = combine_complete_predictions(missing, results, mode="cluster_accuracy")
    filled = np.array(missing, dtype=np.float64, copy=True)
    put = hole & np.isfinite(pred)
    filled[put] = pred[put]
    path = os.path.join(out_dir, "imputed_scheme2.csv")
    _write_imputed(path, header, text, missing, filled)
    n_hole = int(hole.sum())
    print(f"[scheme] {missing_stem} scheme2 filled {int(put.sum())}/{n_hole}  {path}", flush=True)
    return {"scheme2": path, "predictions": store}

def resolve_missing_csv(source_dataset, missing_csv_or_stem):
    """Find an existing missing CSV under data/{dataset}/. Does not inject missing values."""
    raw = str(missing_csv_or_stem).strip()
    stem = os.path.splitext(os.path.basename(raw))[0]
    candidates = []
    if os.path.isabs(raw) and raw.lower().endswith(".csv"):
        candidates.append(raw)
    candidates.append(resolve_dataset_csv(stem, DATA_DIR))
    candidates.append(resolve_dataset_csv(source_dataset + "_missing", DATA_DIR))
    if stem != source_dataset:
        candidates.append(os.path.join(DATA_DIR, source_dataset, os.path.basename(stem) + ".csv"))
    seen = []
    for path in candidates:
        norm = os.path.normpath(path)
        if norm in seen:
            continue
        seen.append(norm)
        if os.path.isfile(norm):
            return norm
    raise FileNotFoundError("missing CSV not found under data/: " + ", ".join(seen))


def run(source_dataset, missing_csv_or_stem, n_workers=4, task_tag="task9", max_missing_ratio=0.3):
    """Mine SubD rules when needed, apply scheme 2, and write an imputed CSV."""
    import rule_apply as ra
    import rule_discovery as rdmod

    tag = _task_tag_name(task_tag)
    rules_pkl = ra._resolve_rules_pkl(source_dataset, tag)
    motif_pkl = ra._resolve_motif_pkl(source_dataset, tag)
    if not (os.path.isfile(rules_pkl) and os.path.isfile(motif_pkl)):
        print(f"[impute] mine {source_dataset} {tag}", flush=True)
        rdmod.run_full_rule_mining_pipeline(
            source_dataset,
            n_workers=n_workers,
            visualize=False,
            save_rules=True,
            task_tag=tag,
        )
    missing_path = resolve_missing_csv(source_dataset, missing_csv_or_stem)
    stem = os.path.splitext(os.path.basename(missing_path))[0]
    out = impute_subd_schemes(
        source_dataset,
        stem,
        task_tag=tag,
        n_workers=n_workers,
        max_missing_ratio=max_missing_ratio,
    )
    print(f"[impute] wrote {out['scheme2']}", flush=True)
    return out


if __name__ == "__main__":
    run("glucose_T1", "glucose_T1_missing", n_workers=4)
