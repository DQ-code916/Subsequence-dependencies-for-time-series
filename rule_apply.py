# -*- coding: utf-8 -*-
""""""
import os
import time
from multiprocessing import Pool

import numpy as np

from utils import (
    calc_error_local_alignment,
    linear_predict,
    load_instance,
    load_subd_dataframe,
    multi_linear_predict,
    overlap_error_penalty,
    resolve_dataset_csv,
    select_predict_nb,
)

current_dir = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(current_dir, "results")
DATA_DIR = os.path.join(current_dir, "data")

def _predict_rhs_curve(md, c_r, k_r, t_2, delta_2, lambda_2):
    """Rebuild the RHS shape from the motif template and place it on the series."""
    n = md.n
    if t_2 < 0 or delta_2 <= 0 or t_2 >= n:
        return None, None
    param, kind = md.G[c_r][k_r].f
    predict_fn = select_predict_nb(kind)
    if delta_2 > 1:
        x_norm = np.arange(delta_2, dtype=np.float64) / (delta_2 - 1)
    else:
        x_norm = np.zeros(1, dtype=np.float64)
    db_init = getattr(md, "db_trend", None)
    if db_init is None:
        db_init = md.db
    db_rhs = np.asarray(db_init[:, c_r], dtype=np.float64)
    if kind != "piecewise":
        shape = predict_fn(x_norm, np.asarray(param, dtype=np.float64))
    else:
        shape = predict_fn(
            x_norm,
            breaks=np.asarray(param["breaks"], dtype=np.float64),
            slopes=np.asarray(param["slopes"], dtype=np.float64),
            intercepts=np.asarray(param["intercepts"], dtype=np.float64),
        )
    S_pred = np.asarray(shape, dtype=np.float64) * float(lambda_2) + db_rhs[t_2]
    end = min(t_2 + len(S_pred), n)
    if end <= t_2:
        return None, None
    x_pred = np.arange(t_2, end)
    return x_pred, S_pred[: end - t_2]



def bind_detect_data(md, dataset_name):
    """"""
    columns, db, path = load_subd_dataframe(dataset_name, DATA_DIR)
    if db.ndim == 1:
        db = db.reshape(-1, 1)
    mined_m = int(getattr(md, "m", 0) or (md.db.shape[1] if getattr(md, "db", None) is not None else 0))
    if mined_m and db.shape[1] != mined_m:
        raise ValueError(f"detect dataset has {db.shape[1]} cols, mined motif has {mined_m}")
    md.dataname = dataset_name
    md.data_path = path
    md.columns = columns
    md.db = db
    md.n, md.m = db.shape
    md.id_col = {i: md.columns[i] for i in range(len(md.columns))}
    md.col_id = {md.columns[i]: i for i in range(len(md.columns))}
    md.db_trend = None
    md.noise = None
    return md

def list_rules(valid_rules_dict):
    """"""
    rows = []
    for rhs in sorted(valid_rules_dict.keys(), key=lambda x: (x[0], x[1])):
        for i, rule in enumerate(valid_rules_dict[rhs]):
            rows.append((rhs, i, rule))
    return rows

def print_rule_catalog(valid_rules_dict):
    rows = list_rules(valid_rules_dict)
    print(f"[apply] {len(rows)} rules", flush=True)
    for i, (rhs, j, rule) in enumerate(rows):
        print(
            f"  [{i}] RHS={rhs} rhs_idx={j} LHS={rule.LHS} "
            f"supp={getattr(rule, 'supp', None)} avg_err={getattr(rule, 'avg_err', None)}",
            flush=True,
        )
    return rows

def pick_rule(valid_rules_dict, rule_rhs=None, rule_index=0):
    selected = select_rules(valid_rules_dict, rule_rhs=rule_rhs, rule_index=rule_index)
    return selected[0][1]

def select_rules(valid_rules_dict, rule_rhs=None, rule_index=None):
    """"""
    rows = list_rules(valid_rules_dict)
    if not rows:
        raise ValueError("no rules in pickle")
    if rule_rhs is not None:
        rows = [(i, rhs, j, r) for i, (rhs, j, r) in enumerate(rows) if rhs == tuple(rule_rhs)]
        if not rows:
            raise ValueError(f"no rules for RHS={rule_rhs}")
        if rule_index is None:
            return [(i, r) for i, _rhs, _j, r in rows]
        if rule_index < 0 or rule_index >= len(rows):
            raise IndexError(f"rule_index={rule_index} out of range for RHS={rule_rhs} (n={len(rows)})")
        i, _rhs, _j, r = rows[rule_index]
        return [(i, r)]
    if rule_index is None:
        return [(i, r) for i, (_rhs, _j, r) in enumerate(rows)]
    if rule_index < 0 or rule_index >= len(rows):
        raise IndexError(f"rule_index={rule_index} out of range (n={len(rows)})")
    return [(rule_index, rows[rule_index][2])]

def _template_shape(md, sss, delta):
    para, kind = sss.f
    if hasattr(md, "_predict_template_shape"):
        return np.asarray(md._predict_template_shape(para, kind, delta), dtype=np.float64)
    predict_fn = select_predict_nb(kind)
    x_norm = np.linspace(0.0, 1.0, int(delta), dtype=np.float64)
    if kind == "piecewise":
        return np.asarray(
            predict_fn(
                x_norm,
                breaks=np.asarray(para["breaks"], dtype=np.float64),
                slopes=np.asarray(para["slopes"], dtype=np.float64),
                intercepts=np.asarray(para["intercepts"], dtype=np.float64),
            ),
            dtype=np.float64,
        )
    return np.asarray(predict_fn(x_norm, np.asarray(para, dtype=np.float64)), dtype=np.float64)

def _group_epsilon_rate(sss, fallback):
    group_eps = getattr(sss, "epsilon_rate", None)
    return float(group_eps) if group_eps is not None else float(fallback)

def _scan_lhs_chunk(args):
    """"""
    (
        t_lo, t_hi, data, delta_list, f_cache, window_cache,
        min_delta, gamma_ref, rate, use_amp_floor, epsM, error_type,
    ) = args
    hits = []
    n = len(data)
    for t1 in range(int(t_lo), int(t_hi)):
        base = data[t1]
        for delta in delta_list:
            if t1 + delta > n:
                continue
            S = data[t1:t1 + delta] - base
            if len(S) < min_delta:
                continue
            lam = float(S.max() - S.min())
            if lam < 0:
                continue
            pred_shape = f_cache[delta]
            if lam <= 1e-12:
                both_zero = (float(np.max(np.abs(S))) <= 1e-12) and (
                    float(np.max(np.abs(pred_shape))) <= 1e-12
                )
                if not both_zero:
                    continue
            else:
                error = calc_error_local_alignment(S, pred_shape * lam, window_cache[delta])
                if error is None:
                    continue
                err_agg = float(np.mean(error)) if error_type == "mae" else float(np.max(error))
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
            hits.append((int(t1), int(delta), float(lam)))
            break
    return hits

def scan_lhs_hits(md, c_id, class_id, epsilon_rate, use_amp_floor=None, n_len_workers=1, len_backend="process"):
    """"""
    if c_id not in md.G or class_id >= len(md.G[c_id]):
        raise KeyError(f"missing motif group c={c_id} class={class_id}")
    if use_amp_floor is None:
        use_amp_floor = bool(getattr(md, "motif_amp_floor", False))
    sss = md.G[c_id][class_id]
    data = np.asarray(md.db[:, c_id], dtype=np.float64)
    n = len(data)
    delta_range = sss.delta_range
    gamma_ref = sss.gamma
    rate = _group_epsilon_rate(sss, epsilon_rate)
    delta_list = list(range(int(delta_range[1]), int(delta_range[0]) - 1, -int(getattr(md, "double_step", 1) or 1)))
    f_cache = {d: _template_shape(md, sss, d) for d in delta_list}
    window_cache = {d: md._alignment_window(d) for d in delta_list}
    forbidden = set()
    hits = []
    min_delta = int(delta_range[0])
    epsM = float(getattr(md, "epsilonM", 0.0) or 0.0)
    n_len = max(1, int(n_len_workers or 1))
    if n_len > 1:
        from rule_discovery import _map_len_chunks, _split_t1_ranges

        ranges = _split_t1_ranges(n, n_len)
        chunk_args = [
            (
                lo, hi, data, delta_list, f_cache, window_cache,
                min_delta, gamma_ref, float(rate), bool(use_amp_floor), epsM,
                getattr(md, "error_type", "max"),
            )
            for lo, hi in ranges
        ]
        parts = _map_len_chunks(_scan_lhs_chunk, chunk_args, n_len, len_backend)
        found = [h for part in parts for h in part]
        found.sort(key=lambda item: item[0])
        minimum_interval = int(getattr(md, "minimum_interval", 1) or 1)
        for t1, delta, lam in found:
            if t1 in forbidden:
                continue
            hits.append({
                "t1": int(t1),
                "delta": int(delta),
                "lam": float(lam),
                "c_id": int(c_id),
                "class_id": int(class_id),
            })
            forbid_end = t1 + int(delta * minimum_interval) + 1
            forbidden.update(range(t1, min(n, forbid_end)))
        return hits
    for t1 in range(n):
        if t1 in forbidden:
            continue
        base = data[t1]
        for delta in delta_list:
            if t1 + delta > n:
                continue
            S = data[t1:t1 + delta] - base
            if len(S) < min_delta:
                continue
            lam = float(S.max() - S.min())
            if lam < 0:
                continue
            pred_shape = f_cache[delta]
            if lam <= 1e-12:
                both_zero = (float(np.max(np.abs(S))) <= 1e-12) and (
                    float(np.max(np.abs(pred_shape))) <= 1e-12
                )
                if not both_zero:
                    continue
            else:
                error = calc_error_local_alignment(S, pred_shape * lam, window_cache[delta])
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
            })
            forbid_end = t1 + int(delta * getattr(md, "minimum_interval", 1)) + 1
            forbidden.update(range(t1, min(n, forbid_end)))
            break
    return hits

def _combine_lhs_hits(rule, per_lhs):
    """"""
    if len(per_lhs) == 1:
        return [[h] for h in per_lhs[0]]
    t1_col_fit = (rule.params or {}).get("t1_col_fit") or {}
    combos = []
    for h0 in per_lhs[0]:
        group = [h0]
        ok = True
        for j in range(1, len(per_lhs)):
            if j not in t1_col_fit:
                ok = False
                break
            para_j = t1_col_fit[j][0]
            tj = float(linear_predict(h0["t1"], para_j))
            cand = per_lhs[j]
            best = None
            best_ov = 0.0
            for h in cand:
                ov = min(tj + h["delta"], h["t1"] + h["delta"]) - max(tj, h["t1"])
                if ov > best_ov:
                    best_ov = ov
                    best = h
            if best is None or best_ov <= 0:
                ok = False
                break
            group.append(best)
        if ok:
            combos.append(group)
    return combos

def _needed_eps_overlap_penalized(md, t_2, delta_2, S_pred, db_rhs, rhs_hits, use_amp_floor):
    """"""
    if S_pred is None or not rhs_hits:
        return float("inf"), None, None, None
    rhs_t1 = np.array([h["t1"] for h in rhs_hits], dtype=np.float64)
    rhs_delta = np.array([h["delta"] for h in rhs_hits], dtype=np.float64)
    o_len = np.minimum(t_2 + delta_2, rhs_t1 + rhs_delta) - np.maximum(t_2, rhs_t1)
    best_k = int(np.argmax(o_len))
    best_overlap = float(o_len[best_k])
    inst_delta = float(rhs_delta[best_k])
    tau = float(getattr(md, "overlap_tau", 0.5) or 0.0)
    denom = min(float(delta_2), inst_delta) if inst_delta > 0 else 0.0
    if best_overlap <= 0 or denom <= 0 or best_overlap / denom < tau:
        return float("inf"), None, None, best_overlap
    o_start = int(max(t_2, rhs_t1[best_k]))
    o_end = int(min(t_2 + delta_2, rhs_t1[best_k] + rhs_delta[best_k]))
    if o_end <= o_start:
        return float("inf"), None, None, best_overlap
    pred_off = o_start - int(t_2)
    S_pred_o = S_pred[pred_off: pred_off + (o_end - o_start)]
    S_actual_o = db_rhs[o_start:o_end]
    min_len = min(len(S_pred_o), len(S_actual_o))
    if min_len <= 0:
        return float("inf"), None, None, best_overlap
    window = md._alignment_window(min_len)
    err_vec = calc_error_local_alignment(
        S_pred_o[:min_len],
        S_actual_o[:min_len],
        window=window,
        gamma_penalty=getattr(md, "gamma_penalty", 0),
    )
    if err_vec is None:
        return float("inf"), None, None, best_overlap
    err_agg = md._error_aggregate(err_vec)
    ov = best_overlap / denom
    alpha = float(getattr(md, "overlap_pen_alpha", 0.5) or 0.0)
    err_agg = float(err_agg) * overlap_error_penalty(ov, alpha)
    M_seg = float(np.max(S_actual_o[:min_len]) - np.min(S_actual_o[:min_len]))
    floor = float(getattr(md, "epsilonM", 0.0) or 0.0) if use_amp_floor else 0.0
    scale = M_seg if M_seg > floor else floor
    if err_agg is not None and np.isfinite(err_agg) and scale > 1e-12:
        needed_eps = float(err_agg / scale)
    else:
        needed_eps = float("inf")
    return needed_eps, float(err_agg), M_seg, best_overlap

def rhs_overlap_span(t2, delta2, rhs_hits, overlap_tau=0.5):
    """"""
    t2 = int(t2)
    delta2 = int(delta2)
    if delta2 <= 0 or not rhs_hits:
        return None
    best_len = -1
    best = None
    for hit in rhs_hits:
        t1 = int(hit["t1"])
        inst_delta = int(hit["delta"])
        o_len = min(t2 + delta2, t1 + inst_delta) - max(t2, t1)
        if o_len > best_len:
            best_len = int(o_len)
            best = (t1, inst_delta)
    if best is None:
        return None
    t1, inst_delta = best
    denom = min(float(delta2), float(inst_delta)) if inst_delta > 0 else 0.0
    if best_len <= 0 or denom <= 0.0 or best_len / denom < float(overlap_tau):
        return None
    o_start = max(t2, t1)
    o_end = min(t2 + delta2, t1 + inst_delta)
    if o_end <= o_start:
        return None
    return int(o_start), int(o_end)

def _predict_rhs_from_lhs(md, rule, lhs_hits, use_amp_floor=None, rhs_hits=None):
    """"""
    if use_amp_floor is None:
        use_amp_floor = bool(getattr(md, "use_amp_floor", False))
    params = getattr(rule, "params", None) or {}
    if "t1" not in params or "delta" not in params or "lambda" not in params:
        return None
    n_lhs = len(rule.LHS)
    if n_lhs != len(lhs_hits):
        return None
    X_one = np.empty(3 * n_lhs, dtype=np.float64)
    if n_lhs == 1:
        h = lhs_hits[0]
        X_one[0] = h["t1"]
        X_one[1] = h["delta"]
        X_one[2] = h["lam"]
    else:
        for j, h in enumerate(lhs_hits):
            X_one[j] = h["t1"]
            X_one[n_lhs + j] = h["delta"]
            X_one[2 * n_lhs + j] = h["lam"]
    coef_t1, _ = params["t1"]
    coef_delta, _ = params["delta"]
    coef_lambda, _ = params["lambda"]
    t_2 = int(round(multi_linear_predict(X_one, coef_t1)))
    delta_2 = int(round(multi_linear_predict(X_one, coef_delta)))
    lambda_2 = float(multi_linear_predict(X_one, coef_lambda))
    n = md.n
    if t_2 < 0 or delta_2 <= 0 or t_2 + delta_2 > n:
        return None
    c_r, k_r = rule.RHS
    x_pred, S_pred = _predict_rhs_curve(md, c_r, k_r, t_2, delta_2, lambda_2)
    if x_pred is None or S_pred is None:
        return None
    S_actual = np.asarray(md.db[t_2:t_2 + delta_2, c_r], dtype=np.float64)
    min_len = min(len(S_pred), len(S_actual))
    if min_len <= 0:
        return None
    mae = float(np.mean(np.abs(S_pred[:min_len] - S_actual[:min_len])))
    use_overlap_pen = (
        bool(getattr(md, "use_overlap_error", False))
        and getattr(md, "overlap_pen_alpha", None) is not None
    )
    if use_overlap_pen:
        needed_eps, err_agg, M_seg, overlap = _needed_eps_overlap_penalized(
            md, t_2, delta_2, S_pred, np.asarray(md.db[:, c_r], dtype=np.float64),
            rhs_hits or [], use_amp_floor,
        )
    else:
        window = md._alignment_window(min_len)
        err_vec = calc_error_local_alignment(
            S_pred[:min_len],
            S_actual[:min_len],
            window=window,
            gamma_penalty=getattr(md, "gamma_penalty", 0),
        )
        if err_vec is None:
            err_agg = float("inf")
        else:
            err_agg = md._error_aggregate(err_vec)
        M_seg = float(np.max(S_actual[:min_len]) - np.min(S_actual[:min_len]))
        floor = float(getattr(md, "epsilonM", 0.0) or 0.0) if use_amp_floor else 0.0
        scale = M_seg if M_seg > floor else floor
        if err_agg is not None and np.isfinite(err_agg) and scale > 1e-12:
            needed_eps = float(err_agg / scale)
        else:
            needed_eps = float("inf")
        overlap = None
    return {
        "t2": t_2,
        "delta2": delta_2,
        "lambda2": lambda_2,
        "x_pred": x_pred,
        "S_pred": S_pred,
        "needed_eps": needed_eps,
        "mae": mae,
        "err_agg": float(err_agg) if err_agg is not None and np.isfinite(err_agg) else None,
        "M_seg": M_seg,
        "overlap": overlap,
    }

def apply_rule(md, rule, epsilon_rate, use_amp_floor=None, n_len_workers=None, len_backend=None):
    """"""
    if use_amp_floor is None:
        use_amp_floor = bool(getattr(md, "use_amp_floor", False))
    if n_len_workers is None:
        n_len_workers = int(getattr(md, "n_len_workers", 1) or 1)
    if len_backend is None:
        len_backend = getattr(md, "len_backend", "process")
    lhs_keys = list(rule.LHS)
    rhs_c, rhs_k = rule.RHS
    per_lhs = [
        scan_lhs_hits(
            md, c, k, epsilon_rate, use_amp_floor=getattr(md, "motif_amp_floor", False),
            n_len_workers=n_len_workers, len_backend=len_backend,
        )
        for c, k in lhs_keys
    ]
    for (c, k), hits_k in zip(lhs_keys, per_lhs):
        print(f"[apply] LHS ({c},{k}) hits={len(hits_k)}", flush=True)
    rhs_hits = []
    if bool(getattr(md, "use_overlap_error", False)) and getattr(md, "overlap_pen_alpha", None) is not None:
        rhs_hits = scan_lhs_hits(
            md, rhs_c, rhs_k, epsilon_rate, use_amp_floor=getattr(md, "motif_amp_floor", False),
            n_len_workers=n_len_workers, len_backend=len_backend,
        )
        print(f"[apply] RHS ({rhs_c},{rhs_k}) hits={len(rhs_hits)}", flush=True)
    try:
        gate = _group_epsilon_rate(md.G[rhs_c][rhs_k], epsilon_rate)
    except (KeyError, IndexError, TypeError):
        gate = float(epsilon_rate)
    hits = []
    hid = 0
    n_pass = 0
    keep_failed_pred = getattr(md, "overlap_pen_alpha", None) is not None
    combos = _combine_lhs_hits(rule, per_lhs)
    for group in combos:
        pred = _predict_rhs_from_lhs(
            md, rule, group, use_amp_floor=use_amp_floor, rhs_hits=rhs_hits,
        )
        lhs_spans = [(h["c_id"], h["t1"], h["t1"] + h["delta"]) for h in group]
        if pred is None:
            if not keep_failed_pred:
                continue
            hid += 1
            rec = {
                "id": hid,
                "lhs_spans": lhs_spans,
                "lhs_hits": group,
                "rhs_c": int(rhs_c),
                "rhs_k": int(rhs_k),
                "rhs_span": None,
                "needed_eps": float("inf"),
                "mae": float("inf"),
                "passed": False,
            }
        else:
            hid += 1
            needed_eps = pred.get("needed_eps")
            passed = needed_eps is not None and np.isfinite(needed_eps) and float(needed_eps) <= gate
            rec = {
                "id": hid,
                "lhs_spans": lhs_spans,
                "lhs_hits": group,
                "rhs_c": int(rhs_c),
                "rhs_k": int(rhs_k),
                "rhs_span": (int(rhs_c), pred["t2"], pred["t2"] + pred["delta2"]),
                "passed": bool(passed),
                **pred,
            }
        if rec["passed"]:
            n_pass += 1
        hits.append(rec)
    n_groups = len(hits)
    support = (n_pass / n_groups) if n_groups else 0.0
    for rec in hits:
        rec["support"] = support
        rec["n_pass"] = n_pass
        rec["n_groups"] = n_groups
        rec["gate_eps"] = gate
    return hits

def _write_hits_txt(path, hits, rule, detect_dataset, epsilon_rate):
    n_groups = hits[0].get("n_groups", len(hits)) if hits else 0
    n_pass = hits[0].get("n_pass", 0) if hits else 0
    support = hits[0].get("support", 0.0) if hits else 0.0
    lines = [
        f"detect={detect_dataset}",
        f"LHS={getattr(rule, 'LHS', None)} RHS={getattr(rule, 'RHS', None)}",
        f"epsilon_rate={epsilon_rate} n_hits={len(hits)} n_pass={n_pass} "
        f"n_groups={n_groups} support={support:.6g}",
        "",
    ]
    for h in hits:
        passed = "pass" if h.get("passed") else "fail"
        lines.append(
            f"#{h['id']} {passed} lhs={h['lhs_spans']} rhs={h.get('rhs_span')} "
            f"needed_eps={h.get('needed_eps')} mae={h.get('mae')} "
            f"err={h.get('err_agg')} M_seg={h.get('M_seg')}"
        )
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path

def _result_task_dir(dataset_name, task_tag=None):
    return os.path.join(RESULTS_DIR, str(dataset_name))

def _resolve_motif_pkl(source_dataset, task_tag=None, motif_pkl=None):
    if motif_pkl:
        return motif_pkl
    path = os.path.join(_result_task_dir(source_dataset, task_tag), "motif_discovery.pkl")
    return path

def _resolve_rules_pkl(source_dataset, task_tag=None, rules_pkl=None):
    if rules_pkl:
        return rules_pkl
    path = os.path.join(_result_task_dir(source_dataset, task_tag), "valid_rules.pkl")
    return path

def _default_epsilon_rate(md, rule, detect_dataset, epsilon_rate):
    if epsilon_rate is not None:
        return float(epsilon_rate)
    try:
        rhs_sss = md.G[rule.RHS[0]][rule.RHS[1]]
        group_eps = getattr(rhs_sss, "epsilon_rate", None)
        if group_eps is not None:
            return float(group_eps)
    except (KeyError, IndexError, TypeError):
        pass
    from rule_discovery import _dataset_motif_config
    return float(_dataset_motif_config(detect_dataset)["epsilon_rate"])

def _fmt_sec(sec):
    sec = float(sec)
    if sec < 60:
        return f"{sec:.1f}s"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{int(m)}m{s:04.1f}s"
    h, m = divmod(int(m), 60)
    return f"{h}h{m:02d}m"

def _label_hits(hits, rule_id):
    for h in hits:
        eps_s = "inf" if h.get("needed_eps") is None or not np.isfinite(h["needed_eps"]) else f"{float(h['needed_eps']):.3g}"
        mae = h.get("mae")
        mae_s = "inf" if mae is None or not np.isfinite(mae) else f"{float(mae):.3g}"
        tag = "pass" if h.get("passed") else "fail"
        h["rule_id"] = rule_id
        h["label"] = f"R{rule_id}#{h['id']} {tag} eps*={eps_s} MAE={mae_s}"
    return hits

def _apply_one_rule_core(md, rule, rule_id, detect_dataset, out_dir, given_eps, use_amp_floor, visualize):
    """"""
    rate = _default_epsilon_rate(md, rule, detect_dataset, given_eps)
    print(f"[apply] rule[{rule_id}] LHS={rule.LHS} RHS={rule.RHS} epsilon_rate={rate:g}", flush=True)
    hits = apply_rule(md, rule, rate, use_amp_floor=use_amp_floor)
    n_pass = hits[0].get("n_pass", 0) if hits else 0
    n_groups = hits[0].get("n_groups", len(hits)) if hits else 0
    support = hits[0].get("support", 0.0) if hits else 0.0
    _label_hits(hits, rule_id)
    txt_path = os.path.join(
        out_dir,
        f"hits_r{rule_id}_lhs{'_'.join(f'{c}-{k}' for c, k in rule.LHS)}_rhs({rule.RHS[0]}-{rule.RHS[1]}).txt",
    )
    _write_hits_txt(txt_path, hits, rule, detect_dataset, rate)
    print(
        f"[apply] rule[{rule_id}] hits={len(hits)} pass={n_pass}/{n_groups} "
        f"support={support:.3g}  {txt_path}",
        flush=True,
    )
    fig_path = None
    if visualize:
        print("[apply] plotting is disabled", flush=True)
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

_md_apply = None
_apply_worker_cfg = None

def _init_apply_worker(md, cfg):
    global _md_apply, _apply_worker_cfg
    _md_apply = md
    _apply_worker_cfg = cfg

def _process_one_apply_rule(task):
    rule_id, rule = task
    cfg = _apply_worker_cfg
    return _apply_one_rule_core(
        _md_apply, rule, rule_id,
        cfg["detect_dataset"], cfg["out_dir"], cfg["given_eps"],
        cfg["use_amp_floor"], cfg["visualize"],
    )

def _timed_apply_rule(task):
    t0 = time.perf_counter()
    out = _process_one_apply_rule(task)
    return out, time.perf_counter() - t0

def run_rule_apply(
    motif_pkl,
    rules_pkl,
    detect_dataset,
    rule_rhs=None,
    rule_index=None,
    epsilon_rate=None,
    use_amp_floor=None,
    visualize=False,
    list_only=False,
    source_dataset=None,
    task_tag=None,
    n_workers=4,
    n_len_workers=1,
    len_backend="process",
):
    if not os.path.isfile(rules_pkl):
        raise FileNotFoundError(f"rules pickle not found: {rules_pkl}")
    rules = load_instance(rules_pkl)
    rows = print_rule_catalog(rules)
    if list_only:
        return None, [], [], None, []
    if not os.path.isfile(motif_pkl):
        raise FileNotFoundError(
            f"motif pickle not found: {motif_pkl}\n"
            "Run mining first so motif_discovery.pkl exists."
        )
    md = load_instance(motif_pkl)
    selected = select_rules(rules, rule_rhs=rule_rhs, rule_index=rule_index)
    print(f"[apply] selected {len(selected)}/{len(rows)} rules", flush=True)
    bind_detect_data(md, detect_dataset)
    if source_dataset:
        out_dir = os.path.join(_result_task_dir(source_dataset, task_tag), "rule_apply")
    else:
        out_dir = os.path.join(os.path.dirname(rules_pkl) or RESULTS_DIR, "rule_apply")
    os.makedirs(out_dir, exist_ok=True)
    md.n_len_workers = max(1, int(n_len_workers or 1))
    md.len_backend = len_backend

    n_total = len(selected)
    n_workers = max(1, int(n_workers or 1))
    if n_total > 0:
        n_workers = min(n_workers, n_total)
    print(
        f"[apply] start  {n_total} rules  workers={n_workers}  len_workers={md.n_len_workers}",
        flush=True,
    )
    t_run = time.perf_counter()
    worker_cfg = {
        "detect_dataset": detect_dataset,
        "out_dir": out_dir,
        "given_eps": epsilon_rate,
        "use_amp_floor": use_amp_floor,
        "visualize": visualize,
    }
    results_by_id = {}
    if n_workers <= 1 or n_total <= 1:
        for done, (i, rule) in enumerate(selected, start=1):
            t0 = time.perf_counter()
            out = _apply_one_rule_core(
                md, rule, i, detect_dataset, out_dir, epsilon_rate, use_amp_floor, visualize,
            )
            results_by_id[i] = out
            print(
                f"[apply] {done}/{n_total}  done rule[{i}]  took {_fmt_sec(time.perf_counter() - t0)}",
                flush=True,
            )
    else:
        from rule_discovery import _attribute_pool
        with _attribute_pool(
            n_workers, md.n_len_workers, initializer=_init_apply_worker, initargs=(md, worker_cfg),
        ) as pool:
            done = 0
            for out, item_sec in pool.imap_unordered(_timed_apply_rule, selected):
                results_by_id[out["rule_id"]] = out
                done += 1
                print(
                    f"[apply] {done}/{n_total}  done rule[{out['rule_id']}]  took {_fmt_sec(item_sec)}",
                    flush=True,
                )

    all_hits = []
    fig_paths = []
    last_rule = None
    for i, rule in selected:
        out = results_by_id[i]
        last_rule = out["rule"]
        all_hits.extend(out["hits"])
        if out.get("fig_path"):
            fig_paths.append(out["fig_path"])
    fig_all = None
    if visualize and len(selected) > 1:
        print("[apply] plotting is disabled", flush=True)
    print(f"[apply] all done  {n_total} rules  {_fmt_sec(time.perf_counter() - t_run)}", flush=True)
    from rule_discovery import _close_len_pool
    _close_len_pool()
    return md, last_rule, all_hits, out_dir, fig_paths

def _normalize_apply_job(job):
    """"""
    if isinstance(job, dict):
        source = job.get("source") or job.get("dataset")
        detect = job.get("detect") or source
        task = job.get("task") or job.get("task_tag")
    elif isinstance(job, (tuple, list)):
        if len(job) == 2:
            source, task = job
            detect = source
        elif len(job) == 3:
            source, detect, task = job
        else:
            raise ValueError(f"job must be (dataset, task) or (source, detect, task), got {job!r}")
    else:
        raise ValueError(f"unsupported job: {job!r}")
    if source is None or task is None:
        raise ValueError(f"job missing dataset/task: {job!r}")
    task_tag = str(task)
    if not task_tag.startswith("task"):
        task_tag = f"task{task_tag}"
    return str(source), str(detect), task_tag

def run_rule_apply_jobs(
    jobs,
    rule_rhs=None,
    rule_index=None,
    epsilon_rate=None,
    use_amp_floor=None,
    visualize=False,
    list_only=False,
    n_workers=4,
):
    """"""
    results = []
    jobs = list(jobs)
    for i, job in enumerate(jobs, start=1):
        source_dataset, detect_dataset, task_tag = _normalize_apply_job(job)
        print(f"[batch] apply {i}/{len(jobs)}  {source_dataset} -> {detect_dataset}  {task_tag}", flush=True)
        motif_pkl = _resolve_motif_pkl(source_dataset, task_tag)
        rules_pkl = _resolve_rules_pkl(source_dataset, task_tag)
        results.append(run_rule_apply(
            motif_pkl=motif_pkl,
            rules_pkl=rules_pkl,
            detect_dataset=detect_dataset,
            rule_rhs=rule_rhs,
            rule_index=rule_index,
            epsilon_rate=epsilon_rate,
            use_amp_floor=use_amp_floor,
            visualize=visualize,
            list_only=list_only,
            source_dataset=source_dataset,
            task_tag=task_tag,
            n_workers=n_workers,
        ))
    return results

if __name__ == "__main__":
    jobs = [
        # ("glucose_T1", 9),
        ("exchange_rate", 9),
        ("SMAP", 9),
    ]
    # jobs=[("glucose_T1", 9)]
    
    n_workers = 4
    rule_rhs = None
    rule_index = None
    epsilon_rate = None
    use_amp_floor = None
    visualize = True
    list_only = False

    run_rule_apply_jobs(
        jobs,
        rule_rhs=rule_rhs,
        rule_index=rule_index,
        epsilon_rate=epsilon_rate,
        use_amp_floor=use_amp_floor,
        visualize=visualize,
        list_only=list_only,
        n_workers=n_workers,
    )
