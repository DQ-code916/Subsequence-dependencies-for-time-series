# -*- coding: utf-8 -*-
""""""

'''
D:/vscode/envs/SubD-env/Scripts/Activate.ps1
'''

import os
import sys
import time
import random
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import Pool

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ["NUMBA_DISABLE_CACHE"] = "1"

import numpy as np
import pandas as pd

MOTIFLET_ROW_PARALLEL_MIN_N = 30000

ANCHOR_PARALLEL_MIN_COMBOS = 32

def _resolve_parallel_axes(
    n_cols=None, n_rows=None, n_workers=None, n_len_workers=None,
    default_cols=1, default_rows=1,
):
    """"""
    cols = n_cols if n_cols is not None else n_workers
    rows = n_rows if n_rows is not None else n_len_workers
    if cols is None:
        cols = default_cols
    if rows is None:
        rows = default_rows
    return max(1, int(cols)), max(1, int(rows))

def _pin_worker_threads(n=1):
    """"""
    n = max(1, int(n or 1))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(n)
    try:
        from numba import set_num_threads
        set_num_threads(n)
    except Exception:
        pass

def _activate_motiflet_threads(n_jobs):
    """"""
    n_jobs = max(1, int(n_jobs or 1))
    prev = 1
    try:
        from numba import get_num_threads, set_num_threads
        prev = int(get_num_threads())
        if n_jobs > prev:
            set_num_threads(n_jobs)
        actual = int(get_num_threads())
        if n_jobs > 1 and actual < n_jobs:
            print(
                ""
                "",
                flush=True,
            )
        else:
            print(
                f"[motif] numba_threads={actual} (requested={n_jobs}, pool_not_lowered)",
                flush=True,
            )
    except Exception as exc:
        print(f"[warn] activate motiflet threads failed: {exc!r}", flush=True)
    return prev

def _restore_motiflet_threads(prev):
    try:
        from numba import set_num_threads
        set_num_threads(max(1, int(prev or 1)))
    except Exception:
        pass

def _ensure_row_thread_budget(n_rows):
    """"""
    n_rows = max(1, int(n_rows or 1))
    if n_rows <= 1:
        return
    try:
        from numba import set_num_threads, get_num_threads
        set_num_threads(n_rows)
        actual = int(get_num_threads())
        if actual < n_rows:
            print(
                f"[warn] n_rows={n_rows} but numba_threads={actual}; "
                f"raise NUMBA_NUM_THREADS before process start",
                flush=True,
            )
    except Exception:
        pass

from utils import (
    Calc_max_turns,
    alignment_window,
    calc_error_local_alignment,
    filter_motif_sets,
    get_min_regression_samples,
    group_shape_median,
    lam_of,
    linear_predict,
    multi_linear_predict,
    normalize_shift_scale,
    overlap_error_penalty,
    piecewise_regression2,
    piecewise_regression_group,
    load_subd_dataframe,
    resolve_dataset_csv,
    save_instance,
    select_predict_nb,
    t1_col_fit_ab_from_X_nb,
)

current_dir = os.path.dirname(os.path.abspath(__file__))
motiflets_main_path = os.path.join(current_dir, "motiflets-main")
if motiflets_main_path not in sys.path:
    sys.path.insert(0, motiflets_main_path)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from motif_mining_function import mine_motifs

RESULTS_DIR = os.path.join(current_dir, "results")

def _fmt_dur(seconds):
    seconds = max(0.0, float(seconds))
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m{sec:05.2f}s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}h{minutes:02d}m{sec:05.2f}s"

def _progress_bar(done, total, width=24):
    total = max(1, int(total))
    done_i = max(0, min(int(done), total))
    frac = done_i / total
    filled = int(round(width * frac))
    return f"|{'#' * filled}{'-' * (width - filled)}| {done_i}/{total} ({100.0 * frac:5.1f}%)"

def _log_unit_progress(stage, done, total, item, item_sec):
    print(
        f"[{stage}] {_progress_bar(done, total)}  done {item}  took {_fmt_dur(item_sec)}",
        flush=True,
    )

def _log_stage_done(stage, stage_sec, total_sec):
    print(
        f"[{stage}] stage done  this stage {_fmt_dur(stage_sec)}  elapsed {_fmt_dur(total_sec)}",
        flush=True,
    )

def _log_run_done(total_sec, stage_secs):
    parts = "  ".join(f"{name} {_fmt_dur(sec)}" for name, sec in stage_secs.items())
    print(f"[all done] total {_fmt_dur(total_sec)}  |  {parts}", flush=True)

def _attr_progress_label(md, c_id):
    name = None
    if hasattr(md, "id_col") and md.id_col is not None:
        name = md.id_col.get(c_id)
    if name:
        return f"attr {name}(c{c_id})"
    return f"attr c{c_id}"

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
class SubSq:
    def __init__(self, t1, delta, lambda_range, class_id, c_id):
        self.lambda_range = lambda_range
        self.delta = delta
        self.t1 = t1
        self.class_id = class_id
        self.c_id = c_id

class SubSqSet:
    def __init__(self, f, c_id, epsilon, lambda_lower_bound, delta_range):
        self.f = f
        self.c_id = c_id
        self.class_id = None
        self.epsilon = epsilon
        self.lambda_lower_bound = lambda_lower_bound
        self.delta_range = delta_range
        self.gamma = None
        self.SubSq_obj_list = []
        self.t1_co_occurrence = set()
        self.par_co_occurrence = set()
        self.epsilon_rate = None
        self.epsilon_rate_input = None
        self.fit_needed_eps = None
        self.eps_raised = False
        self.fit_method = None

class MotifDiscovery:
    def __init__(
        self,
        dataname,
        epsilonM,
        delta_range,
        window_rate=0.08,
        min_window=2,
        A_id_set=None,
        error_percentage_tolerance=0.1,
        minimum_interval=1,
        scale=1,
        r=15,
        error_type="max",
        gamma_penalty=0,
        min_count=3,
        double_step=1,
    ):
        self.dataname = dataname
        self.data_path = resolve_dataset_csv(dataname, os.path.join(current_dir, "data"))
        self.db = None
        self.epsilonM = epsilonM
        self.delta_range = delta_range
        self.lambda_lower_bound = 2 * epsilonM
        self.G = {}
        self.A_id_set = A_id_set
        self.error_percentage_tolerance = error_percentage_tolerance
        self.minimum_interval = minimum_interval
        self.window_rate = window_rate
        self.min_window = 2 if min_window is None else int(min_window)
        self.temp_window_rate = None
        self.forbidden_area = set()
        self.forbidden_area2 = []
        self.permitted_area = None
        self.scale = scale
        self.nearly_all_forbidden = False
        self.ending = False
        self.r = r
        self.SSM = None
        self.error_type = error_type
        self.gamma_penalty = gamma_penalty
        self.min_count = min_count
        self.double_step = max(1, int(double_step))
        self.use_amp_floor = False
        self.db_trend = None
        self.noise = None
        self.epsilon_rate_max = None
        
        self.motif_backend = "motiflets"
        self.motif_options = {}

    def _alignment_window(self, length, min_window=None):
        """"""
        w_min = self.min_window if min_window is None else min_window
        return alignment_window(length, self.window_rate, min_window=w_min)

    def _error_aggregate(self, error):
        if error is None or len(error) == 0:
            return np.inf
        if self.error_type == "mae":
            return float(np.mean(error))
        return float(np.max(error))

    def prune_small_subsets(self):
        """"""
        min_count = self.min_count
        for c_id in list(self.G.keys()):
            kept = [sss for sss in self.G[c_id] if len(sss.SubSq_obj_list) >= min_count]
            for i, sss in enumerate(kept):
                sss.class_id = i
            self.G[c_id] = kept

    def read_data(self):
        data_dir = os.path.join(current_dir, "data")
        columns, db, path = load_subd_dataframe(self.dataname, data_dir)
        self.data_path = path
        self.columns = columns
        self.db = db
        if self.db.ndim == 1:
            self.db = self.db.reshape(-1, 1)
        self.id_col = {i: self.columns[i] for i in range(len(self.columns))}
        self.col_id = {self.columns[i]: i for i in range(len(self.columns))}
        self.n, self.m = self.db.shape
        self.G = {c_id: [] for c_id in self.id_col.keys()}
        if self.A_id_set is None:
            self.A_id_set = list(self.id_col.keys())

    def call_motiflets(self, db, k_max=10, motif_length=None, motif_length_range=None, distance="znormed_ed", n_jobs=-1):
        """"""
        series = np.asarray(db, dtype=np.float64).ravel()
        series = np.nan_to_num(series, nan=0.0, posinf=0.0, neginf=0.0)
        if len(series) == 0:
            raise ValueError("empty series")
        jobs = os.cpu_count() if n_jobs is None or int(n_jobs) < 1 else max(1, int(n_jobs))
        prev_threads = _activate_motiflet_threads(jobs)
        try:
            
            try:
                from joblib import parallel_backend
                _motif_ctx = parallel_backend("threading", n_jobs=jobs)
            except Exception:
                from contextlib import nullcontext
                _motif_ctx = nullcontext()
            try:
                with _motif_ctx:
                    try:
                        ml, motif_sets, motif_length = mine_motifs(
                            k_max=k_max,
                            motif_length=motif_length,
                            motif_length_range=motif_length_range,
                            ds_name=self.dataname,
                            distance=distance,
                            n_jobs=jobs,
                            db=series,
                            forbidden_area=self.forbidden_area2,
                        )
                    except TypeError as e:
                        if "'nonetype' object is not iterable" not in str(e).lower():
                            raise
                        motif_sets = None
                        motif_length = None
            finally:
                pass
        finally:
            _restore_motiflet_threads(prev_threads)
        if motif_sets is None or motif_length is None:
            self.nearly_all_forbidden = True
            self.permitted_area = [x for x in range(self.n) if x not in self.forbidden_area]
            motif_sets, motif_length = self.find_continuous_region()
            if self.ending:
                return motif_sets, motif_length
        motif_sets = filter_motif_sets(motif_sets, motif_length, self.minimum_interval)
        result = [(x + 1, int(x + motif_length + 1)) for x in motif_sets]
        return result, motif_length

    def call_motif_miner(self, backend, db, motif_length_range=None, n_jobs=-1):
        """Seed motifs with Motiflets."""
        name = str(backend or "motiflets").lower()
        if name in ("motiflets", "motiflet"):
            return self.call_motiflets(db, motif_length_range=motif_length_range, n_jobs=n_jobs)
        raise ValueError(f"unknown motif backend: {backend}")

    def check_length(self, motif, c_id, threshold=4, data=None):
        """"""
        series = self.db[:, c_id] if data is None else np.asarray(data)
        S = series[motif[0]:motif[1]]
        delta = len(S)
        if delta <= 1:
            self.temp_window_rate = 0
            return (0, delta)
        left_trim_max = 0
        cum_left = 0
        for i in range(1, delta):
            if S[i] > S[i - 1]:
                cum_left += 1
            elif S[i] < S[i - 1]:
                cum_left -= 1
            if np.abs(cum_left) >= threshold:
                left_trim_max = i - 1
                break
            left_trim_max = i
        right_trim_max = 0
        cum_right = 0
        for i in range(1, delta):
            if S[delta - i] > S[delta - i - 1]:
                cum_right += 1
            elif S[delta - i] < S[delta - i - 1]:
                cum_right -= 1
            if np.abs(cum_right) >= threshold:
                right_trim_max = i - 1
                break
            right_trim_max = i
        if left_trim_max + right_trim_max >= delta:
            err_full = lam_of(S - np.mean(S))
            if err_full < self.epsilonM:
                self.temp_window_rate = 0
                return (0, delta)
        left_trim = 0
        for i in range(1, min(left_trim_max + 1, delta)):
            seg = S[:i]
            if lam_of(seg - np.mean(seg)) < self.epsilonM:
                left_trim = i
            else:
                break
        right_trim = 0
        for i in range(1, min(right_trim_max + 1, delta)):
            seg = S[delta - i:]
            if lam_of(seg - np.mean(seg)) < self.epsilonM:
                right_trim = i
            else:
                break
        if left_trim + right_trim > delta:
            return (0, delta)
        if delta - (right_trim + left_trim) < self.delta_range[0]:
            min_len = self.delta_range[0]
            effective_len = delta - (left_trim + right_trim)
            toggle = False
            while effective_len < min_len:
                if not toggle:
                    if left_trim > 0:
                        left_trim -= 1
                    elif right_trim > 0:
                        right_trim -= 1
                    else:
                        break
                else:
                    if right_trim > 0:
                        right_trim -= 1
                    elif left_trim > 0:
                        left_trim -= 1
                    else:
                        break
                toggle = not toggle
                effective_len = delta - (left_trim + right_trim)
        return (max((left_trim - 1, 0)), min((delta - right_trim + 1, delta)))

    def calc_f(self, motif_sets, c_id, longest_delta_rate=5):
        """"""
        Y = [[normalize_shift_scale(self.db[s[0]:s[1], c_id], self.scale)] for s in motif_sets]
        X = [list(range(s[1] - s[0])) for s in motif_sets]
        X = [[a / (len(i) - 1) for a in i] for i in X]
        y_item = Y[0]
        if isinstance(y_item, list) and len(y_item) > 0:
            y_best = np.asarray(y_item[0]).flatten()
        else:
            y_best = np.asarray(y_item).flatten()
        x_best = np.asarray(X[0])
        para, _expr = piecewise_regression2(x_best, y_best)
        delta = motif_sets[0][1] - motif_sets[0][0]
        S0 = self.db[motif_sets[0][0]:motif_sets[0][1], c_id]
        lam = lam_of(S0)
        gamma_best = (lam / delta) if delta else 0.0
        delta_range = (self.delta_range[0], min((longest_delta_rate * delta, self.delta_range[1])))
        self.G.setdefault(c_id, []).append(SubSqSet(para, c_id, 0.0, 0.0, delta_range))
        self.G[c_id][-1].class_id = len(self.G[c_id]) - 1
        sss = self.G[c_id][-1]
        sss.gamma = gamma_best
        if self.nearly_all_forbidden:
            s = motif_sets[0]
            sss.SubSq_obj_list.append(SubSq(s[0], s[1] - s[0], [lam, lam], sss.class_id, c_id))

    def _seed_needed_epsilon_rate(self, c_id, motif_sets):
        """"""
        if not motif_sets:
            return float("inf")
        return self._needed_epsilon_rate_span(c_id, motif_sets[0][0], motif_sets[0][1])

    def _predict_template_shape(self, para, kind, delta):
        predict_fn = select_predict_nb(kind)
        x_norm = np.linspace(0.0, 1.0, int(delta), dtype=np.float64)
        if kind == "piecewise":
            return predict_fn(
                x_norm,
                breaks=np.asarray(para["breaks"], dtype=np.float64),
                slopes=np.asarray(para["slopes"], dtype=np.float64),
                intercepts=np.asarray(para["intercepts"], dtype=np.float64),
            )
        return predict_fn(x_norm, np.asarray(para, dtype=np.float64))

    def _needed_epsilon_rate_span(self, c_id, t0, t1):
        t0, t1 = max(0, int(t0)), min(int(self.n), int(t1))
        delta = t1 - t0
        if delta <= 0:
            return float("inf")
        para, kind = self.G[c_id][-1].f
        data = self.db[:, c_id]
        S = data[t0:t1] - data[t0]
        lam = float(S.max() - S.min()) if S.size else 0.0
        pred_shape = self._predict_template_shape(para, kind, delta)
        if lam <= 1e-12:
            both_zero = (float(np.max(np.abs(S))) <= 1e-12) and (
                float(np.max(np.abs(pred_shape))) <= 1e-12
            )
            return 0.0 if both_zero else float("inf")
        error = calc_error_local_alignment(S, pred_shape * lam, self._alignment_window(delta))
        err_agg = self._error_aggregate(error)
        if not np.isfinite(err_agg):
            return float("inf")
        return float(err_agg / lam)

    def _group_needed_score(self, neededs):
        """"""
        vals = [float(v) for v in neededs]
        if not vals:
            return float("inf")
        if len(vals) >= 3:
            return float(sorted(vals)[-2])
        return float(max(vals))

    def _motif_normalized_shapes(self, motif_sets, c_id, data):
        ys = []
        for a, b in motif_sets:
            a, b = int(a), int(b)
            if b <= a:
                continue
            ys.append(normalize_shift_scale(data[a:b, c_id], self.scale))
        return ys

    def _group_gamma(self, motif_sets, c_id, data):
        gs = []
        for a, b in motif_sets:
            a, b = int(a), int(b)
            delta = b - a
            if delta <= 0:
                continue
            lam = float(lam_of(data[a:b, c_id]))
            if lam > 1e-12:
                gs.append(lam / delta)
        return float(np.median(gs)) if gs else 0.0

    def _group_epsilon_cap(self, given):
        """"""
        cap = getattr(self, "epsilon_rate_max", None)
        if cap is None:
            cap = _dataset_motif_config(self.dataname).get("epsilon_rate_max")
        if cap is None:
            raise RuntimeError("epsilon_rate_max is not set in _dataset_motif_config")
        return float(cap)

    def _commit_group_epsilon(self, sss, given, needed, method):
        used = max(float(given), float(needed))
        sss.fit_needed_eps = float(needed)
        sss.epsilon_rate_input = float(given)
        sss.epsilon_rate = float(used)
        sss.eps_raised = bool(needed > given + 1e-15)
        sss.fit_method = method
        if sss.eps_raised or method != "piecewise_seed0":
            print(
                f"motif epsilon_rate {method}: c_id={sss.c_id} class={sss.class_id} "
                f"needed={needed:.6g} given={given:.6g} used={used:.6g}",
                flush=True,
            )
        return float(used)

    def _apply_group_epsilon_rate(self, c_id, motif_sets, epsilon_rate):
        """"""
        given = float(epsilon_rate)
        cap = self._group_epsilon_cap(given)
        sss = self.G[c_id][-1]
        seed_key = tuple((int(a), int(b)) for a, b in motif_sets)
        needed1 = self._seed_needed_epsilon_rate(c_id, motif_sets)
        if needed1 <= cap:
            return self._commit_group_epsilon(sss, given, needed1, "piecewise_seed0")

        data = self.db
        ys = self._motif_normalized_shapes(motif_sets, c_id, data)
        n_grid = max((int(b) - int(a)) for a, b in motif_sets) if motif_sets else 2
        trials = [("piecewise_seed0", needed1, None)]

        para2, _ = piecewise_regression_group(ys, n=n_grid)
        sss.f = para2
        sss.gamma = self._group_gamma(motif_sets, c_id, data)
        neededs2 = [self._needed_epsilon_rate_span(c_id, a, b) for a, b in motif_sets]
        score2 = self._group_needed_score(neededs2)
        trials.append(("piecewise_group", score2, neededs2))
        if score2 <= cap:
            return self._commit_group_epsilon(sss, given, score2, "piecewise_group")

        _x, y_med, _mat = group_shape_median(ys, n=n_grid)
        sss.f = (np.asarray(y_med, dtype=np.float64), "shape")
        neededs3 = [self._needed_epsilon_rate_span(c_id, a, b) for a, b in motif_sets]
        score3 = self._group_needed_score(neededs3)
        trials.append(("shape_median", score3, neededs3))
        if score3 <= cap:
            return self._commit_group_epsilon(sss, given, score3, "shape_median")

        return self._record_fit_skip(c_id, motif_sets, given, cap, trials)

    def _record_fit_skip(self, c_id, motif_sets, given, cap, trials):
        """"""
        detail = "; ".join(
            f"{name}={val:.6g}" + (f" { [round(float(x), 6) for x in extra] }" if extra is not None else "")
            for name, val, extra in trials
        )
        self._last_fit_skip = {
            "c_id": int(c_id),
            "seeds": [(int(a), int(b)) for a, b in motif_sets],
            "given": float(given),
            "cap": float(cap),
            "detail": detail,
        }
        return None

    def _occupy_motif_seeds(self, motif_sets):
        """"""
        for a, b in motif_sets:
            a, b = int(a), min(int(self.n), int(b))
            if b <= a:
                continue
            self.forbidden_area.update(range(a, b))
            self.forbidden_area2.append((a, b))

    def double_matching(self, c_id, epsilon_rate, sampling_num=5, n_len_workers=1, len_backend="process"):
        """"""
        sub_sq_set = self.G[c_id][-1]
        class_id, c_id = sub_sq_set.class_id, sub_sq_set.c_id
        para, kind = sub_sq_set.f
        gamma_ref = sub_sq_set.gamma
        data = self.db[:, c_id]
        n = len(data)
        delta_range = sub_sq_set.delta_range
        if kind != "piecewise":
            para = np.asarray(para, dtype=np.float64)
            breaks = slopes = intercepts = None
        else:
            breaks = np.asarray(para["breaks"], dtype=np.float64)
            slopes = np.asarray(para["slopes"], dtype=np.float64)
            intercepts = np.asarray(para["intercepts"], dtype=np.float64)
        predict_fn = select_predict_nb(kind)
        delta_list = list(range(delta_range[1], delta_range[0] - 1, -self.double_step))
        x_norm_cache = {d: np.linspace(0, 1, d, dtype=np.float64) for d in delta_list}
        f_cache = {}
        for d in delta_list:
            x_norm = x_norm_cache[d]
            if kind != "piecewise":
                f_cache[d] = predict_fn(x_norm, para)
            else:
                f_cache[d] = predict_fn(x_norm, breaks=breaks, slopes=slopes, intercepts=intercepts)
        window_cache = {d: self._alignment_window(d) for d in delta_list}
        local_forbidden = set()
        for s in sub_sq_set.SubSq_obj_list:
            a = int(s.t1)
            b = a + int(s.delta * self.minimum_interval) + 1
            local_forbidden.update(range(a, min(n, b)))
        n_len = max(1, int(n_len_workers or 1))
        if n_len > 1:
            data64 = np.asarray(data, dtype=np.float64)
            forbidden_mask = np.zeros(n, dtype=np.bool_)
            if local_forbidden:
                idx = np.fromiter(local_forbidden, dtype=np.int64)
                idx = idx[(idx >= 0) & (idx < n)]
                if idx.size:
                    forbidden_mask[idx] = True
            f_cache64 = {int(d): np.asarray(v, dtype=np.float64) for d, v in f_cache.items()}
            ranges = _split_t1_ranges(n, n_len)
            chunk_args = [
                (
                    lo, hi, data64, forbidden_mask, delta_list, f_cache64, window_cache,
                    delta_range[0], gamma_ref, float(epsilon_rate),
                    bool(getattr(self, "use_amp_floor", False)), float(self.epsilonM or 0.0),
                    self.error_type,
                )
                for lo, hi in ranges
            ]
            parts = _map_len_chunks(_scan_matching_chunk, chunk_args, n_len, len_backend)
            hits = [h for part in parts for h in part]
            hits.sort(key=lambda item: item[0])
            for t1, delta, lam in hits:
                if t1 in local_forbidden:
                    continue
                sub_sq_set.SubSq_obj_list.append(SubSq(t1, delta, [lam, lam], class_id, c_id))
                forbid_end = t1 + int(delta * self.minimum_interval) + 1
                local_forbidden.update(range(t1, min(n, forbid_end)))
                self.forbidden_area.update(range(t1, forbid_end))
                self.forbidden_area2.append((t1, forbid_end))
                if self.nearly_all_forbidden:
                    forbidden = self.forbidden_area
                    self.permitted_area = [x for x in self.permitted_area if x not in forbidden]
                if self.SSM is not None:
                    n_ssm = self.SSM.shape[0]
                    mask_start = max(0, min(t1, n_ssm))
                    mask_end = max(0, min(forbid_end, n_ssm))
                    if mask_start < mask_end:
                        self.SSM[mask_start:mask_end, :] = -100.0
                        self.SSM[:, mask_start:mask_end] = -100.0
            return
        for t1 in range(n):
            if t1 in local_forbidden:
                continue
            base = data[t1]
            for delta in delta_list:
                if t1 + delta > n:
                    continue
                S = data[t1:t1 + delta] - base
                if len(S) < delta_range[0]:
                    continue
                lam = float(S.max() - S.min())
                if lam < 0:
                    continue
                if lam <= 1e-12:
                    pred_shape = f_cache[delta]
                    both_zero = (float(np.max(np.abs(S))) <= 1e-12) and (
                        float(np.max(np.abs(pred_shape))) <= 1e-12
                    )
                    if not both_zero:
                        continue
                else:
                    S_pred = f_cache[delta] * lam
                    error = calc_error_local_alignment(S, S_pred, window_cache[delta])
                    if error is None:
                        continue
                    err_agg = self._error_aggregate(error)
                    gamma = lam / delta if delta else 0.0
                    if gamma <= 0.0 or gamma_ref is None or gamma_ref <= 0.0:
                        continue
                    r = gamma / gamma_ref
                    if r < 1.0:
                        r = 1.0 / r
                    t = (r - 1.0) / 45.0
                    pen = 1.0 + t ** 5
                    if pen > r:
                        pen = r
                    if getattr(self, "use_amp_floor", False):
                        lam_scale = lam if lam > float(self.epsilonM or 0.0) else float(self.epsilonM or 0.0)
                    else:
                        lam_scale = lam
                    if err_agg * pen > epsilon_rate * lam_scale:
                        continue
                sub_sq_set.SubSq_obj_list.append(SubSq(t1, delta, [lam, lam], class_id, c_id))
                forbid_end = t1 + int(delta * self.minimum_interval) + 1
                local_forbidden.update(range(t1, min(n, forbid_end)))
                self.forbidden_area.update(range(t1, forbid_end))
                self.forbidden_area2.append((t1, forbid_end))
                if self.nearly_all_forbidden:
                    forbidden = self.forbidden_area
                    self.permitted_area = [x for x in self.permitted_area if x not in forbidden]
                if self.SSM is not None:
                    n_ssm = self.SSM.shape[0]
                    mask_start = max(0, min(t1, n_ssm))
                    mask_end = max(0, min(forbid_end, n_ssm))
                    if mask_start < mask_end:
                        self.SSM[mask_start:mask_end, :] = -100.0
                        self.SSM[:, mask_start:mask_end] = -100.0
                break

    def find_continuous_region(self):
        """"""
        if not self.permitted_area:
            raise RuntimeError("all regions forbidden")
        sorted_permitted = sorted(self.permitted_area)
        longest_start = sorted_permitted[0]
        longest_end = sorted_permitted[0] + 1
        longest_length = 1
        current_start = sorted_permitted[0]
        current_end = sorted_permitted[0] + 1
        current_length = 1
        for i in range(1, len(sorted_permitted)):
            if sorted_permitted[i] == sorted_permitted[i - 1] + 1:
                current_end = sorted_permitted[i] + 1
                current_length += 1
            else:
                if current_length > longest_length:
                    longest_start = current_start
                    longest_end = current_end
                    longest_length = current_length
                current_start = sorted_permitted[i]
                current_end = sorted_permitted[i] + 1
                current_length = 1
        if current_length > longest_length:
            longest_start = current_start
            longest_end = current_end
            longest_length = current_length
        motif_sets = [longest_start]
        motif_length = longest_length
        if longest_length < self.delta_range[0]:
            self.ending = True
        longest_segment = set(range(longest_start, longest_end))
        self.permitted_area = [x for x in self.permitted_area if x not in longest_segment]
        self.forbidden_area.update(longest_segment)
        return motif_sets, motif_length

def _apply_calc_range(md, calc_range):
    ''''''
    if calc_range in (None, "All"):
        return
    if not isinstance(calc_range, tuple) or len(calc_range) != 2:
        raise ValueError("calc_range must be 'All'/None or (start, end)")
    start, end = int(calc_range[0]), int(calc_range[1])
    md.db = md.db[start:end, :]
    md.n, md.m = md.db.shape

def _resolve_selected_cols(selected_cols, total_cols):
    if selected_cols in (None, "All"):
        return list(range(total_cols))
    if not isinstance(selected_cols, tuple) or len(selected_cols) != 2:
        raise ValueError("selected_cols must be 'All'/None or (start, end)")
    start, end = int(selected_cols[0]), int(selected_cols[1])
    return list(range(total_cols))[start:end]

def _classification_dataset_key(dataset):
    """"""
    name = str(dataset)
    if name.startswith("cls_"):
        name = name[4:]
        if "_" in name:
            name = name.rsplit("_", 1)[0]
    return name

def _dataset_motif_config(dataset, window_rate=None, double_step=1, selected_cols="All", calc_range="All"):
    """"""
    if dataset in {"glucose_T1", "glucose_T1_3"}:
        return dict(
            epsilonM=0.1,
            delta_range=[5, 150],
            A_id_set=None,
            error_percentage_tolerance=0.15,
            r=8,
            motif_length_range=list(range(5, 150, 10)),
            window_rate=window_rate if window_rate is not None else 0.05,
            min_window=2,
            gamma_penalty=-0.5,
            double_step=double_step,
            selected_cols=selected_cols,
            calc_range=calc_range,
            supp_threshold=0.75,
            epsilon_rate=0.2,
            epsilon_rate_max=0.4,
        )
    elif dataset in {"exchange_rate", "exchange_rate_part"}:
        return dict(
            epsilonM=0.002,
            delta_range=[100, 300],
            A_id_set=None,
            error_percentage_tolerance=0.15,
            r=8,
            motif_length_range=list(range(100, 300, 10)),
            window_rate=window_rate if window_rate is not None else 0.05,
            min_window=5,
            gamma_penalty=-0.5,
            double_step=double_step,
            selected_cols=selected_cols,
            calc_range=calc_range,
            supp_threshold=0.75,
            epsilon_rate=0.2,
            epsilon_rate_max=0.6,
        )
    elif dataset in {"GPS","GPS_missing"}:
        return dict(
            epsilonM=0.002,
            delta_range=[10,150],
            A_id_set=None,
            error_percentage_tolerance=0.15,
            r=8,
            motif_length_range=list(range(10,150, 10)),
            window_rate=window_rate if window_rate is not None else 0.05,
            min_window=5,
            gamma_penalty=-0.5,
            double_step=double_step,
            selected_cols=selected_cols,
            calc_range=calc_range,
            supp_threshold=0.75,
            epsilon_rate=0.2,
            epsilon_rate_max=0.6,
        )
    elif (
        dataset in {"SMAP", "SMAP_train", "SMAP_test", "SMAP_enhanced", "SMAP_enhanced_test"}
        or str(dataset).startswith("SMAP_MSL")
    ):
        
        return dict(
            epsilonM=0.002,
            delta_range=[5, 150],
            A_id_set=None,
            error_percentage_tolerance=0.15,
            r=8,
            motif_length_range=list(range(5, 150, 10)),
            window_rate=window_rate if window_rate is not None else 0.05,
            min_window=2,
            gamma_penalty=-0.5,
            double_step=double_step,
            selected_cols=selected_cols,
            calc_range=calc_range,
            supp_threshold=0.75,
            epsilon_rate=0.2,
            epsilon_rate_max=0.8,
        )
    elif dataset in {"wave_train", "wave_test", "wave"}:
        
        return dict(
            epsilonM=0.08,
            delta_range=[500, 800],
            A_id_set=None,
            error_percentage_tolerance=0.2,
            r=6,
            motif_length_range=list(range(500, 800, 10)),
            window_rate=window_rate if window_rate is not None else 0.05,
            min_window=3,
            gamma_penalty=-0.5,
            double_step=double_step,
            selected_cols=selected_cols,
            calc_range=calc_range,
            supp_threshold=0.75,
            epsilon_rate=0.5,
            epsilon_rate_max=0.9,
        )
    elif dataset in {"VALVE", "VALVE_train", "VALVE_test"}:
        return dict(
            epsilonM=0.05,
            delta_range=[100, 400],
            A_id_set=None,
            error_percentage_tolerance=0.15,
            r=4,
            motif_length_range=list(range(100, 400, 10)),
            window_rate=window_rate if window_rate is not None else 0.05,
            min_window=3,
            gamma_penalty=-0.5,
            double_step=double_step,
            selected_cols=selected_cols,
            calc_range=calc_range,
            supp_threshold=0.7,
            epsilon_rate=0.25,
            epsilon_rate_max=0.6,
        )
    elif str(dataset) == "MBA" or str(dataset).startswith("MBA_"):
        
        return dict(
            epsilonM=0.05,
            delta_range=[20, 200],
            A_id_set=None,
            error_percentage_tolerance=0.15,
            r=6,
            motif_length_range=list(range(20, 200, 10)),
            window_rate=window_rate if window_rate is not None else 0.05,
            min_window=3,
            gamma_penalty=-0.5,
            double_step=double_step,
            selected_cols=selected_cols,
            calc_range=calc_range,
            supp_threshold=0.7,
            epsilon_rate=0.25,
            epsilon_rate_max=0.6,
        )
    elif str(dataset).startswith("cand_"):
        
        return dict(
            epsilonM=0.08,
            delta_range=[5, 120],
            A_id_set=None,
            error_percentage_tolerance=0.15,
            r=6,
            motif_length_range=list(range(5, 120, 10)),
            window_rate=window_rate if window_rate is not None else 0.05,
            min_window=2,
            gamma_penalty=-0.5,
            double_step=double_step,
            selected_cols=selected_cols,
            calc_range=calc_range,
            supp_threshold=0.7,
            epsilon_rate=0.25,
            epsilon_rate_max=0.55,
        )
    elif str(dataset) == "Motion" or str(dataset).startswith("Motion_"):
        
        return dict(
            epsilonM=0.05,
            delta_range=[70, 500],
            A_id_set=None,
            error_percentage_tolerance=0.15,
            r=6,
            motif_length_range=list(range(70, 500, 20)),
            window_rate=window_rate if window_rate is not None else 0.05,
            min_window=3,
            gamma_penalty=-0.5,
            double_step=double_step,
            selected_cols=selected_cols,
            calc_range=calc_range,
            supp_threshold=0.7,
            epsilon_rate=0.25,
            epsilon_rate_max=0.6,
        )

    cls_key = _classification_dataset_key(dataset)
    if cls_key in {"Coffee", "Lighting7", "Trace"}:
        
        delta = [10, 40] if cls_key == "Trace" else [5, 30]
        return dict(
            epsilonM=0.1,
            delta_range=delta,
            A_id_set=None,
            error_percentage_tolerance=0.15,
            r=8,
            motif_length_range=list(range(delta[0], delta[1], 5)),
            window_rate=window_rate if window_rate is not None else 0.05,
            min_window=2,
            gamma_penalty=-0.5,
            double_step=double_step,
            selected_cols=selected_cols,
            calc_range=calc_range,
            supp_threshold=0.75,
            epsilon_rate=1.0,
            epsilon_rate_max=1.0,
        )

    raise ValueError(f"Unknown dataset: {dataset}")

def _resolve_dataset_thresholds(dataset_name, supp_threshold=None, epsilon_rate=None):
    """"""
    cfg = _dataset_motif_config(dataset_name)
    if supp_threshold is None:
        supp_threshold = cfg["supp_threshold"]
    if epsilon_rate is None:
        epsilon_rate = cfg["epsilon_rate"]
    return float(supp_threshold), float(epsilon_rate)






def _motif_worker_one_attr(args):
    """"""
    (
        dataset, error_type, c_id, epsilonM, delta_range, A_id_set,
        error_percentage_tolerance, r, motif_length_range, window_rate,
        gamma_penalty, double_step, calc_range, epsilon_rate,
        *rest
    ) = args
    min_window = int(rest[0]) if len(rest) >= 1 else 2
    use_amp_floor = bool(rest[1]) if len(rest) >= 2 else False
    n_len_workers = int(rest[2]) if len(rest) >= 3 else 1
    len_backend = rest[3] if len(rest) >= 4 else "process"
    motif_backend = rest[4] if len(rest) >= 5 and rest[4] else "motiflets"
    motif_options = dict(rest[5]) if len(rest) >= 6 and rest[5] else {}
    n_rows = max(1, int(n_len_workers or 1))
    _ensure_row_thread_budget(n_rows)
    md = MotifDiscovery(
        dataname=dataset, epsilonM=epsilonM, delta_range=delta_range, window_rate=window_rate,
        min_window=min_window,
        A_id_set=A_id_set, error_percentage_tolerance=error_percentage_tolerance,
        r=r, error_type=error_type, gamma_penalty=gamma_penalty, double_step=double_step,
    )
    md.use_amp_floor = use_amp_floor
    md.motif_backend = str(motif_backend)
    md.motif_options = motif_options
    md.read_data()
    _apply_calc_range(md, calc_range)
    md.nearly_all_forbidden = False
    md.ending = False
    md.forbidden_area = set()
    md.forbidden_area2 = []
    md.permitted_area = None
    md.SSM = None
    skipped = []
    prev_state = None
    round_id = 0
    attr_workers_hint = int(motif_options.get("attr_workers", 1) or 1)
    req_jobs = int(motif_options.get("n_jobs", 1) or 1)
    row_parallel = bool(motif_options.get("row_parallel", False))
    min_n = motif_options.get("row_parallel_min_n", None)
    motif_n_jobs = _resolve_motiflet_n_jobs(
        md.n, requested=req_jobs, n_cols=attr_workers_hint, n_rows=n_rows,
        row_parallel=row_parallel, min_n=min_n,
    )
    
    sec_seed = 0.0
    sec_fit = 0.0
    sec_double = 0.0
    while len(md.forbidden_area) < md.n:
        round_id += 1
        md.temp_window_rate = None
        print(
            f"[motif] c{c_id} round={round_id} forbidden={len(md.forbidden_area)}/{md.n} "
            f"groups={len(md.G.get(c_id, []))} motiflet_n_jobs={motif_n_jobs} "
            f"n={md.n} n_rows={n_rows}",
            flush=True,
        )
        t_part = time.perf_counter()
        if not md.nearly_all_forbidden:
            motif_sets, motif_length = md.call_motif_miner(
                md.motif_backend, md.db[:, c_id],
                motif_length_range=motif_length_range, n_jobs=motif_n_jobs,
            )
        else:
            motif_sets, motif_length = md.find_continuous_region()
            motif_sets = [(motif_sets[0], motif_sets[0] + motif_length)]
        sec_seed += time.perf_counter() - t_part
        if md.ending:
            break
        start_idx, end_idx = md.check_length(motif_sets[0], c_id)
        motif_sets = [(x[0] + start_idx, x[0] + end_idx) for x in motif_sets]
        t_part = time.perf_counter()
        md.calc_f(motif_sets, c_id)
        group_eps = md._apply_group_epsilon_rate(c_id, motif_sets, epsilon_rate)
        sec_fit += time.perf_counter() - t_part
        if group_eps is None:
            _handle_failed_group_fit(md, c_id, motif_sets, skipped)
            continue
        n_inst_before = len(md.G[c_id][-1].SubSq_obj_list)
        t_part = time.perf_counter()
        md.double_matching(
            c_id, group_eps, sampling_num=0,
            n_len_workers=n_len_workers, len_backend=len_backend,
        )
        sec_double += time.perf_counter() - t_part
        n_inst_after = len(md.G[c_id][-1].SubSq_obj_list)
        matched_this_round = n_inst_after - n_inst_before
        motif_key = tuple((int(a), int(b)) for a, b in motif_sets)
        forbid_key = frozenset(md.forbidden_area)
        seed0, seed1 = motif_key[0] if motif_key else (0, 0)
        seed_seg = md.db[seed0:seed1, c_id] if seed1 > seed0 else np.array([])
        seed_lam = float(seed_seg.max() - seed_seg.min()) if seed_seg.size else 0.0
        state = (motif_key, forbid_key)
        if prev_state is not None and state == prev_state:
            seed_lams = []
            for a, b in motif_key:
                seg = md.db[a:b, c_id]
                sl = float(seg.max() - seg.min()) if seg.size else 0.0
                seed_lams.append(f"[{a},{b}) lam={sl:.6g}")
            raise RuntimeError(
                "motif discovery deadlock: seeds and forbidden_area unchanged, stop this process. "
                f"c_id={c_id} round={round_id} seeds={motif_key} "
                f"motif_length={motif_length} trim=({start_idx},{end_idx}) "
                f"first-seed lam={seed_lam:.6g} gate={epsilon_rate * seed_lam:.6g} "
                f"matches={matched_this_round} forbidden={len(md.forbidden_area)}/{md.n} "
                f"groups={len(md.G[c_id])} seed_lams={'; '.join(seed_lams)}"
            )
        prev_state = state
    md.prune_small_subsets()
    _close_len_pool()
    sub_secs = {"motif_seed": sec_seed, "motif_fit": sec_fit, "motif_double": sec_double}
    return c_id, md.G.get(c_id, []), skipped, sub_secs

def _timed_motif_worker(args):
    t0 = time.perf_counter()
    c_id, G_cid, skipped, sub_secs = _motif_worker_one_attr(args)
    wall = time.perf_counter() - t0
    sub = dict(sub_secs or {})
    sub["attr_wall"] = wall
    return c_id, G_cid, skipped, wall, sub

def discover_motifs(
    dataset, error_type="max", n_workers=None, window_rate=None, double_step=1,
    selected_cols="All", calc_range="All", epsilon_rate=None, min_window=None, use_amp_floor=False,
    n_len_workers=None, len_backend="process", motif_backend="motiflets", motif_options=None,
    n_cols=None, n_rows=None,
):
    """"""
    n_cols, n_rows = _resolve_parallel_axes(
        n_cols=n_cols, n_rows=n_rows, n_workers=n_workers, n_len_workers=n_len_workers,
        default_cols=4, default_rows=1,
    )
    n_workers, n_len_workers = n_cols, n_rows
    _ensure_row_thread_budget(n_rows)
    cfg = _dataset_motif_config(dataset, window_rate, double_step, selected_cols, calc_range)
    if epsilon_rate is None:
        epsilon_rate = cfg["epsilon_rate"]
    if min_window is None:
        min_window = cfg.get("min_window", 2)
    md = MotifDiscovery(
        dataname=dataset, epsilonM=cfg["epsilonM"], delta_range=cfg["delta_range"],
        window_rate=cfg["window_rate"], min_window=min_window,
        A_id_set=cfg["A_id_set"],
        error_percentage_tolerance=cfg["error_percentage_tolerance"], r=cfg["r"],
        error_type=error_type, gamma_penalty=cfg["gamma_penalty"], double_step=cfg["double_step"],
    )
    md.use_amp_floor = bool(use_amp_floor)
    md.epsilon_rate_max = float(cfg["epsilon_rate_max"])
    md.motif_backend = str(motif_backend or "motiflets")
    md.motif_options = dict(motif_options or {})
    md.motif_options.setdefault("attr_workers", n_cols)
    md.read_data()
    _apply_calc_range(md, cfg["calc_range"])
    if md.A_id_set is None:
        attr_ids = list(range(md.db.shape[1]))
    else:
        attr_ids = list(md.A_id_set)
    selected_set = set(_resolve_selected_cols(cfg["selected_cols"], md.db.shape[1]))
    attr_ids = [c for c in attr_ids if c in selected_set]
    row_parallel = bool(md.motif_options.get("row_parallel", False))
    min_n = md.motif_options.get("row_parallel_min_n", None)
    thr = int(MOTIFLET_ROW_PARALLEL_MIN_N if min_n is None else min_n)
    backend_l = str(md.motif_backend or "motiflets").lower()
    auto_jobs = _resolve_motiflet_n_jobs(
        md.n,
        requested=int(md.motif_options.get("n_jobs", 1) or 1),
        n_cols=n_cols,
        n_rows=n_rows,
        row_parallel=row_parallel,
        min_n=min_n,
    )
    print(
        f"[motif] motif_n_jobs={auto_jobs} (n={md.n} threshold={thr}) "
        f"n_cols={n_cols} n_rows={n_rows} row_parallel={row_parallel} backend={backend_l}",
        flush=True,
    )
    worker_opts = dict(md.motif_options)
    worker_opts["n_jobs"] = auto_jobs
    worker_opts["attr_workers"] = n_cols
    worker_opts["row_parallel"] = row_parallel
    worker_args = [
        (
            dataset, error_type, c_id, cfg["epsilonM"], cfg["delta_range"], [c_id],
            cfg["error_percentage_tolerance"], cfg["r"], cfg["motif_length_range"],
            cfg["window_rate"], cfg["gamma_penalty"], cfg["double_step"], cfg["calc_range"],
            epsilon_rate, int(min_window), bool(use_amp_floor),
            int(n_rows), len_backend,
            md.motif_backend, worker_opts,
        )
        for c_id in attr_ids
    ]
    results = {}
    skipped_all = []
    n_total = len(worker_args)
    motif_sub = {"motif_seed": 0.0, "motif_fit": 0.0, "motif_double": 0.0, "attr_wall_sum": 0.0}
    print(
        f"[motif] start  {n_total} attributes  n_cols={n_cols}  n_rows={n_rows}"
        f"  backend={md.motif_backend}",
        flush=True,
    )
    done = 0
    with _attribute_pool(n_workers, n_len_workers) as pool:
        for c_id, G_cid, skipped, item_sec, sub in pool.imap_unordered(
            _timed_motif_worker, worker_args
        ):
            results[c_id] = G_cid
            skipped_all.extend(skipped or [])
            done += 1
            _log_unit_progress("motif", done, n_total, _attr_progress_label(md, c_id), item_sec)
            for k in ("motif_seed", "motif_fit", "motif_double"):
                motif_sub[k] += float((sub or {}).get(k, 0.0) or 0.0)
            motif_sub["attr_wall_sum"] += float((sub or {}).get("attr_wall", item_sec) or 0.0)
    for c_id in results:
        md.G[c_id] = results[c_id]
    md.skipped_fit_seeds = skipped_all
    md.prune_small_subsets()
    
    md._last_motif_sub_secs = motif_sub
    return md






def _split_t1_ranges(n, n_chunks):
    """"""
    n = int(n)
    n_chunks = max(1, int(n_chunks))
    if n <= 0:
        return []
    n_chunks = min(n_chunks, n)
    base, extra = divmod(n, n_chunks)
    ranges = []
    t = 0
    for i in range(n_chunks):
        w = base + (1 if i < extra else 0)
        if w <= 0:
            continue
        ranges.append((t, t + w))
        t += w
    return ranges

def _scan_matching_chunk(args):
    """"""
    (
        t_lo, t_hi, data, forbidden_mask, delta_list, f_cache, window_cache,
        min_delta, gamma_ref, epsilon_rate, use_amp_floor, epsilonM, error_type,
    ) = args
    hits = []
    n = len(data)
    for t1 in range(int(t_lo), int(t_hi)):
        if forbidden_mask[t1]:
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
            if lam <= 1e-12:
                pred_shape = f_cache[delta]
                both_zero = (float(np.max(np.abs(S))) <= 1e-12) and (
                    float(np.max(np.abs(pred_shape))) <= 1e-12
                )
                if not both_zero:
                    continue
            else:
                S_pred = f_cache[delta] * lam
                error = calc_error_local_alignment(S, S_pred, window_cache[delta])
                if error is None:
                    continue
                err_agg = float(np.max(error)) if error_type == "max" else float(np.mean(error))
                gamma = lam / delta if delta else 0.0
                if gamma <= 0.0 or gamma_ref is None or gamma_ref <= 0.0:
                    continue
                r = gamma / gamma_ref
                if r < 1.0:
                    r = 1.0 / r
                t = (r - 1.0) / 45.0
                pen = 1.0 + t ** 5
                if pen > r:
                    pen = r
                if use_amp_floor:
                    lam_scale = lam if lam > epsilonM else epsilonM
                else:
                    lam_scale = lam
                if err_agg * pen > epsilon_rate * lam_scale:
                    continue
            hits.append((int(t1), int(delta), float(lam)))
            break
    return hits

_len_pool = None
_len_pool_n = 0
_len_pool_backend = None

class _NoDaemonProcess(mp.Process):
    """"""

    @property
    def daemon(self):
        return False

    @daemon.setter
    def daemon(self, value):
        pass

class _NoDaemonSpawnContext(mp.context.SpawnContext):
    Process = _NoDaemonProcess

def _attribute_pool(n_workers, n_len_workers, **kwargs):
    """"""
    n_workers = max(1, int(n_workers))
    kwargs["processes"] = n_workers
    if int(n_len_workers or 1) <= 1:
        return Pool(**kwargs)
    return _NoDaemonSpawnContext().Pool(**kwargs)

def _resolve_motiflet_n_jobs(
    series_len, requested=1, attr_workers=1, len_workers=1,
    n_cols=None, n_rows=None, row_parallel=False, min_n=None,
):
    """"""
    attr_w, len_w = _resolve_parallel_axes(
        n_cols=n_cols, n_rows=n_rows, n_workers=attr_workers, n_len_workers=len_workers,
        default_cols=1, default_rows=1,
    )
    n = int(series_len or 0)
    req = max(1, int(requested or 1))
    thr = int(MOTIFLET_ROW_PARALLEL_MIN_N if min_n is None else min_n)
    if not bool(row_parallel):
        return 1
    if n <= thr:
        return 1
    jobs = max(req, len_w)
    if attr_w > 1:
        
        per = max(2, int(len_w) // int(attr_w)) if len_w > 1 else 2
        jobs = min(int(jobs), int(per))
    return max(1, int(jobs))

def _split_index_ranges(n_items, n_parts):
    n_items = int(n_items)
    n_parts = max(1, min(int(n_parts or 1), max(1, n_items)))
    if n_items <= 0:
        return []
    ranges = []
    for p in range(n_parts):
        lo = (p * n_items) // n_parts
        hi = ((p + 1) * n_items) // n_parts
        if lo < hi:
            ranges.append((lo, hi))
    return ranges

def _close_len_pool():
    global _len_pool, _len_pool_n, _len_pool_backend
    if _len_pool is not None:
        _len_pool.shutdown(wait=True)
        _len_pool = None
        _len_pool_n = 0
        _len_pool_backend = None

def _init_len_pool_worker():
    _pin_worker_threads(1)

def _map_len_chunks(fn, chunk_args, n_len, backend="process"):
    """"""
    global _len_pool, _len_pool_n, _len_pool_backend
    n_len = max(1, int(n_len or 1))
    if n_len <= 1 or len(chunk_args) <= 1:
        return [fn(item) for item in chunk_args]
    backend = str(backend or "process")
    if backend != "process" or mp.current_process().daemon:
        with ThreadPoolExecutor(max_workers=n_len) as pool:
            return list(pool.map(fn, chunk_args))
    if _len_pool is None or _len_pool_n != n_len or _len_pool_backend != "process":
        _close_len_pool()
        _len_pool = ProcessPoolExecutor(
            max_workers=n_len,
            mp_context=mp.get_context("spawn"),
            initializer=_init_len_pool_worker,
        )
        _len_pool_n = n_len
        _len_pool_backend = "process"
    return list(_len_pool.map(fn, chunk_args))




def _handle_failed_group_fit(md, c_id, motif_sets, skipped):
    """"""
    rec = getattr(md, "_last_fit_skip", None)
    if rec is not None:
        skipped.append(rec)
        print(
            f"motif fit skipped: c_id={rec['c_id']} seeds={rec['seeds']} "
            f"given={rec['given']:.6g} cap={rec['cap']:.6g} {rec.get('detail', '')}",
            flush=True,
        )
    if c_id in md.G and md.G[c_id]:
        md.G[c_id].pop()
    
    md.G.setdefault(c_id, [])
    md._occupy_motif_seeds(motif_sets)

def _save_skipped_fit_seeds(md, vis_name):
    """"""
    recs = list(getattr(md, "skipped_fit_seeds", None) or [])
    out_dir = os.path.join(RESULTS_DIR, "testing", vis_name)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "skipped_fit_seeds.txt")
    lines = [f"dataset={md.dataname} n_skipped={len(recs)}", ""]
    for i, rec in enumerate(recs):
        seeds = rec.get("seeds") or []
        lines.append(
            f"[{i}] c_id={rec.get('c_id')} seeds={seeds} "
            f"given={rec.get('given')} cap={rec.get('cap')}"
        )
        if rec.get("detail"):
            lines.append(f"    {rec['detail']}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[motif] skipped_fit_seeds={len(recs)}  saved {path}", flush=True)
    return path

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
class Node:
    def __init__(self, lhs, rhs, father, ignore, node_id):
        self.lhs = lhs
        self.rhs = rhs
        self.father = father
        self.ignore = ignore
        self.node_id = node_id

class ValidRule:
    def __init__(self, LHS, RHS, C_phi, supp, params, lhs_combinations, avg_err, epsilon):
        self.LHS = LHS
        self.RHS = RHS
        self.C_phi = C_phi
        self.supp = supp
        self.params = params
        self.lhs_combinations = lhs_combinations
        self.avg_err = avg_err
        self.epsilon = epsilon

class Motif_pair:
    def __init__(self, c_ids, class_ids):
        self.c_ids = c_ids
        self.class_ids = class_ids
        self.best_match = None
        self.best_score = None
        self.best_supp = None
        self.best_params = None

def sample_parameter_from_pair(indep_subsqs, dep_subsqs):
    """"""
    d = len(indep_subsqs)
    if d != len(dep_subsqs) or d == 0:
        raise ValueError("indep_subsqs and dep_subsqs must have same positive length")
    k = len(indep_subsqs[0])
    X = np.empty((d, 3 * k), dtype=np.float64)
    X_t1 = np.empty((d, k), dtype=np.float64)
    Y = np.empty((d, 3), dtype=np.float64)
    for i in range(d):
        row = indep_subsqs[i]
        base = 0
        for j in range(k):
            s = row[j]
            X[i, base] = s.t1
            X[i, base + 1] = s.delta
            X[i, base + 2] = s.lambda_range[0]
            X_t1[i, j] = s.t1
            base += 3
        dep = dep_subsqs[i]
        Y[i, 0] = dep.t1
        Y[i, 1] = dep.delta
        Y[i, 2] = dep.lambda_range[0]
    X_design = np.empty((d, 3 * k + 1), dtype=np.float64)
    X_design[:, 0] = 1.0
    X_design[:, 1:] = X
    coef, *_ = np.linalg.lstsq(X_design, Y, rcond=None)
    a_all, b_all = t1_col_fit_ab_from_X_nb(X_t1)
    t1_col_fit = {
        j: ((float(a_all[j - 1]), float(b_all[j - 1])), "linear")
        for j in range(1, k)
    }
    para = {
        "t1": (coef[:, 0], "multi_linear"),
        "delta": (coef[:, 1], "multi_linear"),
        "lambda": (coef[:, 2], "multi_linear"),
        "t1_col_fit": t1_col_fit,
    }
    return para, t1_col_fit

def upper_bound_from_valid_pairs(valid_pairs):
    """"""
    s_ids = {}
    for i in range(len(valid_pairs)):
        for j in range(len(valid_pairs[0])):
            s_ids.setdefault(j, []).append(valid_pairs[i][j])
    s_ids_length = [len(set(s_ids[j])) for j in s_ids]
    return min(s_ids_length) if len(s_ids_length) > 0 else 0

def ordered_dp_max_matching_weighted(valid_pairs, weights):
    """"""
    n = len(valid_pairs)
    if n == 0:
        return 0.0, []
    if len(weights) != n:
        raise ValueError("valid_pairs and weights must have same length")

    def strictly_less(u, v):
        return all(u[k] < v[k] for k in range(len(u)))

    dp = [float(w) for w in weights]
    parent = [-1] * n
    for i in range(n):
        for j in range(i):
            if strictly_less(valid_pairs[j], valid_pairs[i]) and dp[j] + weights[i] > dp[i]:
                dp[i] = dp[j] + weights[i]
                parent[i] = j
    best_idx = max(range(n), key=lambda i: dp[i])
    total_weight = dp[best_idx]
    match = []
    cur = best_idx
    while cur != -1:
        match.append(valid_pairs[cur])
        cur = parent[cur]
    match.reverse()
    return total_weight, match

class RuleDiscovery:
    def __init__(
        self,
        md,
        supp_threshold=0.7,
        max_iter=100000,
        para_model_type="linear",
        confidence_threshold=0.95,
        epsilon_rate=0.8,
        max_lhs_len=None,
        overlap_tau=0.5,
        overlap_pen_alpha=0.5,
        n_anchor_workers=1,
    ):
        self.md = md
        self.max_iter = max_iter
        self.supp_threshold = supp_threshold
        self.para_model_type = para_model_type
        self.C_phi_threshold = 2 if para_model_type == "linear" else 5
        self.mp = None
        self.confidence_threshold = confidence_threshold
        self.epsilon_rate = epsilon_rate
        self.max_lhs_len = max_lhs_len
        
        self.n_anchor_workers = max(1, int(n_anchor_workers or 1))
        self.overlap_tau = 0.5 if overlap_tau is None else float(overlap_tau)
        self.overlap_pen_alpha = 0.5 if overlap_pen_alpha is None else float(overlap_pen_alpha)

    def _rhs_epsilon_rate(self, c_id, class_id):
        """"""
        sss = self.md.G[c_id][class_id]
        r = getattr(sss, "epsilon_rate", None)
        if r is None or not np.isfinite(r):
            return float(self.epsilon_rate)
        return float(r)





    def _rhs_overlap_score(self, t_2, delta_2, S_pred, db_rhs, rhs_t1, rhs_delta, amp_floor):
        """"""
        if S_pred is None or len(rhs_t1) == 0:
            return None
        o_len = np.minimum(t_2 + delta_2, rhs_t1 + rhs_delta) - np.maximum(t_2, rhs_t1)
        best_k = int(np.argmax(o_len))
        best_overlap = float(o_len[best_k])
        if best_overlap <= 0:
            return None
        inst_delta = float(rhs_delta[best_k])
        tau = float(getattr(self, "overlap_tau", 0.5) or 0.0)
        denom = min(float(delta_2), inst_delta) if inst_delta > 0 else 0.0
        if denom <= 0 or best_overlap / denom < tau:
            return None
        o_start = int(max(t_2, rhs_t1[best_k]))
        o_end = int(min(t_2 + delta_2, rhs_t1[best_k] + rhs_delta[best_k]))
        if o_end <= o_start:
            return None
        pred_off = o_start - int(t_2)
        S_pred_o = S_pred[pred_off: pred_off + (o_end - o_start)]
        S_actual_o = db_rhs[o_start:o_end]
        min_len = min(len(S_pred_o), len(S_actual_o))
        if min_len == 0:
            return None
        window = self.md._alignment_window(min_len)
        err_vec = calc_error_local_alignment(
            S_pred_o[:min_len], S_actual_o[:min_len], window=window, gamma_penalty=self.md.gamma_penalty,
        )
        if err_vec is None:
            return None
        err_agg = float(np.max(err_vec)) if getattr(self.md, "error_type", "max") == "max" else float(np.mean(err_vec))
        mean_err = float(np.mean(err_vec))
        M_seg = float(np.max(S_actual_o[:min_len]) - np.min(S_actual_o[:min_len]))
        scale = M_seg if M_seg > amp_floor else amp_floor
        if scale <= 0:
            return None
        return err_agg, mean_err, scale, best_k, best_overlap, min_len



    def compute_valid_pair(self, c_ids, class_ids, sq_sets, para, t1_col_fit):
        """"""
        n_attr = len(sq_sets)
        n_lhs = n_attr - 1
        n_anchor = len(sq_sets[0])
        db_rhs = np.asarray(self.md.db[:, c_ids[-1]], dtype=np.float64)
        n_rhs = len(db_rhs)
        rhs_t1 = np.array([s.t1 for s in sq_sets[-1]], dtype=np.float64)
        rhs_delta = np.array([s.delta for s in sq_sets[-1]], dtype=np.float64)
        lhs_all_t1 = [np.array([s.t1 for s in sq_sets[j]], dtype=np.float64) for j in range(n_lhs)]
        lhs_all_delta = [np.array([s.delta for s in sq_sets[j]], dtype=np.float64) for j in range(n_lhs)]
        lhs_all_lambda = [np.array([s.lambda_range[0] for s in sq_sets[j]], dtype=np.float64) for j in range(n_lhs)]
        coef_t1, _ = para["t1"]
        coef_delta, _ = para["delta"]
        coef_lambda, _ = para["lambda"]
        if n_lhs > 1:
            j_range = list(range(1, n_attr - 1))
            lhs_t1_arrays = [lhs_all_t1[j] for j in range(1, n_lhs)]
            lhs_delta_arrays = [lhs_all_delta[j] for j in range(1, n_lhs)]
            t1_combos = []
            for i0, s1 in enumerate(sq_sets[0]):
                matched = {}
                skip = False
                for idx, j in enumerate(j_range):
                    if j not in t1_col_fit:
                        skip = True
                        break
                    para_j = t1_col_fit[j][0]
                    tj = linear_predict(s1.t1, para_j)
                    arr_t1 = lhs_t1_arrays[idx]
                    arr_delta = lhs_delta_arrays[idx]
                    overlap_len = np.minimum(tj + arr_delta, arr_t1 + arr_delta) - np.maximum(tj, arr_t1)
                    best_idx = int(np.argmax(overlap_len))
                    if overlap_len[best_idx] <= 0:
                        skip = True
                        break
                    matched[j] = best_idx
                if not skip and len(matched) == len(j_range):
                    t1_combos.append([i0] + [matched[j] for j in j_range])
        else:
            t1_combos = [[i0] for i0 in range(n_anchor)]
        num_lhs = len(t1_combos)
        if num_lhs < get_min_regression_samples(len(c_ids) - 1):
            return [], num_lhs, {}, float("inf"), float("inf")
        param, kind = self.md.G[c_ids[-1]][class_ids[-1]].f
        predict_fn = select_predict_nb(kind)
        if kind != "piecewise":
            param = np.asarray(param, dtype=np.float64)
            breaks = slopes = intercepts = None
        else:
            breaks = np.asarray(param["breaks"], dtype=np.float64)
            slopes = np.asarray(param["slopes"], dtype=np.float64)
            intercepts = np.asarray(param["intercepts"], dtype=np.float64)
        amp_floor = float(getattr(self.md, "epsilonM", 0.0) or 0.0)
        eps_rate_rhs = self._rhs_epsilon_rate(c_ids[-1], class_ids[-1])
        n_anchor_w = max(1, int(getattr(self, "n_anchor_workers", 1) or 1))

        def _score_combo_range(lo_hi):
            lo, hi = lo_hi
            X_one = np.empty(3 * n_lhs, dtype=np.float64)
            x_norm_cache_local = {}
            pred_cache_dict_local = {}
            pairs_i, weights_i, preds_i = [], [], []
            for combo in t1_combos[lo:hi]:
                if n_lhs == 1:
                    idx0 = combo[0]
                    X_one[0] = lhs_all_t1[0][idx0]
                    X_one[1] = lhs_all_delta[0][idx0]
                    X_one[2] = lhs_all_lambda[0][idx0]
                else:
                    for j in range(n_lhs):
                        idx = combo[j]
                        X_one[j] = lhs_all_t1[j][idx]
                        X_one[n_lhs + j] = lhs_all_delta[j][idx]
                        X_one[2 * n_lhs + j] = lhs_all_lambda[j][idx]
                t_2 = int(round(multi_linear_predict(X_one, coef_t1)))
                delta_2 = int(round(multi_linear_predict(X_one, coef_delta)))
                lambda_2 = multi_linear_predict(X_one, coef_lambda)
                if t_2 < 0 or delta_2 <= 0 or t_2 + delta_2 > n_rhs:
                    continue
                x_norm = x_norm_cache_local.get(delta_2)
                if x_norm is None:
                    if delta_2 > 1:
                        x_norm = np.arange(delta_2, dtype=np.float64) / (delta_2 - 1)
                    else:
                        x_norm = np.zeros(1, dtype=np.float64)
                    x_norm_cache_local[delta_2] = x_norm
                pred_key = (delta_2, lambda_2, t_2)
                S_pred = pred_cache_dict_local.get(pred_key)
                if S_pred is None:
                    if kind != "piecewise":
                        S_pred = predict_fn(x_norm, param) * lambda_2 + db_rhs[t_2]
                    else:
                        S_pred = (
                            predict_fn(x_norm, breaks=breaks, slopes=slopes, intercepts=intercepts)
                            * lambda_2 + db_rhs[t_2]
                        )
                    pred_cache_dict_local[pred_key] = S_pred
                scored = self._rhs_overlap_score2(
                    t_2, delta_2, S_pred, db_rhs, rhs_t1, rhs_delta, amp_floor,
                )
                if scored is None:
                    continue
                err_agg, _mean_err, scale, best_k, best_overlap, _min_len = scored
                if err_agg <= eps_rate_rhs * scale:
                    pairs_i.append(combo + [best_k])
                    weights_i.append(best_overlap)
                    preds_i.append((tuple(combo), int(t_2), int(delta_2), float(lambda_2)))
            return pairs_i, weights_i, preds_i, x_norm_cache_local

        ranges = _split_index_ranges(len(t1_combos), n_anchor_w)
        use_anchor_parallel = (
            n_anchor_w > 1
            and len(t1_combos) >= int(ANCHOR_PARALLEL_MIN_COMBOS)
            and len(ranges) > 1
        )
        valid_pairs_raw, weights_raw, pred_cache = [], [], []
        x_norm_cache = {}
        if use_anchor_parallel:
            with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
                parts = list(pool.map(_score_combo_range, ranges))
            for pairs_i, weights_i, preds_i, cache_i in parts:
                valid_pairs_raw.extend(pairs_i)
                weights_raw.extend(weights_i)
                pred_cache.extend(preds_i)
                x_norm_cache.update(cache_i)
        else:
            pairs_i, weights_i, preds_i, cache_i = _score_combo_range((0, len(t1_combos)))
            valid_pairs_raw, weights_raw, pred_cache = pairs_i, weights_i, preds_i
            x_norm_cache = cache_i
        if not valid_pairs_raw:
            return [], num_lhs, {}, float("inf"), float("inf")
        _, valid_pairs = ordered_dp_max_matching_weighted(valid_pairs_raw, weights_raw)
        max_err = 0.0
        total_err_weighted = 0.0
        total_weight = 0.0
        if len(pred_cache) >= get_min_regression_samples(len(c_ids) - 1) and len(pred_cache) / num_lhs >= self.supp_threshold:
            for combo, t_2, delta_2, lambda_2 in pred_cache:
                if t_2 < 0 or delta_2 <= 0 or t_2 + delta_2 > n_rhs:
                    continue
                x_norm = x_norm_cache.get(delta_2)
                if x_norm is None:
                    continue
                if kind != "piecewise":
                    S_pred = predict_fn(x_norm, param) * lambda_2 + db_rhs[t_2]
                else:
                    S_pred = predict_fn(x_norm, breaks=breaks, slopes=slopes, intercepts=intercepts) * lambda_2 + db_rhs[t_2]
                scored = self._rhs_overlap_score2(
                    t_2, delta_2, S_pred, db_rhs, rhs_t1, rhs_delta, amp_floor,
                )
                if scored is None:
                    continue
                err_agg, mean_err, _scale, _best_k, _ov, min_len = scored
                if err_agg > max_err:
                    max_err = err_agg
                total_err_weighted += mean_err * min_len
                total_weight += min_len
        epsilon = max_err if max_err > 0 else float("inf")
        avg_err = total_err_weighted / total_weight if total_weight > 0 else float("inf")
        return valid_pairs, num_lhs, para, avg_err, epsilon


    def _rhs_overlap_score2(self, t_2, delta_2, S_pred, db_rhs, rhs_t1, rhs_delta, amp_floor):
        """"""
        scored = self._rhs_overlap_score(t_2, delta_2, S_pred, db_rhs, rhs_t1, rhs_delta, amp_floor)
        if scored is None:
            return None
        err_agg, mean_err, scale, best_k, best_overlap, min_len = scored
        inst_delta = float(rhs_delta[best_k]) if best_k < len(rhs_delta) else 0.0
        denom = min(float(delta_2), inst_delta) if inst_delta > 0 else 0.0
        ov = (float(best_overlap) / denom) if denom > 0 else 0.0
        alpha = float(getattr(self, "overlap_pen_alpha", 0.5) or 0.0)
        pen = overlap_error_penalty(ov, alpha)
        return err_agg * pen, mean_err * pen, scale, best_k, best_overlap, min_len


    def find_best_motif_match_linear_ransac(self, c_ids, class_ids, task="3par", seed=42):
        """"""
        n_lhs = len(c_ids) - 1
        min_regression_samples = get_min_regression_samples(n_lhs)
        sq_sets = []
        for i in range(len(c_ids)):
            temp = self.md.G[c_ids[i]][class_ids[i]].SubSq_obj_list
            if len(temp) < min_regression_samples:
                return 0, [], 0, {}, [], float("inf"), float("inf")
            sq_sets.append(temp)
        D = len(c_ids)
        best_score = D - 1
        best_num_lhs = D - 1
        best_match = []
        best_params = {}
        best_avg_err = float("inf")
        best_epsilon = float("inf")
        t1_arrays = [np.array([s.t1 for s in sq_sets[i]], dtype=np.float64) for i in range(len(sq_sets))]
        sq_lens = [len(s) for s in sq_sets]
        n_sample = max(D, min_regression_samples)
        max_iter = self.max_iter
        round_id = 0
        while round_id <= max_iter:
            round_id += 1
            combination0 = [random.randrange(sq_lens[s_id]) for s_id in range(len(sq_sets))]
            combination0_obj = [sq_sets[s_id][combination0[s_id]] for s_id in range(len(sq_sets))]
            combinations = []
            combination_objs = []
            for _id in range(1, n_sample):
                i0 = random.randrange(sq_lens[0])
                while i0 == combination0[0] or i0 in [c[0] for c in combinations]:
                    i0 = random.randrange(sq_lens[0])
                combinations.append([i0])
                combination_objs.append([sq_sets[0][i0]])
                for id2 in range(1, len(c_ids)):
                    t_reference = combination0_obj[id2].t1 + combination_objs[-1][0].t1 - combination0_obj[0].t1
                    arr = t1_arrays[id2]
                    pos = np.searchsorted(arr, t_reference)
                    if pos == 0:
                        id3 = 0
                    elif pos == len(arr):
                        id3 = len(arr) - 1
                    else:
                        id3 = pos if abs(arr[pos] - t_reference) < abs(arr[pos - 1] - t_reference) else pos - 1
                    combinations[-1].append(id3)
                    combination_objs[-1].append(sq_sets[id2][id3])
            combination_objs = [combination0_obj] + combination_objs
            indep_subsqs = [[x[i] for i in range(len(x) - 1)] for x in combination_objs]
            dep_subsqs = [x[-1] for x in combination_objs]
            try:
                para, t1_col_fit = sample_parameter_from_pair(indep_subsqs, dep_subsqs)
            except Exception:
                continue
            valid_pairs, num_lhs, params, avg_err, epsilon = self.compute_valid_pair(
                c_ids, class_ids, sq_sets, para, t1_col_fit,
            )
            ub = upper_bound_from_valid_pairs(valid_pairs)
            if ub <= best_score:
                continue
            if not valid_pairs or not params:
                continue
            score = len(valid_pairs)
            improved = score > best_score
            update_best = improved or (score == best_score and (epsilon < best_epsilon or avg_err < best_avg_err))
            if update_best:
                best_score = score
                best_match = valid_pairs
                best_num_lhs = num_lhs
                best_params = params
                best_avg_err = avg_err
                best_epsilon = epsilon
                if improved:
                    max_iter = Calc_max_turns(
                        self.confidence_threshold, D, best_score, sq_lens[0], sq_lens[-1],
                    )
                    max_iter = min(self.max_iter, max_iter)
                    if max_iter < 500:
                        max_iter = 500
        supp = best_score / best_num_lhs if best_num_lhs > 0 else 0
        best_lhs_combinations = [x[:-1] for x in best_match]
        return best_score, best_match, supp, best_params, best_lhs_combinations, best_avg_err, best_epsilon






    def find_all_best_motif_match(self, rhs_attribute_list=None, n_workers=4):
        """"""
        if rhs_attribute_list is None:
            c_id_pairs = [(i, j) for i in self.md.G.keys() for j in self.md.G.keys() if i != j]
        else:
            c_id_pairs = [(i, j) for i in self.md.G.keys() for j in self.md.G.keys() if i != j and j in rhs_attribute_list]
        self.motif_pairs = {}
        tasks = []
        for c_ids in c_id_pairs:
            c_id1, c_id2 = c_ids
            for class_id1 in range(len(self.md.G[c_id1])):
                min_lhs = get_min_regression_samples(1, use_t1_only=True)
                if len(self.md.G[c_id1][class_id1].SubSq_obj_list) <= min_lhs:
                    continue
                for class_id2 in range(len(self.md.G[c_id2])):
                    if len(self.md.G[c_id2][class_id2].SubSq_obj_list) / len(self.md.G[c_id1][class_id1].SubSq_obj_list) < self.supp_threshold:
                        continue
                    key = ((c_id1, class_id1), (c_id2, class_id2))
                    tasks.append((key, c_ids, (class_id1, class_id2)))
        for c_id in self.md.G.keys():
            if rhs_attribute_list is not None and c_id not in rhs_attribute_list:
                continue
            for class_id1 in range(len(self.md.G[c_id])):
                min_lhs = get_min_regression_samples(1, use_t1_only=True)
                if len(self.md.G[c_id][class_id1].SubSq_obj_list) <= min_lhs:
                    continue
                for class_id2 in range(len(self.md.G[c_id])):
                    if class_id1 == class_id2:
                        continue
                    if len(self.md.G[c_id][class_id2].SubSq_obj_list) / len(self.md.G[c_id][class_id1].SubSq_obj_list) < self.supp_threshold:
                        continue
                    key = ((c_id, class_id1), (c_id, class_id2))
                    tasks.append((key, (c_id, c_id), (class_id1, class_id2)))
        if not tasks:
            return
        rd_kwargs = dict(
            supp_threshold=self.supp_threshold,
            max_iter=self.max_iter,
            para_model_type=self.para_model_type,
            confidence_threshold=self.confidence_threshold,
            epsilon_rate=self.epsilon_rate,
            max_lhs_len=self.max_lhs_len,
            overlap_tau=getattr(self, "overlap_tau", 0.5),
            overlap_pen_alpha=getattr(self, "overlap_pen_alpha", 0.5),
            n_anchor_workers=getattr(self, "n_anchor_workers", 1),
        )
        n_total = len(tasks)
        print(
            f"[pairing] start  {n_total} pairs  workers={n_workers} "
            f"anchor_workers={rd_kwargs['n_anchor_workers']}",
            flush=True,
        )
        done = 0
        with Pool(processes=n_workers, initializer=_init_worker_motif_match, initargs=(self.md, rd_kwargs)) as pool:
            for key, temp, item_sec in pool.imap_unordered(_timed_motif_pair, tasks):
                self.motif_pairs[key] = temp
                done += 1
                (c1, k1), (c2, k2) = key
                _log_unit_progress("pairing", done, n_total, f"lhs({c1}_{k1})->rhs({c2}_{k2})", item_sec)

    def find_t1_par_co_occurrence(self, mp):
        """"""
        G = self.md.G
        for c_id in G.keys():
            for sqset in G[c_id]:
                sqset.t1_co_occurrence = set()
                sqset.par_co_occurrence = set()
        for pair in mp.keys():
            pair_obj = mp[pair]
            c_id1, class_id1 = pair[0]
            c_id2, class_id2 = pair[1]
            min_t1 = get_min_regression_samples(1, use_t1_only=True)
            if pair_obj.C_phi_t >= min_t1:
                G[c_id1][class_id1].t1_co_occurrence.add((c_id2, class_id2))
            min_all = get_min_regression_samples(1, use_t1_only=False)
            if pair_obj.C_phi >= min_all and pair_obj.supp >= self.supp_threshold:
                G[c_id2][class_id2].par_co_occurrence.add((c_id1, class_id1))
        for c_id in G.keys():
            for sqset in G[c_id]:
                sqset.t1_co_occurrence = sorted(sqset.t1_co_occurrence, key=lambda x: (x[0], x[1]))
                sqset.par_co_occurrence = sorted(sqset.par_co_occurrence, key=lambda x: (x[0], x[1]))
                sqset.par_co_occurrence_set = set(sqset.par_co_occurrence)









    def find_all_valid_lhs_for_rhs(self, RHS, all_motif_pairs, mp):
        """"""
        self.valid_rules = []
        self.NodeList = []
        self._node_id_counter = [0]
        ignore = [RHS]
        for m in all_motif_pairs:
            par_set = getattr(self.md.G[RHS[0]][RHS[1]], "par_co_occurrence_set", None)
            par_coll = self.md.G[RHS[0]][RHS[1]].par_co_occurrence
            rhs_not_in_par = m not in par_set if par_set is not None else m not in par_coll
            if rhs_not_in_par:
                self.node_processing(LHS=[m], RHS=RHS, Father=-1, ignore=ignore + [m])
            else:
                temp = mp[(m, RHS)]
                self.valid_rules.append(
                    ValidRule([m], RHS, temp.C_phi, temp.supp, temp.params, temp.best_lhs_combinations, temp.avg_err, temp.epsilon)
                )
        return self.valid_rules

    def node_processing(self, LHS, RHS, Father, ignore):
        """"""
        if RHS in LHS:
            return
        self._node_id_counter[0] += 1
        current_node_id = self._node_id_counter[0]
        self.NodeList.append(Node(LHS, RHS, Father, ignore, current_node_id))
        c_ids = [L[0] for L in LHS] + [RHS[0]]
        class_ids = [L[1] for L in LHS] + [RHS[1]]
        po = self.mp.get((LHS[0], RHS)) if len(LHS) == 1 else None
        if po is not None:
            C_phi, supp = po.C_phi, po.supp
            params, best_lhs_combinations, avg_err = po.params, po.best_lhs_combinations, po.avg_err
            epsilon = getattr(po, "epsilon", float("inf"))
        elif len(LHS) == 1 and po is None:
            return
        else:
            C_phi, best_match, supp, params, best_lhs_combinations, avg_err, epsilon = self.find_best_motif_match_linear_ransac(
                c_ids, class_ids
            )
        if C_phi >= get_min_regression_samples(len(LHS)) and supp >= self.supp_threshold:
            self.valid_rules.append(ValidRule(LHS, RHS, C_phi, supp, params, best_lhs_combinations, avg_err, epsilon))
            return
        num_lhs = C_phi / supp if supp > 0 else 0
        if num_lhs < get_min_regression_samples(len(LHS)):
            return
        if num_lhs >= get_min_regression_samples(len(LHS)) and supp < self.supp_threshold:
            max_lhs_len = getattr(self, "max_lhs_len", None)
            if max_lhs_len is not None and len(LHS) >= max_lhs_len:
                return
            anchor = LHS[0]
            sqset = self.md.G[anchor[0]][anchor[1]]
            if hasattr(sqset, "t1_co_occurrence"):
                ignore_set = set(ignore)
                m_set = [x for x in sqset.t1_co_occurrence if x not in ignore_set]
                if len(m_set) == 0:
                    return
                if C_phi < get_min_regression_samples(len(LHS) + 1):
                    return
                temp = []
                for m in m_set:
                    temp.append(m)
                    self.node_processing(LHS=LHS + [m], RHS=RHS, Father=current_node_id, ignore=ignore + temp)

_md_mm = None
_rd_kwargs_mm = None
_md = None
_mp = None
_all_motif_pairs = None
_rd_kwargs = None

def _init_worker_motif_match(md_inst, rd_kwargs):
    global _md_mm, _rd_kwargs_mm
    _pin_worker_threads(1)
    _md_mm = md_inst
    _rd_kwargs_mm = rd_kwargs








def _process_one_motif_pair(task):
    """"""
    key, c_ids, class_ids = task
    rd_local = RuleDiscovery(_md_mm, **_rd_kwargs_mm)
    temp = Motif_pair(c_ids, class_ids)
    temp.best_score, temp.best_match, temp.supp, temp.params, temp.best_lhs_combinations, temp.avg_err, temp.epsilon = (
        rd_local.find_best_motif_match_linear_ransac(c_ids, class_ids)
    )
    temp.C_phi = temp.best_score
    n_lhs = len(_md_mm.G[c_ids[0]][class_ids[0]].SubSq_obj_list)
    temp.supp = temp.best_score / n_lhs if n_lhs > 0 else 0
    temp.C_phi_t = temp.best_score
    temp.best_match_t = temp.best_match
    return (key, temp)

def _timed_motif_pair(task):
    t0 = time.perf_counter()
    key, temp = _process_one_motif_pair(task)
    return key, temp, time.perf_counter() - t0

def _init_worker(md_inst, mp_inst, all_pairs, kwargs):
    global _md, _mp, _all_motif_pairs, _rd_kwargs
    _pin_worker_threads(1)
    _md = md_inst
    _mp = mp_inst
    _all_motif_pairs = all_pairs
    _rd_kwargs = kwargs












def _process_one_rhs(rhs):
    """"""
    rd_local = RuleDiscovery(_md, **_rd_kwargs)
    rd_local.mp = _mp
    rules = rd_local.find_all_valid_lhs_for_rhs(RHS=rhs, all_motif_pairs=_all_motif_pairs, mp=_mp)
    return (rhs, rules)

def _timed_rhs(rhs):
    t0 = time.perf_counter()
    rhs, rules = _process_one_rhs(rhs)
    return rhs, rules, time.perf_counter() - t0

def find_all_valid_rules_parallel(md, mp, rd, n_workers=4):
    """"""
    all_rhs_list = []
    for c_id in md.G:
        for class_id in range(len(md.G[c_id])):
            all_rhs_list.append((c_id, class_id))
    if not all_rhs_list:
        return {}
    rd.find_t1_par_co_occurrence(mp)
    all_motif_pairs = list(all_rhs_list)
    rd_kwargs = dict(
        supp_threshold=rd.supp_threshold,
        max_iter=rd.max_iter,
        para_model_type=rd.para_model_type,
        confidence_threshold=rd.confidence_threshold,
        epsilon_rate=rd.epsilon_rate,
        max_lhs_len=getattr(rd, "max_lhs_len", None),
        overlap_tau=getattr(rd, "overlap_tau", 0.5),
        overlap_pen_alpha=getattr(rd, "overlap_pen_alpha", 0.5),
        n_anchor_workers=getattr(rd, "n_anchor_workers", 1),
    )
    valid_rules_dict = {}
    n_total = len(all_rhs_list)
    print(
        f"[rules] start  {n_total} RHS  workers={n_workers} "
        f"anchor_workers={rd_kwargs['n_anchor_workers']}",
        flush=True,
    )
    done = 0
    with Pool(processes=n_workers, initializer=_init_worker, initargs=(md, mp, all_motif_pairs, rd_kwargs)) as pool:
        for rhs, rules, item_sec in pool.imap_unordered(_timed_rhs, all_rhs_list):
            valid_rules_dict[rhs] = rules
            done += 1
            _log_unit_progress("rules", done, n_total, f"rhs({rhs[0]}_{rhs[1]})", item_sec)
    return valid_rules_dict


def _as_dataset_list(datasets):
    if isinstance(datasets, str):
        return [datasets]
    return list(datasets)

def _result_task_dir(dataset_name, task_tag=None):
    """Save mined rules under results/{dataset}/."""
    out_dir = os.path.join(RESULTS_DIR, str(dataset_name))
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def _save_rules_and_md(md, valid_rules_dict, dataset_name, rules_tag, vis_name=None):
    """"""
    out_dir = _result_task_dir(dataset_name, rules_tag)
    rules_path = os.path.join(out_dir, "valid_rules.pkl")
    md_path = os.path.join(out_dir, "motif_discovery.pkl")
    save_instance(valid_rules_dict, rules_path)
    save_instance(md, md_path)
    print(f"[save] rules  {rules_path}", flush=True)
    print(f"[save] motif_discovery  {md_path}", flush=True)
    return md_path

def _write_testing_run_summary(
    md, mp, valid_rules_dict, vis_name, task_id, epsilon_rate, extra_lines=None,
    stage_secs=None, total_sec=None, task_tag=None,
):
    """"""
    out_dir = os.path.join(RESULTS_DIR, "testing", vis_name)
    os.makedirs(out_dir, exist_ok=True)
    lines = [
        f"task_id={task_id}",
        f"dataset={md.dataname}",
        f"epsilon_rate={epsilon_rate}",
        f"epsilon_rate_max={getattr(md, 'epsilon_rate_max', None)}",
        f"window_rate={md.window_rate}",
        f"min_window={getattr(md, 'min_window', None)}",
        f"pair_amp_floor={getattr(md, 'use_amp_floor', None)}",
        f"motif_amp_floor={getattr(md, 'motif_amp_floor', None)}",
        f"use_overlap_error={getattr(md, 'use_overlap_error', None)}",
        f"overlap_tau={getattr(md, 'overlap_tau', None)}",
        f"overlap_pen_alpha={getattr(md, 'overlap_pen_alpha', None)}",
        f"epsilonM={md.epsilonM}",
        f"n_pairs={len(mp) if mp is not None else 0}",
        f"n_rhs_with_rules={len(valid_rules_dict) if valid_rules_dict else 0}",
        f"n_rules={sum(len(v) for v in valid_rules_dict.values()) if valid_rules_dict else 0}",
    ]
    if stage_secs or total_sec is not None:
        lines.extend(["", "timing:"])
        if total_sec is not None:
            lines.append(f"  total={_fmt_dur(total_sec)}")
        for name, sec in (stage_secs or {}).items():
            lines.append(f"  {name}={_fmt_dur(sec)}")
    lines.extend(["", "motifs:"])
    for c_id in sorted(md.G.keys()):
        for sss in md.G[c_id]:
            lams = [s.lambda_range[0] for s in sss.SubSq_obj_list]
            if lams:
                extra_eps = ""
                if getattr(sss, "epsilon_rate", None) is not None:
                    extra_eps = f" eps={float(sss.epsilon_rate):.4g}"
                    method = getattr(sss, "fit_method", None)
                    if method:
                        extra_eps += f" fit={method}"
                    if getattr(sss, "eps_raised", False):
                        extra_eps += (
                            f" RAISED(given={float(sss.epsilon_rate_input):.4g},"
                            f"fit={float(sss.fit_needed_eps):.4g})"
                        )
                lines.append(
                    f"  c{c_id} class={sss.class_id} n={len(lams)} "
                    f"lam[{min(lams):.4g},{max(lams):.4g}]{extra_eps}"
                )
            else:
                lines.append(f"  c{c_id} class={sss.class_id} n=0")
    skipped = list(getattr(md, "skipped_fit_seeds", None) or [])
    lines.extend(["", f"skipped_fit_seeds: {len(skipped)}"])
    for rec in skipped:
        lines.append(
            f"  c{rec.get('c_id')} seeds={rec.get('seeds')} "
            f"given={rec.get('given')} cap={rec.get('cap')} {rec.get('detail', '')}"
        )
    if extra_lines:
        lines.extend(["", *extra_lines])
    summary_text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "run_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary_text)
    _save_skipped_fit_seeds(md, vis_name)
    tag = task_tag or f"task{task_id}"
    pkl_dir = _result_task_dir(md.dataname, tag)
    with open(os.path.join(pkl_dir, "run_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary_text)
    md_path = os.path.join(pkl_dir, "motif_discovery.pkl")
    save_instance(md, md_path)
    print(f"[save] motif_discovery  {md_path}", flush=True)







def run_full_rule_mining_pipeline(
    dataset_name,
    error_type="max",
    n_workers=None,
    rhs_attribute_list=None,
    supp_threshold=None,
    epsilon_rate=None,
    save_rules=True,
    visualize=False,
    overlap_tau=0.5,
    overlap_pen_alpha=0.5,
    n_len_workers=None,
    len_backend="process",
    motif_options=None,
    max_lhs_len=None,
    task_tag="task9",
    n_cols=None,
    n_rows=None,
    n_pair_workers=None,
):
    """"""
    supp_threshold, epsilon_rate = _resolve_dataset_thresholds(dataset_name, supp_threshold, epsilon_rate)
    overlap_pen_alpha = 0.5 if overlap_pen_alpha is None else float(overlap_pen_alpha)
    motif_options = dict(motif_options or {})
    tag = str(task_tag or "task9")
    n_cols, n_rows = _resolve_parallel_axes(
        n_cols=n_cols, n_rows=n_rows, n_workers=n_workers, n_len_workers=n_len_workers,
        default_cols=4, default_rows=1,
    )
    n_workers, n_len_workers = n_cols, n_rows
    pair_w = max(1, int(n_pair_workers if n_pair_workers is not None else n_cols))
    _ensure_row_thread_budget(n_rows)
    
    if n_cols <= 1:
        n_anchor = n_rows
    elif n_cols <= 2:
        n_anchor = max(2, min(int(n_rows), max(2, int(n_rows) // int(n_cols))))
    else:
        n_anchor = min(int(n_rows), 2)
    
    if pair_w > 1:
        n_anchor = 1
    print(
        f"[pipeline] task_tag={tag} min_window=2 pair_amp_floor=True motif_amp_floor=False "
        f"overlap_tau={overlap_tau} overlap_pen_alpha={overlap_pen_alpha} "
        f"epsilon_rate={epsilon_rate} max_lhs_len={max_lhs_len} local_forbidden_matching "
        f"n_cols={n_cols} n_rows={n_rows} pair_workers={pair_w} anchor_workers={n_anchor} "
        f"motif_options={motif_options}",
        flush=True,
    )
    t_run = time.perf_counter()
    t0 = time.perf_counter()
    md = discover_motifs(
        dataset_name, error_type=error_type, n_cols=n_cols, n_rows=n_rows,
        epsilon_rate=epsilon_rate,
        min_window=2, use_amp_floor=False,
        len_backend=len_backend,
        motif_options=motif_options,
    )
    t_motif = time.perf_counter() - t0
    _log_stage_done("motif", t_motif, time.perf_counter() - t_run)
    md.motif_amp_floor = False
    md.use_amp_floor = True
    md.use_overlap_error = True
    md.overlap_tau = float(overlap_tau)
    md.overlap_pen_alpha = overlap_pen_alpha
    rd = RuleDiscovery(
        md=md, supp_threshold=supp_threshold, epsilon_rate=epsilon_rate,
        overlap_tau=overlap_tau, overlap_pen_alpha=overlap_pen_alpha,
        n_anchor_workers=n_anchor,
    )
    if max_lhs_len is not None:
        rd.max_lhs_len = int(max_lhs_len)
    elif getattr(md, "m", 0) > 1:
        rd.max_lhs_len = 1
    t0 = time.perf_counter()
    rd.find_all_best_motif_match(rhs_attribute_list=rhs_attribute_list, n_workers=pair_w)
    mp = rd.motif_pairs
    rd.mp = mp
    t_pair = time.perf_counter() - t0
    _log_stage_done("pairing", t_pair, time.perf_counter() - t_run)
    t0 = time.perf_counter()
    valid_rules_dict = find_all_valid_rules_parallel(md, mp, rd, n_workers=pair_w)
    t_rules = time.perf_counter() - t0
    _log_stage_done("rules", t_rules, time.perf_counter() - t_run)
    vis_name = f"{dataset_name}_{tag}"
    t0 = time.perf_counter()
    print("[visualize] start  save pkl / plots / summary", flush=True)
    if save_rules:
        _save_rules_and_md(md, valid_rules_dict, dataset_name, tag, vis_name)
    if visualize:
        print("[visualize] plotting is disabled", flush=True)
    extra = [
        f"local_forbidden_matching=True",
        f"overlap_pen_alpha={overlap_pen_alpha}",
        f"max_lhs_len={getattr(rd, 'max_lhs_len', None)}",
        f"n_cols={n_cols}",
        f"n_rows={n_rows}",
        f"n_pair_workers={pair_w}",
        f"n_anchor_workers={getattr(rd, 'n_anchor_workers', 1)}",
        f"motiflet_row_parallel_min_n={MOTIFLET_ROW_PARALLEL_MIN_N}",
    ]
    t_vis = time.perf_counter() - t0
    motif_sub = dict(getattr(md, "_last_motif_sub_secs", {}) or {})
    stage_secs = {
        "motif": t_motif,
        "motif_seed": float(motif_sub.get("motif_seed", 0.0) or 0.0),
        "motif_fit": float(motif_sub.get("motif_fit", 0.0) or 0.0),
        "motif_double": float(motif_sub.get("motif_double", 0.0) or 0.0),
        "pairing": t_pair,
        "rules": t_rules,
        "visualize": t_vis,
    }
    total_sec = time.perf_counter() - t_run
    _write_testing_run_summary(
        md, mp, valid_rules_dict, vis_name, 9, epsilon_rate, extra_lines=extra,
        stage_secs=stage_secs, total_sec=total_sec, task_tag=tag,
    )
    _log_stage_done("visualize", t_vis, total_sec)
    _log_run_done(total_sec, stage_secs)
    
    md._last_stage_secs = stage_secs
    md._last_total_sec = total_sec
    return md, mp, valid_rules_dict


def mine_rules(dataset_name, task_tag=None, **kwargs):
    """Mine SubD rules."""
    kwargs = dict(kwargs)
    kwargs.setdefault("visualize", False)
    kwargs.setdefault("save_rules", True)
    return run_full_rule_mining_pipeline(
        dataset_name, task_tag=task_tag or "task9", **kwargs,
    )


if __name__ == "__main__":
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "GPS"
    mine_rules(dataset_name)
