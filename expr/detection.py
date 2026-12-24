# -*- coding: utf-8 -*-
"""Anomaly detection with Motiflets-SubD v2 scores (before DL fusion)."""
from __future__ import annotations

import os
import sys

_EXPR_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_EXPR_DIR)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if _EXPR_DIR not in sys.path:
    sys.path.insert(0, _EXPR_DIR)
CURRENT_DIR = _ROOT

import pickle
import time

import numpy as np

from utils import load_subd_dataframe, resolve_dataset_csv

DATA_DIR = os.path.join(CURRENT_DIR, "data")
RESULTS_DIR = os.path.join(CURRENT_DIR, "results")
DET_ROOT = os.path.join(RESULTS_DIR, "detection")

SOURCE_DATASET = "wave_train"
DETECT_DATASET = "wave_test"
TASK_TAG = 9

N_WORKERS = 4
N_LEN_WORKERS = 4
APPLY_EPSILON_RATE = 0.55

SUBD_SMOOTH_WIN = 41

DATASET_SPECS = {
    "wave": {
        "source": "wave_train",
        "detect": "wave_test",
        "raw_dir": os.path.join(DATA_DIR, "wave"),
        "train_file": "wave_TRAIN.csv",
        "test_file": "wave_TEST.csv",
        "label_file": "label.csv",
        "columns": ["latitude", "longitude", "mean_wave_period"],
        "interp_cols": ["mean_wave_period"],
        "task_tag": 9,
        "apply_epsilon": 0.55,
    },
    "VALVE": {
        "source": "VALVE_train",
        "detect": "VALVE_test",
        "raw_dir": os.path.join(DATA_DIR, "VALVE"),
        "train_file": "VALVE_TRAIN.csv",
        "test_file": "VALVE_TEST.csv",
        "label_file": "label.csv",
        "columns": None,
        "interp_cols": [],
        "task_tag": 9,
        "apply_epsilon": 0.45,
    },
    "SMAP": {
        "source": "SMAP_train",
        "detect": "SMAP_test",
        "raw_dir": os.path.join(DATA_DIR, "SMAP"),
        "train_file": "SMAP_TRAIN.csv",
        "test_file": "SMAP_TEST.csv",
        "label_file": "label.csv",
        "columns": None,
        "interp_cols": [],
        "task_tag": 9,
        "apply_epsilon": 0.50,
    },
}


def det_dir(dataset_name):
    """One result directory per dataset so runs do not overwrite each other."""
    path = os.path.join(DET_ROOT, str(dataset_name))
    os.makedirs(path, exist_ok=True)
    return path


def get_spec(dataset_name):
    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"unknown detection dataset: {dataset_name}; choices {list(DATASET_SPECS)}")
    return DATASET_SPECS[dataset_name]


def prepare_dataset_csvs(dataset_name, force=False):
    """Ensure TRAIN/TEST CSVs can be read. Series stay in data/<dataset>/."""
    spec = get_spec(dataset_name)
    source, detect = spec["source"], spec["detect"]
    train_out = resolve_dataset_csv(source, DATA_DIR)
    test_out = resolve_dataset_csv(detect, DATA_DIR)
    if (not force) and os.path.isfile(train_out) and os.path.isfile(test_out):
        print(f"[detection:{dataset_name}] using {train_out} / {test_out}", flush=True)
        return train_out, test_out
    _h1, train_arr, _ = load_subd_dataframe(source, DATA_DIR)
    _h2, test_arr, _ = load_subd_dataframe(detect, DATA_DIR)
    print(
        f"[detection:{dataset_name}] series {train_out} {train_arr.shape}, "
        f"{test_out} {test_arr.shape}",
        flush=True,
    )
    return train_out, test_out


def load_dataset_arrays(dataset_name):
    prepare_dataset_csvs(dataset_name)
    spec = get_spec(dataset_name)
    _h1, train, _ = load_subd_dataframe(spec["source"], DATA_DIR)
    _h2, test, _ = load_subd_dataframe(spec["detect"], DATA_DIR)
    return train, test


def _empirical_cdf_map(train_scores, test_scores):
    """Map scores to [0, 1] with the train empirical CDF so train and test residual scales stay closer."""
    tr = np.asarray(train_scores, dtype=np.float64).ravel()
    te = np.asarray(test_scores, dtype=np.float64).ravel()
    tr = tr[np.isfinite(tr)]
    if tr.size == 0:
        return np.zeros_like(te), np.zeros_like(te)
    tr_sorted = np.sort(tr)
    tr_cdf = np.searchsorted(tr_sorted, tr, side="right") / float(tr_sorted.size)
    te_cdf = np.searchsorted(tr_sorted, te, side="right") / float(tr_sorted.size)
    return tr_cdf, te_cdf


def _smooth_max(scores, win=SUBD_SMOOTH_WIN):
    """Local-window max: spread a spike on an anomalous subsequence into a steadier segment."""
    x = np.asarray(scores, dtype=np.float64).ravel()
    w = int(win or 1)
    if w <= 1 or x.size == 0:
        return x.copy()
    w = min(w, max(1, x.size))
    if w % 2 == 0:
        w += 1
    pad = w // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    from numpy.lib.stride_tricks import sliding_window_view

    return sliding_window_view(xp, w).max(axis=1)


def _rules_ready(dataset=SOURCE_DATASET, task_tag=TASK_TAG):
    import rule_apply as ra

    tag = f"task{task_tag}" if not str(task_tag).startswith("task") else str(task_tag)
    rules = ra._resolve_rules_pkl(dataset, tag)
    motif = ra._resolve_motif_pkl(dataset, tag)
    return os.path.isfile(rules) and os.path.isfile(motif), rules, motif


def _task_tag_name(task_tag=None):
    tag = TASK_TAG if task_tag is None else task_tag
    return tag, f"task{tag}" if not str(tag).startswith("task") else str(tag)


def mine_subd(
    dataset_name="wave",
    n_workers=N_WORKERS,
    n_len_workers=N_LEN_WORKERS,
    force=False,
):
    """Mine Motiflets-SubD rules on the dataset train series."""
    prepare_dataset_csvs(dataset_name)
    spec = get_spec(dataset_name)
    source = spec["source"]
    _tid, task_tag_name = _task_tag_name(spec.get("task_tag", TASK_TAG))
    ready, rules, motif = _rules_ready(source, task_tag=task_tag_name)
    if ready and not force:
        print(f"[detection:{dataset_name}] SubD rules exist {rules}", flush=True)
        return rules
    motif_n_jobs = max(1, int(os.environ.get("MOTIF_NJOBS", str(n_len_workers or 1))))
    print(
        f"[detection:{dataset_name}] mine SubD source={source} "
        f"n_workers={n_workers} len_workers={n_len_workers} motif_n_jobs={motif_n_jobs}",
        flush=True,
    )
    from rule_discovery import run_full_rule_mining_pipeline

    run_full_rule_mining_pipeline(
        source,
        error_type="max",
        n_workers=max(1, int(n_workers)),
        n_len_workers=max(1, int(n_len_workers)),
        len_backend="thread",
        visualize=False,
        save_rules=True,
        motif_options={"n_jobs": motif_n_jobs},
        task_tag=task_tag_name,
    )
    ready, rules, motif = _rules_ready(source, task_tag=task_tag_name)
    if not ready:
        raise FileNotFoundError(
            f"SubD still missing valid_rules.pkl after mining ({source}/{task_tag_name})"
        )
    return rules


def _apply_complete_on(
    dataset,
    source=SOURCE_DATASET,
    task_tag=TASK_TAG,
    n_workers=4,
    n_len_workers=1,
    epsilon_rate=APPLY_EPSILON_RATE,
):
    """Apply rules mined on source to the full dataset series. Return the combined prediction and the raw data."""
    import rule_apply as ra
    from imputation import (
        _bind_missing_frame,
        apply_complete_rules,
        combine_complete_predictions,
        score_complete_rules,
    )

    tag = f"task{task_tag}" if not str(task_tag).startswith("task") else str(task_tag)
    rules_pkl = ra._resolve_rules_pkl(source, tag)
    motif_pkl = ra._resolve_motif_pkl(source, tag)
    rules = ra.load_instance(rules_pkl)
    try:
        selected = ra.select_rules(rules, rule_rhs=None, rule_index=None)
    except ValueError as exc:
        if "no rules" not in str(exc).lower():
            raise
        print(f"[detection] {dataset}: valid_rules is empty, skip apply", flush=True)
        md = ra.load_instance(motif_pkl)
        _bind_missing_frame(md, dataset)
        data = np.asarray(md.db, dtype=np.float64)
        pred = np.full_like(data, np.nan, dtype=np.float64)
        return data, pred, {}
    md = ra.load_instance(motif_pkl)
    _bind_missing_frame(md, dataset)
    use_amp_floor = bool(getattr(md, "use_amp_floor", True))
    cfg = {
        "dataset": dataset,
        "epsilon_rate": float(epsilon_rate) if epsilon_rate is not None else None,
        "use_amp_floor": use_amp_floor,
    }
    md.n_len_workers = max(1, int(n_len_workers or 1))
    md.len_backend = "thread"
    n_workers = max(1, min(int(n_workers or 1), max(1, len(selected))))
    print(
        f"[detection] apply SubD {source}->{dataset} rules={len(selected)} "
        f"workers={n_workers} len_workers={md.n_len_workers} epsilon_rate={cfg['epsilon_rate']}",
        flush=True,
    )
    t0 = time.perf_counter()
    results = apply_complete_rules(md, selected, cfg, n_workers)["by_id"]
    print(f"[detection] apply {dataset} done {time.perf_counter() - t0:.1f}s", flush=True)
    data = score_complete_rules(md, results, use_amp_floor)
    combined = combine_complete_predictions(data, results, conflict_ratio=0.5, mode="cluster_accuracy")
    return data, combined, results


def _mad_residual_scores(
    train_data, train_pred, data, pred,
    agg="mean",
    smooth_win=SUBD_SMOOTH_WIN,
):
    """v2 residual: scale by the train covered-point residual MAD, then aggregate columns and smooth in time."""
    train_data = np.asarray(train_data, dtype=np.float64)
    train_pred = np.asarray(train_pred, dtype=np.float64)
    data = np.asarray(data, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    n, m = data.shape
    scales = []
    for j in range(m):
        cover = np.isfinite(train_data[:, j]) & np.isfinite(train_pred[:, j])
        res = np.abs(train_data[cover, j] - train_pred[cover, j]) if cover.any() else np.array([1.0])
        med = float(np.median(res)) if res.size else 0.0
        mad = float(np.median(np.abs(res - med))) * 1.4826 if res.size else 1.0
        if not np.isfinite(mad) or mad < 1e-12:
            mad = float(np.std(res)) if res.size else 1.0
        if not np.isfinite(mad) or mad < 1e-12:
            mad = 1.0
        scales.append(mad)

    def _one(arr, pr):
        nn = arr.shape[0]
        cols = []
        cover_n = np.zeros(nn, dtype=np.float64)
        for j in range(m):
            cover = np.isfinite(arr[:, j]) & np.isfinite(pr[:, j])
            cover_n += cover.astype(np.float64)
            ce = np.full(nn, np.nan, dtype=np.float64)
            if cover.any():
                ce[cover] = np.abs(arr[cover, j] - pr[cover, j]) / scales[j]
            cols.append(ce)
        C = np.stack(cols, axis=1)
        if agg == "max":
            with np.errstate(all="ignore"):
                err = np.nanmax(C, axis=1)
            err = np.where(np.isfinite(err), err, 0.0)
        elif agg == "rms":
            with np.errstate(all="ignore"):
                err = np.sqrt(np.nanmean(C ** 2, axis=1))
            err = np.where(np.isfinite(err), err, 0.0)
        else:
            valid = np.isfinite(C)
            cnt = valid.sum(axis=1)
            filled = np.where(valid, C, 0.0)
            with np.errstate(invalid="ignore"):
                err = np.divide(filled.sum(axis=1), cnt, out=np.zeros(nn), where=cnt > 0)
        err = np.where(cover_n > 0, err, 0.0)
        err = _smooth_max(err, smooth_win)
        return err, float((cover_n > 0).mean())

    train_err, train_cover = _one(train_data, train_pred)
    test_err, test_cover = _one(data, pred)
    train_score, test_score = _empirical_cdf_map(train_err, test_err)
    return train_score, test_score, train_cover, test_cover, train_err, test_err, scales


def _load_subd_pred_cache(dataset_name):
    """Prefer saved apply predictions so rescoring does not remine or reapply rules."""
    pkl = os.path.join(det_dir(dataset_name), "subd_scores_v2.pkl")
    if not os.path.isfile(pkl):
        return None
    with open(pkl, "rb") as f:
        payload = pickle.load(f)
    if "train_pred" not in payload or "test_pred" not in payload:
        return None
    return payload


def subd_anomaly_scores(
    dataset_name="wave",
    n_workers=N_WORKERS,
    n_len_workers=N_LEN_WORKERS,
    force_mine=False,
    epsilon_rate=None,
    force_rescore=False,
    smooth_win=SUBD_SMOOTH_WIN,
):
    """Rule anomaly scores: train residual MAD, smoothing, and the train CDF."""
    spec = get_spec(dataset_name)
    source, detect = spec["source"], spec["detect"]
    task_tag, task_tag_name = _task_tag_name(spec.get("task_tag", TASK_TAG))
    if epsilon_rate is None:
        epsilon_rate = float(spec.get("apply_epsilon", APPLY_EPSILON_RATE))
    out_dir = det_dir(dataset_name)
    cache_npz = os.path.join(out_dir, "subd_scores_v2.npz")
    cache_pkl = os.path.join(out_dir, "subd_scores_v2.pkl")

    if (not force_mine) and (not force_rescore) and os.path.isfile(cache_npz):
        blob = np.load(cache_npz)
        payload = {
            "train_score": blob["train_score"],
            "test_score": blob["test_score"],
            "train_cover": float(blob["train_cover"][0]) if "train_cover" in blob.files else float("nan"),
            "test_cover": float(blob["test_cover"][0]) if "test_cover" in blob.files else float("nan"),
            "scale": float(blob["scale"][0]) if "scale" in blob.files else float("nan"),
            "score_version": "v2",
        }
        print(f"[detection:{dataset_name}] load SubD v2 scores {cache_npz}", flush=True)
        return payload["train_score"], payload["test_score"], payload
    if (not force_mine) and (not force_rescore) and os.path.isfile(cache_pkl):
        with open(cache_pkl, "rb") as f:
            payload = pickle.load(f)
        print(f"[detection:{dataset_name}] load SubD v2 scores {cache_pkl}", flush=True)
        return payload["train_score"], payload["test_score"], payload

    cached = None if force_mine else _load_subd_pred_cache(dataset_name)
    if cached is not None:
        train_pred = np.asarray(cached["train_pred"], dtype=np.float64)
        test_pred = np.asarray(cached["test_pred"], dtype=np.float64)
        train_data, test_data = load_dataset_arrays(dataset_name)
        print(
            f"[detection:{dataset_name}] reuse existing SubD predictions",
            flush=True,
        )
    else:
        mine_subd(
            dataset_name, n_workers=n_workers, n_len_workers=n_len_workers,
            force=force_mine,
        )
        train_data, train_pred, _ = _apply_complete_on(
            source, source=source, task_tag=task_tag,
            n_workers=n_workers, n_len_workers=n_len_workers, epsilon_rate=epsilon_rate,
        )
        test_data, test_pred, _ = _apply_complete_on(
            detect, source=source, task_tag=task_tag,
            n_workers=n_workers, n_len_workers=n_len_workers, epsilon_rate=epsilon_rate,
        )

    (
        train_score, test_score, train_cover, test_cover,
        train_err, test_err, scales,
    ) = _mad_residual_scores(
        train_data, train_pred, test_data, test_pred,
        agg="mean", smooth_win=smooth_win,
    )
    scale = float(np.mean(scales)) if scales else 1.0

    payload = {
        "train_score": train_score,
        "test_score": test_score,
        "train_cover": train_cover,
        "test_cover": test_cover,
        "scale": scale,
        "train_pred": train_pred,
        "test_pred": test_pred,
        "train_err_raw": train_err,
        "test_err_raw": test_err,
        "score_version": "v2",
        "smooth_win": int(smooth_win),
    }
    np.savez(
        cache_npz,
        train_score=train_score,
        test_score=test_score,
        train_cover=np.array([train_cover]),
        test_cover=np.array([test_cover]),
        scale=np.array([scale]),
    )
    with open(cache_pkl, "wb") as f:
        pickle.dump(payload, f)
    np.save(os.path.join(out_dir, "subd_test_score_v2.npy"), test_score)
    print(
        f"[detection:{dataset_name}] SubD v2 cover train={train_cover:.3f} "
        f"test={test_cover:.3f} scale={scale:.4g}",
        flush=True,
    )
    return train_score, test_score, payload


def run_detection(
    dataset_name="wave",
    n_workers=N_WORKERS,
    n_len_workers=N_LEN_WORKERS,
    force_mine=False,
    epsilon_rate=None,
    force_rescore=False,
    smooth_win=SUBD_SMOOTH_WIN,
):
    """Mine/apply SubD and write v2 anomaly scores. No DL fusion and no metric table."""
    prepare_dataset_csvs(dataset_name)
    spec = get_spec(dataset_name)
    if epsilon_rate is None:
        epsilon_rate = float(spec.get("apply_epsilon", APPLY_EPSILON_RATE))
    rule_train, rule_test, _ = subd_anomaly_scores(
        dataset_name,
        n_workers=n_workers,
        n_len_workers=n_len_workers,
        force_mine=force_mine,
        epsilon_rate=epsilon_rate,
        force_rescore=force_rescore,
        smooth_win=smooth_win,
    )
    out_dir = det_dir(dataset_name)
    rule_path = os.path.join(out_dir, "scores_SubD_v2.npz")
    np.savez(rule_path, train=rule_train, test=rule_test)
    print(f"[detection:{dataset_name}] scores SubD -> {rule_path}", flush=True)
    return rule_path


def run(dataset_name="wave", **kwargs):
    """Score one dataset with SubD."""
    return run_detection(dataset_name, **kwargs)


if __name__ == "__main__":
    run("wave")
