# -*- coding: utf-8 -*-
"""Classification experiments using Motiflets-SubD (task9)."""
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

import os
import pickle
import time
from multiprocessing import Pool

import numpy as np

import rule_apply as ra
import rule_discovery as rdmod
from utils import resolve_dataset_csv

CURRENT_DIR = _ROOT
DATA_DIR = os.path.join(CURRENT_DIR, "data")
RESULTS_DIR = os.path.join(CURRENT_DIR, "results", "classification")

DATASETS = ["Lighting7", "Coffee", "Trace"]

_CLS2 = {}


def load_labeled_series(path):
    """Read a classification CSV. Column 0 is the label; the rest is one series. Skip the header."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = [p.strip() for p in line.strip().split(",") if p.strip() != ""]
            if not parts:
                continue
            rows.append([float(p) for p in parts])
    if not rows:
        raise ValueError(f"{path} has no data rows")
    return np.asarray(rows, dtype=np.float64)

def dataset_paths(name):
    folder = os.path.join(DATA_DIR, name)
    return (
        os.path.join(folder, f"{name}_TRAIN.csv"),
        os.path.join(folder, f"{name}_TEST.csv"),
    )

def class_order_of(*tables):
    labels = np.concatenate([table[:, 0] for table in tables if len(table)])
    return [float(x) for x in np.unique(labels)]

def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def _seed_dir(dataset, backend="motiflets"):
    """Motiflets stay in the dataset folder. Other seed miners use their own subdirectory."""
    name = str(backend or "motiflets").lower()
    base = os.path.join(RESULTS_DIR, dataset)
    if name in ("", "motiflets", "motiflet"):
        return base
    return os.path.join(base, name)

def load_rules(dataset, backend="motiflets"):
    """valid_rules.pkl is {key: [rule, ...]}. When the key is a tuple, item 2 is the rule class."""
    path = os.path.join(_seed_dir(dataset, backend), "valid_rules.pkl")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"prepare the rule file first {path}")
    payload = _load_pickle(path)
    if not isinstance(payload, dict):
        raise TypeError(f"{path} should be a dict")
    return payload

def rule_class(key):
    if isinstance(key, tuple) and len(key) >= 2:
        return float(key[1])
    return float(key)

def _motif_path(dataset, key, backend="motiflets"):
    base = _seed_dir(dataset, backend)
    single = os.path.join(base, "motif_discovery.pkl")
    if os.path.isfile(single):
        return single
    if isinstance(key, tuple) and len(key) >= 2:
        named = os.path.join(base, "motif_res", f"{int(key[0])}_{int(key[1])}.pkl")
        if os.path.isfile(named):
            return named
    raise FileNotFoundError(f"{dataset} missing motif_discovery.pkl or motif_res")

def _restore_series(md, saved):
    md.db, md.n, md.m = saved

def ensure_classification_csvs(datasets=None):
    """Raw files have no header. Add one so rule scoring and the classifiers can read them."""
    datasets = list(datasets or DATASETS)
    for name in datasets:
        folder = os.path.join(DATA_DIR, name)
        for split in ("TRAIN", "TEST"):
            src = os.path.join(folder, f"{name}_{split}")
            dst = os.path.join(folder, f"{name}_{split}.csv")
            if os.path.isfile(dst) and os.path.getsize(dst) > 0:
                continue
            if not os.path.isfile(src):
                raise FileNotFoundError(src)
            with open(src, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
            if not lines:
                raise ValueError(f"{src} is empty")
            n_feat = len(lines[0].split(",")) - 1
            header = "label," + ",".join(f"t{i}" for i in range(n_feat))
            with open(dst, "w", encoding="utf-8", newline="\n") as f:
                f.write(header + "\n")
                f.write("\n".join(lines) + "\n")
            print(f"[cls] csv {dst} rows={len(lines)}", flush=True)

def _sample_series(table, sample_num, seed=0):
    """Draw several train series per class. Use all of them when there are too few."""
    rng = np.random.default_rng(seed)
    chosen = []
    for lab in np.unique(table[:, 0]):
        idx = np.flatnonzero(table[:, 0] == lab)
        take = min(int(sample_num), int(idx.size))
        pick = np.sort(rng.choice(idx, size=take, replace=False))
        for i in pick.tolist():
            chosen.append((int(i), float(lab), table[int(i), 1:]))
    return chosen

def _write_series_csv(path, series):
    series = np.asarray(series, dtype=np.float64).ravel()
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("v\n")
        for value in series:
            f.write(f"{float(value):.8g}\n")

def _flatten_rules(valid_rules_dict):
    rules = []
    for rule_list in (valid_rules_dict or {}).values():
        rules.extend(list(rule_list or []))
    return rules

def mine_one_series(
    dataset, sample_id, label, series, n_workers=4, epsilon_rate=1.0,
    motif_backend="motiflets", n_rows=1,
):
    """Mine shapes on one series, then find same-column subsequence rules. motif_backend picks the seed shapes."""
    temp_name = f"cls_{dataset}_{int(sample_id)}"
    csv_path = resolve_dataset_csv(temp_name, DATA_DIR)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    _write_series_csv(csv_path, series)
    try:
        md = rdmod.discover_motifs(
            temp_name, error_type="max", n_cols=1, n_rows=int(n_rows),
            epsilon_rate=epsilon_rate, use_amp_floor=False, len_backend="thread",
            motif_backend=motif_backend,
        )
        md.motif_amp_floor = False
        md.use_amp_floor = True
        md.use_overlap_error = True
        md.overlap_tau = 0.5
        md.overlap_pen_alpha = 0.5
        finder = rdmod.RuleDiscovery(
            md=md, supp_threshold=0.6, epsilon_rate=epsilon_rate,
            overlap_tau=0.5, overlap_pen_alpha=0.5, n_anchor_workers=1,
            max_lhs_len=1,
        )
        finder.find_all_best_motif_match(rhs_attribute_list=[0], n_workers=int(n_workers))
        mp = finder.motif_pairs
        finder.mp = mp
        for key, pair in mp.items():
            print(
                f"[cls] pair {key} C_phi={pair.C_phi} supp={pair.supp:.3f}",
                flush=True,
            )
        found = rdmod.find_all_valid_rules_parallel(md, mp, finder, n_workers=int(n_workers))
        return md, _flatten_rules(found)
    finally:
        if os.path.isfile(csv_path):
            os.remove(csv_path)

def mine_classification_rules(
    datasets=None, sample_num=20, n_workers=4, epsilon_rate=1.0,
    motif_backend="motiflets", n_rows=1,
):
    """Mine datasets one by one. Reuse a result that already exists."""
    datasets = list(datasets or DATASETS)
    ensure_classification_csvs(datasets)
    for dataset in datasets:
        train_path, _test_path = dataset_paths(dataset)
        train = load_labeled_series(train_path)
        samples = _sample_series(train, sample_num, seed=0)
        out_dir = _seed_dir(dataset, motif_backend)
        motif_dir = os.path.join(out_dir, "motif_res")
        os.makedirs(motif_dir, exist_ok=True)
        rules_path = os.path.join(out_dir, "valid_rules.pkl")
        seen_path = os.path.join(out_dir, "mined_keys.pkl")
        rules = _load_pickle(rules_path) if os.path.isfile(rules_path) else {}
        seen = set(_load_pickle(seen_path)) if os.path.isfile(seen_path) else set()
        print(
            f"[cls] mine {dataset} backend={motif_backend} samples={len(samples)} "
            f"rules={len(rules)} seen={len(seen)}",
            flush=True,
        )
        for order, (sample_id, label, series) in enumerate(samples, 1):
            key = (int(sample_id), int(label))
            motif_path = os.path.join(motif_dir, f"{key[0]}_{key[1]}.pkl")
            if key in seen or (key in rules and os.path.isfile(motif_path)):
                print(f"[cls] {dataset} {order}/{len(samples)} skip {key}", flush=True)
                continue
            t0 = time.perf_counter()
            md, rule_list = mine_one_series(
                dataset, sample_id, label, series,
                n_workers=n_workers, epsilon_rate=epsilon_rate,
                motif_backend=motif_backend, n_rows=n_rows,
            )
            seen.add(key)
            with open(seen_path, "wb") as f:
                pickle.dump(seen, f, protocol=pickle.HIGHEST_PROTOCOL)
            if not rule_list:
                print(
                    f"[cls] {dataset} {order}/{len(samples)} {key} no rules "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
                continue
            with open(motif_path, "wb") as f:
                pickle.dump(md, f, protocol=pickle.HIGHEST_PROTOCOL)
            rules[key] = rule_list
            with open(rules_path, "wb") as f:
                pickle.dump(rules, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(
                f"[cls] {dataset} {order}/{len(samples)} {key} rules={len(rule_list)} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
        print(f"[cls] mine done {dataset} keys={len(rules)}", flush=True)
    return datasets

def _bind_full_series(md, series):
    """Tile one classification series onto every column the rules read."""
    series = np.asarray(series, dtype=np.float64).ravel()
    m = max(int(getattr(md, "m", 1) or 1), 1)
    saved = (md.db, int(md.n), int(md.m))
    md.db = np.repeat(series[:, None], m, axis=1)
    md.n = int(series.size)
    md.m = int(m)
    return saved

def _fit_score(series, pred):
    """Higher when the combined prediction is closer and covers more. Uncovered scores 0."""
    obs = np.asarray(series, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    n = int(obs.size)
    if pred.size < n:
        padded = np.full(n, np.nan, dtype=np.float64)
        padded[: pred.size] = pred
        pred = padded
    cover = np.isfinite(pred[:n]) & np.isfinite(obs)
    if not np.any(cover):
        return 0.0
    finite = obs[np.isfinite(obs)]
    q1, q3 = np.quantile(finite, [0.25, 0.75]) if finite.size else (0.0, 1.0)
    scale = float(q3 - q1)
    if scale < 1e-12:
        scale = float(np.std(finite)) if finite.size else 1.0
    if scale < 1e-12:
        scale = 1.0
    mae = float(np.mean(np.abs(obs[cover] - pred[:n][cover])))
    return float(np.mean(cover)) * max(0.0, 1.0 - mae / scale)

def _rules_by_class(rules):
    grouped = {}
    for key, rule_list in rules.items():
        if not rule_list:
            continue
        grouped.setdefault(rule_class(key), []).append((key, list(rule_list)))
    return grouped

def _apply_source(md, rule_list, series, epsilon_rate):
    """Apply one train series rules to the target series. Return the series and each rule prediction."""
    import imputation as imp

    saved = _bind_full_series(md, series)
    try:
        md.n_len_workers = 1
        md.len_backend = "thread"
        results = {}
        use_amp = bool(getattr(md, "use_amp_floor", True))
        for i, rule in enumerate(rule_list):
            rate = ra._default_epsilon_rate(md, rule, getattr(md, "dataname", ""), epsilon_rate)
            hits = ra.apply_rule(
                md, rule, rate, use_amp_floor=use_amp,
                n_len_workers=1, len_backend="thread",
            )
            ra._label_hits(hits, i)
            results[i] = {"rule_id": i, "rule": rule, "hits": hits}
        data = imp.score_complete_rules(md, results, use_amp)
        return np.asarray(data, dtype=np.float64), results
    finally:
        _restore_series(md, saved)

def _curve_parts(series, pred):
    """Coverage, MAE on the covered span, and fit score. Uncovered error is -1."""
    obs = np.asarray(series, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    n = int(obs.size)
    if pred.size < n:
        padded = np.full(n, np.nan, dtype=np.float64)
        padded[: pred.size] = pred
        pred = padded
    cover_mask = np.isfinite(pred[:n]) & np.isfinite(obs)
    cover = float(np.mean(cover_mask)) if n else 0.0
    if not np.any(cover_mask):
        return cover, -1.0, 0.0
    finite = obs[np.isfinite(obs)]
    q1, q3 = np.quantile(finite, [0.25, 0.75]) if finite.size else (0.0, 1.0)
    scale = float(q3 - q1)
    if scale < 1e-12:
        scale = float(np.std(finite)) if finite.size else 1.0
    if scale < 1e-12:
        scale = 1.0
    mae = float(np.mean(np.abs(obs[cover_mask] - pred[:n][cover_mask])))
    score = cover * max(0.0, 1.0 - mae / scale)
    return cover, mae, score

def source_match_stats(md, rule_list, series, epsilon_rate):
    """One apply pass records coverage and error under both the strict and relaxed gates."""
    import imputation as imp

    data, results = _apply_source(md, rule_list, series, epsilon_rate)
    preds = imp._predictions_by_column(results).get(0, [])
    needed = []
    n_pass = 0
    for pred in preds:
        if not pred.get("passed"):
            continue
        n_pass += 1
        val = pred.get("needed_eps", float("inf"))
        try:
            val = float(val)
        except (TypeError, ValueError):
            val = float("inf")
        if np.isfinite(val):
            needed.append(val)
    scale = imp._robust_scale(data[:, 0])
    n = int(data.shape[0])
    stats = [float(len(preds)), float(n_pass), float(np.median(needed)) if needed else -1.0]
    for rel in (0.35, 1.0):
        curve = imp._combine_column_scheme2(n, preds, 0.5, scale, rel_limit=rel)
        stats.extend(_curve_parts(series, curve))
    return np.asarray(stats, dtype=np.float64)

def _source_list(grouped, order):
    sources = []
    for lab in order:
        for key, rule_list in grouped.get(float(lab), []):
            sources.append((key, float(lab), rule_list))
    return sources

def _cls2_stats_init(dataset, sources, epsilon_rate, backend="motiflets"):
    cache = {}
    packed = []
    for key, lab, rule_list in sources:
        if key not in cache:
            cache[key] = _load_pickle(_motif_path(dataset, key, backend))
        packed.append((key, lab, rule_list))
    _CLS2["sources"] = packed
    _CLS2["eps"] = float(epsilon_rate)
    _CLS2["md"] = cache

def _cls2_stats_one(series):
    rows = []
    for key, _lab, rule_list in _CLS2["sources"]:
        rows.append(source_match_stats(_CLS2["md"][key], rule_list, series, _CLS2["eps"]))
    if not rows:
        return np.zeros((0, 9), dtype=np.float64)
    return np.vstack(rows)

def collect_source_stats(dataset, epsilon_rate=1.0, n_workers=4, split="test", backend="motiflets"):
    """Record coverage and error per test series and train rule source so later scoring skips re-apply."""
    train_path, test_path = dataset_paths(dataset)
    train = load_labeled_series(train_path)
    test = load_labeled_series(test_path)
    table = train if split == "train" else test
    rules = load_rules(dataset, backend)
    grouped = _rules_by_class(rules)
    order = class_order_of(train, test)
    sources = _source_list(grouped, order)
    print(
        f"[cls2] stats {dataset} {backend} {split} sources={len(sources)} rows={len(table)}",
        flush=True,
    )
    series_rows = [row[1:].copy() for row in table]
    workers = int(n_workers)
    blocks = []
    if workers <= 1 or len(series_rows) <= 1:
        _cls2_stats_init(dataset, sources, epsilon_rate, backend)
        for i, series in enumerate(series_rows):
            blocks.append(_cls2_stats_one(series))
            if (i + 1) % 5 == 0 or i + 1 == len(series_rows):
                print(f"[cls2] stats {dataset} {split} {i + 1}/{len(series_rows)}", flush=True)
    else:
        with Pool(
            workers, initializer=_cls2_stats_init,
            initargs=(dataset, sources, epsilon_rate, backend),
        ) as pool:
            for i, block in enumerate(pool.imap(_cls2_stats_one, series_rows, chunksize=1)):
                blocks.append(block)
                if (i + 1) % 5 == 0 or i + 1 == len(series_rows):
                    print(f"[cls2] stats {dataset} {split} {i + 1}/{len(series_rows)}", flush=True)
    stats = np.stack(blocks, axis=0) if blocks else np.zeros((0, 0, 9))
    keys = np.asarray([[int(key[0]), int(key[1])] for key, _lab, _rules in sources], dtype=np.int64)
    labels = np.asarray([lab for _key, lab, _rules in sources], dtype=np.float64)
    path = os.path.join(_seed_dir(dataset, backend), f"task2_{split}_source_stats.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(
        path, stats=stats, source_keys=keys, source_labels=labels,
        y_true=table[:, 0], order=np.asarray(order, dtype=np.float64),
    )
    print(f"[cls2] stats saved {path} {stats.shape}", flush=True)
    return path

def _class_mean(values, source_labels, order):
    """Per class, average that class train rule sources."""
    order = np.asarray(order, dtype=np.float64)
    out = np.zeros((values.shape[0], order.size), dtype=np.float64)
    labels = np.asarray(source_labels, dtype=np.float64)
    for i, lab in enumerate(order):
        mask = labels == lab
        if np.any(mask):
            out[:, i] = np.mean(values[:, mask], axis=1)
    return out

def _winner_bonus(matrix, ratio):
    """Bonus only a clearly leading class, by how far it leads second place."""
    best_idx = np.argmax(matrix, axis=1)
    ordered = np.partition(matrix, -2, axis=1)
    best = ordered[:, -1]
    second = ordered[:, -2] if matrix.shape[1] > 1 else np.zeros(matrix.shape[0])
    clear = best > float(ratio) * np.maximum(second, 0.0)
    bonus = np.zeros_like(matrix)
    rows = np.arange(matrix.shape[0])
    bonus[rows[clear], best_idx[clear]] = (best - second)[clear]
    return bonus

def _lead_scale(matrix):
    """Scale the typical train-set lead up to 1."""
    if matrix.shape[1] < 2:
        return 1.0
    ordered = np.partition(matrix, -2, axis=1)
    lead = ordered[:, -1] - ordered[:, -2]
    pos = lead[lead > 1e-6]
    if pos.size == 0:
        return 1.0
    return float(1.0 / np.median(pos))

def _score_views(stats):
    """Strict fit score, plus a score that rises as error falls among predictions that pass the gate."""
    strict = stats[:, :, 5]
    needed = stats[:, :, 2]
    tight = np.where(needed >= 0.0, 1.0 - needed, 0.0)
    return strict, tight

def _ensure_source_stats(dataset, epsilon_rate, n_workers, backend="motiflets"):
    for split in ("train", "test"):
        path = os.path.join(_seed_dir(dataset, backend), f"task2_{split}_source_stats.npz")
        if not os.path.isfile(path):
            collect_source_stats(
                dataset, epsilon_rate=epsilon_rate, n_workers=n_workers,
                split=split, backend=backend,
            )

def prepare_task2_bonus(dataset, epsilon_rate=1.0, n_workers=4, ratio=1.5, backend="motiflets"):
    """After combined prediction, add only clearly better classes onto the deep model."""
    _ensure_source_stats(dataset, epsilon_rate, n_workers, backend)
    train = np.load(os.path.join(_seed_dir(dataset, backend), "task2_train_source_stats.npz"))
    test = np.load(os.path.join(_seed_dir(dataset, backend), "task2_test_source_stats.npz"))
    order = test["order"]
    strict_test, tight_test = _score_views(test["stats"])
    _strict_train, tight_train = _score_views(train["stats"])
    tight_test = _class_mean(tight_test, test["source_labels"], order)
    tight_train = _class_mean(tight_train, train["source_labels"], train["order"])
    strict_test = _class_mean(strict_test, test["source_labels"], order)
    scale = _lead_scale(tight_train)
    bonus = np.minimum(_winner_bonus(tight_test, ratio) * scale, 1.0)
    bonus = bonus + _winner_bonus(strict_test, ratio)
    rule_scores = tight_test + strict_test
    y_true = test["y_true"]
    return {
        "order": [float(x) for x in order],
        "scores": rule_scores,
        "bonus": bonus,
        "y_true": y_true,
    }

def run_rule_task(datasets=None, epsilon_rate=1.0, n_workers=4):
    """Write task2 rule scores and winner bonus. No DL fusion and no accuracy table."""
    datasets = list(datasets or DATASETS)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_paths = []
    for dataset in datasets:
        prepared = prepare_task2_bonus(
            dataset, epsilon_rate=epsilon_rate, n_workers=n_workers,
        )
        ds_dir = os.path.join(RESULTS_DIR, dataset)
        os.makedirs(ds_dir, exist_ok=True)
        rule_path = os.path.join(ds_dir, "task2_rule_scores.npy")
        bonus_path = os.path.join(ds_dir, "task2_rule_bonus.npy")
        np.save(rule_path, prepared["scores"])
        np.save(bonus_path, prepared["bonus"])
        out_paths.extend([rule_path, bonus_path])
        print(f"[cls] {dataset} wrote rule scores {rule_path}", flush=True)
        print(f"[cls] {dataset} wrote rule bonus {bonus_path}", flush=True)
    return out_paths


def run(dataset_name="Coffee", epsilon_rate=1.0, n_workers=4, sample_num=20):
    """Mine SubD rules when needed, then write rule scores."""
    mine_classification_rules(
        [dataset_name],
        sample_num=sample_num,
        n_workers=n_workers,
        epsilon_rate=epsilon_rate,
        motif_backend="motiflets",
    )
    return run_rule_task(
        [dataset_name],
        epsilon_rate=epsilon_rate,
        n_workers=n_workers,
    )


if __name__ == "__main__":
    run("Coffee")
