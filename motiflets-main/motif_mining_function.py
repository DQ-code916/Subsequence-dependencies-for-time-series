# -*- coding: utf-8 -*-
""""""
import os
import warnings

import numpy as np
import pandas as pd

from motiflets.plotting import Motiflets

warnings.simplefilter("ignore")

def load_time_series_from_csv(csv_path, column=None, index_col=None):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"file not found: {csv_path}")
    if index_col is not None:
        df = pd.read_csv(csv_path, index_col=index_col)
    else:
        df = pd.read_csv(csv_path)
    if df.shape[1] == 1:
        series = df.iloc[:, 0]
    else:
        if column is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) == 0:
                raise ValueError("no numeric column in csv")
            column = numeric_cols[0]
        if isinstance(column, int):
            series = df.iloc[:, column]
        elif isinstance(column, str):
            series = df[column]
        else:
            raise ValueError(f"invalid column: {column}")
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    if not isinstance(series, pd.Series):
        series = pd.Series(series.values.flatten())
    series = series.dropna()
    if len(series) == 0:
        raise ValueError("empty series")
    return series

def mine_motifs(
    csv_path=None,
    k_max=20,
    motif_length=None,
    motif_length_range=None,
    ds_name=None,
    column=None,
    distance="znormed_ed",
    n_jobs=-1,
    db=None,
    forbidden_area=None,
):
    """"""
    if db is not None:
        series = pd.Series(np.asarray(db, dtype=np.float64).ravel())
        series = series.dropna()
    elif csv_path is not None:
        series = load_time_series_from_csv(csv_path, column=column)
    else:
        raise ValueError("need db or csv_path")
    if ds_name is None:
        ds_name = "series"
    ml = Motiflets(
        ds_name=ds_name,
        series=series,
        distance=distance,
        n_jobs=n_jobs,
    )
    if motif_length is None:
        if motif_length_range is None:
            min_len = max(10, len(series) // 50)
            max_len = min(len(series) // 4, 500)
            motif_length_range = np.arange(
                min_len, max_len + 1, max(1, (max_len - min_len) // 10)
            )
        motif_length = ml.fit_motif_length(
            k_max=k_max,
            motif_length_range=motif_length_range,
            plot=False,
        )
    dists, motif_sets, elbow_points = ml.fit_k_elbow(
        k_max=k_max,
        motif_length=motif_length,
        plot_elbows=False,
        plot_motifs_as_grid=False,
        forbidden_area=forbidden_area,
    )
    if elbow_points is None or len(elbow_points) == 0:
        return ml, None, motif_length
    k = elbow_points[0]
    found = motif_sets[k] if motif_sets is not None else None
    if found is None or (hasattr(found, "__len__") and len(found) == 0):
        return ml, None, motif_length
    return ml, found, motif_length
