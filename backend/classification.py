from __future__ import annotations
from skimage.io import imread,imshow
import numpy as np

import os
import rasterio
from timeit import default_timer as timer
import matplotlib.pyplot as plt
from skimage.measure import regionprops_table
import pandas as pd
from skimage.segmentation import mark_boundaries
from skimage.util import map_array
import matplotlib.colors as mcolors
from sklearn.ensemble import RandomForestClassifier
from PIL import Image
from segmentation import latest_labels, latest_imgname
from pathlib import Path
from typing import Dict, Iterable, Tuple, Optional

def std(regionmask, intensity_img):
    vals = intensity_img[regionmask]
    return np.std(vals)

def mean(regionmask, intensity_img):
    vals = intensity_img[regionmask]
    return np.mean(vals)

def compactness(regionmask):
    from skimage.measure import perimeter
    return 4 * np.pi * regionmask.sum() / (perimeter(regionmask)**2 + 1e-6)

def rectangularity(regionmask):
    return regionmask.sum() / regionmask.size

from scipy import stats
def entropy_sar(regionmask, intensity_img):
    vals = intensity_img[regionmask]
    arr = stats.relfreq(vals, 100, defaultreallimits=(0, 255))[0]
    return stats.entropy(arr)

def calc_sar_feats(seg_arr, img_arr):
    # Spectral features for each SAR band
    spectral_feats = []
    for band in range(img_arr.shape[-1]):
        props = regionprops_table(
            label_image=seg_arr,
            intensity_image=img_arr[:, :, band],
            properties=["label", "mean_intensity"],
            extra_properties=(std, mean)
        )
        spectral_feats.append(pd.DataFrame(props).add_suffix(f"_b{band+1}"))

    # Shape features
    shape_feats = pd.DataFrame(
        regionprops_table(
            label_image=seg_arr,
            properties=["solidity"],
            extra_properties=(compactness, rectangularity)
        )
    )

    # Texture (using band 1, or change to preferred band)
    textural_feats = pd.DataFrame(
        regionprops_table(
            label_image=seg_arr,
            intensity_image=img_arr[:, :, 0],
            properties=[],
            extra_properties=(entropy_sar,)
        )
    )

    # Combine all
    all_feats = pd.concat(spectral_feats + [shape_feats, textural_feats], axis=1)

    # Rename columns for clarity
    rename_dict = {
        'label_b1': 'segment_id',
        'mean_intensity_b1': 'mean_intensity_vv',
        'std_b1': 'std_vv',
        'mean_b1': 'mean_vv',
        'label_b2': 'segment_id_vh',
        'mean_intensity_b2' : 'mean_intensity_vh',
        'std_b2': 'std_vh',
        'mean_b2': 'mean_vh',
        'label_b3': 'segment_id_ratio',
        'mean_intensity_b3': 'mean_intensity_ratio',
        'std_b3': 'std_ratio',
        'mean_b3': 'mean_ratio'       
    }
    all_feats = all_feats.rename(columns=rename_dict)

    return all_feats

def prepare_sar_feats(labels, imgname) -> pd.DataFrame:
    df = calc_sar_feats(labels, imgname)
    df = df.loc[:, ~df.columns.duplicated()]
    return df.rename(columns={"label_b1": "segment_id"})


def apply_user_labels(features_df: pd.DataFrame,
                      user_labels: Dict[int, int],
                      unlabeled_value: int = -1) -> pd.DataFrame:
    """
    features_df must contain a 'segment_id' column.
    user_labels is { segment_id: class } where class is 0/1 (non-water/water).
    Sets df['class'] = -1 for unlabeled, 0/1 for labeled ones.
    """
    df = features_df.copy()
    if "class" not in df.columns:
        df["class"] = unlabeled_value
    # set labeled rows
    seg_series = df["segment_id"]
    mask = seg_series.isin(user_labels.keys())
    df.loc[mask, "class"] = df.loc[mask, "segment_id"].map(user_labels).astype(int)
    return df


def train_and_predict(df: pd.DataFrame,
                      feature_cols: Optional[Iterable[str]] = None,
                      class_col: str = "class",
                      id_col: str = "segment_id",
                      oob: bool = True,
                      n_estimators: int = 300,
                      random_state: int = 42) -> Tuple[pd.DataFrame, float]:
    """
    Trains RF on labeled rows (class != -1), predicts class for -1 rows,
    returns (df_with_predictions, oob_score).
    """
    work = df.copy()

    if feature_cols is None:
        # drop obvious non-features
        feature_cols = [c for c in work.columns
                        if c not in {id_col, class_col}
                        and pd.api.types.is_numeric_dtype(work[c])]

    labeled = work[work[class_col] != -1].copy()
    if labeled.empty:
        # nothing to train on — return as-is with score 0.0
        return work, 0.0

    X = labeled[feature_cols]
    y = labeled[class_col].astype(int)

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        oob_score=oob,
        n_jobs=-1,
        random_state=random_state
    )
    clf.fit(X, y)
    oob_score = getattr(clf, "oob_score_", 0.0) if oob else 0.0

    # predict unlabeled
    unlabeled = work[work[class_col] == -1]
    if not unlabeled.empty:
        X_u = unlabeled[feature_cols]
        preds = clf.predict(X_u)
        work.loc[unlabeled.index, class_col] = preds.astype(int)

    return work, float(oob_score)


def class_mask_from_labels(labels_hw: np.ndarray,
                           seg_to_class: Dict[int, int],
                           palette: Tuple[Tuple[int,int,int], Tuple[int,int,int]] = ((0,0,255),(255,0,0))
                           ) -> Image.Image:
    """
    Build a visualization PNG from per-pixel segment IDs (labels_hw) and
    a map {segment_id -> class (0/1)}. palette[0] used for class 0, palette[1] for class 1.
    """
    h, w = labels_hw.shape
    # default to 0 if segment id not found
    classes = np.vectorize(lambda sid: seg_to_class.get(int(sid), 0))(labels_hw).astype(np.uint8)
    # palette to RGB
    c0, c1 = palette
    r = np.where(classes == 1, c1[0], c0[0]).astype(np.uint8)
    g = np.where(classes == 1, c1[1], c0[1]).astype(np.uint8)
    b = np.where(classes == 1, c1[2], c0[2]).astype(np.uint8)
    rgb = np.dstack([r, g, b])
    return Image.fromarray(rgb, mode="RGB")

# classification.py (or inside the classify route)
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def run_rf_classification(image_id: str, n: int, c: float, labels_list: list,
                          features_path_func,  # your features_path(image_id,n,c)
                          idmap_png_path_func, # optional: idmap_path(image_id,n,c)
                          ) -> dict:
    # ---- 1) Load features for THIS (image_id, n, c) ----
    feats_path = features_path_func(image_id, n, c)   # e.g. /static/features/...csv
    feats = pd.read_csv(feats_path)                   # must include 'segment_id'
    feats['segment_id'] = feats['segment_id'].astype(int)

    # Pick your feature columns (everything except non-features)
    non_feats = {'segment_id', 'class', 'label'}
    feature_cols = [col for col in feats.columns if col not in non_feats]
    if not feature_cols:
        raise ValueError("No feature columns found in features CSV.")

    # ---- 2) Ingest labels from frontend ----
    # labels_list is like [{"segment_id": 12, "label": 1}, ...]
    lab = pd.DataFrame(labels_list)
    if lab.empty:
        raise ValueError("No labels received. Label some segments first.")

    # force integer types & de-duplicate (keep the LAST choice user made)
    lab['segment_id'] = lab['segment_id'].astype(int)
    lab['label']      = lab['label'].astype(int)
    lab = lab.drop_duplicates(subset=['segment_id'], keep='last')

    # ---- 3) Merge labels onto features by segment_id ----
    df = feats.merge(lab, on='segment_id', how='left')
    df['label'] = df['label'].fillna(-1).astype(int)

    # Debug visibility (leave these prints in until you’re happy)
    print("[classify] total feats:", len(df))
    print("[classify] labeled   :", (df['label'] != -1).sum())
    print("[classify] label counts:", df.loc[df['label']!=-1, 'label'].value_counts().to_dict())

    # ---- 4) Train on labeled rows only ----
    labeled = df[df['label'] != -1].copy()
    classes = labeled['label'].unique()
    if len(classes) < 2:
        raise ValueError(
            f"Need at least two classes among labeled rows; got {classes}. "
            "Label some segments as 0 (non-water) and some as 1 (water)."
        )

    X = labeled[feature_cols].to_numpy()
    y = labeled['label'].to_numpy()

    clf = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=42)
    clf.fit(X, y)
    oob = getattr(clf, "oob_score_", None)

    # ---- 5) Predict for ALL segments (so overlay paints everything) ----
    df['pred'] = clf.predict(df[feature_cols].to_numpy())

    print("[classify] pred counts:", df['pred'].value_counts().to_dict())

    # ---- 6) (Optional) Paint a two-color overlay (blue=1, red=0) ----
    # If you already have segment-id raster in memory skip; else read idmap
    # from idmap_png_path_func and paint by segment_id.
    # You can keep your existing painter; just ensure class 0 != transparent.
    # Example painter call (pseudo):
    # overlay_png_path = paint_pred_overlay(image_id, n, c, df[['segment_id','pred']])

    # If you’re still debugging, return just counts so the FE can show them:
    return {
        "oob_score": float(oob) if oob is not None else None,
        "pred_counts": {int(k): int(v) for k, v in df['pred'].value_counts().to_dict().items()},
        # "classified_url": to_url(overlay_png_path),   # enable once painter is confirmed
    }
