# backend/main.py
from fastapi import FastAPI, HTTPException, Query, Body, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
from pathlib import Path
from typing import List, Dict, Optional, cast
from io import BytesIO
from segmentation import snicdemo, latest_imgname, latest_labels
import shutil
import os
from classification import prepare_sar_feats, run_rf_classification, apply_user_labels, train_and_predict, class_mask_from_labels
import numpy as np
import pandas as pd
from PIL import Image
import csv
from fastapi import HTTPException
from sklearn.ensemble import RandomForestClassifier

# --- If you use tifffile for robust GeoTIFF reading (recommended) ---
try:
    from tifffile import imread as tiff_read
except Exception:
    tiff_read = None

# --- import YOUR SNIC function here ---
# It should return a 2D numpy array (labels per pixel)
# from segmentation import run_snic


# --------------------------------------------------------------------

app = FastAPI()

FEATS_FMT = "parquet"   # change to "csv" if you prefer CSV

# Paths
ROOT         = Path(__file__).parent
static_path  = ROOT / "static"
images_root  = static_path / "images"   # inputs (TIFFs)
masks_root   = static_path / "masks"    # outputs (overlay PNGs)
idmaps_root  = static_path / "idmaps" 
features_root = static_path / "features"
labels_root = static_path / "labels"
images_root.mkdir(parents=True, exist_ok=True)
masks_root.mkdir(parents=True, exist_ok=True)
features_root.mkdir(parents=True, exist_ok=True)
labels_root.mkdir(parents=True, exist_ok=True)

latest_seg_image_id: str | None = None
latest_seg_n: int | None = None
latest_seg_c: float | None = None
latest_idmap_path: Path | None = None

# Serve /static/*
app.mount("/static", StaticFiles(directory=static_path), name="static")

# Constants
VALID_TIFF_EXTS = {".tif", ".tiff"}
PREVIEW_MAX     = 1024  # max side for preview/overlay

# ---------- helpers ----------

def list_countries() -> List[str]:
    return sorted([p.name for p in images_root.iterdir() if p.is_dir()])

def resolve_image_id(image_id: str) -> Path:
    """'country:file.tif' -> Path to TIFF on disk."""
    if ":" not in image_id:
        raise HTTPException(400, "image_id must be 'country:filename'")
    country, filename = image_id.split(":", 1)
    path = images_root / country / filename
    if not path.is_file():
        raise HTTPException(404, f"Image not found: {image_id}")
    if path.suffix.lower() not in VALID_TIFF_EXTS:
        raise HTTPException(400, "Only .tif/.tiff supported")
    return path

def to_url(p: Path) -> str:
    """Path under /static -> URL path."""
    return f"/static/{p.relative_to(static_path).as_posix()}"

def mask_path(image_id: str, r: int, c: int) -> Path:
    """Cache filename for overlay by params."""
    country, filename = image_id.split(":", 1)
    stem = Path(filename).stem
    d = masks_root / country
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{stem}_snic_r{r}_c{c}.png"

def idmap_path(image_id: str, n: int, c: float) -> Path:
    country, filename = image_id.split(":", 1)
    stem = Path(filename).stem
    out = idmaps_root / country
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{stem}_idmap_n{n}_c{int(c)}.png"

def features_path(image_id: str, n: int, c: float, ext: str = "csv" ) -> Path:
    """
    e.g. backend/static/features/Ghana/scene_feats_n500_c20.parquet
    """
    country, filename = image_id.split(":", 1)
    stem = Path(filename).stem
    out_dir = features_root / country
    out_dir.mkdir(parents=True, exist_ok=True)
    #return out_dir / f"{stem}_feats_n{n}_c{int(c)}.{ 'parquet' if use_parquet else 'csv' }"
    return out_dir / f"{stem}_feats_n{n}_c{int(c)}.{ext}"

# Put this next to features_path / idmap_path helpers
def labels_csv_path(image_id: str, n: int, c: float, ext: str = "csv") -> Path:
    """
    e.g. backend/static/labels/Ghana/scene_labels_n500_c20.csv
    """
    country, filename = image_id.split(":", 1)
    stem = Path(filename).stem
    out_dir = labels_root / country
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{stem}_labels_n{n}_c{int(c)}.{ext}"
    
# ---------- preview generation (no pre-generated files) ----------

def _array_to_preview_png(arr: np.ndarray, max_side: int = PREVIEW_MAX) -> bytes:
    """
    Accepts 2D (H,W) or 3D (H,W,C) or (C,H,W) arrays, normalizes to 8-bit, downsizes, returns PNG bytes.
    """
    # CHW -> HWC if needed
    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[0] < arr.shape[1]:
        arr = np.transpose(arr, (1, 2, 0))

    if arr.ndim == 2:
        a = arr.astype(np.float32)
        mn, mx = float(np.nanmin(a)), float(np.nanmax(a))
        if mx == mn:
            a8 = np.zeros_like(a, dtype=np.uint8)
        else:
            a8 = np.clip((a - mn) / (mx - mn), 0, 1)
            a8 = (a8 * 255).astype(np.uint8)
        img = Image.fromarray(a8, "L")
    else:
        # normalize up to first 3 bands independently
        c = min(arr.shape[2], 3)
        chans = []
        for i in range(c):
            ch = arr[..., i].astype(np.float32)
            mn, mx = float(np.nanmin(ch)), float(np.nanmax(ch))
            if mx == mn:
                ch8 = np.zeros_like(ch, dtype=np.uint8)
            else:
                ch = np.clip((ch - mn) / (mx - mn), 0, 1)
                ch8 = (ch * 255).astype(np.uint8)
            chans.append(Image.fromarray(ch8, "L"))
        while len(chans) < 3:
            chans.append(chans[0])
        img = Image.merge("RGB", chans[:3])

    # downscale
    img.thumbnail((max_side, max_side))
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()

# ---------- segmentation helpers ----------

def _downscale_labels(labels: np.ndarray, max_side: int = PREVIEW_MAX) -> np.ndarray:
    """Downscale label image using NEAREST so IDs stay intact."""
    h, w = labels.shape
    scale = min(max_side / max(h, w), 1.0)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    im = Image.fromarray(labels.astype(np.int32))
    im = im.resize((new_w, new_h), resample=Image.NEAREST)
    return np.array(im)

def _boundary_overlay(labels_small: np.ndarray, alpha: int = 200) -> Image.Image:
    """Create RGBA overlay with dark boundaries from a label map."""
    h, w = labels_small.shape
    b = np.zeros_like(labels_small, dtype=bool)
    b[1:, :] |= labels_small[1:, :] != labels_small[:-1, :]
    b[:, 1:] |= labels_small[:, 1:] != labels_small[:, :-1]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[b] = (0, 0, 0, alpha)  # black boundaries
    return Image.fromarray(rgba, "RGBA")

def labels_to_idmap_png(labels: np.ndarray) -> Image.Image:
    """Encode integer labels (0..~16.7M) into RGB so the browser can read IDs."""
    lab = labels.astype(np.uint32)                 # make sure it's unsigned
    h, w = lab.shape
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    rgb[..., 0] = (lab & 255).astype(np.uint8)         # R = lowest 8 bits
    rgb[..., 1] = ((lab >> 8) & 255).astype(np.uint8)  # G = next 8 bits
    rgb[..., 2] = ((lab >> 16) & 255).astype(np.uint8) # B = next 8 bits
    return Image.fromarray(rgb, mode="RGB")

def abs_url(p: Path, request: Request) -> str:
    """Convert a file path under /static to an absolute URL."""
    return str(request.base_url).rstrip("/") + to_url(p)

def features_basename(image_id: str, n: int, c: float) -> str:
    """
    One canonical name for features for (image_id, n, c).
    Keep it consistent with whatever you already used for masks/idmap.
    Example: <scene>_snic_r{n}_c{c}.(parquet/csv)
    """
    # image_id like "Country:scene.tif"
    country, scene = image_id.split(":", 1)
    scene = Path(scene).stem
    # If you quantize compactness in filenames, do it here the same in both places:
    c_str = f"{c}".replace(".", "_")
    return f"{scene}_snic_r{n}_c{c_str}"


# ---------- routes ----------

@app.get("/")
def root():
    return {"status": "ok"}

@app.get("/api/countries")
def api_countries():
    return {"countries": list_countries()}

@app.get("/api/images")
def api_images(country: str = Query(...)):
    """List TIFF scenes for a country; each has a preview URL for the gallery."""
    cdir = images_root / country
    if not cdir.is_dir():
        raise HTTPException(404, f"Unknown country '{country}'")

    items: List[Dict] = []
    for f in sorted(cdir.iterdir()):
        if f.suffix.lower() in VALID_TIFF_EXTS:
            items.append({
                "id": f"{country}:{f.name}",
                "name": f.name,
                "country": country,
                "full_url": f"/static/images/{country}/{f.name}",             # the TIFF itself
                "preview_url": f"/api/preview?image_id={country}:{f.name}"    # browser-friendly PNG
            })
    return {"images": items}

@app.get("/api/preview")
def api_preview(image_id: str = Query(...)):
    """Return PNG preview for a TIFF so the browser can display it."""
    p = resolve_image_id(image_id)
    try:
        if tiff_read is not None:
            arr = tiff_read(str(p))
        else:
            with Image.open(p) as im:
                arr = np.array(im)
        png = _array_to_preview_png(arr, PREVIEW_MAX)
        return StreamingResponse(BytesIO(png), media_type="image/png")
    except Exception as e:
        raise HTTPException(500, f"Preview failed: {e}")

@app.post("/api/segment")
def api_segment(payload: dict, request: Request):
    """
    Body:
    {
      "image_id": "Country:file.tif",
      "params": { "numsuperpixels": 800, "compactness": 30, "doRGBtoLAB: false}
    }
    Returns:
    { "overlay_url": "/static/masks/<country>/<scene>_snic_rXX_cYY.png" }
    """
    image_id = payload.get("image_id")
    if not image_id:
        raise HTTPException(status_code=400, detail="Missing image_id")
    
    params = payload.get("params") or {}
    numsuperpixels = int(params.get("numsuperpixels", 500))
    compactness = float(params.get("compactness", 20))
    doRGBtoLAB = bool(params.get("doRGBtoLAB", False))

    tiff_path = resolve_image_id(image_id)

    # 1) run SNIC at full res -> labels (H,W)
    try:
            labels, imgname  = snicdemo(str(tiff_path), numsuperpixels=numsuperpixels, compactness=compactness, doRGBtoLAB=doRGBtoLAB)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SNIC failed: {e}")
    
    # --- where snicdemo wrote the last overlay ---
    tmp = masks_root / "latest_snic.png"
    if not tmp.exists():
         raise HTTPException(status_code=500, detail=f"SNIC output not found at {tmp}")

    final_path = mask_path(image_id, numsuperpixels, compactness)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), str(final_path))

    #url_path = to_url(final_path)                 # "/static/masks/COUNTRY/file.png"
    #base = str(request.base_url).rstrip("/")      # e.g. "http://localhost:8000" or "https://yourdomain.com"
    #return {"overlay_url": f"{base}{url_path}"}
    #return {"overlay_url": to_url(final_path)}   

    idmap_final_path = idmap_path(image_id, numsuperpixels, compactness)  # .png path
    idmap_final_path.parent.mkdir(parents=True, exist_ok=True)

    feats_final_path = features_path(image_id, numsuperpixels, compactness)
    feats_final_path.parent.mkdir(parents=True, exist_ok=True)


    #try:
        # grab the labels your SNIC just produced
     #   labels = latest_labels
     #   if labels is not None:
            # your helper returns a PIL.Image in RGB
      #      id_img = labels_to_idmap_png(labels)
       #     id_img.save(idmap_final_path, "PNG")
   # except Exception as e:
        # don't block the overlay just because idmap failed
    #    print("[idmap] save failed:", e)
    feats_url_abs = None
    idmap_url_abs = None

    try:
        labels 
        imgname 

        if labels is None or imgname is None:
            print("[features] skip: labels or imgname is None",
            {"labels_is_none": labels is None, "imgname_is_none": imgname is None})
        else:   
            try:

                id_img = labels_to_idmap_png(labels)  # your existing helper
                id_img.save(idmap_final_path, "PNG")
                print("[idmap] saved ->", idmap_final_path)
            except Exception as e:
                print("[idmap] save failed:", repr(e))

            try:
           
                feats_df = prepare_sar_feats(labels, imgname)  # -> pd.DataFrame
                feats_final_path = features_path(image_id, numsuperpixels, compactness, ext="csv")
                feats_final_path.parent.mkdir(parents=True, exist_ok=True)
                feats_df.to_csv(feats_final_path, index=False)   # ensure this actually writes
                print("[features] wrote CSV:", feats_final_path)
                feats_url_abs = abs_url(feats_final_path, request)

            except Exception as fe:
                print("[features] save failed:", repr(fe))
    except Exception as outer:
         print("[features/idmap] unexpected outer error:", repr(outer))
    # consider re-raising or attaching an error field in the response

# --- IDMAP: ensure it's saved before you check exists() ---
    try:

        print("[idmap] expecting at:", idmap_final_path)
        if idmap_final_path.exists():
            idmap_url_abs = abs_url(idmap_final_path, request)
        else:
            print("[idmap] file does not exist:", idmap_final_path)
    except Exception as ie:
         print("[idmap] save/lookup failed:", repr(ie))
    # do not raise — overlay/idmap should still be returned
# -----------------------------------------------------

    # ---- absolute URLs (works immediately in dev & prod) ----
    overlay_url_abs = abs_url(final_path, request)
    #idmap_url_abs   = abs_url(idmap_final_path, request) if idmap_final_path.exists() else None

    # --- remember the latest run for debugging ---

    global latest_seg_image_id, latest_seg_n, latest_seg_c, latest_idmap_path
    latest_seg_n = int(numsuperpixels)
    latest_seg_c = float(compactness)
    latest_idmap_path = idmap_final_path  # Path to the PNG we just saved
     # or whatever variable stores the loaded image path/name
    return {
        "overlay_url": overlay_url_abs,
        "idmap_url":   idmap_url_abs,
        "feats_url":   feats_url_abs  
    }


@app.get("/api/_debug_idmap_latest")
def debug_idmap_latest():
    """
    Verifies that the most-recently-saved idmap PNG decodes back to the
    latest_labels produced by SNIC. No parameters needed.
    """
    import numpy as np
    from PIL import Image

    # Basic presence info
    info = {
        "latest_seg_image_id": latest_seg_image_id,
        "latest_seg_n": latest_seg_n,
        "latest_seg_c": latest_seg_c,
        "latest_idmap_path": str(latest_idmap_path) if latest_idmap_path else None,
        "idmap_exists": bool(latest_idmap_path and Path(latest_idmap_path).exists()),
        "labels_in_memory": False,
        "shape_ok": None,
        "ids_equal": None,
        "labels_shape": None,
        "png_shape": None,
        "unique_labels": None,
        "unique_png": None,
        "idmap_url": None,
    }

    # If we don't even have the path yet
    if not (latest_idmap_path and Path(latest_idmap_path).exists()):
        return info

    # Pull labels from your module (the same array SNIC produced)
    try:
        from segmentation import latest_labels  # your existing global
        labels = latest_labels
        info["labels_in_memory"] = labels is not None
    except Exception:
        labels = None

    # Decode PNG back to ids
    with Image.open(latest_idmap_path) as im:
        arr = np.asarray(im, dtype=np.uint8)
    back = (arr[..., 0].astype(np.uint32)
            + (arr[..., 1].astype(np.uint32) << 8)
            + (arr[..., 2].astype(np.uint32) << 16))
    info["png_shape"] = tuple(map(int, back.shape))
    info["unique_png"] = int(np.unique(back).size)

    if labels is not None:
        lab = labels.astype(np.uint32)
        info["labels_shape"] = tuple(map(int, lab.shape))
        info["unique_labels"] = int(np.unique(lab).size)
        info["shape_ok"] = (lab.shape == back.shape)
        info["ids_equal"] = bool(np.array_equal(lab, back))

    # Also return an absolute URL to open the PNG quickly
    # (uses the same helper you already have)
    try:
        # If you have abs_url(), use it; else comment this out
        from fastapi import Request  # only for type; not needed here
        # We can't build abs URL without a Request here, so return /static path instead:
        info["idmap_url"] = to_url(latest_idmap_path)
    except Exception:
        info["idmap_url"] = None

    return info

from fastapi import HTTPException
import pandas as pd

@app.get("/api/segment_features")
def api_segment_features(image_id: str, n: int, c: float, segment_id: int):
    """
    Return one row of the precomputed features for a given segment.
    Example:
      /api/segment_features?image_id=Country:file.tif&n=800&c=20&segment_id=12345
    """
    # your helper should give you the *base* path without extension
    base = features_path(image_id, n, c)  # e.g. /.../static/features/..._snic_rN_cC
    parq = base.with_suffix(".parquet")
    csv  = base.with_suffix(".csv")

    if parq.exists():
        df = pd.read_parquet(parq)
    elif csv.exists():
        df = pd.read_csv(csv)
    else:
        raise HTTPException(status_code=404, detail="Features file not found")

    # adjust these candidates to match your DF
    id_col = None
    for cand in ("segment_id", "id", "seg_id"):
        if cand in df.columns:
            id_col = cand
            break
    if id_col is None:
        raise HTTPException(status_code=400, detail=f"No segment id column found. Columns: {list(df.columns)}")

    row = df.loc[df[id_col] == segment_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Segment {segment_id} not in features")
    rec = row.iloc[0].to_dict()
    rec["segment_id"] = int(segment_id)  # ensure present
    # (optional) rec = {k: (float(v) if np.isscalar(v) else v) for k, v in rec.items()}
    return rec

@app.post("/api/submit_labels")
def submit_labels(payload: dict = Body(...)):
    """
    Body:
    {
      "image_id": "Country:file.tif",
      "n": 300,
      "c": 20,
      "labels": [ { "segment_id": 123, "label": 1 }, ... ]
    }
    """
    image_id = payload.get("image_id")
    n = int(payload.get("n"))
    c = float(payload.get("c"))
    labels = payload.get("labels") or []

    if not image_id or not labels:
      raise HTTPException(400, "Missing image_id or labels")

    country, scene = image_id.split(":", 1)
    outdir = labels_root / country
    outdir.mkdir(parents=True, exist_ok=True)

    # one file per (image, n, c)
    stem = Path(scene).stem
    fpath = outdir / f"{stem}_labels_n{n}_c{int(c)}.csv"
    

    # write (append-safe)
    with open(fpath, "w", newline="") as f:
      w = csv.writer(f)
      w.writerow(["image_id", "n", "c", "segment_id", "label"])
      for it in labels:
        w.writerow([image_id, n, c, int(it["segment_id"]), int(it["label"])])

    return {"ok": True, "saved": str(fpath)}

# backend/main.py (add near other imports)
from pathlib import Path
import pandas as pd
from fastapi import HTTPException
from typing import Dict
# if your file structure is flat, adjust the import accordingly:
# from classification import apply_user_labels, train_and_predict, class_mask_from_labels

# make sure you already have helpers:
#   features_path(image_id, n, c)  -> Path to CSV/Parquet you saved earlier
#   idmap_path(image_id, n, c)     -> PNG path for per-pixel segment IDs
#   to_url(path)                   -> relative URL (e.g. /static/...)
#   abs_url(path, request)         -> absolute URL if you prefer
#   latest_labels                  -> np.ndarray with pixel segment IDs (H,W) (fallback if needed)


# main.py (inside /api/classify) — FastAPI example

@app.post("/api/classify")
def api_classify(payload: dict, request: Request):
    """
    Body (labels optional; we fall back to static/labels/*.csv):
    {
      "image_id": "Country:file.tif",
      "params": {"n": 500, "c": 20},
      // optional:
      "labels": [ {"segment_id": 123, "label": 1}, {"segment_id": 456, "label": 0} ]
    }
    """
    # ---- Parse inputs ----
    image_id = payload.get("image_id")
    if not image_id:
        raise HTTPException(400, "Missing image_id")

    params = payload.get("params") or {}
    n = int(params.get("n") or params.get("numsuperpixels") or 500)
    c = float(params.get("c") or params.get("compactness") or 20)

    # ---- Load features for this (image_id, n, c) ----
    fpath = features_path(image_id, n, c)  # you already have this helper
    if not fpath.exists():
        raise HTTPException(404, f"Features not found for (n={n}, c={c}).")

    # support parquet / csv / directory-with-csv
    if fpath.suffix.lower() == ".parquet":
        feats = pd.read_parquet(fpath)
    elif fpath.is_dir():
        feats_csv = fpath / "features.csv"
        if not feats_csv.exists():
            raise HTTPException(404, f"Features CSV not found at {feats_csv}")
        feats = pd.read_csv(feats_csv)
    else:
        feats = pd.read_csv(fpath)

    if "segment_id" not in feats.columns:
        raise HTTPException(500, "Features file missing 'segment_id' column.")
    feats["segment_id"] = feats["segment_id"].astype(int)

    # choose numeric feature columns
    non_feats = {"segment_id", "label", "class"}
    feature_cols = [c for c in feats.columns
                    if c not in non_feats and pd.api.types.is_numeric_dtype(feats[c])]
    if not feature_cols:
        raise HTTPException(500, "No numeric feature columns to train on.")

    # ---- Get labels: prefer request payload, else read static/labels/*.csv ----
    raw_labels = payload.get("labels") or []
    labels = []
    for it in raw_labels:
        if not isinstance(it, dict):
            continue
        seg = it.get("segment_id") or it.get("segmentId") or it.get("id")
        lab = it.get("label") or it.get("cls") or it.get("class")
        if seg is None or lab is None:
            continue
        try:
            labels.append({"segment_id": int(seg), "label": int(lab)})
        except Exception:
            continue

    if not labels:
        csv = labels_csv_path(image_id, n, c)
        if not csv.exists():
            raise HTTPException(400, f"No labels received and labels file not found: {csv.name}")
        labdf = pd.read_csv(csv)
        # normalize possible alternate column names
        if "segment_id" not in labdf.columns and "segmentId" in labdf.columns:
            labdf = labdf.rename(columns={"segmentId": "segment_id"})
        if "label" not in labdf.columns and "cls" in labdf.columns:
            labdf = labdf.rename(columns={"cls": "label"})
        if not {"segment_id", "label"}.issubset(labdf.columns) or labdf.empty:
            raise HTTPException(400, f"labels.csv invalid at {csv}")
        labdf = labdf[["segment_id", "label"]].astype(int).drop_duplicates("segment_id", keep="last")
    else:
        labdf = pd.DataFrame(labels).astype({"segment_id": int, "label": int}).drop_duplicates("segment_id", keep="last")

    # ---- Merge + train RF ----
    df = feats.merge(labdf, on="segment_id", how="left")
    df["label"] = df["label"].fillna(-1).astype(int)

    # Debug
    print("[classify] total feats:", len(df))
    print("[classify] labeled    :", int((df["label"] != -1).sum()))
    print("[classify] label counts:", df.loc[df["label"] != -1, "label"].value_counts().to_dict())

    labeled = df[df["label"] != -1].copy()
    if labeled.empty or labeled["label"].nunique() < 2:
        raise HTTPException(400, "Need labeled samples from BOTH classes (0 and 1).")

    X = labeled[feature_cols].to_numpy()
    y = labeled["label"].to_numpy()

    clf = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=42)
    clf.fit(X, y)
    oob = float(getattr(clf, "oob_score_", 0.0))

    # Predict for ALL segments so overlay is complete
    df["pred"] = clf.predict(df[feature_cols].to_numpy())
    pred_counts = {str(int(k)): int(v) for k, v in df["pred"].value_counts().to_dict().items()}
    print("[classify] pred counts:", pred_counts)

    # ---- Paint overlay (two colors) from RGB idmap ----
    ipath = idmap_path(image_id, n, c)  # your helper that points to .../static/idmaps/...png
    if not ipath.exists():
        raise HTTPException(404, f"idmap not found at {ipath}")
    arr = np.array(Image.open(ipath).convert("RGB"), dtype=np.uint8)
    seg_id = arr[..., 0].astype(np.uint32) \
          + (arr[..., 1].astype(np.uint32) << 8) \
          + (arr[..., 2].astype(np.uint32) << 16)

    pred_map = dict(zip(df["segment_id"].astype(np.uint32), df["pred"].astype(np.uint8)))
    max_sid = int(seg_id.max())
    lut = np.zeros(max_sid + 1, dtype=np.uint8)
    for sid, cls in pred_map.items():
        if 0 <= sid <= max_sid:
            lut[sid] = cls
    cls_img = lut[seg_id]  # 0/1 per pixel

    rgba = np.zeros((*cls_img.shape, 4), dtype=np.uint8)
    rgba[cls_img == 0] = [255, 80, 40, 160]   # class 0: orange/red, semi-transparent
    rgba[cls_img == 1] = [40, 120, 255, 160]  # class 1: blue, semi-transparent

    # Save alongside your SNIC mask using the same naming scheme
    mpath = mask_path(image_id, n, c)  # e.g., .../static/masks/..._snic_r{n}_c{c}.png
    out_png = mpath.with_name(mpath.stem.replace("_snic_", "_cls_") + ".png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(out_png, "PNG")

    return {
        "oob_score": oob,
        "pred_counts": pred_counts,
        "classified_url": to_url(out_png),  # keep relative (works in dev + prod)
    }
