"""
run_mesmer.py — Mesmer (DeepCell) segmentation for a single sample.

compartment "whole-cell" needs a membrane/boundary stain, "nuclear" only DAPI,
"auto" picks whole-cell when the stain is there.
TensorFlow lives in its own conda env, so this script calls itself with that
interpreter (--predict) on the patches it wrote, then stitches the masks.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

PX = 0.2125                                  # um per pixel (Xenium morphology)
MEMBRANE_NAMES = ("e-cadherin", "atp1a1", "boundary", "membrane")


def predict(work: Path):
    """Runs in the Mesmer env: load the model once, segment every patch."""
    import tensorflow as tf
    from deepcell.applications import Mesmer

    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    models = os.environ.get("MESMER_MODEL_DIR", "/opt/deepcell_home/.deepcell/models")
    app = Mesmer(model=tf.keras.models.load_model(models + "/MultiplexSegmentation", compile=False))
    info = json.loads((work / "patches.json").read_text())
    for i in range(len(info["boxes"])):
        a = np.load(work / f"patch_{i}.npy")
        h, w = a.shape[1:]
        # Mesmer resizes to 0.5 um/px and then needs >= 256 px a side: pad narrow edge patches.
        a = np.pad(a, ((0, 0), (0, max(0, 640 - h)), (0, max(0, 640 - w)))).astype("float32")
        mask = app.predict(np.moveaxis(a, 0, -1)[None], image_mpp=PX, compartment=info["compartment"])
        np.save(work / f"mask_{i}.npy", mask[0, :h, :w, 0])
        print(f"[INFO] Mesmer patch {i + 1}/{len(info['boxes'])}", flush=True)


def write_patches(sdata, work: Path, params: dict):
    import sopa
    from spatialdata.models import get_channel_names

    image = sdata.images["morphology_focus"]
    array = next(iter(image["scale0"].values())) if hasattr(image, "children") else image
    names = [str(n) for n in get_channel_names(image)]
    dapi = next(n for n in names if "dapi" in n.lower())
    membrane = next((n for n in names if any(k in n.lower() for k in MEMBRANE_NAMES)), None)
    compartment = params.get("compartment", "auto")
    if compartment == "auto":
        compartment = "whole-cell" if membrane else "nuclear"
    if compartment == "whole-cell" and not membrane:
        raise SystemExit(f"[ERROR] whole-cell needs a membrane/boundary stain; channels: {names}")
    print(f"[INFO] Channels: {names}  ->  {compartment}, nuclear={dapi}, membrane={membrane}")

    sopa.make_image_patches(sdata, image_key="morphology_focus",
                            patch_width=params.get("patch_width", 1024),
                            patch_overlap=params.get("patch_overlap", 200))
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    boxes = []
    for i, g in enumerate(sdata.shapes["image_patches"].geometry):
        x0, y0, x1, y1 = (int(v) for v in g.bounds)
        tile = array.isel(y=slice(y0, y1), x=slice(x0, x1))
        nuc = tile.sel(c=dapi).values
        mem = tile.sel(c=membrane).values if membrane else np.zeros_like(nuc)
        np.save(work / f"patch_{i}.npy", np.stack([nuc, mem]))
        boxes.append([x0, y0, x1, y1])
    (work / "patches.json").write_text(json.dumps({"compartment": compartment, "boxes": boxes}))


def stitch(sdata, work: Path):
    """Masks -> polygons. Each cell is taken from the one patch whose core holds its center."""
    import geopandas as gpd
    from shapely.affinity import translate
    from sopa.segmentation.resolve import solve_conflicts
    from sopa.shapes import vectorize
    from spatialdata.models import ShapesModel
    from spatialdata.transformations import get_transformation

    boxes = json.loads((work / "patches.json").read_text())["boxes"]

    def cores(k):                            # cores meet at the middle of each overlap
        spans = sorted({(b[k], b[k + 2]) for b in boxes})
        cuts = [-np.inf] + [(a[1] + b[0]) / 2 for a, b in zip(spans, spans[1:])] + [np.inf]
        return {s: (cuts[i], cuts[i + 1]) for i, s in enumerate(spans)}

    cx, cy = cores(0), cores(1)
    polys = []
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        mask = np.load(work / f"mask_{i}.npy")
        if not mask.max():
            continue
        (a, b), (c, d) = cx[(x0, x1)], cy[(y0, y1)]
        for p in (translate(p, x0, y0) for p in vectorize(mask).geometry):
            m = p.centroid
            if a <= m.x < b and c <= m.y < d:
                polys.append(p)
    if not polys:
        raise SystemExit("[ERROR] Mesmer found no cells")
    out = solve_conflicts(gpd.GeoDataFrame(geometry=polys))
    cells = gpd.GeoDataFrame(geometry=list(getattr(out, "geometry", out)))
    cells.index = cells.index.astype(str)
    sdata.shapes["mesmer_boundaries"] = ShapesModel.parse(
        cells, transformations=get_transformation(sdata.images["morphology_focus"], get_all=True))
    print(f"[INFO] Mesmer cells: {len(cells)}")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--predict":
        return predict(Path(sys.argv[2]))

    from utils.config_loader import load_config, get_method_config
    from utils.data_io import (runner_parser, configure_threads, configure_dask,
                               load_platform_data, aggregate_and_save, save_run_metadata)

    args = runner_parser("Run Mesmer segmentation (single sample)").parse_args()
    cfg = load_config(args.config)
    method_cfg = get_method_config(cfg, args.method or "mesmer")
    params = method_cfg["params"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    work = output_dir / "mesmer_patches"

    configure_dask(configure_threads())
    t_start = time.time()
    sdata = load_platform_data(cfg["data"]["platform"], args.sample_dir)
    write_patches(sdata, work, params)

    env = dict(os.environ, PYTHONNOUSERSITE="1")
    env["LD_LIBRARY_PATH"] = os.environ.get("MESMER_LD_LIBRARY_PATH", "") + ":" + env.get("LD_LIBRARY_PATH", "")
    python = os.environ.get("MESMER_PYTHON", "/opt/miniforge3/envs/mesmer_env/bin/python")
    subprocess.run([python, "-u", os.path.abspath(__file__), "--predict", str(work)], env=env, check=True)

    stitch(sdata, work)
    import sopa
    sopa.make_transcript_patches(sdata, patch_width=500, prior_shapes_key="mesmer_boundaries")
    aggregate_and_save(sdata, output_dir, args.sample_id,
                       explorer_mode=params.get("explorer_mode", "+cbm"),
                       method="mesmer", shapes_key="mesmer_boundaries")
    shutil.rmtree(work)
    elapsed = time.time() - t_start
    save_run_metadata(output_dir, "mesmer", method_cfg, elapsed)
    print(f"[DONE] Mesmer — {args.sample_id} — {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
