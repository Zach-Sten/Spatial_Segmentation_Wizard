"""
run_segger.py — Segger for a single sample.

Segger lives in its own conda env and is run through its command line. It reads a
Xenium folder, so we hand it a small one: transcripts plus the starting boundaries
(the 10x ones, or the nuclear segmentation named by data.nuclei).
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config_loader import load_config, get_method_config
from utils.data_io import (
    runner_parser, configure_threads, save_run_metadata, save_assignment,
    load_nuclei, as_str, PIXEL_UM,
)


def prepare_input(cfg, sample_dir: Path, output_dir: Path, inp: Path):
    import numpy as np
    import pandas as pd
    import shapely

    shutil.rmtree(inp, ignore_errors=True)
    inp.mkdir(parents=True)
    shutil.copy(sample_dir / "experiment.xenium", inp)
    version = json.loads((sample_dir / "experiment.xenium").read_text()).get("analysis_sw_version", "")
    # Segger's Xenium 1.x reader expects -1 for "no cell", later versions UNASSIGNED
    unassigned = "-1" if version.split("-")[-1].startswith("1.") else "UNASSIGNED"

    tx = pd.read_parquet(sample_dir / "transcripts.parquet")
    for c in ("cell_id", "feature_name"):
        tx[c] = as_str(tx[c]).values

    source = cfg["data"].get("nuclei", "xenium")
    if source == "xenium":
        for name in ("nucleus_boundaries.parquet", "cell_boundaries.parquet"):
            shutil.copy(sample_dir / name, inp)
        have = set(as_str(pd.read_parquet(inp / "cell_boundaries.parquet").cell_id))
        outside = ~tx.cell_id.isin(have)
        tx.loc[outside, "cell_id"] = unassigned
        tx.loc[outside, "overlaps_nucleus"] = 0
    else:
        polys = [g if g.geom_type == "Polygon" else max(g.geoms, key=lambda p: p.area)
                 for g in load_nuclei(source, output_dir).geometry]
        polys = [shapely.affinity.scale(p, PIXEL_UM, PIXEL_UM, origin=(0, 0)) for p in polys]
        xy, which = shapely.get_coordinates([p.exterior for p in polys], return_index=True)
        names = np.array([f"n{i + 1}" for i in range(len(polys))])
        table = pd.DataFrame({"cell_id": names[which], "vertex_x": xy[:, 0], "vertex_y": xy[:, 1],
                              "label_id": which + 1})
        for name in ("nucleus_boundaries.parquet", "cell_boundaries.parquet"):
            table.to_parquet(inp / name)
        points = shapely.points(tx.x_location.values, tx.y_location.values)
        pi, gi = shapely.STRtree(polys).query(points, predicate="within")
        cell = np.full(len(tx), unassigned, dtype=object)
        cell[pi] = names[gi]
        tx["cell_id"] = cell
        tx["overlaps_nucleus"] = (cell != unassigned).astype("uint8")
    tx.to_parquet(inp / "transcripts.parquet")
    print(f"[INFO] Segger input: {int((tx.cell_id != unassigned).sum())} of {len(tx)} transcripts in a cell")


def main():
    args = runner_parser("Run Segger segmentation (single sample)").parse_args()
    cfg = load_config(args.config)
    method_cfg = get_method_config(cfg, "segger")
    params = method_cfg["params"]
    sample_dir = Path(args.sample_dir)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_threads()
    t_start = time.time()

    inp, raw = output_dir / "segger_input", output_dir / "segger_output"
    prepare_input(cfg, sample_dir, output_dir, inp)
    shutil.rmtree(raw, ignore_errors=True)
    raw.mkdir()

    python = os.environ.get("SEGGER_PYTHON", "/opt/miniforge3/envs/segger_env/bin/python")
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    env["LD_LIBRARY_PATH"] = os.environ.get("SEGGER_LD_LIBRARY_PATH", "") + ":" + env.get("LD_LIBRARY_PATH", "")
    subprocess.run([str(Path(python).parent / "segger"), "segment", "-i", str(inp), "-o", str(raw),
                    "--n-epochs", str(params.get("n_epochs", 20))], env=env, check=True)

    import pandas as pd
    s = pd.read_parquet(raw / "segger_segmentation.parquet")
    s = s[s.segger_cell_id.notna() & (s.segger_similarity >= s.similarity_threshold)]
    v = pd.read_parquet(inp / "transcripts.parquet").iloc[s.row_index.values]
    keep = (v.qv >= 20).values
    save_assignment(output_dir, args.sample_id, sample_dir, s.segger_cell_id.values[keep],
                    v.x_location.values[keep], v.y_location.values[keep], v.feature_name.values[keep])
    shutil.rmtree(inp)
    save_run_metadata(output_dir, "segger", method_cfg, time.time() - t_start)
    print(f"[DONE] Segger — {args.sample_id} — {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
