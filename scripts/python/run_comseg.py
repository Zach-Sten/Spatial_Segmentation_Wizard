"""
run_comseg.py — ComSeg for a single sample, one SLURM array task per group of patches.

Run in one piece ComSeg takes days (about 50 h per mm² of tissue), so the wizard
submits three jobs:
    --stage prepare                    write the transcript patches
    --stage patch --task K --ntasks N  segment patches K, K+N, K+2N, ...  (array)
    --stage merge                      SOPA stitching and the usual outputs

Prior: the 10x cells, or the nuclear segmentation named by data.nuclei.
"""

import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="cudf: GPU unavailable", category=UserWarning)
warnings.filterwarnings("ignore", message="An input array is constant")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config_loader import load_config, get_method_config
from utils.data_io import (
    runner_parser, configure_threads, load_platform_data,
    aggregate_and_save, save_run_metadata, prior_key,
)

RESULTS = ("segmentation_counts.h5ad", "segmentation_polygons.json")   # json is written last


def comseg_config(params: dict) -> dict:
    """SOPA uses a passed config as-is, so every key has to be there.
    allow_disconnected_polygon: False crashes on real tissue at patch borders."""
    defaults = {"mean_cell_diameter": 10, "max_cell_radius": 17.5, "norm_vector": False, "alpha": 0.5,
                "allow_disconnected_polygon": True, "min_rna_per_cell": 20}
    return {"dict_scale": {"x": 1, "y": 1, "z": 1},
            **{k: params.get(k, v) for k, v in defaults.items()}}


def lines(path) -> int:
    with open(path) as f:
        return sum(1 for _ in f)


def finished(patch_dir: Path) -> bool:
    try:
        with open(patch_dir / RESULTS[1]) as f:
            json.load(f)
        return (patch_dir / RESULTS[0]).exists()
    except (OSError, ValueError):
        return False


def make_patches(cfg, params, args, output_dir):
    import sopa
    import sopa.utils.utils as sopa_utils
    from sopa.utils import get_transcripts_patches_dirs

    sopa_utils.HOME_CACHE_DIR = output_dir / ".sopa_cache"   # home quotas are small
    sdata = load_platform_data(cfg["data"]["platform"], args.sample_dir)
    key = prior_key(sdata, cfg, output_dir, params.get("prior_shapes_key", "cell_boundaries"))
    sopa.make_transcript_patches(sdata, patch_width=params.get("patch_width", 200),
                                 prior_shapes_key=key, write_cells_centroids=True)
    return sdata, [Path(d) for d in get_transcripts_patches_dirs(sdata)]


def main():
    parser = runner_parser("Run ComSeg segmentation (single sample)")
    parser.add_argument("--stage", required=True, choices=["prepare", "patch", "merge"])
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--ntasks", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    method_cfg = get_method_config(cfg, "comseg")
    params = method_cfg["params"]
    output_dir = Path(args.output_dir).resolve()
    work = output_dir / "comseg_work"
    configure_threads()
    t_start = time.time()

    if args.stage == "prepare":
        shutil.rmtree(work, ignore_errors=True)
        (work / "patches").mkdir(parents=True)
        dirs = make_patches(cfg, params, args, output_dir)[1]
        for d in dirs:
            shutil.copytree(d, work / "patches" / d.name)
        (work / "todo.json").write_text(json.dumps(sorted(int(d.name) for d in dirs)))
        print(f"[DONE] ComSeg prepare: {len(dirs)} patches")
        return

    todo = json.loads((work / "todo.json").read_text())

    if args.stage == "patch":
        from sopa.constants import SopaKeys
        from sopa.segmentation.methods._comseg import comseg_patch
        config = {**comseg_config(params), "gene_column": "feature_name", "prior_name": SopaKeys.SOPA_PRIOR}
        failed = []
        for i in todo[args.task::args.ntasks]:
            d = work / "patches" / str(i)
            if finished(d):
                continue
            try:
                t = time.time()
                comseg_patch(d, dict(config))
                print(f"[INFO] patch {i} done in {(time.time() - t) / 60:.1f} min", flush=True)
            except Exception as e:
                print(f"[ERROR] patch {i} failed: {type(e).__name__}: {e}", flush=True)
                failed.append(i)
        if failed:
            sys.exit(f"[ERROR] failed patches: {failed}")
        return

    # merge
    import sopa
    missing = [i for i in todo if not finished(work / "patches" / str(i))]
    if missing:
        sys.exit(f"[ERROR] {len(missing)} patches unfinished: {missing[:50]}")
    sdata, dirs = make_patches(cfg, params, args, output_dir)
    assert sorted(int(d.name) for d in dirs) == todo, "patch list differs from the prepared one"
    for d in dirs:
        src = work / "patches" / d.name
        assert lines(d / "transcripts.csv") == lines(src / "transcripts.csv"), f"patch {d.name} differs"
        for name in RESULTS:
            shutil.copy(src / name, d / name)
    sopa.settings.parallelization_backend = None
    sopa.segmentation.comseg(sdata, config=comseg_config(params),
                             min_area=params.get("min_area", 0), recover=True)
    print(f"[INFO] ComSeg cells: {len(sdata.shapes['comseg_boundaries'])}")
    aggregate_and_save(sdata, output_dir, args.sample_id,
                       explorer_mode=params.get("explorer_mode", "+cbm"), method="comseg")
    save_run_metadata(output_dir, "comseg", method_cfg, time.time() - t_start)   # merge time only
    shutil.rmtree(work)
    shutil.rmtree(output_dir / ".sopa_cache", ignore_errors=True)
    print(f"[DONE] ComSeg — {args.sample_id}")


if __name__ == "__main__":
    main()
