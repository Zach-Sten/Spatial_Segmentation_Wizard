"""
run_cellpose.py — Cellpose segmentation for a single sample.

Called by the generated SLURM script with sample-specific paths:
    python run_cellpose.py --config CONFIG --sample-dir /path/to/output-XETG... \
                           --output-dir /path/to/cellpose_reseg/XETG... --sample-id XETG...
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config_loader import load_config, get_method_config
from utils.data_io import (
    runner_parser,
    configure_threads, configure_dask, load_platform_data,
    aggregate_and_save, save_run_metadata, timed,
    inspect_morphology, read_transcripts, PIXEL_UM, CONTROL_PREFIXES,
)


def rna_image(sdata, sample_dir):
    """Two-channel image for whole-cell Cellpose: DAPI + the 18S stain, or, without that
    stain, a channel drawn from transcript density. Returns (image key, channel names)."""
    import numpy as np
    from spatialdata.models import Image2DModel, get_channel_names
    from spatialdata.transformations import get_transformation

    image = sdata.images["morphology_focus"]
    names = [str(n) for n in get_channel_names(image)]
    dapi = next(n for n in names if "dapi" in n.lower())
    stain = next((n for n in names if "18s" in n.lower()), None)
    if stain:
        print(f"[INFO] Cellpose RNA channels: {dapi} + {stain} stain")
        return "morphology_focus", [dapi, stain]

    array = next(iter(image["scale0"].values())) if hasattr(image, "children") else image
    nuclear = array.sel(c=dapi).values
    # proteomics-kit runs keep 18S in its own file, which is not part of morphology_focus
    own_file = next((f for _, n, f in inspect_morphology(sample_dir)["channels"] if "18s" in n.lower()), None)
    if own_file:
        import tifffile
        second, label = tifffile.imread(own_file, key=0), "18S"
    else:
        from scipy.ndimage import gaussian_filter
        tx = read_transcripts(sample_dir)
        tx = tx[(tx.qv >= 20) & ~tx.feature_name.str.startswith(CONTROL_PREFIXES)]
        h, w = nuclear.shape
        counts = np.zeros((h, w), "float32")
        ix = (tx.x_location.values / PIXEL_UM).astype(int)
        iy = (tx.y_location.values / PIXEL_UM).astype(int)
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        np.add.at(counts, (iy[inside], ix[inside]), 1)
        smooth = gaussian_filter(counts, sigma=7)                       # 1.5 um
        sample = smooth[::4, ::4]
        top = np.percentile(sample[sample > sample.max() * 1e-3], 99.5)
        second, label = (np.clip(smooth / top, 0, 1) * 65535).astype(nuclear.dtype), "transcripts"
    print(f"[INFO] Cellpose RNA channels: {dapi} + {label}")
    sdata.images["cellpose_rna_image"] = Image2DModel.parse(
        np.stack([nuclear, second]), dims=("c", "y", "x"), c_coords=[dapi, label],
        chunks=(1, 2048, 2048), transformations=get_transformation(image, get_all=True))
    return "cellpose_rna_image", [dapi, label]


def main():
    args = runner_parser("Run Cellpose segmentation (single sample)").parse_args()

    cfg = load_config(args.config)
    method = args.method or "cellpose"
    method_cfg = get_method_config(cfg, method)
    params = method_cfg["params"]
    platform = cfg["data"]["platform"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Ensure dask workers find the pre-cached CPSAM model (cellpose 4.x)
    # rather than attempting an internet download on HPC nodes.
    if "CELLPOSE_LOCAL_MODELS_PATH" not in os.environ:
        os.environ["CELLPOSE_LOCAL_MODELS_PATH"] = "/opt/cellpose_models"

    cpus = configure_threads()
    configure_dask(cpus)
    t_start = time.time()

    print("=" * 60)
    print(f"  Cellpose — {args.sample_id}")
    print(f"  Input:  {args.sample_dir}")
    print(f"  Output: {output_dir}")
    print("=" * 60)

    sdata = load_platform_data(platform, args.sample_dir)

    import sopa
    image_key, channels = "morphology_focus", params.get("channels", ["DAPI"])
    if method == "cellpose_rna":
        image_key, channels = rna_image(sdata, args.sample_dir)
    sopa.segmentation.tissue(sdata, image_key="morphology_focus")
    sopa.make_image_patches(
        sdata,
        image_key=image_key,
        patch_width=params.get("patch_width", 1200),
        patch_overlap=params.get("patch_overlap", 50),
    )
    # GPU check
    use_gpu = params.get("gpu", True)
    if use_gpu:
        try:
            import torch
            if not torch.cuda.is_available():
                print("[WARN] GPU not available, falling back to CPU")
                use_gpu = False
            else:
                print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        except ImportError:
            use_gpu = False

    # Dask workers would each load the model onto the same GPU (out of memory on a
    # 10 GB slice), so patches run one at a time on GPU and in parallel on CPU.
    sopa.settings.parallelization_backend = None if use_gpu else "dask"

    @timed("Cellpose segmentation")
    def _run():
        sopa.segmentation.cellpose(
            sdata,
            channels=channels,
            image_key=image_key,
            diameter=params.get("diameter", 35),
            gpu=use_gpu,
        )
    _run()

    # Transcript patches for aggregation
    sopa.make_transcript_patches(sdata, patch_width=500, prior_shapes_key="cellpose_boundaries")

    aggregate_and_save(
        sdata, output_dir, args.sample_id,
        explorer_mode=params.get("explorer_mode", "+cbm"),
        method="cellpose",
    )

    elapsed = time.time() - t_start
    save_run_metadata(output_dir, "cellpose", method_cfg, elapsed)
    print(f"[DONE] Cellpose — {args.sample_id} — {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
