"""
run_bidcell.py — BIDCell deep learning segmentation for a single sample.

The wizard submits three jobs:
    --stage train    (GPU)  prepare maps and train
    --stage predict  (CPU)  prediction does not fit a 10 GB GPU slice
    --stage post     (CPU)  cleanup in a fresh process (its workers hang if it runs
                            right after prediction), then h5ad + outlines

Starts from the 10x nuclei, or the nuclear segmentation named by data.nuclei.
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config_loader import load_config, get_method_config
from utils.data_io import (
    runner_parser, configure_threads, save_run_metadata, save_assignment,
    load_nuclei, read_transcripts, inspect_morphology, PIXEL_UM,
)

# transcripts BIDCell drops before building maps (its xenium template list)
CONTROL_PREFIXES = ("NegControlProbe_", "antisense_", "NegControlCodeword_", "BLANK_", "Blank-", "NegPrb",
                    "UnassignedCodeword_", "DeprecatedCodeword_")


def get_panel_genes(sample_dir: Path):
    """Read the spatial gene panel from Xenium features.tsv.gz."""
    features_gz = sample_dir / "cell_feature_matrix" / "features.tsv.gz"
    if features_gz.exists():
        import gzip
        with gzip.open(features_gz, "rt") as f:
            genes = [line.strip().split("\t")[1] for line in f if line.strip()]
        print(f"[INFO] Panel genes from features.tsv.gz: {len(genes)}")
        return set(genes)
    # Fallback: read unique genes from transcripts
    for fname in ["transcripts.parquet", "transcripts.csv.gz"]:
        p = sample_dir / fname
        if p.exists():
            if fname.endswith(".parquet"):
                import pyarrow.parquet as pq
                genes = set(pq.read_table(p, columns=["feature_name"])["feature_name"].to_pylist())
            else:
                genes = set(pd.read_csv(p, usecols=["feature_name"])["feature_name"].unique())
            print(f"[INFO] Panel genes from transcripts: {len(genes)}")
            return genes
    return None


def prepare_bidcell_reference(
    reference_path: str,
    celltype_col: str,
    panel_genes,
    cache_dir: Path,
):
    """Generate fp_ref, fp_pos_markers, fp_neg_markers CSVs for BIDCell.

    BIDCell wants cell types as ROWS:
    - fp_ref: mean expression per type, then columns ct_idx, cell_type, atlas
    - fp_pos_markers / fp_neg_markers: 0/1 matrix, cell types x genes
    Every panel gene must be a column; genes the reference lacks are zero
    and are never used as markers.

    Files are cached so subsequent runs reuse them without recomputation.
    Returns (ref_csv, pos_csv, neg_csv) paths.
    """
    import scanpy as sc

    ref_csv = cache_dir / "sc_ref.csv"
    pos_csv = cache_dir / "sc_markers_pos.csv"
    neg_csv = cache_dir / "sc_markers_neg.csv"

    if ref_csv.exists() and pos_csv.exists() and neg_csv.exists():
        print(f"[INFO] BIDCell reference files found in cache: {cache_dir}")
        return ref_csv, pos_csv, neg_csv

    print(f"[INFO] Generating BIDCell reference files from: {reference_path}")
    ref = sc.read_h5ad(reference_path)

    if celltype_col not in ref.obs.columns:
        raise ValueError(
            f"Column '{celltype_col}' not found in reference .obs. "
            f"Available: {list(ref.obs.columns)}"
        )

    genes = sorted(g for g in (panel_genes or ref.var_names) if not g.startswith(CONTROL_PREFIXES))
    common = [g for g in genes if g in ref.var_names]
    if not common:
        raise ValueError("No overlap between reference genes and spatial panel genes.")
    print(f"[INFO] Panel genes found in reference: {len(common)} / {len(genes)}")

    X = ref[:, common].X
    cell_types = ref.obs[celltype_col].astype(str)
    sorted_types = sorted(cell_types.unique())
    means = pd.DataFrame(
        [np.asarray(X[(cell_types == ct).values].mean(axis=0)).ravel() for ct in sorted_types],
        index=sorted_types, columns=common,
    )

    pos = means.ge(means.quantile(0.9, axis=1), axis=0) & (means > 0)
    neg = means.le(means.quantile(0.1, axis=1), axis=0)

    ref_df = means.reindex(columns=genes, fill_value=0.0)
    ref_df["ct_idx"] = range(len(sorted_types))
    ref_df["cell_type"] = sorted_types
    ref_df["atlas"] = "reference"

    cache_dir.mkdir(parents=True, exist_ok=True)
    ref_df.reset_index(drop=True).to_csv(ref_csv)
    pos.reindex(columns=genes, fill_value=False).astype(int).to_csv(pos_csv)
    neg.reindex(columns=genes, fill_value=False).astype(int).to_csv(neg_csv)
    print(f"[INFO] Saved BIDCell reference ({len(sorted_types)} cell types) to {cache_dir}")

    return ref_csv, pos_csv, neg_csv


def use_nuclei(source: str, sample_dir: Path, output_dir: Path):
    """Give BIDCell our nuclei instead of letting it detect them with Cellpose."""
    import importlib
    import tifffile
    from skimage.draw import polygon

    def outlines_um():
        if source == "xenium":
            bd = pd.read_parquet(sample_dir / "nucleus_boundaries.parquet")
            for _, v in bd.groupby("cell_id", sort=False):
                yield v["vertex_x"].values, v["vertex_y"].values
        else:
            for g in load_nuclei(source, output_dir).geometry:
                p = g if g.geom_type == "Polygon" else max(g.geoms, key=lambda q: q.area)
                x, y = p.exterior.xy
                yield np.asarray(x) * PIXEL_UM, np.asarray(y) * PIXEL_UM

    def write_nuclei(config):
        with tifffile.TiffFile(config.files.fp_dapi, is_ome=False) as tf:
            h, w = tf.pages[0].shape[-2:]
        um = config.affine.target_pix_um
        # BIDCell requires this to be at least as large as its transcript map (max coordinate + 1)
        shape = (int(np.ceil(h * PIXEL_UM / um)) + 2, int(np.ceil(w * PIXEL_UM / um)) + 2)
        nuclei = np.zeros(shape, dtype=np.uint32)
        label = 0
        for label, (x, y) in enumerate(outlines_um(), start=1):
            rr, cc = polygon(y / um, x / um, shape)
            nuclei[rr, cc] = label
        tifffile.imwrite(os.path.join(config.files.data_dir, config.files.fp_nuclei),
                         nuclei, photometric="minisblack")
        print(f"[INFO] Wrote {label} nuclei as the BIDCell starting point")

    importlib.import_module("bidcell.BIDCellModel").segment_nuclei = write_nuclei


def write_config(cfg, params, args, sample_dir: Path, output_dir: Path) -> Path:
    """BIDCell's own YAML, pointed at this sample and the reference."""
    import shutil
    import yaml
    from bidcell import BIDCellModel

    if not args.reference_path:
        raise SystemExit("[ERROR] BIDCell needs a reference h5ad (data.reference_path)")
    ref_csv, pos_csv, neg_csv = prepare_bidcell_reference(
        args.reference_path, args.reference_celltype_col, get_panel_genes(sample_dir),
        output_dir / "reference_cache")

    template = params.get("config_template", cfg["data"]["platform"])
    path = output_dir / "bidcell_config.yaml"
    os.chdir(output_dir)   # the template is written into the working directory
    BIDCellModel.get_example_config(template)
    shutil.move(f"{template}_example_config.yaml", path)
    bc = yaml.safe_load(path.read_text())

    files = bc.setdefault("files", {})
    files["data_dir"] = str(output_dir)   # raw data stays untouched
    mip = sample_dir / "morphology_mip.ome.tif"
    dapi = inspect_morphology(sample_dir)["dapi"]   # proteomics kit: one file per channel
    files["fp_dapi"] = str(mip if mip.exists() else
                           dapi or sample_dir / "morphology_focus" / "morphology_focus_0000.ome.tif")
    csv = sample_dir / "transcripts.csv.gz"
    if not csv.exists():   # newer Xenium runs ship parquet only
        csv = output_dir / "transcripts.csv.gz"
        tx = pd.read_parquet(sample_dir / "transcripts.parquet")
        for c in ("feature_name", "cell_id"):
            tx[c] = tx[c].map(lambda v: v.decode() if isinstance(v, bytes) else v)
        tx.to_csv(csv, index=False)
    files["fp_transcripts"] = str(csv)
    files["fp_ref"], files["fp_pos_markers"], files["fp_neg_markers"] = map(str, (ref_csv, pos_csv, neg_csv))

    bc["cpus"] = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
    bc.setdefault("transcripts", {})["transcripts_to_filter"] = list(CONTROL_PREFIXES)
    # the template lists breast cell types; keep only names present in this reference
    types = set(pd.read_csv(ref_csv, usecols=["cell_type"])["cell_type"])
    model = bc.setdefault("model_params", {})
    model["elongated"] = [t for t in model.get("elongated", []) if t in types]
    path.write_text(yaml.dump(bc, default_flow_style=False))
    return path


def checkpoints(output_dir: Path):
    """[(epoch, step), ...] saved so far, oldest first."""
    import re
    found = (re.match(r"epoch_(\d+)_step_(\d+)$", f.stem) for f in output_dir.glob("model_outputs/*/**/*.pth"))
    return sorted((int(m[1]), int(m[2])) for m in found if m)


def train(config_path: Path, output_dir: Path, target_steps: int):
    """Preprocess and train for about target_steps.

    BIDCell saves a checkpoint at step 0 of every epoch (an epoch is shorter than
    its default save interval), so train whole epochs and predict from the last.
    """
    import yaml
    from bidcell import BIDCellModel

    model = BIDCellModel(str(config_path))
    model.preprocess()

    data_dir = Path(model.config.files.data_dir)
    patch_dirs = data_dir.glob("**/" + Path(model.config.files.dir_patches).name + "*")
    n_patches = max((len(list(d.iterdir())) for d in patch_dirs if d.is_dir()), default=0)
    if not n_patches:
        raise RuntimeError(f"BIDCell made no training patches under {data_dir}")
    last_epoch = int(np.ceil(target_steps / n_patches)) + 1

    cfg = yaml.safe_load(config_path.read_text())
    # The model has one input channel per reference gene, while the expression maps
    # have one per gene seen in the transcripts. Give both the same genes, same order.
    genes = (data_dir / model.config.files.fp_gene_names).read_text().splitlines()
    for key in ("fp_ref", "fp_pos_markers", "fp_neg_markers"):
        src = Path(cfg["files"][key])
        df = pd.read_csv(src, index_col=0)
        meta = [c for c in ("ct_idx", "cell_type", "atlas") if c in df.columns]
        out = data_dir / f"aligned_{src.name.removeprefix('aligned_')}"
        df.reindex(columns=genes + meta, fill_value=0).to_csv(out)
        cfg["files"][key] = str(out)

    # BIDCell saves every min(model_freq, test_step) steps, so test_step must be nonzero here
    never = 10**9
    cfg.setdefault("training_params", {}).update(
        total_epochs=last_epoch, total_steps=last_epoch * n_patches, model_freq=never)
    cfg.setdefault("testing_params", {}).update(test_epoch=last_epoch, test_step=never)
    config_path.write_text(yaml.safe_dump(cfg))
    print(f"[INFO] {len(genes)} genes; {n_patches} patches per epoch; training {last_epoch} epochs")
    try:
        BIDCellModel(str(config_path)).train()
    except RuntimeError as e:   # large samples can run out of GPU memory part-way
        if not checkpoints(output_dir):
            raise
        print(f"[WARN] Training stopped early ({e}); using the last saved checkpoint")


def predict(config_path: Path, output_dir: Path):
    """Prediction + stitching of the shifted grids, from the last checkpoint, on CPU."""
    import torch
    import yaml
    from bidcell.config import load_config as load_bidcell_config
    from bidcell.model.predict import fill_grid, predict as run_predict

    saved = checkpoints(output_dir)
    if not saved:
        raise RuntimeError("No BIDCell checkpoint: did the train stage run?")
    epoch, step = saved[-1]
    cfg = yaml.safe_load(config_path.read_text())
    cfg["testing_params"].update(test_epoch=epoch, test_step=step)
    config_path.write_text(yaml.safe_dump(cfg))

    load = torch.load
    torch.load = lambda *a, **k: load(*a, **{**k, "map_location": "cpu"})   # saved on GPU
    config = load_bidcell_config(str(config_path))
    out = Path(run_predict(config))
    fill_grid(config, out.parent.name)


def post(config_path: Path, sample_dir: Path, output_dir: Path, sample_id: str):
    """Cleanup of the predicted mask, then the count table and outlines."""
    import cv2
    import shapely
    import tifffile
    from skimage.measure import find_contours, regionprops
    from bidcell.config import load_config as load_bidcell_config
    from bidcell.model.postprocess_predictions import postprocess_predictions

    cv2.setNumThreads(0)
    config = load_bidcell_config(str(config_path))
    name = "epoch_%d_step_%d" % (config.testing_params.test_epoch, config.testing_params.test_step)
    pred = max(output_dir.glob(f"model_outputs/*/test_output/{name}.tif"), key=os.path.getmtime)
    postprocess_predictions(config, pred.parent.parent.name)

    mask = tifffile.imread(pred.with_name(name + "_connected.tif"))   # 1 um/px, transcript origin
    polys = {}
    for p in regionprops(mask):
        c = find_contours(np.pad(p.image, 1).astype(float), 0.5)[0]
        if len(c) > 3:
            polys[str(p.label)] = shapely.make_valid(
                shapely.Polygon(np.c_[c[:, 1] - 1 + p.bbox[1], c[:, 0] - 1 + p.bbox[0]]))
    tx = read_transcripts(sample_dir)
    tx = tx[tx.qv >= 20]
    ix = np.clip(tx.x_location.values.round().astype(int), 0, mask.shape[1] - 1)
    iy = np.clip(tx.y_location.values.round().astype(int), 0, mask.shape[0] - 1)
    label = mask[iy, ix]
    keep = label > 0
    save_assignment(output_dir, sample_id, sample_dir, label[keep], tx.x_location.values[keep],
                    tx.y_location.values[keep], tx.feature_name.values[keep], polys)


def main():
    parser = runner_parser("Run BIDCell segmentation (single sample)")
    parser.add_argument("--stage", required=True, choices=["train", "predict", "post"])
    parser.add_argument("--reference-path", default=None)
    parser.add_argument("--reference-celltype-col", default="cell_type")
    args = parser.parse_args()
    if args.stage != "train":   # before anything imports torch or numpy-backed libraries
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    cfg = load_config(args.config)
    method_cfg = get_method_config(cfg, "bidcell")
    params = method_cfg["params"]
    sample_dir = Path(args.sample_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    configure_threads(1 if args.stage == "post" else None)
    t_start = time.time()
    config_path = output_dir / "bidcell_config.yaml"

    if args.stage == "train":
        import shutil
        shutil.rmtree(output_dir / "model_outputs", ignore_errors=True)   # no stale checkpoints
        config_path = write_config(cfg, params, args, sample_dir, output_dir)
        use_nuclei(cfg["data"].get("nuclei", "xenium"), sample_dir, output_dir)
        train(config_path, output_dir, params.get("target_steps", 4000))
    elif args.stage == "predict":
        os.chdir(output_dir)
        predict(config_path, output_dir)
    else:
        os.chdir(output_dir)
        post(config_path, sample_dir, output_dir, args.sample_id)

    save_run_metadata(output_dir, "bidcell" if args.stage == "post" else f"bidcell_{args.stage}", method_cfg, time.time() - t_start)
    print(f"[DONE] BIDCell {args.stage} — {args.sample_id} — {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
