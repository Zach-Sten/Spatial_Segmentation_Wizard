"""
run_bering.py — Bering for a single sample.

Always starts from the 10x cells, labelled with 10x's graph-based clusters (Bering
needs a label per cell). Image: DAPI, plus the membrane stain when there is one.

The patches to Bering below keep it within a 10 GB GPU slice and stop a crash
in its edge sampler.
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config_loader import load_config, get_method_config
from utils.data_io import (
    runner_parser, configure_threads, load_platform_data, save_run_metadata, save_assignment,
    read_transcripts, PIXEL_UM, CONTROL_PREFIXES,
)

PAD = 32   # um (= image pixels here), so image patches at the border are never cut off


def spot_tables(sample_dir: Path):
    """(transcripts in 10x cells with their cluster label, all other transcripts)."""
    import pandas as pd
    path = sample_dir / "analysis" / "clustering" / "gene_expression_graphclust" / "clusters.csv"
    if not path.exists():
        raise SystemExit(f"[ERROR] Bering needs the 10x graph clusters: {path} (unpack analysis.tar.gz)")
    clusters = pd.read_csv(path, dtype={"Barcode": str})
    labels = dict(zip(clusters.Barcode, "cluster_" + clusters.Cluster.astype(str)))

    tx = read_transcripts(sample_dir, ("x_location", "y_location", "z_location", "feature_name", "qv", "cell_id"))
    tx = tx[(tx.qv >= 20) & ~tx.feature_name.str.startswith(CONTROL_PREFIXES)]
    df = pd.DataFrame({"x": tx.x_location.values, "y": tx.y_location.values, "z": tx.z_location.values,
                       "features": tx.feature_name.values, "cell": tx.cell_id.values})
    df["raw_labels"] = df.cell.map(labels)
    seg = df[df.raw_labels.notna()].copy()
    size = seg.raw_labels.value_counts()
    seg = seg[seg.raw_labels.isin(size[size >= 500].index)]
    seg["raw_cells"] = pd.factorize(seg.cell)[0] + 1
    unseg = df.drop(seg.index).drop(columns=["cell", "raw_labels"])
    return seg.drop(columns="cell"), unseg


def stain_image(sample_dir: Path, platform: str, extent_um: float):
    """DAPI (+ membrane) resampled to 1 um/px, with the margin."""
    import numpy as np
    from skimage.transform import resize
    from spatialdata.models import get_channel_names

    image = load_platform_data(platform, str(sample_dir)).images["morphology_focus"]
    array = next(iter(image["scale0"].values())) if hasattr(image, "children") else image
    names = [str(n) for n in get_channel_names(image)]
    wanted = [next(n for n in names if "dapi" in n.lower())]
    wanted += [n for n in names if any(k in n.lower() for k in ("e-cadherin", "atp1a1", "boundary", "membrane"))][:1]
    planes = []
    for n in wanted:
        c = array.sel(c=n).values.astype("float32")
        c = resize(c, tuple(int(np.ceil(s * PIXEL_UM)) for s in c.shape), anti_aliasing=True, preserve_range=True)
        planes.append(np.clip(c / np.percentile(c, 99.5), 0, 1) * 255)
    side = int(max(max(planes[0].shape), np.ceil(extent_um) + 2))
    out = np.zeros((len(planes), side + 2 * PAD, side + 2 * PAD))
    for i, c in enumerate(planes):
        out[i, PAD:PAD + c.shape[0], PAD:PAD + c.shape[1]] = c
    print(f"[INFO] Bering image channels: {wanted}")
    return out, wanted


def patch_bering(br):
    import inspect
    import types
    import torch
    from torch_geometric.loader import DataLoader
    from Bering.training import _record
    from Bering.segment import _link_prediction_clustering as links

    # the accuracy check moves each stored graph to the GPU in place: give it copies
    evaluate = _record._evaluate_metrics
    _record._evaluate_metrics = lambda trainer, loader: evaluate(
        trainer, types.SimpleNamespace(dataset=(g.clone() for g in loader.dataset)))

    # the edge sampler crashes on a batch with no between-cell edges: train edges only
    # on graphs holding two cells of 10 or more transcripts
    trainer = sys.modules[br.train.Training.__module__]
    train_edge = trainer._trainEdge

    def two_cells(loader):
        keep = [g for g in loader.dataset
                if (torch.unique(g.pos[:, 4][g.pos[:, 4] != 0], return_counts=True)[1] >= 10).sum() >= 2]
        print(f"[INFO] Bering edge training: {len(keep)} of {len(loader.dataset)} graphs", flush=True)
        assert keep, "no graph holds two cells"
        return DataLoader(keep, batch_size=loader.batch_size,
                          shuffle=isinstance(loader.sampler, torch.utils.data.RandomSampler))

    def train_edge_filtered(*args, **kwargs):
        call = inspect.signature(train_edge).bind(*args, **kwargs)
        for name in ("train_loader", "test_loader"):
            call.arguments[name] = two_cells(call.arguments[name])
        return train_edge(*call.args, **call.kwargs)

    trainer._trainEdge = train_edge_filtered

    # prediction builds the all-edges image table on the GPU: keep it in CPU memory
    source = inspect.getsource(links._get_edge_embedding)
    for old, new in (
        (".double().cuda()", ".double()"),
        ("edge_attr_image[bin_indices, :] = edge_attr_image_bin",
         "edge_attr_image[bin_indices.cpu(), :] = edge_attr_image_bin.double().cpu()"),
        ("edge_attr_image[bin_indices[i:i+_max_subplots_perRound], :] = edge_attr_image_bin",
         "edge_attr_image[bin_indices[i:i+_max_subplots_perRound].cpu(), :] = edge_attr_image_bin.double().cpu()"),
    ):
        assert source.count(old) == 1, f"Bering changed, patch no longer applies: {old}"
        source = source.replace(old, new)
    exec(source, links.__dict__)


def main():
    args = runner_parser("Run Bering segmentation (single sample)").parse_args()
    cfg = load_config(args.config)
    method_cfg = get_method_config(cfg, "bering")
    params = method_cfg["params"]
    sample_dir = Path(args.sample_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    configure_threads()
    t_start = time.time()

    seg, unseg = spot_tables(sample_dir)
    print(f"[INFO] transcripts in 10x cells {len(seg)}, outside {len(unseg)}, clusters {seg.raw_labels.nunique()}")
    img, channels = stain_image(sample_dir, cfg["data"]["platform"], max(seg.x.max(), seg.y.max(), unseg.x.max(), unseg.y.max()))
    for t in (seg, unseg):
        t[["x", "y"]] += PAD

    os.chdir(output_dir)   # Bering writes logs into the current folder, from import on
    import torch
    import Bering as br
    patch_bering(br)

    bg = br.BrGraph(seg.reset_index(drop=True), unseg.reset_index(drop=True), image=img, channels=channels)
    gpu = bg.device
    bg.device = torch.device("cpu")   # keep the graphs in CPU memory; batches are moved over in training
    br.graph.BuildWindowGraphs(bg, n_cells_perClass=10)
    br.graph.CreateData(bg, batch_size=params.get("batch_size", 4))
    bg.device = gpu

    br.train.Training(bg, node_epoches=params.get("epochs", 50), edge_epoches=params.get("epochs", 50),
                      edge_image_repr="cnn_embedding")
    try:   # so the trained networks survive a failed prediction
        torch.save({"node": bg.trainer_node.model, "edge": bg.trainer_edge.model}, output_dir / "models.pt")
    except Exception as e:
        print(f"[WARN] could not save models: {e}")
    br.tl.node_classification(bg, bg.spots_all.copy())
    br.tl.cell_segmentation(bg, use_image=True)

    s = bg.spots_all[["x", "y", "features", "predicted_cells"]].astype({"features": str, "predicted_cells": str})
    s = s[~s.predicted_cells.isin(["0", "background"])]
    save_assignment(output_dir, args.sample_id, sample_dir, s.predicted_cells.values,
                    s.x.values - PAD, s.y.values - PAD, s.features.values)
    save_run_metadata(output_dir, "bering", method_cfg, time.time() - t_start)
    print(f"[DONE] Bering — {args.sample_id} — {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
