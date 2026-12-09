"""
run_qc.py — QC across all completed segmentation results for a single sample.

Auto-discovers completed methods by scanning *_reseg/ dirs for h5ad files.
Computes summary + morphological metrics in Python (shapely / scipy).

Called by the generated SLURM script:
    python run_qc.py --config CONFIG --sample-id XETG... --slide-dir /path/to/slide_folder
                     [--sample-dir /path/to/raw/output-XETG...]
"""

import os
import sys
import time
import math
import argparse
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config_loader import load_config, get_method_config, get_output_base_override
from utils.data_io import PIXEL_UM, configure_threads, save_run_metadata, timed


# CellSPA was removed 2026-08-13: its usage had shrunk to one tryCatch'd
# processingSPE() call in an R subprocess whose only output was four base
# statistics — now computed directly in compute_summary_stats(). Its
# morphological metrics were dropped long before (generatePolygon() returned
# 0 polygons on our boundary format) in favor of the shapely-based
# compute_morphological_metrics(). The summary CSV keeps the historical
# name cellspa.csv; the wizard method key stays cellspa_qc.

# ── PDF report R script path (standalone file — see scripts/r/qc_report.R) ────
_QC_REPORT_R_SCRIPT = Path(__file__).resolve().parent.parent / "r" / "qc_report.R"


def count_total_transcripts(sample_dir: Path) -> Optional[int]:
    """Count total transcripts in the raw Xenium sample directory."""
    tx_parquet = sample_dir / "transcripts.parquet"
    tx_csv_gz  = sample_dir / "transcripts.csv.gz"
    try:
        if tx_parquet.exists():
            return len(pd.read_parquet(tx_parquet, columns=["transcript_id"]))
        elif tx_csv_gz.exists():
            return len(pd.read_csv(tx_csv_gz, usecols=["transcript_id"]))
    except Exception as e:
        print(f"[WARN] Could not count transcripts: {e}")
    return None


def load_boundary_geodataframe(method_output_dir: Path, adata) -> Optional[object]:
    """Load cell boundary geometries as a GeoDataFrame, indexed by cell_id.

    Handles both GeoParquet format (proseg/baysor sopa output) and Xenium native
    format (regular parquet with vertex_x, vertex_y, cell_id columns).
    Returns None if boundaries are unavailable.
    """
    import geopandas as gpd
    from shapely.geometry import Polygon, MultiPolygon

    boundary_parquet = next(
        (p for p in [
            method_output_dir / "cell_boundaries.parquet",
            method_output_dir / "cell_segmentation" / "cell_boundaries.parquet",
        ] if p.exists()),
        None,
    )
    if boundary_parquet is None:
        print(f"[INFO] No cell_boundaries.parquet found in {method_output_dir}")
        return None

    cell_ids = set(adata.obs_names.astype(str))

    # Try GeoParquet first (proseg/baysor sopa output)
    try:
        gdf = gpd.read_parquet(boundary_parquet)
        gdf.index = gdf.index.astype(str)
        # Some outputs name their cells in a cell_id column and leave a row-number index
        if "cell_id" in gdf.columns:
            ids = gdf["cell_id"].astype(str)
            if (ids != gdf.index).any() and ids.isin(cell_ids).sum() >= gdf.index.isin(cell_ids).sum():
                gdf.index = ids.to_numpy()
        gdf = gdf[gdf.index.isin(cell_ids)].copy()

        # Resolve MultiPolygon: keep largest component
        def _resolve(geom):
            if isinstance(geom, MultiPolygon):
                return max(geom.geoms, key=lambda p: p.area)
            return geom
        gdf["geometry"] = gdf["geometry"].apply(_resolve)

        print(f"[INFO] Loaded GeoParquet boundaries: {len(gdf)} shapes")
        return gdf
    except Exception as e:
        if "geo metadata" not in str(e).lower() and "missing geo" not in str(e).lower():
            print(f"[WARN] Could not load boundary GeoParquet: {e}")
            return None

    # Xenium native format: regular parquet with vertex_x, vertex_y, cell_id
    try:
        df = pd.read_parquet(boundary_parquet)
        if not all(c in df.columns for c in ["vertex_x", "vertex_y", "cell_id"]):
            print(f"[WARN] Unexpected Xenium boundary parquet columns: {list(df.columns)}")
            return None

        df["cell_id"] = df["cell_id"].astype(str)
        df = df[df["cell_id"].isin(cell_ids)]

        polys = {}
        for cell_id, group in df.groupby("cell_id"):
            coords = list(zip(group["vertex_x"], group["vertex_y"]))
            if len(coords) >= 3:
                polys[cell_id] = Polygon(coords)

        gdf = gpd.GeoDataFrame(
            {"geometry": list(polys.values())},
            index=list(polys.keys()),
        )
        print(f"[INFO] Loaded Xenium native boundaries: {len(gdf)} shapes")
        return gdf
    except Exception as e:
        print(f"[WARN] Could not load Xenium native boundary parquet: {e}")
        return None


def load_nucleus_geodataframe(sample_dir: Path) -> Optional[object]:
    """Load all nucleus boundary geometries from a Xenium raw sample directory.

    Loads all nuclei (unfiltered) so they can be spatially joined against any
    reseg method's cell boundaries regardless of cell ID scheme.
    Returns None if not found.
    """
    nucleus_parquet = next(
        (p for p in [
            sample_dir / "nucleus_segmentation" / "nucleus_boundaries.parquet",
            sample_dir / "nucleus_boundaries.parquet",
        ] if p.exists()),
        None,
    )
    if nucleus_parquet is None:
        return None

    try:
        from shapely.geometry import Polygon
        import geopandas as gpd

        df = pd.read_parquet(nucleus_parquet)
        if not all(c in df.columns for c in ["vertex_x", "vertex_y", "cell_id"]):
            return None

        df["cell_id"] = df["cell_id"].astype(str)

        polys = {}
        for cell_id, group in df.groupby("cell_id"):
            coords = list(zip(group["vertex_x"], group["vertex_y"]))
            if len(coords) >= 3:
                polys[cell_id] = Polygon(coords)

        gdf = gpd.GeoDataFrame(
            {"geometry": list(polys.values())},
            index=list(polys.keys()),
        )
        print(f"[INFO] Loaded nucleus boundaries: {len(gdf)} shapes")
        return gdf
    except Exception as e:
        print(f"[WARN] Could not load nucleus boundaries: {e}")
        return None


def to_microns(gdf, nucleus_gdf):
    """Image-based methods (Cellpose, StarDist) save outlines in image pixels; nuclei are
    in microns. An extent far beyond the nuclei's means pixels: convert."""
    if nucleus_gdf is not None and len(nucleus_gdf) and gdf.total_bounds[2] > 2 * nucleus_gdf.total_bounds[2]:
        print("[INFO] Outlines are in pixels; converting to microns")
        gdf = gdf.set_geometry(gdf.geometry.scale(PIXEL_UM, PIXEL_UM, origin=(0, 0)))
    return gdf


NUCLEAR_METHODS = ["cellpose", "stardist", "mesmer_nuclear"]   # outline nuclei, not whole cells


def generate_region_page(outlines: dict, sample_dir: Path, out_path: Path,
                         width: float = 250.0, seed: int = 0, nuclei=None):
    """Letter-size pages comparing outlines in the same three regions of the DAPI image.

    Nuclear segmentations (10x nuclei first, if given) make up the first block, whole-cell
    ones follow. outlines is {method: GeoSeries in microns}; nuclei is a GeoDataFrame.
    Regions are drawn at random (fixed seed) from the tiles that hold at least the median
    number of cells.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    import shapely
    import tifffile

    image = next((p for p in [sample_dir / "morphology_focus" / "morphology_focus_0000.ome.tif",
                              sample_dir / "morphology_focus.ome.tif",
                              sample_dir / "morphology_mip.ome.tif"] if p.exists()), None)
    if image is None or not outlines:
        print("[WARN] Region page skipped: no DAPI image or no outlines")
        return
    with tifffile.TiffFile(image, is_ome=False) as tif:   # this file's channel only, full resolution
        dapi = tif.pages[0].asarray()
    vmax = np.percentile(dapi[::4, ::4], 99.5)

    reference = outlines.get("xenium")
    centroids = (reference if reference is not None else next(iter(outlines.values()))).centroid
    bins = [max(1, int(dapi.shape[i] * PIXEL_UM // width)) for i in (1, 0)]
    tiles = np.histogram2d(centroids.x, centroids.y, bins=bins,
                           range=[[0, bins[0] * width], [0, bins[1] * width]])[0]
    candidates = np.argwhere((tiles > 0) & (tiles >= np.median(tiles[tiles > 0])))
    picks = np.random.default_rng(seed).choice(len(candidates), min(3, len(candidates)), replace=False)
    windows = candidates[picks] * width

    def rings(shapes, x, y):
        near = shapes.iloc[shapes.sindex.query(shapely.box(x, y, x + width, y + width))]
        near = near.explode(index_parts=False)
        return [np.asarray(g.exterior.coords) for g in near[near.geom_type == "Polygon"]]

    # blocks of up to four methods: (section, [(name, shapes, 10x reference)])
    nuclear = [(m, outlines[m], None) for m in NUCLEAR_METHODS if m in outlines]
    if nuclei is not None and len(nuclei):
        nuclear = [("10x nuclei", nuclei.geometry, None)] + [(m, g, nuclei.geometry) for m, g, _ in nuclear]
    whole = [("10x cells" if m == "xenium" else m, g, None if m == "xenium" else reference)
             for m, g in outlines.items() if m not in NUCLEAR_METHODS]
    ncol, blocks, side = 4, 2, 1.52          # two blocks a page, panels in inches
    sections = [(label, group[i:i + ncol])
                for label, group in [("Nuclear segmentation", nuclear), ("Whole-cell segmentation", whole)]
                for i in range(0, len(group), ncol)]
    gap, title, head = 0.04, 0.5, 0.45
    left = (8.5 - ncol * side) / 2 + 0.1
    block_height = title + len(windows) * (side + gap)
    with PdfPages(out_path) as pdf:
        for start in range(0, len(sections), blocks):
            fig = plt.figure(figsize=(8.5, 11))
            for block, (label, panels) in enumerate(sections[start:start + blocks]):
                fig.text(left / 8.5, 1 - (head + block * block_height + 0.09) / 11, label,
                         fontsize=9, fontweight="bold", va="center")
                for col, (name, shapes, under) in enumerate(panels):
                    for i, (x, y) in enumerate(windows):
                        top = head + block * block_height + title + i * (side + gap)
                        ax = fig.add_axes([(left + col * side) / 8.5, 1 - (top + side) / 11,
                                           (side - gap) / 8.5, side / 11])
                        ax.set_xticks([])
                        ax.set_yticks([])
                        ax.imshow(dapi[int(y / PIXEL_UM):int((y + width) / PIXEL_UM),
                                       int(x / PIXEL_UM):int((x + width) / PIXEL_UM)],
                                  cmap="gray", vmin=0, vmax=vmax, extent=(x, x + width, y + width, y))
                        if under is not None:   # 10x underneath, to show what changed
                            ax.add_collection(LineCollection(rings(under, x, y), colors="#2f7bff", linewidths=0.6))
                        color = "#2f7bff" if name.startswith("10x") else "#ee9b00"
                        ax.add_collection(LineCollection(rings(shapes, x, y), colors=color, linewidths=0.5))
                        ax.set_xlim(x, x + width)
                        ax.set_ylim(y + width, y)
                        if col == 0:
                            ax.set_ylabel(f"region {i + 1}", fontsize=8)
                        if i == 0:
                            ax.set_title(f"{name}\n{len(shapes):,} outlines", fontsize=8)
            fig.suptitle(f"Region comparison: three {width:.0f} um windows over DAPI",
                         fontsize=10, y=1 - 0.12 / 11)
            fig.legend(handles=[Line2D([], [], color="#ee9b00", label="method outlines"),
                                Line2D([], [], color="#2f7bff", label="10x outlines")],
                       loc="lower center", ncol=2, fontsize=8, frameon=False, borderaxespad=0.1)
            pdf.savefig(fig, dpi=220)
            plt.close(fig)
    print(f"[INFO] Region page saved: {out_path}")


def compute_morphological_metrics(gdf, adata, nucleus_gdf=None) -> Optional[pd.DataFrame]:
    """Compute per-cell morphological metrics from shapely polygon geometry.

    Metrics:
        cell_area    : polygon area
        perimeter    : polygon perimeter
        elongation   : major_axis / minor_axis (minimum rotated rectangle; 1 = circular)
        circularity  : 4π * area / perimeter²  (1 = perfect circle)
        compactness  : √(4π * area) / perimeter (isoperimetric quotient square root)
        eccentricity : √(1 - (minor/major)²)   (0 = circular, 1 = line)
        solidity     : area / convex_hull_area
        convexity    : convex_hull_perimeter / perimeter
        density      : area / bounding_box_area
        nuclear_ratio: nucleus_area / cell_area  (spatial join — works across any cell ID scheme)
    """
    # Pre-compute nuclear areas via spatial join so all methods get nuclear_ratio,
    # regardless of whether their cell IDs match the Xenium nucleus IDs.
    # Strategy: project each nucleus centroid into whatever cell polygon contains it,
    # then use that nucleus's area. Cells with multiple nuclei keep the largest.
    nuc_area_by_cell = {}
    if nucleus_gdf is not None and len(nucleus_gdf) > 0:
        try:
            import geopandas as gpd
            nuc_cents = nucleus_gdf.copy()
            nuc_cents["_nuc_area"] = nucleus_gdf.geometry.area
            nuc_cents["geometry"] = nucleus_gdf.geometry.centroid

            joined = gpd.sjoin(
                nuc_cents[["geometry", "_nuc_area"]],
                gdf[["geometry"]].rename_axis(None),  # a named index would replace "index_right"
                how="inner",
                predicate="within",
            )
            nuc_area_by_cell = (
                joined["_nuc_area"]
                .groupby(joined["index_right"])
                .max()
                .to_dict()
            )
            print(f"[INFO] Nuclear areas matched to {len(nuc_area_by_cell)} / {len(gdf)} cells")
        except Exception as e:
            print(f"[WARN] Nuclear area spatial join failed: {e}")

    rows = []
    n_empty = 0
    n_failed = 0
    first_error = None
    for cell_id, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            n_empty += 1
            continue
        try:
            area = geom.area
            peri = geom.length

            # Minimum rotated rectangle → major / minor axes
            rect = geom.minimum_rotated_rectangle
            rc   = list(rect.exterior.coords)
            s0   = math.sqrt((rc[1][0] - rc[0][0])**2 + (rc[1][1] - rc[0][1])**2)
            s1   = math.sqrt((rc[2][0] - rc[1][0])**2 + (rc[2][1] - rc[1][1])**2)
            major = max(s0, s1)
            minor = min(s0, s1)

            elongation   = major / minor if minor > 0 else float("nan")
            eccentricity = math.sqrt(1 - (minor / major) ** 2) if major > 0 else float("nan")
            circularity  = (4 * math.pi * area / peri ** 2) if peri > 0 else float("nan")
            compactness  = (math.sqrt(4 * math.pi * area) / peri) if peri > 0 else float("nan")

            hull      = geom.convex_hull
            solidity  = area / hull.area if hull.area > 0 else float("nan")
            convexity = hull.length / peri if peri > 0 else float("nan")

            b        = geom.bounds  # (minx, miny, maxx, maxy)
            bbox_a   = (b[2] - b[0]) * (b[3] - b[1])
            density  = area / bbox_a if bbox_a > 0 else float("nan")

            centroid = geom.centroid
            rec = {
                "cell_id":          str(cell_id),
                "cell_area":        area,
                "perimeter":        peri,
                "elongation":       elongation,
                "circularity":      circularity,
                "compactness":      compactness,
                "eccentricity":     eccentricity,
                "solidity":         solidity,
                "convexity":        convexity,
                "density":          density,
                "cell_centroid_x":  centroid.x,
                "cell_centroid_y":  centroid.y,
            }

            if nuc_area_by_cell:
                nuc_area = nuc_area_by_cell.get(cell_id)
                if nuc_area is not None:
                    rec["nuclear_ratio"] = nuc_area / area if area > 0 else float("nan")

            rows.append(rec)
        except Exception as e:
            n_failed += 1
            if first_error is None:
                first_error = e
            continue

    # Dropped cells skew every downstream morphological statistic, so account for
    # them out loud rather than silently reporting on whatever survived.
    n_skipped = n_empty + n_failed
    if n_skipped:
        pct = 100.0 * n_skipped / len(gdf) if len(gdf) else 0.0
        level = "WARN" if pct >= 1.0 else "INFO"
        print(f"[{level}] compute_morphological_metrics: skipped {n_skipped} / {len(gdf)} "
              f"cells ({pct:.1f}%) — {n_empty} empty geometry, {n_failed} raised")
        if first_error is not None:
            print(f"[{level}] first failure: {type(first_error).__name__}: {first_error}")

    if not rows:
        print("[WARN] compute_morphological_metrics: no valid geometries processed")
        return None
    df = pd.DataFrame(rows)
    print(f"[INFO] Morphological metrics computed: {len(df)} cells, "
          f"columns: {[c for c in df.columns if c != 'cell_id']}")
    return df


def _accumulate_family(acc: dict, family: str, df: pd.DataFrame, method: str):
    """Tag df with the method name and queue it for the merged <family>.csv."""
    df = df.copy()
    df["method"] = method
    acc.setdefault(family, []).append(df)


def write_merged_families(acc: dict, qc_dir: Path):
    """Write one <family>.csv per accumulated family — all methods stacked,
    distinguished by the `method` column."""
    for family, dfs in acc.items():
        merged = pd.concat(dfs, ignore_index=True, sort=False)
        out = qc_dir / f"{family}.csv"
        merged.to_csv(out, index=False)
        print(f"[INFO] {out.name}: {len(merged)} rows, {merged['method'].nunique()} methods")


def _clean_stale_qc_files(qc_dir: Path):
    """Remove per-method QC files written by earlier pipeline versions, so a
    rerun into an existing qc dir doesn't mix old per-method and new merged
    outputs. counts_<method>.mtx is still current and cellseg_*.csv predates
    this pipeline, so both are left alone."""
    for pattern in ("annotations_*.csv", "cellspa_*.csv", "coords_*.csv",
                    "meta_*.csv", "morpho_*.csv", "run_cellspa_*.R", "run_cellspa.R"):
        for stale in qc_dir.glob(pattern):
            stale.unlink()


def export_matrices(adata, method: str, qc_dir: Path, acc: Optional[dict] = None):
    """Export counts_<method>.mtx and accumulate coords/meta for the merged CSVs.

    counts stays per method — MatrixMarket format has no columns to carry a
    method label; its column order matches the cell_id order of that method's
    rows in coords.csv / meta.csv.
    """
    from scipy.io import mmwrite
    import scipy.sparse as sp

    # Write genes × cells MTX
    X = adata.X if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    mmwrite(str(qc_dir / f"counts_{method}.mtx"), X.T)

    if acc is None:
        return

    # Extract spatial coords — sopa stores them in obsm['spatial']
    if "spatial" in adata.obsm:
        coords = adata.obsm["spatial"][:, :2]
    else:
        xy_cols = [c for c in adata.obs.columns if c in ("x", "y", "spatial_x", "spatial_y")]
        coords = adata.obs[xy_cols[:2]].values if len(xy_cols) >= 2 else None

    if coords is not None:
        _accumulate_family(acc, "coords",
                           pd.DataFrame({"cell_id": adata.obs_names.astype(str),
                                         "x": coords[:, 0], "y": coords[:, 1]}), method)
    else:
        print(f"[WARN] No spatial coordinates found for {method}")

    numeric_obs = adata.obs.select_dtypes(include="number").copy()
    numeric_obs.index = adata.obs_names
    meta_df = numeric_obs.rename_axis("cell_id").reset_index()
    meta_df["cell_id"] = meta_df["cell_id"].astype(str)
    _accumulate_family(acc, "meta", meta_df, method)


def compute_summary_stats(adata, method: str, qc_dir: Path, acc: Optional[dict] = None) -> pd.DataFrame:
    """Per-method QC summary row (replaces the former CellSPA R round-trip).

    Zero-count cells are dropped before the medians — the visible effect of
    CellSPA's processingSPE() on our data. Also exports counts_<method>.mtx
    and accumulates coords/meta via export_matrices().
    """
    import scipy.sparse as sp

    export_matrices(adata, method, qc_dir, acc)

    X = adata.X if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    counts_per_cell = np.asarray(X.sum(axis=1)).ravel()
    genes_per_cell = np.asarray((X > 0).sum(axis=1)).ravel()
    keep = counts_per_cell > 0
    if keep.sum() < adata.n_obs:
        print(f"[INFO] Summary stats: dropped {adata.n_obs - keep.sum()} zero-count cells")

    return pd.DataFrame([{
        "method": method,
        "n_cells": int(keep.sum()),
        "n_genes": int(adata.n_vars),
        "median_counts": float(np.median(counts_per_cell[keep])) if keep.any() else float("nan"),
        "median_genes": float(np.median(genes_per_cell[keep])) if keep.any() else float("nan"),
    }])


def _stitch_pdfs(pages: list, output: Path):
    """Combine a list of PDF paths into one file. Skips paths that don't exist."""
    existing = [p for p in pages if Path(p).exists()]
    if not existing:
        return
    try:
        from pypdf import PdfWriter, PdfReader
        writer = PdfWriter()
        for p in existing:
            writer.append(PdfReader(str(p)))
        with open(output, "wb") as f:
            writer.write(f)
    except ImportError:
        # Fallback: ghostscript (usually available on HPC)
        result = subprocess.run(
            ["gs", "-dBATCH", "-dNOPAUSE", "-q", "-sDEVICE=pdfwrite", "-dAutoRotatePages=/None",
             f"-sOutputFile={output}", *[str(p) for p in existing]],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"ghostscript PDF stitch failed: {result.stderr}")


def generate_multi_sample_summary_page(method_data: dict, qc_dir: Path) -> Path:
    """Generate a summary page with a barplot of cell counts per sample per method."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = qc_dir / "_temp_multi_sample_summary.pdf"

    # Build {method: {sample_id: n_cells}} from adata.obs["sample_id"]
    counts: dict = {}
    all_samples: list = []
    for method, (adata, _) in method_data.items():
        if "sample_id" not in adata.obs.columns:
            continue
        per_sample = adata.obs["sample_id"].value_counts().sort_index()
        counts[method] = per_sample.to_dict()
        for s in per_sample.index:
            if s not in all_samples:
                all_samples.append(s)

    if not counts:
        return out_path

    all_samples = sorted(all_samples)
    methods = list(counts.keys())
    n_methods = len(methods)
    x = range(len(all_samples))
    bar_width = 0.8 / max(n_methods, 1)

    fig, ax = plt.subplots(figsize=(max(6, len(all_samples) * 1.5), 4))
    for i, method in enumerate(methods):
        vals = [counts[method].get(s, 0) for s in all_samples]
        offsets = [xi - 0.4 + bar_width * (i + 0.5) for xi in x]
        ax.bar(offsets, vals, width=bar_width * 0.9, label=method)
        for ox, v in zip(offsets, vals):
            if v > 0:
                ax.text(ox, v, f"{v:,}", ha="center", va="bottom", fontsize=7, rotation=45)

    ax.set_xticks(list(x))
    ax.set_xticklabels(all_samples, rotation=30, ha="right")
    ax.set_ylabel("Cell Count")
    ax.set_title("Cells per Sample")
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_pdf_report(comparison_csv: Path, qc_dir: Path, sample_id: str, guide_dir: Path,
                        cv_metrics_path: Optional[Path] = None,
                        multi_sample_summary_page: Optional[Path] = None,
                        region_page: Optional[Path] = None):
    """Generate the QC report by interleaving guide pages with R-generated plots.

    Page order (pages without data are left out):
        1. segmentation_qc_guide_pg1.pdf  (static guide)
        2. region comparison (8 methods a page)
        3. QC summary
        4. morpholgical_metrics_pg3.pdf   (static guide)
        5. morphological plots
        6. cell type composition and counts
        7. contamination heatmaps, then Segger metrics with MECR vs cell area
    """
    pdf_path      = qc_dir / "qc_report.pdf"
    qc_page        = qc_dir / "_temp_qc_page.pdf"
    morpho_page    = qc_dir / "_temp_morpho_page.pdf"
    celltype_page  = qc_dir / "_temp_celltype_page.pdf"
    segger_page    = qc_dir / "_temp_celltype_page_segger.pdf"

    if not _QC_REPORT_R_SCRIPT.exists():
        print(f"[ERROR] R script not found: {_QC_REPORT_R_SCRIPT}")
        return pdf_path

    r_args = ["Rscript", str(_QC_REPORT_R_SCRIPT),
              str(comparison_csv), str(qc_dir),
              str(qc_page), sample_id, str(morpho_page), str(celltype_page)]
    if cv_metrics_path and cv_metrics_path.exists():
        r_args.append(str(cv_metrics_path))
    result = subprocess.run(r_args, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(f"[ERROR] PDF report failed:\n{result.stderr}")
        return pdf_path

    guide_pg1 = guide_dir / "segmentation_qc_guide_pg1.pdf"
    guide_pg3 = guide_dir / "morpholgical_metrics_pg3.pdf"

    pages = []
    if multi_sample_summary_page and multi_sample_summary_page.exists():
        pages.append(multi_sample_summary_page)
    pages.append(guide_pg1)
    if region_page:
        pages.append(region_page)
    pages.append(qc_page)
    if morpho_page.exists():
        pages += [guide_pg3, morpho_page]
    if celltype_page.exists():
        pages.append(celltype_page)
    if segger_page.exists():
        pages.append(segger_page)

    try:
        _stitch_pdfs(pages, pdf_path)
    except Exception as e:
        print(f"[WARN] PDF stitch failed ({e}) — falling back to R output only")
        if qc_page.exists():
            import shutil
            shutil.copy(qc_page, pdf_path)

    # Compress final PDF via ghostscript (reduces file size for email)
    compressed = qc_dir / "_temp_compressed.pdf"
    try:
        result = subprocess.run(
            ["gs", "-dBATCH", "-dNOPAUSE", "-q", "-sDEVICE=pdfwrite", "-dAutoRotatePages=/None",
             "-dPDFSETTINGS=/ebook", f"-sOutputFile={compressed}", str(pdf_path)],
            capture_output=True, text=True,
        )
        if result.returncode == 0 and compressed.exists() and compressed.stat().st_size > 0:
            compressed.replace(pdf_path)
            print(f"[INFO] PDF compressed: {pdf_path.stat().st_size / 1e6:.1f} MB")
        else:
            compressed.unlink(missing_ok=True)
    except Exception:
        pass  # ghostscript not available — use uncompressed PDF

    cleanup = [qc_page, morpho_page, celltype_page, segger_page]
    if region_page:
        cleanup.append(region_page)
    if multi_sample_summary_page:
        cleanup.append(multi_sample_summary_page)
    for p in cleanup:
        if p.exists():
            p.unlink()

    return pdf_path


def _run_multi_sample_qc(args):
    """Run QC on concatenated h5ads from multiple samples under a single slide_dir."""
    import scanpy as sc
    import scipy.sparse as sp

    cfg = load_config(args.config)
    method_cfg = get_method_config(cfg, "cellspa_qc")
    output_base = get_output_base_override(cfg)

    slide_dir = Path(args.slide_dir)
    sample_ids = args.sample_ids or []
    sample_dirs_map = {}  # sample_id → raw sample dir Path
    if args.sample_dirs:
        for sid, sdir in zip(sample_ids, args.sample_dirs):
            sample_dirs_map[sid] = Path(sdir)

    base_dir = Path(output_base) / slide_dir.name if output_base else slide_dir
    qc_dir = base_dir / "qc" / "combined"
    qc_dir.mkdir(parents=True, exist_ok=True)
    _clean_stale_qc_files(qc_dir)

    configure_threads()
    t_start = time.time()

    n = len(sample_ids)
    label = ", ".join(sample_ids)
    print("=" * 60)
    print(f"  Multi-Sample QC — {n} samples: {label}")
    print(f"  Slide: {slide_dir}")
    print(f"  Output: {qc_dir}")
    print("=" * 60)

    # Discover completed methods across all samples
    methods_multi = discover_completed_methods_multi(slide_dir, sample_ids, output_base)
    print(f"[INFO] Methods found: {', '.join(methods_multi.keys()) or 'none'}")

    # Build method_data: {method: (concatenated_adata, representative_output_dir)}
    # Also track per-sample info for morphological metrics.
    method_data = {}
    # {method: [(sid, per_sample_adata, output_dir), ...]} — used for morpho
    method_per_sample: dict = {}

    # --- Xenium baselines (concatenate across samples) ---
    baseline_per_sample = []
    for sid in sample_ids:
        raw_dir = sample_dirs_map.get(sid)
        if raw_dir:
            bl = load_xenium_baseline(raw_dir)
            if bl is not None:
                bl.obs["sample_id"] = sid
                baseline_per_sample.append((sid, bl, raw_dir))
    if baseline_per_sample:
        combined_bl = sc.concat(
            [a for _, a, _ in baseline_per_sample],
            keys=[sid for sid, _, _ in baseline_per_sample],
            label="sample_id",
            index_unique="-",
        )
        method_data["xenium"] = (combined_bl, sample_dirs_map.get(sample_ids[0]))
        method_per_sample["xenium"] = baseline_per_sample
        print(f"[INFO] Xenium baseline: {combined_bl.n_obs} cells (combined)")

    # --- Reseg methods (concatenate across samples) ---
    for method, sample_h5ads in methods_multi.items():
        per_sample = []
        for sid in sample_ids:
            if sid not in sample_h5ads:
                print(f"[WARN] {method}: no h5ad for {sid} — skipping that sample")
                continue
            try:
                a = sc.read_h5ad(sample_h5ads[sid])
                a.obs["sample_id"] = sid
                per_sample.append((sid, a, sample_h5ads[sid].parent))
            except Exception as e:
                print(f"[WARN] {method}/{sid}: could not load h5ad: {e}")

        if not per_sample:
            continue

        combined = sc.concat(
            [a for _, a, _ in per_sample],
            keys=[sid for sid, _, _ in per_sample],
            label="sample_id",
            index_unique="-",
        )
        method_data[method] = (combined, per_sample[0][2])
        method_per_sample[method] = per_sample
        print(f"[INFO] {method}: {combined.n_obs} cells (combined from {len(per_sample)} samples)")

    if not method_data:
        print("[WARN] No data found for any method — nothing to QC")
        save_run_metadata(qc_dir, "qc", method_cfg, time.time() - t_start)
        return

    # Merged per-family CSVs — one <family>.csv with a `method` column
    merged_families: dict = {}

    # --- Annotation CSVs: concatenate from each sample (with sample-prefixed cell IDs) ---
    for method, (adata, output_dir) in method_data.items():
        all_annot_rows = []
        for sid in sample_ids:
            if method == "xenium":
                annot_csv = base_dir / "xenium_export_reseg" / sid / f"{sid}_predicted_celltypes.csv"
            else:
                method_reseg = base_dir / f"{method}_reseg" / sid
                annot_csv = method_reseg / f"{sid}_predicted_celltypes.csv"
            if not annot_csv.exists():
                # Fallback: use the actual resolved sample dir (handles non-standard
                # directory names where the output landed outside the expected path).
                for s, _, actual_dir in method_per_sample.get(method, []):
                    if s == sid:
                        candidates = sorted(actual_dir.glob("*_predicted_celltypes.csv"))
                        if candidates:
                            annot_csv = candidates[0]
                        break
            if not annot_csv.exists():
                continue
            try:
                df = pd.read_csv(annot_csv, index_col=0)
                df.index = (df.index.astype(str) + "-" + sid).astype(str)
                all_annot_rows.append(df)
            except Exception as e:
                print(f"[WARN] {method}/{sid} annotation CSV: {e}")

        if all_annot_rows:
            merged_annot = pd.concat(all_annot_rows)
            _accumulate_family(merged_families, "annotations",
                               merged_annot.rename_axis("cell_id").reset_index(), method)
            print(f"[INFO] Annotations merged for {method}: {len(merged_annot)} cells")
            # Merge into adata.obs
            adata.obs.index = adata.obs.index.astype(str)
            merged_annot.index = merged_annot.index.astype(str)
            for col in ["pred_cell_type", "pred_confidence"]:
                if col in merged_annot.columns:
                    adata.obs[col] = merged_annot[col].reindex(adata.obs.index)

    # Total transcripts (sum across all samples)
    total_transcripts = None
    _total = 0
    for sid, raw_dir in sample_dirs_map.items():
        t = count_total_transcripts(raw_dir)
        if t:
            _total += t
    if _total > 0:
        total_transcripts = _total
        print(f"[INFO] Total transcripts (all samples): {total_transcripts:,}")

    # Nucleus GDF is per-sample and spatial — skip for multi-sample concatenated QC
    nucleus_gdf = None

    cellspa_results = []
    title_label = f"{n} samples"

    for method, (adata, output_dir) in method_data.items():
        print(f"\n── {method} ──")
        print(f"[INFO] {adata.n_obs} cells × {adata.n_vars} genes")

        @timed(f"Summary stats: {method}")
        def _summary():
            return compute_summary_stats(adata, method, qc_dir, acc=merged_families)
        df = _summary()

        if total_transcripts:
            X = adata.X
            assigned = int(X.sum()) if sp.issparse(X) else int(np.sum(X))
            df["pct_transcripts_captured"] = round(100.0 * assigned / total_transcripts, 2)
        cellspa_results.append(df)

        @timed(f"Morphological metrics: {method}")
        def _morpho(method=method):
            per_sample = method_per_sample.get(method, [])
            all_morpho_dfs = []
            for sid, sample_adata, out_dir in per_sample:
                gdf = load_boundary_geodataframe(out_dir, sample_adata)
                if gdf is None or len(gdf) == 0:
                    print(f"[INFO] {method}/{sid}: no boundaries — skipping morpho")
                    continue
                # Load nucleus boundaries for this sample independently (no spatial overlap)
                raw_dir = sample_dirs_map.get(sid)
                nuc_gdf = load_nucleus_geodataframe(raw_dir) if raw_dir else None
                mdf = compute_morphological_metrics(to_microns(gdf, nuc_gdf), sample_adata, nucleus_gdf=nuc_gdf)
                if mdf is not None:
                    # Suffix cell_id to match sc.concat obs_names format (cellid-sampleid)
                    mdf["cell_id"] = mdf["cell_id"].astype(str) + "-" + sid
                    all_morpho_dfs.append(mdf)
            if all_morpho_dfs:
                combined_morpho = pd.concat(all_morpho_dfs, ignore_index=True)
                _accumulate_family(merged_families, "morpho", combined_morpho, method)
                print(f"[INFO] Morpho computed for {method} ({len(combined_morpho)} cells)")
        _morpho()

        generate_qc_plots(adata, method, qc_dir)

        # Save concatenated h5ad for this method (incl. the xenium baseline) so
        # downstream tools have a single file covering all samples.
        try:
            concat_path = base_dir / "qc" / f"{method}_concat.h5ad"
            adata.write_h5ad(concat_path)
            print(f"[INFO] Concat h5ad saved: {concat_path.name} ({adata.n_obs} cells)")
        except Exception as e:
            print(f"[WARN] Could not save concat h5ad for {method}: {e}")

    # One CSV per family with a `method` column — must land before segger,
    # which reads morpho.csv back for cell areas / centroids.
    write_merged_families(merged_families, qc_dir)

    print("\n── Segger Metrics ──")
    compute_segger_metrics(method_data, qc_dir, base_dir,
                           reference_path=args.reference_path or "")

    if cellspa_results:
        comparison = pd.concat(cellspa_results, ignore_index=True)
        comparison_csv = qc_dir / "cellspa.csv"
        comparison.to_csv(comparison_csv, index=False)
        print(f"\n── QC Summary ──")
        print(comparison.to_string(index=False))

        guide_dir = Path(__file__).parents[2] / "guide_pgs"
        ref_path = args.reference_path or ""
        cv_metrics_path = find_classifier_cache(base_dir, ref_path) / "cv_metrics.json"

        summary_page = generate_multi_sample_summary_page(method_data, qc_dir)

        @timed("Generate PDF report")
        def _pdf():
            return generate_pdf_report(
                comparison_csv, qc_dir,
                f"Combined ({title_label})",
                guide_dir,
                cv_metrics_path=cv_metrics_path,
                multi_sample_summary_page=summary_page,
            )
        pdf_path = _pdf()
        print(f"[INFO] Report: {pdf_path}")

    elapsed = time.time() - t_start
    save_run_metadata(qc_dir, "qc", method_cfg, elapsed)
    print(f"\n[DONE] Multi-Sample QC — {title_label} — {elapsed / 60:.1f} min")


@timed("Generate QC plots")
def generate_qc_plots(adata, method_name: str, output_dir: Path):
    """Generate violin + scatter QC plots."""
    import scanpy as sc
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_genes = adata.n_vars
    percent_top = [n for n in (50, 100, 200, 500) if n <= n_genes]
    sc.pp.calculate_qc_metrics(adata, percent_top=percent_top or None, inplace=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"QC — {method_name}", fontsize=14)
    for ax, metric, label in zip(
        axes,
        ["n_genes_by_counts", "total_counts", "pct_counts_in_top_50_genes"],
        ["Unique Genes per Cell", "Total Counts", "% in Top 50 Genes"],
    ):
        if metric in adata.obs.columns:
            ax.violinplot(adata.obs[metric].values, showmedians=True)
            ax.set_title(label)
            ax.set_ylabel(label)
    plt.tight_layout()
    fig.savefig(output_dir / f"qc_violin_{method_name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    scatter_df = adata.obs[["total_counts", "n_genes_by_counts"]].dropna()
    if len(scatter_df) > 5000:
        scatter_df = scatter_df.sample(5000, random_state=42)
    ax.scatter(scatter_df["total_counts"], scatter_df["n_genes_by_counts"], s=1, alpha=0.3, c="steelblue")
    ax.set_xlabel("Total Counts")
    ax.set_ylabel("Genes Detected")
    ax.set_title(f"{method_name}: Counts vs Genes (n={len(scatter_df):,})")
    fig.savefig(output_dir / f"qc_scatter_{method_name}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def find_classifier_cache(base_dir: Path, reference_path: str = "") -> Path:
    """The classifier writes its cache under its own data dir, which can be the
    slide dir or the folder above it. Named after the reference h5ad stem."""
    name = f"classifier_cache_{Path(reference_path).stem}" if reference_path else "classifier_cache"
    return next((d / name for d in (base_dir, base_dir.parent) if (d / name).is_dir()),
                base_dir / name)


def compute_segger_metrics(method_data: dict, qc_dir: Path, base_dir: Path,
                           reference_path: str = ""):
    """Compute segger QC metrics (contamination, MECR, sensitivity, quantized MECR area)
    for each method that has pred_cell_type annotations.

    Requires markers.pkl and gene_pairs.pkl in classifier_cache/ (generated by the
    classifier script). Results are saved as CSVs for the R report to plot.
    """
    import pickle

    # Remove stale segger CSVs from previous runs so R never reads empty/outdated files
    for stale in qc_dir.glob("segger_*.csv"):
        stale.unlink()

    try:
        from segger_functions.metrics import (
            compute_MECR, compute_quantized_mecr_area,
            calculate_contamination, calculate_sensitivity,
        )
    except ImportError as e:
        print(f"[WARN] segger_functions not importable — skipping segger metrics: {e}")
        return

    cache_dir = find_classifier_cache(base_dir, reference_path)
    m_path  = cache_dir / "markers.pkl"
    gp_path = cache_dir / "gene_pairs.pkl"
    if not (m_path.exists() and gp_path.exists()):
        print(f"[INFO] Segger marker cache not found at {cache_dir} — skipping segger metrics")
        return

    with open(m_path, "rb") as f:
        markers = pickle.load(f)
    with open(gp_path, "rb") as f:
        gene_pairs = pickle.load(f)
    print(f"[INFO] Segger markers loaded: {len(markers)} cell types, {len(gene_pairs)} gene pairs")

    # One merged CSV per segger metric, all methods stacked with a `method` column
    mecr_all, contam_all, sens_all, qmecr_all = [], [], [], []

    for method, (adata, output_dir) in method_data.items():
        if "pred_cell_type" not in adata.obs.columns:
            continue

        print(f"[INFO] Computing segger metrics: {method}")
        # Alias pred_cell_type to celltype_major (used by segger functions)
        adata = adata.copy()
        adata.obs["celltype_major"] = adata.obs["pred_cell_type"].astype(str)

        # If annotation merge produced mostly NaNs (cell ID mismatch), skip segger for this method
        valid_frac = (adata.obs["celltype_major"] != "nan").mean()
        if valid_frac < 0.2:
            print(f"[WARN] {method}: only {valid_frac:.0%} cells have valid cell types "
                  f"(annotation cell ID mismatch?) — skipping segger metrics")
            continue

        # Ensure a "raw" layer exists (contamination function requires it)
        if "raw" not in adata.layers:
            import scipy.sparse as _sp
            adata.layers["raw"] = adata.X.copy() if not _sp.issparse(adata.X) else adata.X

        # Merge cell_area and centroids from the merged morpho CSV if available
        morpho_csv = qc_dir / "morpho.csv"
        if morpho_csv.exists():
            try:
                morpho_df = pd.read_csv(morpho_csv)
                if "method" in morpho_df.columns:
                    morpho_df = morpho_df[morpho_df["method"] == method]
                if "cell_id" in morpho_df.columns and len(morpho_df):
                    morpho_df = morpho_df.set_index("cell_id")
                    morpho_df.index = morpho_df.index.astype(str)  # match adata.obs_names string type
                    for col in ["cell_area", "cell_centroid_x", "cell_centroid_y"]:
                        if col in morpho_df.columns:
                            adata.obs[col] = morpho_df[col].reindex(adata.obs_names).values
            except Exception as e:
                print(f"[WARN] Could not merge morpho data for {method}: {e}")

        # Add centroids from boundary geometries if still missing
        if "cell_centroid_x" not in adata.obs.columns:
            try:
                import geopandas as gpd
                boundary_parquet = next(
                    (p for p in [
                        output_dir / "cell_boundaries.parquet",
                        output_dir / "cell_segmentation" / "cell_boundaries.parquet",
                    ] if p.exists()), None)
                if boundary_parquet:
                    gdf = gpd.read_parquet(boundary_parquet)
                    gdf["cell_centroid_x"] = gdf.geometry.centroid.x
                    gdf["cell_centroid_y"] = gdf.geometry.centroid.y
                    gdf.index = gdf.index.astype(str)
                    adata.obs["cell_centroid_x"] = gdf["cell_centroid_x"].reindex(adata.obs_names).values
                    adata.obs["cell_centroid_y"] = gdf["cell_centroid_y"].reindex(adata.obs_names).values
            except Exception as e:
                print(f"[WARN] Could not add centroids for {method}: {e}")

        # Filter gene_pairs to genes present in this adata (reference may have extra genes)
        method_genes = set(adata.var_names)
        filtered_pairs = [p for p in gene_pairs
                          if (isinstance(p, (list, tuple)) and len(p) >= 2
                              and p[0] in method_genes and p[1] in method_genes)
                          or (isinstance(p, str) and p in method_genes)]
        active_pairs = filtered_pairs if filtered_pairs else gene_pairs

        # ── MECR ──
        try:
            mecr_dict = compute_MECR(adata, active_pairs)
            mecr_df = pd.DataFrame([
                {"gene1": g1, "gene2": g2, "mecr": v, "method": method}
                for (g1, g2), v in mecr_dict.items()
            ])
            if len(mecr_df) > 0:
                mecr_all.append(mecr_df)
                print(f"[INFO]   MECR: mean={mecr_df['mecr'].mean():.4f}")
        except Exception as e:
            print(f"[WARN]   MECR failed for {method}: {e}")

        # ── Contamination ──
        try:
            # Cells without an outline have no position, so leave them out of the neighbour graph
            placed = adata
            if "cell_centroid_x" in adata.obs.columns and adata.obs["cell_centroid_x"].isna().any():
                placed = adata[adata.obs["cell_centroid_x"].notna()].copy()
                print(f"[INFO]   Contamination: {adata.n_obs - placed.n_obs} cells without an outline left out")
            contam_df = calculate_contamination(placed, markers, celltype_column="celltype_major")
            if len(contam_df) > 0:
                # Square source × target matrix — reshape long so all methods
                # can share one CSV.
                contam_long = (
                    contam_df.rename_axis("source_cell_type").reset_index()
                    .melt(id_vars="source_cell_type",
                          var_name="target_cell_type", value_name="contamination")
                )
                contam_long["method"] = method
                contam_all.append(contam_long)
                print(f"[INFO]   Contamination computed")
        except Exception as e:
            print(f"[WARN]   Contamination failed for {method}: {e}")

        # ── Sensitivity ──
        try:
            sens = calculate_sensitivity(adata, markers)
            rows = [{"cell_type": ct, "sensitivity": v, "method": method}
                    for ct, vals in sens.items() for v in vals]
            if rows:
                sens_all.append(pd.DataFrame(rows))
                print(f"[INFO]   Sensitivity computed")
        except Exception as e:
            print(f"[WARN]   Sensitivity failed for {method}: {e}")

        # ── Quantized MECR by area ──
        if "cell_area" in adata.obs.columns and adata.obs["cell_area"].notna().any():
            try:
                qmecr_df = compute_quantized_mecr_area(adata, active_pairs)
                qmecr_df["method"] = method
                if len(qmecr_df) > 0:
                    qmecr_all.append(qmecr_df)
                    print(f"[INFO]   Quantized MECR area computed")
            except Exception as e:
                print(f"[WARN]   Quantized MECR area failed for {method}: {e}")

    for dfs, name in [(mecr_all, "segger_mecr.csv"),
                      (contam_all, "segger_contamination.csv"),
                      (sens_all, "segger_sensitivity.csv"),
                      (qmecr_all, "segger_mecr_area.csv")]:
        if dfs:
            merged = pd.concat(dfs, ignore_index=True)
            merged.to_csv(qc_dir / name, index=False)
            print(f"[INFO] {name}: {len(merged)} rows, {merged['method'].nunique()} methods")


def _find_sample_output_dir(reseg_dir: Path, sample_id: str):
    """Find the per-sample output dir inside a *_reseg directory.

    Checks naming conventions in order:
      1. {reseg_dir}/{sample_id}/            (current)
      2. {reseg_dir}/output-{sample_id}*/    (legacy — full raw folder name)
      3. Any subdir whose name is a substring of sample_id, or vice versa —
         handles truncated names, missing prefixes, extra suffixes, etc.
         A minimum name length of 6 prevents trivially short names from matching.
    Returns the first directory that contains an h5ad, or None.
    """
    candidates = [reseg_dir / sample_id]
    candidates += sorted(reseg_dir.glob(f"output-{sample_id}*"))
    for candidate in candidates:
        if candidate.is_dir() and list(candidate.glob("*.h5ad")):
            return candidate

    # Fallback: substring match in either direction — catches cases like a dir
    # named "XETG00395__0105924" matching sample_id
    # "output-XETG00395__0105924__TMA2__20260411__182440", or a dir with extra
    # suffixes beyond the sample_id.
    for subdir in sorted(reseg_dir.iterdir()):
        if not subdir.is_dir():
            continue
        name = subdir.name
        if len(name) >= 6 and (name in sample_id or sample_id in name) and list(subdir.glob("*.h5ad")):
            return subdir

    return None


def discover_completed_methods(slide_dir: Path, sample_id: str, output_base: str) -> dict:
    """Scan *_reseg/ dirs and return {method: h5ad_path} for those with results."""
    base = Path(output_base) / slide_dir.name if output_base else slide_dir
    found = {}
    for reseg_dir in sorted(base.glob("*_reseg")):
        method = reseg_dir.name.replace("_reseg", "")
        if method == "xenium_export":
            continue  # xenium baseline is loaded separately via load_xenium_baseline
        sample_dir = _find_sample_output_dir(reseg_dir, sample_id)
        if sample_dir:
            found[method] = list(sample_dir.glob("*.h5ad"))[0]
    return found


def discover_completed_methods_multi(slide_dir: Path, sample_ids: list, output_base: str) -> dict:
    """Multi-sample: return {method: {sample_id: h5ad_path}} for all found results."""
    base = Path(output_base) / slide_dir.name if output_base else slide_dir
    result = {}
    for reseg_dir in sorted(base.glob("*_reseg")):
        method = reseg_dir.name.replace("_reseg", "")
        if method == "xenium_export":
            continue
        for sample_id in sample_ids:
            sample_dir = _find_sample_output_dir(reseg_dir, sample_id)
            if sample_dir:
                result.setdefault(method, {})[sample_id] = list(sample_dir.glob("*.h5ad"))[0]
    return result


def load_xenium_baseline(sample_dir: Path):
    """Load the original Xenium segmentation as a baseline AnnData.

    Reads cell_feature_matrix/ (10x MTX format) and attaches spatial
    coordinates from cells.csv.gz.  Returns None if the data is missing.
    """
    import scanpy as sc

    mtx_path = sample_dir / "cell_feature_matrix"
    if not mtx_path.exists():
        print("[WARN] Xenium baseline: cell_feature_matrix/ not found — skipping")
        return None

    try:
        adata = sc.read_10x_mtx(str(mtx_path), var_names="gene_symbols", cache=False)
    except Exception as e:
        print(f"[WARN] Xenium baseline: could not load cell_feature_matrix: {e}")
        return None

    # Attach spatial coordinates from cells.csv.gz
    for cells_file in [sample_dir / "cells.csv.gz", sample_dir / "cells.csv"]:
        if cells_file.exists():
            try:
                cells_df = pd.read_csv(cells_file)
                id_col = next((c for c in ["cell_id", "barcode"] if c in cells_df.columns), None)
                if id_col:
                    cells_df = cells_df.set_index(id_col)
                xy = [c for c in ["x_centroid", "y_centroid"] if c in cells_df.columns]
                if len(xy) == 2:
                    coords = cells_df.reindex(adata.obs_names)[xy].values.astype(float)
                    adata.obsm["spatial"] = coords
            except Exception as e:
                print(f"[WARN] Xenium baseline: could not attach coordinates: {e}")
            break

    return adata


def main():
    parser = argparse.ArgumentParser(description="QC — all completed segmentation methods")
    parser.add_argument("--config", required=True)
    parser.add_argument("--slide-dir", required=True, help="Slide folder containing {method}_reseg/ dirs")
    parser.add_argument("--reference-path", default=None, help="Reference h5ad path (to locate classifier cache)")
    # Single-sample args
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--sample-dir", default=None, help="Raw sample dir (for % transcripts captured)")
    # Multi-sample args
    parser.add_argument("--multi-sample", action="store_true",
                        help="Concatenate h5ads across all samples before QC")
    parser.add_argument("--sample-ids", nargs="+", default=None,
                        help="Sample IDs to include (multi-sample mode)")
    parser.add_argument("--sample-dirs", nargs="*", default=None,
                        help="Raw sample dirs, parallel to --sample-ids (for xenium baseline)")
    args = parser.parse_args()

    if args.multi_sample:
        _run_multi_sample_qc(args)
        return

    if not args.sample_id:
        parser.error("--sample-id is required for single-sample mode (or use --multi-sample)")

    cfg = load_config(args.config)
    method_cfg = get_method_config(cfg, "cellspa_qc")
    output_base = get_output_base_override(cfg)

    slide_dir = Path(args.slide_dir)
    qc_dir = (Path(output_base) / slide_dir.name if output_base else slide_dir) / "qc" / args.sample_id
    qc_dir.mkdir(parents=True, exist_ok=True)
    _clean_stale_qc_files(qc_dir)

    configure_threads()
    t_start = time.time()

    print("=" * 60)
    print(f"  QC — {args.sample_id}")
    print("=" * 60)

    # Count total transcripts once for % capture calculation
    total_transcripts = None
    if args.sample_dir:
        total_transcripts = count_total_transcripts(Path(args.sample_dir))
        if total_transcripts:
            print(f"[INFO] Total transcripts in sample: {total_transcripts:,}")
        else:
            print("[WARN] Could not count total transcripts — % capture will be skipped")

    # Auto-discover completed reseg methods
    discovered = discover_completed_methods(slide_dir, args.sample_id, output_base)
    if discovered:
        print(f"[INFO] Reseg results found: {', '.join(discovered.keys())}")
    else:
        print(f"[INFO] No reseg results found under {slide_dir}")

    import scanpy as sc
    import scipy.sparse as sp

    # Build method → (adata, output_dir) — xenium baseline first, then reseg methods
    method_data = {}

    if args.sample_dir:
        baseline = load_xenium_baseline(Path(args.sample_dir))
        if baseline is not None:
            method_data["xenium"] = (baseline, Path(args.sample_dir))
            print(f"[INFO] Xenium baseline: {baseline.n_obs} cells × {baseline.n_vars} genes")

    for method, h5ad_path in discovered.items():
        try:
            method_data[method] = (sc.read_h5ad(h5ad_path), h5ad_path.parent)
        except Exception as e:
            print(f"[WARN] Could not load {method}: {e}")

    if not method_data:
        print("[WARN] No data to compare (no reseg results and no Xenium baseline found)")
        elapsed = time.time() - t_start
        save_run_metadata(qc_dir, "qc", method_cfg, elapsed)
        sys.exit(0)

    print(f"[INFO] Methods to compare: {', '.join(method_data.keys())}\n")

    # Merged per-family CSVs — one <family>.csv with a `method` column
    merged_families: dict = {}

    # Collect annotation CSVs from classifier output into the merged annotations.csv.
    # The classifier writes {sample_id}_predicted_celltypes.csv alongside the h5ad.
    base_dir = Path(output_base) / slide_dir.name if output_base else slide_dir
    for method, (adata, output_dir) in method_data.items():
        if method == "xenium":
            # Annotations for xenium baseline come from xenium_export_reseg (not the raw dir)
            annot_csv = base_dir / "xenium_export_reseg" / args.sample_id / f"{args.sample_id}_predicted_celltypes.csv"
        else:
            annot_csv = output_dir / f"{args.sample_id}_predicted_celltypes.csv"
        if annot_csv.exists():
            print(f"[INFO] Annotation CSV found for {method}: {annot_csv.name}")
            # Merge annotations into adata.obs so segger metrics can use them
            annot_df = pd.read_csv(annot_csv, index_col=0)
            annot_df.index = annot_df.index.astype(str)
            adata.obs.index = adata.obs.index.astype(str)
            for col in ["pred_cell_type", "pred_confidence"]:
                if col in annot_df.columns:
                    adata.obs[col] = annot_df[col].reindex(adata.obs.index)
            annot_out = annot_df
            # Xenium: fix cell ID mismatch between baseline and annotation CSV.
            # Baseline obs_names = barcode strings (from cell_feature_matrix/barcodes.tsv.gz).
            # Annotation CSV indices = integer positions (from spatialdata_io xenium_export h5ad).
            # Fix: read barcodes.tsv.gz in positional order; annotation index i → barcodes[i].
            if method == "xenium":
                valid_frac = adata.obs.get("pred_cell_type", pd.Series(dtype=str)).notna().mean()
                if valid_frac < 0.05 and args.sample_dir:
                    _barcodes_path = Path(args.sample_dir) / "cell_feature_matrix" / "barcodes.tsv.gz"
                    if _barcodes_path.exists():
                        try:
                            _barcodes = pd.read_csv(_barcodes_path, header=None, compression="gzip")[0].values
                            _idx_ints = annot_df.index.astype(int)
                            _remapped = annot_df.copy()
                            _remapped.index = _barcodes[_idx_ints].astype(str)
                            for col in ["pred_cell_type", "pred_confidence"]:
                                if col in _remapped.columns:
                                    adata.obs[col] = _remapped[col].reindex(adata.obs.index)
                            annot_out = _remapped
                            new_frac = adata.obs.get("pred_cell_type", pd.Series(dtype=str)).notna().mean()
                            print(f"[INFO] Xenium annotation: mapped via barcodes.tsv.gz ({new_frac:.0%} matched)")
                        except Exception as _e:
                            print(f"[WARN] Xenium barcode mapping failed: {_e}")
                    else:
                        print("[WARN] Xenium annotation: barcodes.tsv.gz not found — xenium segger metrics will be skipped")
            _accumulate_family(merged_families, "annotations",
                               annot_out.rename_axis("cell_id").reset_index(), method)

    # Load Xenium nucleus boundaries once — spatially joined against every method's
    # cell polygons so nuclear_ratio is available for proseg/baysor too.
    nucleus_gdf = None
    if args.sample_dir:
        nucleus_gdf = load_nucleus_geodataframe(Path(args.sample_dir))
        if nucleus_gdf is None:
            print("[INFO] No nucleus boundaries found — nuclear_ratio will be skipped")

    cellspa_results = []
    outlines = {}   # method → GeoSeries in microns, for the region comparison page

    for method, (adata, output_dir) in method_data.items():
        print(f"\n── {method} ──")
        print(f"[INFO] {adata.n_obs} cells × {adata.n_vars} genes")

        # ── Summary QC stats ──
        @timed(f"Summary stats: {method}")
        def _summary():
            return compute_summary_stats(adata, method, qc_dir, acc=merged_families)
        df = _summary()

        # % transcripts captured
        if total_transcripts:
            X = adata.X
            assigned = int(X.sum()) if sp.issparse(X) else int(np.sum(X))
            df["pct_transcripts_captured"] = round(100.0 * assigned / total_transcripts, 2)
            print(f"[INFO] Transcripts captured: {assigned:,} / {total_transcripts:,} "
                  f"({df['pct_transcripts_captured'].iloc[0]:.1f}%)")

        cellspa_results.append(df)

        # ── Python morphological metrics ──
        @timed(f"Morphological metrics: {method}")
        def _morpho():
            gdf = load_boundary_geodataframe(output_dir, adata)
            if gdf is None or len(gdf) == 0:
                print(f"[INFO] No boundaries available for {method} — skipping morpho metrics")
                return

            gdf = to_microns(gdf, nucleus_gdf)
            outlines[method] = gdf.geometry
            morpho_df = compute_morphological_metrics(gdf, adata, nucleus_gdf=nucleus_gdf)
            if morpho_df is not None:
                _accumulate_family(merged_families, "morpho", morpho_df, method)
                print(f"[INFO] Morphological metrics computed for {method} ({len(morpho_df)} cells)")
        _morpho()

        # Python QC plots
        generate_qc_plots(adata, method, qc_dir)

    # One CSV per family with a `method` column — must land before segger,
    # which reads morpho.csv back for cell areas / centroids.
    write_merged_families(merged_families, qc_dir)

    # ── Segger QC metrics (requires classifier to have run first) ──
    print("\n── Segger Metrics ──")
    compute_segger_metrics(method_data, qc_dir, base_dir,
                           reference_path=args.reference_path or "")

    # Combined CellSPA comparison table + PDF report
    if cellspa_results:
        comparison = pd.concat(cellspa_results, ignore_index=True)
        comparison_csv = qc_dir / "cellspa.csv"
        comparison.to_csv(comparison_csv, index=False)
        print(f"\n── QC Summary ──")
        print(comparison.to_string(index=False))

        guide_dir = Path(__file__).parents[2] / "guide_pgs"

        # Discover cv_metrics.json from classifier cache (same logic as compute_segger_metrics)
        ref_path = args.reference_path or ""
        cv_metrics_path = find_classifier_cache(base_dir, ref_path) / "cv_metrics.json"

        region_page = qc_dir / "_temp_region_page.pdf"
        if args.sample_dir:
            try:
                generate_region_page(outlines, Path(args.sample_dir), region_page, nuclei=nucleus_gdf)
            except Exception as e:
                print(f"[WARN] Region page failed: {e}")

        @timed("Generate PDF report")
        def _pdf():
            return generate_pdf_report(comparison_csv, qc_dir, args.sample_id, guide_dir,
                                       cv_metrics_path=cv_metrics_path, region_page=region_page)
        pdf_path = _pdf()
        print(f"[INFO] Report: {pdf_path}")

    elapsed = time.time() - t_start
    save_run_metadata(qc_dir, "qc", method_cfg, elapsed)
    print(f"\n[DONE] QC — {args.sample_id} — {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
