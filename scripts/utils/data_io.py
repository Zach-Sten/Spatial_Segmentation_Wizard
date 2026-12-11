"""
data_io.py — Shared utilities for the per-method runner scripts.

Data loading, saving, export, thread setup, and the common CLI contract.
"""

import os
import time
import argparse
from pathlib import Path
from functools import wraps

import numpy as np


# ── Runner CLI ──
def runner_parser(description: str) -> argparse.ArgumentParser:
    """Parser with the four arguments every runner receives from its SLURM script.

    Runners needing extra flags call add_argument() on the result.
    """
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config",     required=True, help="Path to pipeline config YAML")
    p.add_argument("--sample-dir", required=True, help="Raw sample directory (input)")
    p.add_argument("--output-dir", required=True, help="Directory to write results to")
    p.add_argument("--sample-id",  required=True, help="Sample identifier")
    p.add_argument("--method",     help="Config entry to use, when one script serves several")
    return p


# ── Timing decorator ──
def timed(step_name: str):
    """Decorator to log timing of pipeline steps."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            print(f"[INFO] Starting: {step_name}")
            t0 = time.time()
            result = func(*args, **kwargs)
            elapsed = (time.time() - t0) / 60
            print(f"[INFO] Completed: {step_name} ({elapsed:.1f} min)")
            return result
        return wrapper
    return decorator


# ── Thread/CPU configuration ──
def configure_threads(cpus: int = None):
    """Set thread counts from SLURM env or explicit value. Call BEFORE heavy imports."""
    if cpus is None:
        cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))

    os.environ["OMP_NUM_THREADS"] = str(cpus)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cpus)
    os.environ["MKL_NUM_THREADS"] = str(cpus)

    # Suppress noisy-but-harmless warnings in dask worker subprocesses (inherited via env).
    # Append so we don't clobber any pre-existing PYTHONWARNINGS value.
    _extra_filters = (
        "ignore::FutureWarning:dask,"
        "ignore::UserWarning:xarray_schema,"
        "ignore::UserWarning:spatialdata_io,"
        "ignore::UserWarning:pkg_resources"
    )
    existing_pw = os.environ.get("PYTHONWARNINGS", "")
    os.environ["PYTHONWARNINGS"] = f"{existing_pw},{_extra_filters}".lstrip(",")

    print(f"[INFO] Thread count set to {cpus}")
    return cpus


def configure_dask(cpus: int):
    """Configure Dask for sopa/Baysor parallelization.

    sopa's Baysor backend uses dask.distributed (LocalCluster with worker
    processes). Do NOT set a ThreadPool here — pool objects cannot be pickled
    across processes and will cause all distributed workers to fail at startup.
    """
    import dask

    dask.config.set({
        "distributed.worker.nthreads": 1,
        "dataframe.query-planning": True,
        "array.rechunk.method": "tasks",
        # Dask caps each worker at a share of memory based on the node's core count
        # (about 2 GB here) and kills workers over it. SLURM already limits the job.
        "distributed.worker.memory.target": False,
        "distributed.worker.memory.spill": False,
        "distributed.worker.memory.pause": False,
        "distributed.worker.memory.terminate": False,
    })
    print(f"[INFO] Dask configured: distributed backend, {cpus} CPUs available")


# ── Data loading ──
def _patch_xenium_v1_reader():
    """spatialdata-io 0.3.0 cannot open Xenium 1.x runs: the table's obs index
    comes out as int and is compared with a str index (bare AssertionError)."""
    from spatialdata_io.readers import xenium as reader

    orig = reader._get_tables_and_circles
    if getattr(orig, "_str_index", False):
        return

    def with_str_index(*args, **kwargs):
        result = orig(*args, **kwargs)
        table = result[0] if isinstance(result, tuple) else result
        table.obs.index = table.obs.index.astype(str)
        return result

    with_str_index._str_index = True
    reader._get_tables_and_circles = with_str_index


def _cell_summary_from_parquet():
    """Cropped regions have no cells.zarr.zip, which Xenium >= 2 reading needs only for
    z_level and nucleus_count. Take those from cells.parquet instead."""
    from spatialdata_io.readers import xenium as reader

    def summary(path, file, specs):
        import pandas as pd
        df = pd.read_parquet(Path(path) / "cells.parquet")
        if "nucleus_count" not in df.columns:
            df["nucleus_count"] = 0
        df["z_level"] = 0.0
        df.index = df.index.astype(str)
        return df

    reader._get_cells_metadata_table_from_zarr = summary


def ome_channel_names(tiff_path) -> list:
    """Channel names from a TIFF's OME-XML description. Reads only the header (standard library)."""
    import re, struct
    try:
        with open(tiff_path, "rb") as f:
            head = f.read(16)
            e = "<" if head[:2] == b"II" else ">"
            big = struct.unpack(e + "H", head[2:4])[0] == 43
            word, n_fmt = ("Q", "Q") if big else ("I", "H")
            f.seek(struct.unpack(e + word, head[8:16] if big else head[4:8])[0])
            n = struct.unpack(e + n_fmt, f.read(struct.calcsize(n_fmt)))[0]
            size = 20 if big else 12
            tags = f.read(n * size)
            for i in range(n):
                t = tags[i * size:(i + 1) * size]
                if struct.unpack(e + "H", t[:2])[0] != 270:        # ImageDescription
                    continue
                count = struct.unpack(e + word, t[4:4 + struct.calcsize(word)])[0]
                f.seek(struct.unpack(e + word, t[-struct.calcsize(word):])[0])
                xml = f.read(count).decode("utf-8", "replace")
                return re.findall(r'<Channel [^>]*?\bName="([^"]*)"', xml)
    except (OSError, struct.error):
        pass
    return []


def inspect_morphology(raw_data_path: str) -> dict:
    """List the morphology_focus files of a Xenium run (no heavy imports).

    Returns {"dapi": Path|None, "legacy": [paths], "channels": [(idx, name, path)],
             "protein": [(idx, name, path)], "stains": [channel names]}.
    Standard runs have 1 (no seg kit) or 4 (seg kit) legacy morphology_focus_*.ome.tif.
    Proteomics-kit runs add one ch####_<name>.ome.tif per channel (DAPI, 18S,
    backgrounds, then antibodies); the antibody channels are returned as "protein".
    """
    import re
    morph_dir = Path(raw_data_path) / "morphology_focus"
    legacy = sorted(morph_dir.glob("morphology_focus_*.ome.tif"))
    chans = []
    for f in sorted(morph_dir.glob("ch*_*.ome.tif")):
        m = re.match(r"ch(\d+)_(.+)\.ome\.tif$", f.name)
        if m:
            chans.append((int(m.group(1)), m.group(2), f))
    non_protein = ("dapi", "18s", "background")
    protein = [c for c in chans if not any(t in c[1].lower() for t in non_protein)]
    dapi = next((c[2] for c in chans if c[1].lower() == "dapi"), None)
    if chans:
        stains = [c[1] for c in chans]
    else:   # segmentation-kit and older runs: names are only in the OME-XML
        first = legacy[0] if legacy else Path(raw_data_path) / "morphology_focus.ome.tif"
        stains = ome_channel_names(first)
    return {"dapi": dapi, "legacy": legacy, "channels": chans, "protein": protein, "stains": stains}


def extract_protein_requested() -> bool:
    return os.environ.get("SEGWIZ_EXTRACT_PROTEIN", "").lower() in ("1", "true", "yes")


@timed("Load spatial data")
def load_xenium_data(raw_data_path: str):
    """Load Xenium data via spatialdata-io.

    Proteomics-kit outputs store one OME-TIFF per channel (ch0000_dapi.ome.tif, ...)
    alongside (or instead of) the legacy morphology_focus_*.ome.tif, and
    spatialdata-io raises when the file count is not 1 or 4. For those we skip its
    morphology reader and attach the images ourselves: DAPI as "morphology_focus",
    and, if SEGWIZ_EXTRACT_PROTEIN=1 (data.extract_protein in the config), the
    antibody channels as a multi-channel "protein_focus" image.
    """
    from spatialdata_io import xenium
    info = inspect_morphology(raw_data_path)
    dapi = info["dapi"]
    # any per-channel ch####_*.ome.tif files make spatialdata-io count the folder wrong
    new_style = dapi is not None

    _patch_xenium_v1_reader()
    # morphology_mip off: Xenium 1.x has both mip and focus, and sopa cannot pick between two images
    kwargs = {"cells_as_circles": True, "morphology_focus": not new_style, "morphology_mip": False}
    if not (Path(raw_data_path) / "cells.zarr.zip").exists():   # cropped test regions
        kwargs.update(cells_labels=False, nucleus_labels=False)
        _cell_summary_from_parquet()
    sdata = xenium(raw_data_path, **kwargs)

    # Xenium 1.x names its single channel 0; sopa and the method configs expect "DAPI"
    if not new_style and "morphology_focus" in sdata.images:
        from spatialdata.models import get_channel_names
        names = list(get_channel_names(sdata.images["morphology_focus"]))
        if len(names) == 1 and not isinstance(names[0], str):
            sdata.set_channel_names("morphology_focus", ["DAPI"])

    if new_style:
        import dask.array as da
        import tifffile
        from spatialdata.models import Image2DModel
        from spatialdata.transformations import Identity

        def _add(key, files, names):
            # key=0 reads only the full-resolution plane, not the multi-file OME series
            planes = [tifffile.imread(f, key=0) for f in files]
            sdata.images[key] = Image2DModel.parse(
                da.from_array(np.stack(planes), chunks=(1, 2048, 2048)),
                dims=("c", "y", "x"), c_coords=names,
                transformations={"global": Identity()},
            )

        _add("morphology_focus", [dapi], ["DAPI"])
        if extract_protein_requested() and info["protein"]:
            _add("protein_focus", [c[2] for c in info["protein"]], [c[1] for c in info["protein"]])
            print(f"[INFO] Extracted {len(info['protein'])} protein channels")
    print(f"[INFO] Loaded: {list(sdata.images.keys())} images, "
          f"{len(sdata.points) if hasattr(sdata, 'points') else '?'} point tables")
    return sdata


def load_platform_data(platform: str, raw_data_path: str):
    """Load data based on platform type."""
    loaders = {
        "xenium": load_xenium_data,
    }
    if platform not in loaders:
        raise ValueError(f"Unsupported platform: {platform}. Supported: {list(loaders.keys())}")
    return loaders[platform](raw_data_path)


# ── Patch preparation ──
@timed("Prepare patches")
def prepare_patches(sdata, image_patch_width=1200, image_patch_overlap=10,
                    transcript_patch_width=None, prior_shapes_key="cell_boundaries",
                    image_key="morphology_focus"):
    """Create image and transcript patches for segmentation."""
    import sopa

    sopa.segmentation.tissue(sdata, image_key=image_key)
    sopa.make_image_patches(sdata, patch_width=image_patch_width, patch_overlap=image_patch_overlap,
                            image_key=image_key)

    kwargs = {"patch_width": transcript_patch_width}
    if prior_shapes_key:
        kwargs["prior_shapes_key"] = prior_shapes_key
    sopa.make_transcript_patches(sdata, **kwargs)

    n_img = len(sdata.shapes.get("image_patches", []))
    n_tx = len(sdata.shapes.get("transcripts_patches", []))
    print(f"[INFO] Patches ready — {n_img} image patches, {n_tx} transcript patches")
    return sdata


# ── Aggregation + export ──
@timed("Aggregate counts")
def aggregate_and_save(sdata, output_dir: Path, sample_id: str,
                       explorer_mode: str = "+cbm", method: str = None,
                       shapes_key: str = None):
    """Aggregate counts, save h5ad, and export for Explorer."""
    import sopa

    # protein_focus (if extracted) makes the image ambiguous; sopa requires an explicit key.
    image_key = "morphology_focus" if "morphology_focus" in sdata.images else next(iter(sdata.images), None)
    sopa.aggregate(sdata, image_key=image_key, **({"shapes_key": shapes_key} if shapes_key else {}))
    adata = sdata["table"]

    # Save h5ad
    h5ad_path = output_dir / f"{sample_id}.h5ad"
    adata.write_h5ad(h5ad_path)
    print(f"[INFO] H5AD saved: {h5ad_path}")

    # Export cell boundaries for downstream QC morphological metrics.
    # Prefer the method-specific key (e.g. proseg_boundaries, baysor_boundaries)
    # over the original Xenium cell_boundaries loaded with the raw data.
    all_keys = [k for k in sdata.shapes if "boundaries" in k and "patch" not in k]
    print(f"[INFO] Boundary shape keys available: {all_keys}")
    boundary_key = None
    if method:
        boundary_key = next((k for k in all_keys if method in k), None)
    if boundary_key is None:
        boundary_key = next((k for k in all_keys if k != "cell_boundaries"), None)
    if boundary_key is None:
        boundary_key = next(iter(all_keys), None)
    if boundary_key:
        try:
            boundary_path = output_dir / "cell_boundaries.parquet"
            sdata.shapes[boundary_key].to_parquet(boundary_path)
            print(f"[INFO] Cell boundaries saved ({boundary_key}): {boundary_path}")
        except Exception as e:
            print(f"[WARN] Could not save cell boundaries: {e}")

    # Explorer export
    sopa.io.explorer.write(
        str(output_dir),
        sdata,
        mode=explorer_mode,
        image_key=image_key,
        save_h5ad=False,
    )
    print(f"[INFO] Explorer export complete: {output_dir}")

    return adata


@timed("Replace counts with ProSeg expected counts")
def replace_proseg_counts(adata, expected_counts_path: str):
    """Replace aggregated counts with ProSeg's expected_counts.mtx.gz."""
    from scipy.io import mmread

    C = mmread(expected_counts_path)
    if C.shape == (adata.n_vars, adata.n_obs):
        C = C.T
    C = C.tocsr()

    # Sopa may filter cells after aggregation (e.g. low channel intensity),
    # leaving adata with fewer rows than the full ProSeg expected counts matrix.
    # Align using _proseg_idx stored in obs before filtering.
    if C.shape[0] != adata.n_obs:
        if "_proseg_idx" not in adata.obs.columns:
            raise ValueError(
                f"Expected counts shape {C.shape} doesn't match adata "
                f"({adata.n_obs}, {adata.n_vars}) and no _proseg_idx column found in obs. "
                f"Re-run with the latest run_proseg.py to generate this index."
            )
        cell_idx = adata.obs["_proseg_idx"].values
        n_original = C.shape[0]
        C = C[cell_idx]
        print(f"[INFO] Aligned expected counts: {n_original} → {adata.n_obs} cells "
              f"({n_original - adata.n_obs} filtered by sopa)")

    adata.layers["expected_counts"] = C.copy()

    C.data = np.rint(C.data)
    C = C.astype(np.int32)

    assert C.shape == (adata.n_obs, adata.n_vars), \
        f"Shape mismatch: counts {C.shape} vs adata ({adata.n_obs}, {adata.n_vars})"
    assert C.min() >= 0, "Negative counts detected"

    adata.layers["counts"] = C
    adata.X = C

    print(f"[INFO] Replaced counts: {C.shape[0]} cells × {C.shape[1]} genes")
    return adata


# ── Metadata logging ──
def peak_memory_gib() -> float:
    """Peak resident memory of this process or any child it waited for, in GiB."""
    import resource, sys
    rss = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return rss / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2)   # bytes on macOS, KiB on Linux


def save_run_metadata(output_dir: Path, method: str, config: dict, elapsed_seconds: float):
    """Save a JSON file with run parameters, timing and peak memory for reproducibility."""
    import json
    from datetime import datetime

    meta = {
        "method": method,
        "timestamp": datetime.now().isoformat(),
        "elapsed_seconds": round(elapsed_seconds, 1),
        "elapsed_minutes": round(elapsed_seconds / 60, 1),
        "peak_mem_gib": round(peak_memory_gib(), 1),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "slurm_cpus": os.environ.get("SLURM_CPUS_PER_TASK", "unknown"),
        "config": config,
    }

    meta_path = output_dir / f"run_metadata_{method}.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"[INFO] Run metadata saved: {meta_path}")


# ── Shared by the methods ──
PIXEL_UM = 0.2125   # um per pixel of the Xenium morphology images
CONTROL_PREFIXES = ("NegControl", "antisense", "BLANK", "Blank", "NegPrb", "Unassigned", "Deprecated")


def as_str(series):
    """Some Xenium files store ids and gene names as bytes."""
    return series.map(lambda v: v.decode() if isinstance(v, bytes) else str(v))


def load_nuclei(source: str, output_dir: Path):
    """Polygons (image pixels) written by the {source}_nuclear job of this sample."""
    import geopandas as gpd
    output_dir = Path(output_dir)
    path = output_dir.parent.parent / f"{source}_nuclear" / output_dir.name / "cell_boundaries.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Nuclear segmentation not found: {path}")
    gdf = gpd.read_parquet(path)[["geometry"]].reset_index(drop=True)
    gdf.index = gdf.index.astype(str)
    print(f"[INFO] Starting from {len(gdf)} {source} nuclei: {path}")
    return gdf


def prior_key(sdata, cfg: dict, output_dir: Path, default: str = "cell_boundaries") -> str:
    """Shapes the transcript methods start from: 10x cells, or the chosen nuclear segmentation."""
    source = cfg["data"].get("nuclei", "xenium")
    if source == "xenium":
        return default
    from spatialdata.models import ShapesModel
    from spatialdata.transformations import get_transformation
    sdata.shapes["nuclear_prior"] = ShapesModel.parse(
        load_nuclei(source, output_dir),
        transformations=get_transformation(sdata.images["morphology_focus"], get_all=True))
    return "nuclear_prior"


def read_transcripts(sample_dir, columns=("x_location", "y_location", "feature_name", "qv")):
    import pandas as pd
    tx = pd.read_parquet(Path(sample_dir) / "transcripts.parquet", columns=list(columns))
    for c in ("feature_name", "cell_id"):
        if c in tx.columns:
            tx[c] = as_str(tx[c]).values
    return tx


def panel_genes(sample_dir) -> list:
    import pandas as pd
    f = pd.read_csv(Path(sample_dir) / "cell_feature_matrix" / "features.tsv.gz", sep="\t", header=None)
    return f[f[2] == "Gene Expression"][1].astype(str).tolist()


def save_assignment(output_dir: Path, sample_id: str, sample_dir, cell, x, y, gene, polys=None):
    """h5ad, cell_boundaries.parquet (microns) and Xenium Explorer files from one row
    per assigned transcript.

    cell/x/y/gene are aligned arrays; polys is {cell id: outline}. Without polys, outlines
    are concave hulls of the transcripts of cells with at least 5.
    """
    import anndata
    import geopandas as gpd
    import pandas as pd
    import shapely
    from scipy import sparse

    genes = panel_genes(sample_dir)
    d = pd.DataFrame({"cell": np.asarray(cell).astype(str), "x": np.asarray(x), "y": np.asarray(y),
                      "gene": np.asarray(gene).astype(str)})
    d = d[d.gene.isin(genes)]
    if not len(d):
        raise RuntimeError("No transcripts were assigned to any cell")
    codes, names = pd.factorize(d.cell)
    X = sparse.csr_matrix((np.ones(len(d), "float32"), (codes, pd.Categorical(d.gene, categories=genes).codes)),
                          shape=(len(names), len(genes)))
    adata = anndata.AnnData(X, obs=pd.DataFrame({"cell_id": names}, index=names),
                            var=pd.DataFrame(index=genes))
    adata.obsm["spatial"] = d.groupby(codes)[["x", "y"]].mean().values
    if polys is None:
        polys = {}
        for c, v in d.groupby("cell"):
            if len(v) >= 5:
                hull = shapely.concave_hull(shapely.MultiPoint(v[["x", "y"]].values), ratio=0.4)
                if hull.geom_type == "Polygon":
                    polys[c] = hull
    output_dir = Path(output_dir)
    keep = [n for n in names if n in polys]
    gpd.GeoDataFrame({"cell_id": keep}, geometry=[polys[n] for n in keep], index=keep).to_parquet(
        output_dir / "cell_boundaries.parquet")
    adata.write_h5ad(output_dir / f"{sample_id}.h5ad")
    print(f"[INFO] {adata.n_obs} cells, {len(d)} assigned transcripts -> {output_dir}")
    export_explorer(output_dir, sample_id, sample_dir)


def export_explorer(output_dir: Path, sample_id: str, sample_dir, platform: str = "xenium"):
    """Xenium Explorer files for a result saved by save_assignment (safe to run again).

    Cells get Explorer-format ids, so the classifier's annotation CSVs match what
    Explorer shows. Cells without an outline stay in the h5ad but are not exported.
    """
    import anndata
    import geopandas as gpd
    import sopa
    from sopa.io.explorer.utils import is_valid_explorer_id, str_cell_id
    from spatialdata.models import ShapesModel, TableModel
    from spatialdata.transformations import get_transformation

    output_dir = Path(output_dir)
    h5ad, parquet = output_dir / f"{sample_id}.h5ad", output_dir / "cell_boundaries.parquet"
    adata, shapes = anndata.read_h5ad(h5ad), gpd.read_parquet(parquet)
    if not all(map(is_valid_explorer_id, adata.obs_names)):
        new = {old: str_cell_id(i) for i, old in enumerate(adata.obs_names)}
        adata.obs["source_cell_id"] = adata.obs_names.to_numpy()
        adata.obs_names = [new[n] for n in adata.obs_names]
        adata.obs["cell_id"] = adata.obs_names.to_numpy()
        shapes.index = [new[n] for n in shapes.index]
        shapes["cell_id"] = shapes.index.to_numpy()
        shapes.to_parquet(parquet)
        adata.write_h5ad(h5ad)

    # Explorer takes one polygon per cell: keep the largest piece of anything else
    def largest(g):
        parts = [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and not p.is_empty]
        return max(parts, key=lambda p: p.area) if parts else None

    polys = shapes.geometry.map(largest).dropna()
    shown = adata[adata.obs_names.isin(polys.index)].copy()

    sdata = load_platform_data(platform, str(sample_dir))
    points = next(iter(sdata.points.values()))   # outlines are in microns, like the transcripts
    sdata.shapes["segmentation_boundaries"] = ShapesModel.parse(
        gpd.GeoDataFrame(geometry=polys.loc[shown.obs_names]),
        transformations=get_transformation(points, get_all=True))
    shown.obs["region"] = "segmentation_boundaries"
    shown.obs["region"] = shown.obs["region"].astype("category")
    shown.obs["instance_id"] = shown.obs_names.to_numpy()
    if "table" in sdata.tables:
        del sdata.tables["table"]
    sdata.tables["table"] = TableModel.parse(
        shown, region="segmentation_boundaries", region_key="region", instance_key="instance_id")
    sopa.io.explorer.write(str(output_dir), sdata, mode="+cbm", image_key="morphology_focus", save_h5ad=False)
    print(f"[INFO] Explorer export: {shown.n_obs} of {adata.n_obs} cells (the rest have no outline)")
