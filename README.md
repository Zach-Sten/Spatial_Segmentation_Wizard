# Spatial Segmentation Wizard:

<img src="img/segmentation_wizard_icon.png" width="200" align="left" hspace="20">

An interactive pipeline developed at UCSF for running and benchmarking 10 unique spatial transcriptomics segmentation methods on HPC clusters via SLURM. Various spatial methods are now available in a singularity container for quick deployment. Stay tuned for an upcoming dockerized container and more! ✨🪄💫✨

This pipeline was built primarily for Xenium datasets and is designed for the default file structure coming off the 10x Xenium instrument. We hope in the future to expand its capabilities to other transcriptomic and proteomic assays.

🚨 Now available: A claude skill file for troubleshooting aspects of the pipeline 🚨

## Comparisons:
Every new segmentation mask can be loaded into Xenium Explorer for a quick visual check.
<p align="center">
  <img src="img/comparison_1.png" width="1000">
</p>

#### Annotations:
If a reference dataset (in the anndata format) is available, the wizard can run a random forest classifier to automatically annotate cells across various segmentation methods. This is particularly important for comparing purity of clusters / annotations identified by the classifier. The classifier can use counts or rank based gene expression matrices for learning the boundaries between cell types given a column in the .obs contains the cell labels. We recommend using coarser annotations for these steps rather than fine level clusters. These annotations are not intended to replace de novo annotations but also come with confidence intervals to give a sense of how confident the model was in its annotation. Keeping in mind that if reference and xenium datasets are mismatched in tissue type and expected cell types... the confidence values will appear misleading.
<p align="center">
  <img src="img/annot_comparison_1.png" width="1000">
</p>

## Current available methods:
**Working:**
- **ProSeg** — probabilistic segmentation with full Explorer export ([paper](https://www.nature.com/articles/s41592-025-02697-0))
- **Baysor** — Bayesian transcript-based segmentation, dask-parallelized ([paper](https://www.nature.com/articles/s41587-021-01044-w))
- **Cellpose** — neural network segmentation of the stain images ([paper](https://www.nature.com/articles/s41592-020-01018-x))
- **StarDist** — deep-learning detection of star-convex polygons ([paper](https://arxiv.org/abs/1806.03535))
- **ComSeg** — KNN point-cloud clustering over transcript positions ([paper](https://www.nature.com/articles/s42003-024-06480-3))
- **FastReseg** — R-based post-hoc refinement that matches cells against a reference ([paper](https://www.nature.com/articles/s41598-025-08733-5))
- **Bering** — graph neural network that classifies transcripts by cell type and links them into cells, using transcript neighbourhoods and the stain images ([paper](https://www.nature.com/articles/s41467-025-60898-9))
- **BIDCell** — self-supervised deep learning on transcript maps and nuclei, guided by cell type expression profiles from a reference ([paper](https://www.nature.com/articles/s41467-023-44560-w))
- **Mesmer** — DeepCell deep-learning model for nuclear or whole-cell segmentation of the stain images ([paper](https://www.nature.com/articles/s41587-021-01094-0))
- **Segger** — graph neural network that assigns transcripts to cells by link prediction between the two ([preprint](https://www.biorxiv.org/content/10.1101/2025.03.14.643160))

## Segmentation wizard exclusives:
- **QC report** — multi-page PDF comparing every method that produced output
  - Basic metrics: cell count, genes/cell, counts/cell, % transcripts captured
  - Morphological metrics: cell area, elongation, circularity, compactness, eccentricity, solidity, convexity, density, nuclear ratio
  - Segger contamination metrics (MECR)
  - All metrics computed from segmentation boundary geometry in Python (shapely)
  - Guide pages interleaved with the data pages for interpretation context
- **Notifications** — one email when the run is submitted and a summary when it finishes, with per-job status and the QC PDFs attached
- **Interactive wizard** — config generation, sample discovery, job preview, and SLURM submission
- **Reference-based cell type classifier**  — Annotate cells from a reference dataset in anndata format.

## Workflow:
The wizard works in three steps.
1. **Nuclei** — the starting point: the 10x segmentation from the Xenium output (default, no job), or Cellpose, Mesmer or StarDist on DAPI. Nuclear results go to `{method}_nuclear/` and are not annotated or QC'd.
2. **Cells** — any of the methods listed above.
3. **Annotation** — optional cell type classification against a reference.
4. **QC report and email notification** — get notified about job progress and QC stats after the run.

## Quick Start

```bash
pip install pyyaml  # only dependency outside the container

# Interactive wizard — walks you through everything:
python segmentation_wizard.py
```

## Configuration

For users outside of UCSF — container runtime, GPU resource string, partition, accounts, bind paths — can be edited in `config/site.yaml`.

## Output

Results are written into `{method}_reseg/` folders alongside your raw data. Raw data is never modified. Each completed sample produces:

| File | Description |
|------|-------------|
| `{sample_id}.h5ad` | AnnData count matrix |
| `cells.zarr.zip` | Cell boundaries for Xenium Explorer |
| `cell_feature_matrix.zarr.zip` | Count matrix for Explorer |
| `run_metadata_{method}.json` | Timing, parameters, SLURM job ID |
| `annotations.csv` | Cell types assigned from the reference dataset |
| `confidence.csv` | Per-cell confidence in those annotations |

QC output per slide — each CSV covers all methods, distinguished by a `method` column:
- `qc_report.pdf` — comparative report, emailed when the run finishes
- `cellspa.csv` — count-based QC summary (one row per method)
- `morpho.csv` — per-cell morphological metrics
- `annotations.csv` — per-cell predicted cell types and confidence
- `coords.csv` / `meta.csv` — per-cell spatial coordinates and numeric metadata
- `segger_mecr.csv`, `segger_contamination.csv`, `segger_sensitivity.csv`, `segger_mecr_area.csv` — segmentation-quality metrics (require the classifier step)
- `counts_{method}.mtx` — sparse count matrices, per method (MatrixMarket format has no columns for a method label); column order matches that method's rows in `coords.csv`/`meta.csv`
