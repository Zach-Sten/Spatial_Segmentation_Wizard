---
name: segmentation-wizard-troubleshooting
description: Troubleshoot the Spatial Segmentation Wizard. Use when a wizard run or SLURM job fails, hangs, runs out of memory or produces odd results; when building or checking the container; when getting model weights; or when asked how a segmentation method (ProSeg, Baysor, Cellpose, Mesmer, StarDist, Segger, Bering, BIDCell, FastReseg, ComSeg) behaves in this pipeline.
---

# Troubleshooting the Spatial Segmentation Wizard

## Ground rules

- **Assume nothing about the cluster.** Runtime name, partitions, accounts, GPU strings, paths and
  limits differ everywhere. Read `config/site.yaml`, and ask or check with `sinfo`.
- **Diagnose first.** Read the log and the generated script before changing anything.
- **Ask before** submitting or cancelling jobs, or deleting results. Never modify raw Xenium folders.
- Data may be sensitive (patient samples): read logs, and avoid printing cell or transcript tables.
- This file can drift from the code. When they disagree, the code is right.

## Where things are

| What | Where |
|---|---|
| Saved run config | `config/pipeline_<timestamp>.yaml` |
| Machine settings | `config/site.yaml` (or `$SEGWIZ_SITE_CONFIG`) |
| Generated job scripts | `scripts/slurm/generated/` (overwritten by each run) |
| Job logs | `logs/<slide_name>/<job_name>_<jobid>.out` / `.err`; classifier in `logs/classifier/` |
| Results | `<slide_dir or output override/slide_name>/<method>_reseg/<sample_id>/` |
| Nuclear results | same place, `<method>_nuclear/<sample_id>/` |
| Method defaults | `METHODS` in `segmentation_wizard.py` |
| Staged-job resources | `STAGES` in `scripts/slurm/generate_slurm.py` |
| One runner per method | `scripts/python/run_<method>.py` |

A method counts as finished when `<sample_id>.h5ad` exists in its result folder.

## How to diagnose

1. `sacct -j <jobid> -o JobID,JobName,State,Elapsed,MaxRSS,ReqMem` for the state.
2. Read the `.err` file from the **bottom**, then the `.out` file for the last `[INFO]` step.
3. Open the generated `submit_*.sh`: it shows the exact container command, binds and arguments.
4. Check the config that job used (`--config` in the script).

| Symptom | Likely cause |
|---|---|
| `OUT_OF_MEMORY`, `Killed`, exit 137 | Raise `slurm.mem` for that method in the saved config |
| `CUDA out of memory` | GPU too small: ask for a larger one (`gpu_gres`), or reduce patch/batch size |
| `ModuleNotFoundError` seconds in | Wrong interpreter: `python_bin` must be the main env's full path, not `python` |
| `Container not found` | `paths.container_sif` is wrong |
| File not found inside the container, though it exists | Path is not bind-mounted: add it to `extra_binds` |
| `Illegal instruction` (exit 132) | TensorFlow on a CPU without AVX2: run StarDist/Mesmer on newer nodes |
| Tries to download a model, then times out | Weights missing from the image (see Models) |
| `Disk quota exceeded` | Home directory: `~/.sopa_cache` and `~/.keras` are written there by some methods |
| `ulimit: open files: cannot modify limit` | Lower or blank `ulimit_nofile` |
| `sbatch error: ... partition/account/gres` | `gpu_partition`, `gpu_account`, `gpu_gres` don't match this cluster |
| Job pending with `DependencyNeverSatisfied`, or cancelled at once | An earlier job it needs failed: fix that one |
| Cellpose fails importing OpenCV (`libgcc` version) | `cellpose_ld_preload` in `site.yaml` |

## Running again

```bash
python segmentation_wizard.py --config config/<saved>.yaml          # generate, then asks to submit
python segmentation_wizard.py --config config/<saved>.yaml --list   # show discovered samples
```

- **The config must stay in the repo's `config/` folder**: the pipeline root is taken from it.
- A saved config reruns **everything** unless `params.rerun: false` is set for a method (then
  samples that already have results are skipped). To rerun one method, copy the config and set
  `enabled: false` on the others. Leave `data.nuclei` as it was.
- A single failed job can also be resubmitted with `sbatch scripts/slurm/generated/submit_<...>.sh`,
  as long as no later wizard run has overwritten the script.
- Classifier and QC run after all methods whether or not they succeeded, and report on what exists.

## The flow

1. **Nuclei** (`data.nuclei`): `xenium` (default, no job), `cellpose`, `mesmer` or `stardist`.
2. **Cells**: any of the methods below.
3. **Annotation**: optional classifier, then QC.

With `xenium`, the methods that use a prior start from the 10x **cell** outlines.

| Method | Input / prior | Needs | Jobs |
|---|---|---|---|
| ProSeg | chosen nuclei | | 1, CPU |
| Baysor | chosen nuclei | lots of memory | 1, CPU |
| Cellpose RNA | images | GPU | 1 |
| Mesmer | images | GPU, membrane stain, weights | 1 |
| Segger | chosen nuclei | GPU, `segger_env` | 1 |
| Bering | 10x cells + 10x clusters | GPU, very large memory | 1 |
| BIDCell | chosen nuclei | reference h5ad, GPU to train, very large memory | train → predict → post |
| FastReseg | 10x cells + 10x clusters | `xenium_export` results | 1, CPU |
| ComSeg | chosen nuclei | many CPU array tasks | prepare → patch array → merge |

## Per-method notes

- **Baysor**: the usual failure is memory. Failed patches are retried; the job fails if more than
  `max_failed_patch_fraction` (2%) still fail. See `baysor_errors.log` in the result folder.
  A smaller `patch_width` (200-300) helps in very dense tissue.
- **ProSeg**: replaces aggregated counts with its expected counts.
- **Cellpose**: patches run one at a time on GPU on purpose (parallel workers overflow it).
  *Cellpose RNA* uses DAPI + 18S; without an 18S stain it draws the second channel from
  transcript density.
- **Mesmer**: whole-cell needs a membrane/boundary stain, nuclear only needs DAPI. TensorFlow
  runs in `mesmer_env`, started as a subprocess. Proteomics-kit runs load DAPI only, so
  whole-cell is not available for them.
- **StarDist**: nuclear only; uses TensorFlow on CPU.
- **Segger**: runs the `segger` command in `segger_env` on a small input folder it writes. Its
  outlines are concave hulls of assigned transcripts.
- **Bering**: needs `analysis/clustering/gene_expression_graphclust/clusters.csv` (unpack
  `analysis.tar.gz` if only the archive is there). The runner patches Bering to keep graphs out of
  GPU memory; a "patch no longer applies" assertion means the Bering version changed. Expect many
  cells with very few transcripts.
- **BIDCell**: training may stop with a GPU out-of-memory error after saving a checkpoint; the run
  continues from it. Prediction is on CPU and slow. Cleanup is a separate job because its worker
  processes hang if started right after prediction. `predict` and `post` can be resubmitted alone.
- **FastReseg**: labels come from the 10x graph clusters (same file as Bering).
- **ComSeg**: slowest method, so it is split into an array of 200 tasks (each takes every 200th
  patch). If tasks fail, resubmit the `patch` script (finished patches are skipped), then the
  `merge` script. Resubmitting `prepare` **deletes** finished patches.
- **Segger, Bering, BIDCell** export to Xenium Explorer from their saved results. Only cells with an
  outline are shown. To redo just the export, call `export_explorer(output_dir, sample_id, sample_dir)`
  from `scripts/utils/data_io.py` inside the container.

## The container

One image, three conda environments, built from `singularity_build/`:

| Env | Holds | Interpreter variable |
|---|---|---|
| `spatial_segmentation_env` | SOPA, QC, classifier, most methods | `MAIN_ENV_PYTHON` |
| `segger_env` | Segger + RAPIDS | `SEGGER_PYTHON` |
| `mesmer_env` | DeepCell / TensorFlow 2.8 | `MESMER_PYTHON` |

ProSeg (`/opt/cargo/bin`), Baysor (`/opt/baysor/bin`) and the R packages are in the same image.

Build, from inside `singularity_build/`:

```bash
sudo apptainer build spatial_segmentation_<date>.sif Singularity_spatial_segmentation_multienv
```

Use the `_multienv` recipe: Segger and Mesmer need its extra environments. Building needs internet
and root or fakeroot. Check an image with `apptainer test <image>.sif`; check one package with
`apptainer exec <image>.sif /opt/miniforge3/envs/spatial_segmentation_env/bin/python -c "import sopa"`.
Some pieces (Segger, GPU libraries) only warn at build time, so test them on a GPU node.

## QC report

`scripts/python/run_qc.py` computes metrics and writes CSVs/matrices to `qc/<sample>` (single
sample) or `qc/combined` (`--multi-sample`, which concatenates samples and suffixes cell IDs with
`-<sample>`). `scripts/r/qc_report.R` draws the pages and Ghostscript stitches them into
`qc_report.pdf`.

- **Page order**: guide, runtime (wall time and peak memory, nuclear and whole cell apart), region comparison (2 pages), QC summary, morphology guide, morphology
  box plots, cell types (composition plus counts with a broken y axis), contamination heatmaps,
  then the marker-metric pages (MECR, contamination, sensitivity, MECR vs area).
- **Runtime page**: built from `run_metadata_*.json` in each `*_nuclear` / `*_reseg` folder (one bar per sample;
  the page lists the samples that ran). `peak_mem_gib` is recorded by `save_run_metadata` (getrusage); runs from before that show
  "not recorded". ComSeg's JSON is the merge job only; BIDCell stages add in time, memory is the largest.
- **Region comparison**: nuclear methods first (10x nuclei, cellpose, stardist, mesmer_nuclear),
  then 10x cells and the whole-cell methods. Single-sample runs only.
- **Method names**: the pipeline uses `comseg` and `fastreseg` (10x-cluster FastReseg). Results
  folders from older runs may still use the old names (`comseg_parallel`); QC looks for the new
  ones, so copy or rename those files.
- **Code layout**: `_qc_setup`, `_annotate`, `_find_annotation_csv`, `_compute_method_metrics` and
  `_finish_qc` are shared; `_run_single_sample_qc` and `_run_multi_sample_qc` only differ in how
  data is loaded. The marker-metric function is `compute_marker_metrics`. The output files still
  carry the old `segger_*.csv` names.
- **Gs flag**: stitching must pass `-dAutoRotatePages=/None`, or pages with vertical text turn.
- **Fonts**: the R `pdf()` device only has base PostScript fonts (Helvetica works, Georgia and
  Avenir do not).
- **Not reproducible by design**: `segger_sensitivity.csv` subsamples cell types over 1,000 cells
  with an unseeded RNG, so two identical runs differ. Contamination differs only at ~1e-14.
- **Runtime**: the marker metrics dominate (about an hour for ~3.4k cells and 9 methods with 4
  CPUs), and slow further when jobs share a node. Multi-sample runs took about 2.6 h.

## Models

Compute nodes often have no internet, so weights are baked into the image.

| Model | In the image | If missing |
|---|---|---|
| Cellpose `cpsam` | `/opt/cellpose_models` | On a networked machine, with `CELLPOSE_LOCAL_MODELS_PATH` set to a folder: `models.CellposeModel(pretrained_model='cpsam')` |
| StarDist `2D_versatile_fluo`, `_he` | `/opt/stardist_models` | Download `python_<name>.zip` from the stardist-models GitHub releases (v0.1); set `data.seg_models_path` to a folder holding `models/StarDist2D/<name>/` (unzipped) and `models/StarDist2D/<name>.zip` |
| Mesmer `MultiplexSegmentation` | `/opt/deepcell_home/.deepcell/models` | Needs a free access token from users.deepcell.org. Put it in `singularity_build/deepcell_token.txt` and rebuild |
| Segger, Bering, BIDCell | none | Trained from scratch on each sample |

To use weights from outside the image, bind the folder (`extra_binds`) and override the variable in
the `preamble`, for example `export APPTAINERENV_MESMER_MODEL_DIR=/path/to/models`
(`SINGULARITYENV_` for Singularity).

The DeepCell token is a secret: it is git-ignored. Never print, log or commit it. Check each
model's licence before using it commercially.

## Moving to a new cluster

Only `config/site.yaml` should need edits: `container_cmd`, `preamble` (module loads), `gpu_gres`,
`gpu_partition`, `gpu_account`, `extra_binds`, `ulimit_nofile`. Built-in defaults may not suit the
new site, so check each. CPU jobs take the cluster's default partition unless the config sets
`slurm.partition` / `slurm.account`.

Memory presets were sized on a sample of roughly 20,000 cells and 10 million transcripts. Raise
them for larger samples. Try a small region first: Bering, BIDCell and ComSeg take hours to days.
