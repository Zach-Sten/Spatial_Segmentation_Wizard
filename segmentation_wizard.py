#!/usr/bin/env python3
"""
segmentation_wizard.py — Interactive terminal launcher.

Walk through pipeline configuration step by step, preview the config,
discover samples, review the job plan, and submit — all from one command.

Usage:
    python segmentation_wizard.py

    # Or skip the wizard and use an existing config:
    python segmentation_wizard.py --config config/my_config.yaml
"""

import os
import re
import sys
import copy
import yaml
import shutil
import argparse
from pathlib import Path
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "scripts"))

from utils.config_loader import (
    load_config, discover_samples, list_enabled_methods,
    get_output_base_override, is_slide_mode, check_container_exists,
)
from slurm.generate_slurm import (
    generate_slurm_script, generate_classifier_script,
    generate_multi_qc_script, METHOD_SCRIPTS, STAGES,
)


# ============================================================================
# Terminal formatting
# ============================================================================

BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
MAGENTA = "\033[35m"
RESET = "\033[0m"
CHECK = f"{GREEN}✓{RESET}"
CROSS = f"{RED}✗{RESET}"
ARROW = f"{CYAN}→{RESET}"


def width():
    return min(shutil.get_terminal_size().columns, 80)


def banner():
    w = width()
    PURPLE = "\033[35m"
    print()
    print(f"{'━' * w}")
    print(f"{BOLD}{PURPLE}")
    print(f"    ·  ✦      ·    ✧        ✦   ·      ✧    ·   ✦     ·")
    print(f"  ✧       ·       ✦    ·  ✧       ·  ✦      ✧       ·")
    print(f"")
    print(f"  ███████╗██████╗  █████╗ ████████╗██╗ █████╗ ██╗")
    print(f"  ██╔════╝██╔══██╗██╔══██╗╚══██╔══╝██║██╔══██╗██║")
    print(f"  ███████╗██████╔╝███████║   ██║   ██║███████║██║")
    print(f"  ╚════██║██╔═══╝ ██╔══██║   ██║   ██║██╔══██║██║")
    print(f"  ███████║██║     ██║  ██║   ██║   ██║██║  ██║███████╗")
    print(f"  ╚══════╝╚═╝     ╚═╝  ╚═╝   ╚═╝   ╚═╝╚═╝  ╚═╝╚══════╝")
    print(f"  ███████╗███████╗ ██████╗    ██╗    ██╗██╗███████╗")
    print(f"  ██╔════╝██╔════╝██╔════╝    ██║    ██║██║╚══███╔╝")
    print(f"  ███████╗█████╗  ██║  ███╗   ██║ █╗ ██║██║  ███╔╝")
    print(f"  ╚════██║██╔══╝  ██║   ██║   ██║███╗██║██║ ███╔╝")
    print(f"  ███████║███████╗╚██████╔╝   ╚███╔███╔╝██║███████╗")
    print(f"  ╚══════╝╚══════╝ ╚═════╝     ╚══╝╚══╝ ╚═╝╚══════╝")
    print(f"")

    print(f"  ·    ✧      ✦  ·       ✧   ·    ✦      ·  ✧     ✦  ·")
    print(f"    ✦     ·  ✧      ·  ✦    ✧     ·   ✦    ·    ✧")
    print(f"{RESET}")
    print(f"  {PURPLE}✦ ProSeg · Baysor · Cellpose · Mesmer · Segger · Bering · BIDCell · FastReseg · ComSeg ✦{RESET}")
    print(f"{'━' * w}")
    print()


def section(title):
    w = width()
    print(f"\n{BOLD}── {title} {'─' * max(0, w - len(title) - 4)}{RESET}\n")


def prompt(label, default=None, required=True):
    """Prompt for text input with optional default."""
    if default:
        display = f"  {label} {DIM}[{default}]{RESET}: "
    else:
        display = f"  {label}: "

    while True:
        val = input(display).strip()
        if not val and default is not None:
            return default
        if val:
            return val
        if not required:
            return ""
        print(f"  {RED}Required field.{RESET}")


def prompt_choice(label, options, default=None):
    """Prompt to choose from numbered options."""
    print(f"  {label}")
    for i, opt in enumerate(options, 1):
        marker = f"{GREEN}*{RESET}" if opt == default else " "
        print(f"   {marker} {i}) {opt}")

    while True:
        hint = f" [{options.index(default) + 1}]" if default else ""
        val = input(f"  Choice{hint}: ").strip()
        if not val and default:
            return default
        try:
            idx = int(val)
            if 1 <= idx <= len(options):
                return options[idx - 1]
        except ValueError:
            if val in options:
                return val
        print(f"  {RED}Enter 1-{len(options)}{RESET}")


def prompt_yn(label, default=True):
    """Yes/no prompt."""
    hint = "y/n [y]" if default else "y/n [n]"
    val = input(f"  {label} [{hint}]: ").strip().lower()
    if not val:
        return default
    return val in ("y", "yes")


def prompt_multi(label, options, defaults=None):
    """Select multiple from a list. Returns list of selected."""
    if defaults is None:
        defaults = options[:]

    print(f"  {label}")
    for i, opt in enumerate(options, 1):
        marker = CHECK if opt in defaults else " "
        print(f"   {marker} {i}) {opt}")

    print(f"  {DIM}Enter numbers separated by spaces, or 'all' / 'none'{RESET}")
    val = input(f"  Select [{','.join(str(options.index(d)+1) for d in defaults)}]: ").strip().strip("'\"")

    if not val:
        return defaults
    if val.lower() == "all":
        return options[:]
    if val.lower() == "none":
        return []

    selected = []
    for tok in val.replace(",", " ").split():
        try:
            idx = int(tok)
            if 1 <= idx <= len(options):
                selected.append(options[idx - 1])
        except ValueError:
            if tok in options:
                selected.append(tok)
    return selected if selected else defaults


def path_prompt(label, default=None, must_exist=False, required=True):
    """Prompt for a file/directory path with tab completion."""
    try:
        import readline
        readline.set_completer_delims(" \t\n")
        readline.parse_and_bind("tab: complete")
        # Enable filesystem tab completion
        import glob
        def _completer(text, state):
            # Expand ~ and glob for matches
            expanded = os.path.expanduser(text)
            matches = glob.glob(expanded + "*")
            # Add trailing / for directories
            matches = [m + "/" if os.path.isdir(m) else m for m in matches]
            return matches[state] if state < len(matches) else None
        readline.set_completer(_completer)
    except (ImportError, Exception):
        pass  # readline not available on all platforms

    while True:
        val = prompt(label, default=default, required=required)
        if not val:
            # Reset completer and return empty (optional path skipped)
            try:
                import readline
                readline.set_completer(None)
            except ImportError:
                pass
            return ""
        val = os.path.expanduser(val)
        # Resolve to absolute path — critical for SLURM jobs that run on compute nodes
        val = os.path.realpath(val)
        if must_exist and not os.path.exists(val):
            print(f"  {RED}Path not found: {val}{RESET}")
            if not prompt_yn("Continue anyway?", default=False):
                continue
        # Reset completer
        try:
            import readline
            readline.set_completer(None)
        except ImportError:
            pass
        return val


# ============================================================================
# Method settings
# ============================================================================

# One place to tune resources and parameters. Only Baysor memory is asked for;
# edit the saved YAML to change anything else. BIDCell and ComSeg run as chains of
# jobs whose resources are in STAGES (scripts/slurm/generate_slurm.py).

def _job(mem, gpu=False, time="2-00:00:00", cpus=8):
    return {"mem": mem, "cpus_per_task": cpus, "gpu": gpu, "time": time}


_CELLPOSE = {"diameter": 35, "gpu": True, "patch_width": 1200, "patch_overlap": 50, "explorer_mode": "+cbm"}
_MESMER = {"patch_width": 1024, "patch_overlap": 200, "explorer_mode": "+cbm"}

METHODS = {
    # nuclear starting points (not annotated, not QC'd)
    "cellpose_nuclear": {"slurm": _job("100G", gpu=True), "params": {**_CELLPOSE, "channels": ["DAPI"]}},
    "mesmer_nuclear":   {"slurm": _job("64G", gpu=True), "params": {**_MESMER, "compartment": "nuclear"}},
    "stardist_nuclear": {"slurm": _job("100G"),
                         "params": {"channels": ["DAPI"], "model_type": "2D_versatile_fluo",
                                    "patch_width": 1200, "patch_overlap": 50,
                                    "prob_thresh": 0.2, "nms_thresh": 0.6, "explorer_mode": "+cbm"}},
    # cell segmentation
    "proseg": {"slurm": _job("100G"),
               "params": {"xenium_mode": True, "no_diffusion": True, "patch_width": 1200,
                          "patch_overlap": 10, "export_expected_counts": True, "explorer_mode": "+cbm"}},
    "baysor": {"slurm": _job("400G"),
               "params": {"min_area": 10, "patch_width": 500, "patch_overlap": 10, "image_patch_width": 1200,
                          "prior_shapes_key": "cell_boundaries", "parallelization_backend": "dask",
                          "explorer_mode": "+cbm"}},
    "cellpose_rna": {"slurm": _job("100G", gpu=True), "params": _CELLPOSE},
    "mesmer":       {"slurm": _job("64G", gpu=True), "params": {**_MESMER, "compartment": "whole-cell"}},
    "segger":       {"slurm": _job("300G", gpu=True), "params": {"n_epochs": 20}},
    "bering":       {"slurm": _job("700G", gpu=True, time="4-00:00:00"),
                     "params": {"batch_size": 4, "epochs": 50}},
    "bidcell":      {"slurm": _job("700G", gpu=True), "params": {"target_steps": 4000}},
    "fastreseg":    {"slurm": _job("100G", cpus=4), "params": {"source_method": "xenium", "explorer_mode": "+cbm"}},
    "comseg":       {"slurm": _job("100G"),
                     "params": {"prior_shapes_key": "cell_boundaries", "patch_width": 200,
                                "min_area": 0, "allow_disconnected_polygon": True, "explorer_mode": "+cbm"}},
}

CELL_METHODS = ["proseg", "baysor", "cellpose_rna", "mesmer", "segger", "bering",
                "bidcell", "fastreseg", "comseg"]
NUCLEAR_SOURCES = {
    "10x (from the Xenium output)": "xenium",
    "Cellpose": "cellpose",
    "Mesmer": "mesmer",
    "StarDist": "stardist",
}
# These start from the chosen nuclei. The others work from the images alone
# (cellpose_rna, mesmer) or need the 10x cells and clusters (bering, fastreseg).
USES_NUCLEI = {"proseg", "baysor", "segger", "bidcell", "comseg"}
MEMBRANE_STAINS = ("e-cadherin", "atp1a1", "boundary", "membrane")


def has_results(sample, method, output_base=""):
    return (sample.output_dir(method, output_base) / f"{sample.sample_id}.h5ad").exists()


def exports_xenium(cfg):
    """The 10x export feeds both the classifier and FastReseg."""
    methods = cfg.get("methods", {})
    return methods.get("xenium_export", {}).get(
        "enabled", methods.get("classifier", {}).get("enabled", False))


def needs_run(cfg, sample, method):
    """False only if results exist and the user declined a re-run."""
    if method == "xenium_export" and not exports_xenium(cfg):
        return False
    params = cfg["methods"].get(method, {}).get("params", {})
    # "reexport" is the old xenium_export key in previously saved configs
    if params.get("rerun", params.get("reexport", True)):
        return True
    return not has_results(sample, method, get_output_base_override(cfg))


# ============================================================================
# Config wizard
# ============================================================================

def wizard():
    """Interactive configuration wizard. Returns a config dict."""
    banner()

    cfg = {"data": {"platform": "xenium"}, "paths": {}, "methods": {}}

    # ── Data ──
    section("Data")

    data_mode = prompt_choice(
        "Data mode:",
        ["experiment (multiple slides)", "single sample"],
        default="experiment (multiple slides)",
    )

    if data_mode.startswith("experiment"):
        cfg["data"]["slide_dir"] = path_prompt(
            "Slide directory path (folder containing multiple sample sub-folders)", must_exist=True
        )
    else:
        cfg["data"]["sample_dir"] = path_prompt(
            "Sample directory path (output-XETG... folder)", must_exist=True
        )

    cfg["data"]["sample_glob"] = "output-*"
    cfg["data"]["include"] = []
    cfg["data"]["exclude"] = []

    # Try to discover samples immediately for feedback
    print()
    try:
        samples = discover_samples({"data": cfg["data"], "paths": {"container_sif": "/placeholder"}, "methods": {}})
        by_slide = defaultdict(list)
        for s in samples:
            by_slide[s.slide_name].append(s)

        print(f"  {CHECK} Discovered {BOLD}{len(samples)}{RESET} sample(s):")
        for slide, ss in by_slide.items():
            print(f"     {slide}/")
            for s in ss:
                print(f"       {ARROW} {s.sample_id}")
    except Exception as e:
        print(f"  {YELLOW}⚠ Could not discover samples: {e}{RESET}")
        print(f"  {DIM}(This is OK if the path isn't accessible from this machine){RESET}")
        samples = []

    # ── Stains, and proteomics-kit extra ch####_*.ome.tif files ──
    no_membrane = []
    try:
        from utils.data_io import inspect_morphology
        found = [(s, inspect_morphology(str(s.sample_dir))) for s in samples]
        if found:
            print(f"\n  {BOLD}Stain channels{RESET}")
            for s, info in found:
                print(f"     {s.sample_id}: {', '.join(info['stains']) or 'unknown'}")
        # per-channel (proteomics-kit) files are loaded as DAPI only, so no membrane there either
        no_membrane = [s.sample_id for s, i in found
                       if i["channels"] or not any(k in n.lower() for n in i["stains"] for k in MEMBRANE_STAINS)]
        with_protein = [(s, i["protein"]) for s, i in found if i["protein"]]
        if with_protein:
            print(f"\n  {YELLOW}{len(with_protein)} sample(s) have extra proteomics channels "
                  f"(beyond the standard morphology files):{RESET}")
            for s, p in with_protein:
                print(f"     {s.sample_id}: {', '.join(c[1] for c in p)}")
            cfg["data"]["extract_protein"] = prompt_yn(
                "Extract protein channels as a 'protein_focus' image?", default=False)
    except Exception as e:
        print(f"  {DIM}(Skipped stain check: {e}){RESET}")

    if samples and len(samples) > 1:
        print()
        if prompt_yn("Filter samples?", default=False):
            excl = prompt("Exclude (comma-separated substrings)", default="", required=False)
            if excl:
                cfg["data"]["exclude"] = [s.strip() for s in excl.split(",")]

    # ── Container + output ──
    section("Container")
    cfg["paths"]["container_sif"] = path_prompt("Path to .sif container", must_exist=True)

    section("Output")
    print(f"  {DIM}Leave blank to place results in experiment directory{RESET}")
    cfg["paths"]["output_base_override"] = path_prompt("Output path", required=False)

    # ── Step 1: nuclei ──
    section("Step 1 · Nuclear Segmentation")
    print(f"  {DIM}The starting point for {', '.join(m for m in CELL_METHODS if m in USES_NUCLEI)}.{RESET}")
    print(f"  {DIM}With 10x they start from the 10x cells, as the Xenium output provides them.{RESET}\n")
    default_source = next(iter(NUCLEAR_SOURCES))
    nuclei = NUCLEAR_SOURCES[prompt_choice("Which nuclei?", list(NUCLEAR_SOURCES), default=default_source)]
    cfg["data"]["nuclei"] = nuclei

    # ── Step 2: cells ──
    section("Step 2 · Cell Segmentation")
    selected = prompt_multi("Which methods to run?", CELL_METHODS, defaults=["proseg", "baysor"])
    if "mesmer" in selected and no_membrane:
        print(f"  {YELLOW}⚠ No membrane stain, so whole-cell Mesmer cannot run on: {', '.join(no_membrane)}{RESET}")
        if len(no_membrane) == len(samples):
            selected = [m for m in selected if m != "mesmer"]
            print(f"  {DIM}Mesmer removed. Choose Mesmer in step 1 for nuclei.{RESET}")
    if "fastreseg" in selected or "bering" in selected:
        print(f"  {DIM}FastReseg and Bering use the 10x cells and 10x graph clusters.{RESET}")

    baysor_mem = METHODS["baysor"]["slurm"]["mem"]
    if "baysor" in selected:
        print(f"\n  {DIM}Raise Baysor memory (e.g. 600G, 800G) if the job is OOM-killed.{RESET}")
        while True:
            baysor_mem = prompt("Baysor memory", default=baysor_mem).strip().upper()
            if re.fullmatch(r"\d+[MGT]", baysor_mem):
                break
            print(f"  {RED}Use a number plus M/G/T, e.g. 400G.{RESET}")

    # ── Step 3: annotation ──
    section("Step 3 · Cell Type Annotation")
    need_ref = "bidcell" in selected
    print(f"  {DIM}Reference h5ad with cell type labels.{RESET}")
    print(f"  {DIM}{'Required: BIDCell trains with it.' if need_ref else 'Leave blank to skip classification.'}{RESET}\n")
    ref_path = path_prompt("Reference h5ad path", default=None if need_ref else "",
                           must_exist=False, required=need_ref)
    cfg["data"]["reference_path"] = ref_path
    cfg["data"]["reference_celltype_col"] = (
        prompt("Cell type column in reference .obs", default="cell_type").strip("'\"") if ref_path else "")
    run_classifier = bool(ref_path) and (not need_ref or prompt_yn("Annotate cell types too?", default=True))
    cfg["data"]["label_source"] = "xenium_clusters"   # what FastReseg labels cells with

    # ── Assemble ──
    nuclear = [] if nuclei == "xenium" else [f"{nuclei}_nuclear"]
    for m in nuclear + selected:
        cfg["methods"][m] = {"enabled": True, **copy.deepcopy(METHODS[m])}
    if "baysor" in selected:
        cfg["methods"]["baysor"]["slurm"]["mem"] = baysor_mem

    need_export = run_classifier or "fastreseg" in selected
    cfg["methods"]["classifier"] = {
        "enabled": run_classifier,
        "slurm": _job("100G", time="1-00:00:00"),
        # the classifier reuses its cached model only if reference and settings match
        "params": {"retrain": False, "use_rank": True},
    }
    cfg["methods"]["xenium_export"] = {
        "enabled": need_export, "slurm": _job("50G", cpus=4, time="0-02:00:00"), "params": {},
    }

    if samples:
        _ob = cfg["paths"]["output_base_override"]
        _check = (["xenium_export"] if need_export else []) + nuclear + selected
        _existing = {m: sum(has_results(x, m, _ob) for x in samples) for m in _check}
        if any(_existing.values()):
            section("Existing Results")
            print(f"  {DIM}No = keep existing results and run only the samples that are missing.{RESET}\n")
        for m, n in _existing.items():
            if n:
                label = "10x Xenium export" if m == "xenium_export" else m
                print(f"  {CHECK} {label} results exist for {BOLD}{n}/{len(samples)}{RESET} sample(s)")
                cfg["methods"][m].setdefault("params", {})["rerun"] = prompt_yn(
                    f"Re-run {label}?", default=False)

    section("QC + Notifications")
    if run_classifier:
        run_qc = True
        print(f"  {CHECK} CellSPA QC enabled automatically (classifier requires it)")
    else:
        run_qc = prompt_yn("Run CellSPA QC?", default=True)
    cfg["methods"]["cellspa_qc"] = {
        "enabled": run_qc,
        "slurm": _job("100G", cpus=4, time="0-12:00:00"),
        "params": {"methods_to_qc": selected},
    }

    # SLURM defaults (edit the saved YAML for a custom partition/account)
    cfg["slurm"] = {
        "partition": "", "account": "", "email": "", "mail_type": "END,FAIL",
        "default": {"nodes": 1, "ntasks": 1, **_job("100G")},
    }
    cfg["notifications"] = {"email": prompt("Email for job alerts (blank for none)", default="", required=False)}

    return cfg


# ============================================================================
# Config review + pretty print
# ============================================================================

def print_config_review(cfg):
    """Pretty-print the config for review."""
    w = width()
    section("Configuration Review")

    data = cfg.get("data", {})
    print(f"  {BOLD}Platform:{RESET}    {data.get('platform', '')}")
    if data.get("experiment_dir"):
        print(f"  {BOLD}Data mode:{RESET}   experiment")
        print(f"  {BOLD}Path:{RESET}        {data['experiment_dir']}")
    elif data.get("slide_dir"):
        print(f"  {BOLD}Data mode:{RESET}   slide (multiple samples)")
        print(f"  {BOLD}Path:{RESET}        {data['slide_dir']}")
    elif data.get("sample_dir"):
        print(f"  {BOLD}Data mode:{RESET}   single sample")
        print(f"  {BOLD}Path:{RESET}        {data['sample_dir']}")

    if data.get("reference_path"):
        print(f"  {BOLD}Reference:{RESET}   {data['reference_path']}")
        print(f"  {BOLD}Celltype col:{RESET} {data.get('reference_celltype_col', 'cell_type')}")
    else:
        print(f"  {BOLD}Reference:{RESET}   {DIM}(none — classification disabled){RESET}")

    if data.get("exclude"):
        print(f"  {BOLD}Exclude:{RESET}     {', '.join(data['exclude'])}")

    print(f"  {BOLD}Nuclei:{RESET}      {data.get('nuclei', 'xenium')}")

    paths = cfg.get("paths", {})
    print(f"  {BOLD}Container:{RESET}   {paths.get('container_sif', '')}")
    override = paths.get("output_base_override", "")
    print(f"  {BOLD}Output:{RESET}      {override if override else '(next to raw data)'}")

    # Methods
    methods = cfg.get("methods", {})
    enabled = [m for m, mc in methods.items() if mc.get("enabled", False)]
    disabled = [m for m, mc in methods.items() if not mc.get("enabled", False)]

    print(f"\n  {BOLD}Methods enabled:{RESET}")
    for m in enabled:
        mc = methods[m]
        slurm_info = mc.get("slurm", {})
        mem = slurm_info.get("mem", "")
        gpu = " +GPU" if slurm_info.get("gpu", False) else ""
        print(f"    {CHECK} {m:17s} {DIM}{mem}{gpu}{RESET}")

    if disabled:
        print(f"    {DIM}disabled: {', '.join(disabled)}{RESET}")

    # Notifications
    notif = cfg.get("notifications", {})
    if notif.get("email"):
        print(f"\n  {BOLD}Notify:{RESET}      email → {notif['email']}")

    print()


def print_run_plan(cfg, samples):
    """Say what will be run, skipped, annotated and QC'd."""
    methods = cfg.get("methods", {})
    on = lambda m: methods.get(m, {}).get("enabled", False)
    ob = get_output_base_override(cfg)
    all_methods = ["xenium_export"] + [m for m in METHOD_SCRIPTS
                                       if m not in ("xenium_export", "classifier", "cellspa_qc")]
    total = len(samples)

    section("Run Plan")
    available = {}  # method -> samples that will have results once the jobs finish
    for m in all_methods:
        label = "10x Xenium" if m == "xenium_export" else m
        running = [on(m) and needs_run(cfg, x, m) for x in samples]
        n_run = sum(running)
        n_have = sum(r or has_results(x, m, ob) for x, r in zip(samples, running))
        if n_have and not m.endswith("_nuclear"):
            available[label] = n_have
        if on(m):
            skipped = f", skip {total - n_run} (results exist)" if n_run < total else ""
            print(f"  {BOLD}{label:17s}{RESET} run {n_run}/{total}{skipped}")

    if on("classifier"):
        print(f"\n  {BOLD}Will annotate{RESET} (everything with results, selected or not):")
        for label, n in available.items():
            print(f"    {CHECK} {label:14s} {n}/{total} sample(s)")
        if not available:
            print(f"    {YELLOW}⚠ nothing found to annotate{RESET}")
    else:
        print(f"\n  {DIM}Annotation: off (no reference){RESET}")
    print(f"  {DIM}CellSPA QC: {'on' if on('cellspa_qc') else 'off'}{RESET}\n")


# ============================================================================
# Submit logic
# ============================================================================

def submit_job(script_path, after_ok=(), after_any=()):
    """Submit via sbatch. Returns job ID or None."""
    import subprocess
    cmd = ["sbatch"]
    deps = [f"{kind}:{':'.join(map(str, ids))}"
            for kind, ids in (("afterok", after_ok), ("afterany", after_any)) if ids]
    if deps:
        cmd += ["--dependency", ",".join(deps)]
    if after_ok:   # otherwise a job whose prerequisite failed stays pending forever
        cmd.append("--kill-on-invalid-dep=yes")
    cmd.append(str(script_path))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"    {RED}sbatch error: {result.stderr.strip()}{RESET}")
        return None
    return result.stdout.strip().split()[-1]


def _generate_chain_notify_script(
    chain_id: str, all_job_ids: list, manifest_path: Path,
    qc_pdf_paths: list, cfg: dict, pipeline_root: str, log_dir: Path,
) -> str:
    """Generate a lightweight SLURM script that sends the chain summary email."""
    notif      = cfg.get("notifications", {})
    email      = notif.get("email", "")
    attach_args = " ".join(f'"{p}"' for p in qc_pdf_paths) if qc_pdf_paths else ""

    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=seg_chain_notify_{chain_id}",
        f"#SBATCH --output={log_dir}/chain_notify_{chain_id}_%j.out",
        f"#SBATCH --error={log_dir}/chain_notify_{chain_id}_%j.err",
        "#SBATCH --time=0-00:15:00",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=1",
        "#SBATCH --mem=4G",
        "",
        f"cd {pipeline_root}",
        "",
        f"python scripts/utils/notify_chain.py \\",
        f"    --email {email} \\",
        f"    --manifest {manifest_path} \\",
        f"    --event finish \\",
    ]
    if attach_args:
        lines.append(f"    --attachments {attach_args}")
    else:
        lines[-1] = lines[-1].rstrip(" \\")  # clean trailing backslash on --event line

    return "\n".join(lines) + "\n"


def generate_and_submit(cfg, config_path, do_submit=False):
    """Generate SLURM scripts and optionally submit them."""
    import json, subprocess as _sp
    if do_submit:
        check_container_exists(cfg)
    samples = discover_samples(cfg)
    methods = list_enabled_methods(cfg)

    nuclear = [m for m in methods if m.endswith("_nuclear")]
    cell = [m for m in methods
            if m not in nuclear and m not in ("cellspa_qc", "classifier", "xenium_export")]
    run_qc = "cellspa_qc" in methods
    run_classifier = cfg.get("methods", {}).get("classifier", {}).get("enabled", False)
    source = cfg["data"].get("nuclei", "xenium")

    out_path = Path("scripts/slurm/generated")
    out_path.mkdir(parents=True, exist_ok=True)

    multi_sample = is_slide_mode(cfg)
    by_slide = defaultdict(list)
    for s in samples:
        by_slide[s.slide_name].append(s)

    # Pre-create log directories — SLURM needs these to exist BEFORE the job starts
    pipeline_root = str(Path(config_path).resolve().parent.parent)
    for sample in samples:
        sample.log_dir_in_pipeline(pipeline_root).mkdir(parents=True, exist_ok=True)

    # Chain ID + manifest for consolidated notifications
    chain_id      = datetime.now().strftime("%Y%m%d_%H%M%S")
    chain_log_dir = Path(pipeline_root) / "logs" / f"chain_{chain_id}"
    chain_log_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = chain_log_dir / "manifest.json"
    chain_manifest: dict = {"chain_id": chain_id, "jobs": []}
    notify_email = cfg.get("notifications", {}).get("email", "")

    # QC PDF paths (one per sample in single mode; one combined in multi-sample mode)
    output_base = get_output_base_override(cfg)
    if multi_sample:
        slide_dir = samples[0].slide_dir
        qc_base = (Path(output_base) / slide_dir.name if output_base else slide_dir)
        qc_pdf_paths = [str(qc_base / "qc" / "combined" / "qc_report.pdf")]
    else:
        qc_pdf_paths = [str((Path(output_base) / s.slide_name if output_base else s.slide_dir)
                            / "qc" / s.sample_id / "qc_report.pdf") for s in samples]

    all_scripts, all_job_ids = [], []

    def emit(content, fname, method, sample_id, after_ok=(), after_any=()):
        """Write one script and submit it. Returns the job id (None on a dry run or error)."""
        spath = out_path / fname
        spath.write_text(content)
        os.chmod(spath, 0o755)
        all_scripts.append(spath)
        if not do_submit:
            print(f"    {CHECK} {fname}")
            return None
        jid = submit_job(spath, after_ok=after_ok, after_any=after_any)
        if not jid:
            print(f"    {CROSS} {sample_id}/{method}")
            return None
        all_job_ids.append(jid)
        chain_manifest["jobs"].append({"method": method, "sample_id": sample_id, "job_id": jid})
        print(f"    {CHECK} {sample_id}/{method} {ARROW} job {jid}")
        return jid

    section("Job Generation")
    final_ids = []    # last job of every method (classifier and QC wait for these)
    export_ids = []

    for slide_name, slide_samples in by_slide.items():
        print(f"  {BOLD}{slide_name}{RESET} ({len(slide_samples)} sample(s))")
        for sample in slide_samples:
            sid = sample.sample_id

            def skip(method):
                if needs_run(cfg, sample, method):
                    return False
                print(f"    {DIM}{sid}/{method} skipped (results exist){RESET}")
                return True

            export_id = None
            if exports_xenium(cfg) and not skip("xenium_export"):
                export_id = emit(generate_slurm_script(cfg, "xenium_export", sample, config_path),
                                 f"submit_xenium_export_{sid}.sh", "xenium_export", sid)
                export_ids += [export_id] if export_id else []

            nuclear_id, nuclear_failed = None, False
            for method in nuclear:
                if skip(method):
                    continue
                nuclear_id = emit(generate_slurm_script(cfg, method, sample, config_path),
                                  f"submit_{method}_{sid}.sh", method, sid)
                nuclear_failed = do_submit and not nuclear_id

            for method in cell:
                if method not in METHOD_SCRIPTS or skip(method):
                    continue
                needs_nuclei = source != "xenium" and method in USES_NUCLEI
                if needs_nuclei and nuclear_failed:
                    print(f"    {CROSS} {sid}/{method} (nuclear job was not submitted)")
                    continue
                after_ok = [nuclear_id] if needs_nuclei and nuclear_id else []
                after_any = [export_id] if method == "fastreseg" and export_id else []
                jid = None
                for stage, _ in STAGES.get(method, [(None, None)]):
                    name = f"{method}_{stage}" if stage else method
                    jid = emit(generate_slurm_script(cfg, method, sample, config_path, stage=stage),
                               f"submit_{name}_{sid}.sh", name, sid, after_ok=after_ok, after_any=after_any)
                    if do_submit and not jid:
                        break
                    after_ok, after_any = ([jid] if jid else []), []
                if jid:
                    final_ids.append(jid)
        print()

    # Everything below waits with afterany: report on whatever finished, so one
    # failed method cannot block the annotation or the comparison.
    classify_id = None
    if run_classifier:
        classify_id = emit(generate_classifier_script(cfg, config_path, sample_ids=[s.sample_id for s in samples]),
                           "submit_classify_all.sh", "classifier", "all", after_any=final_ids + export_ids)

    if run_qc:
        wait = final_ids + ([classify_id] if classify_id else [])
        if multi_sample:
            emit(generate_multi_qc_script(cfg, config_path, samples),
                 "submit_qc_combined.sh", "cellspa_qc", "combined", after_any=wait)
        else:
            for sample in samples:
                emit(generate_slurm_script(cfg, "cellspa_qc", sample, config_path),
                     f"submit_qc_{sample.sample_id}.sh", "cellspa_qc", sample.sample_id, after_any=wait)
    print()

    # ── Chain notifications ──
    if do_submit and notify_email and all_job_ids:
        manifest_path.write_text(json.dumps(chain_manifest, indent=2))
        # Send start email immediately from here (login node)
        _sp.run(["python", f"{pipeline_root}/scripts/utils/notify_chain.py",
                 "--email", notify_email, "--manifest", str(manifest_path), "--event", "start"],
                check=False)
        notify_spath = out_path / f"chain_notify_{chain_id}.sh"
        notify_spath.write_text(_generate_chain_notify_script(
            chain_id, all_job_ids, manifest_path, qc_pdf_paths, cfg, pipeline_root, chain_log_dir))
        os.chmod(notify_spath, 0o755)
        notify_jid = submit_job(notify_spath, after_any=all_job_ids)
        if notify_jid:
            print(f"  {CHECK} chain_notify {ARROW} job {notify_jid} {DIM}(after all jobs){RESET}")

    # Summary
    w = width()
    print(f"  {BOLD}{len(all_scripts)}{RESET} script(s) generated {ARROW} {out_path}/")
    if do_submit:
        print(f"  {BOLD}{len(all_job_ids)}{RESET} job(s) submitted")
        print(f"  Monitor: {BOLD}squeue -u $USER{RESET}")
    print(f"  Config:  {BOLD}{config_path}{RESET}")
    print(f"{'━' * w}")
    print()

    PURPLE = "\033[35m"
    print(PURPLE + BOLD + f"    ·  ✦      ·    ✧        ✦   ·      ✧    ·   ✦     ·" + RESET)
    print(PURPLE + BOLD + f"·  ✦      ·   ✧    ·   Off I go!   ✧   ·   ✦   ·   ✧ · " + RESET)
    print(PURPLE + BOLD + f"  ✧       ·       ✦    ·  ✧       ·  ✦      ✧       ·" + RESET)
    rocket = r"""
                                  ....
                                .'' .'''
.                             .'   :
\                          .:    :
 \                        _:    :       ..----.._
  \                    .:::.....:::.. .'         ''.
   \                 .'  #-. .-######'     #        '.
    \                 '.##'/ ' ################       :
     \                  #####################         :
      \               ..##.-.#### .''''###'.._        :
       \             :--:########:            '.    .' :
        \..__...--.. :--:#######.'   '.         '.     :
        :     :  : : '':'-:'':'::        .         '.  .'
        '---'''..: :    ':    '..'''.      '.        :'
           \  :: : :     '      ''''''.     '.      .:
            \ ::  : :     '            '.      '      :
             \::   : :           ....' ..:       '     '.
              \::  : :    .....####\ .~~.:.             :
               \':.:.:.:'#########.===. ~ |.'-.   . '''.. :
                \    .'  ########## \ \ _.' '. '-.       '''.
                :\  :     ########   \ \      '.  '-.        :
               :  \'    '   #### :    \ \      :.    '-.      :
              :  .'\ :'  :     :     \ \       :      '-.    :
             : .'  .\ '  :      :     :\ \       :        '.   :
             ::   :  \'  :.      :     : \ \      :          '. :
             ::. :    \  : :      :    ;  \ \     :           '.:
              : ':    '\ :  :     :     :  \:\     :        ..'
                 :    ' \ :        :     ;  \|      :   .'''
                 '.   '  \:                         :.''
                  .:..... \:       :            ..''
                 '._____|'.\ ......'''''''.:..'''
                          \
"""
    print(PURPLE + BOLD + rocket + RESET)
    print(PURPLE + BOLD + f"    ·  ✦      ·    ✧        ✦   ·      ✧    ·   ✦     ·" + RESET)
    print(PURPLE + BOLD + f"  ✧       ·       ✦    ·  ✧       ·  ✦      ✧       ·" + RESET)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Spatial Segmentation Pipeline — Interactive Launcher")
    parser.add_argument("--config", help="Skip wizard, use existing config YAML")
    parser.add_argument("--list", action="store_true",
                        help="List discovered samples for --config and exit")
    args = parser.parse_args()

    if args.list:
        if not args.config:
            parser.error("--list requires --config")
        samples = discover_samples(load_config(os.path.realpath(args.config)))
        print(f"\nDiscovered {len(samples)} sample(s):\n")
        for s in samples:
            print(f"  {s.slide_name}/{s.sample_id}  {DIM}← {s.sample_dir.name}{RESET}")
        print()
        return

    if args.config:
        # Direct mode — load existing config
        config_path = os.path.realpath(args.config)
        cfg = load_config(config_path)
    else:
        # Interactive wizard
        cfg = wizard()

        # Save config
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        config_path = os.path.realpath(f"config/pipeline_{timestamp}.yaml")
        Path(config_path).parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    # ── Review ──
    print_config_review(cfg)

    # ── Discover + preview ──
    try:
        samples = discover_samples(cfg)
        by_slide = defaultdict(list)
        for s in samples:
            by_slide[s.slide_name].append(s)

        section("Discovered Samples")
        for slide, ss in by_slide.items():
            print(f"  {slide}/")
            for s in ss:
                print(f"    {ARROW} {s.sample_id}")

        print(f"\n  {BOLD}Total: {len(samples)} sample(s){RESET}")
        print_run_plan(cfg, samples)
    except Exception as e:
        print(f"\n  {YELLOW}⚠ Cannot discover samples: {e}{RESET}")
        print(f"  {DIM}Generating scripts anyway (paths will be baked in from config){RESET}\n")

    # ── Generate + Submit ──
    print(f"  Generate SLURM scripts?")
    print(f"   {GREEN}*{RESET} y) generate and run")
    print(f"     g) generate only")
    print(f"     n) cancel")
    action = input(f"  Choice [y]: ").strip().lower()
    if not action:
        action = "y"

    if action == "n":
        print(f"\n  {DIM}Exiting. Config saved to: {config_path}{RESET}\n")
        return
    elif action == "g":
        print()
        generate_and_submit(cfg, config_path, do_submit=False)
        print(f"  {DIM}To submit later: python segmentation_wizard.py --config {config_path}{RESET}\n")
    else:
        print()
        generate_and_submit(cfg, config_path, do_submit=True)


if __name__ == "__main__":
    main()
