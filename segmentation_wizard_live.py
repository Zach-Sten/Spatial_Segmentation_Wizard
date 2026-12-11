#!/usr/bin/env python3
"""
segmentation_wizard_live.py — the wizard as one live form.

Every answer sits on one screen. Move with the arrow keys, press Enter to change a row,
and everything that depends on it (sample discovery, Mesmer availability, required rows,
the job summary) updates at once. The step-by-step wizard, segmentation_wizard.py, is left
as it was and is the fallback: it runs here when the input is not a terminal.

Keys:  up/down move   Enter edit   Esc cancel an edit   Space tick (method list)
       Tab completes paths   Ctrl-C quits
"""

import os
import sys
import re
import copy
import glob
import select
import io
import shutil
import argparse
import contextlib
from pathlib import Path
from collections import defaultdict
from datetime import datetime

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import segmentation_wizard as W
from segmentation_wizard import BOLD, DIM, GREEN, YELLOW, RED, CYAN, RESET

MODES = ["experiment (multiple slides)", "single sample"]
NUCLEI = {label: key for label, key in W.NUCLEAR_SOURCES.items()}
NUCLEI_LABEL = {key: label for label, key in NUCLEI.items()}
LABEL_W = 15


# ============================================================================
# State and the rules that follow from it
# ============================================================================

def new_state():
    return {
        "mode": MODES[0], "path": "", "exclude": "", "extract_protein": False,
        "container": "", "output": "",
        "nuclei": "xenium", "methods": ["proseg", "baysor"],
        "baysor_mem": W.METHODS["baysor"]["slurm"]["mem"],
        "ref": "", "ref_col": "cell_type", "annotate": True,
        "rerun": [], "qc": True, "email": "",
    }


def _data_section(S):
    data = {"platform": "xenium", "sample_glob": "output-*", "include": [],
            "exclude": [x.strip() for x in S["exclude"].split(",") if x.strip()]}
    data["slide_dir" if S["mode"] == MODES[0] else "sample_dir"] = S["path"]
    return data


_discovery_cache = {}


def discover(S):
    """Samples, stains and extra channels for the data path. Cached: the path is the slow part."""
    key = (S["mode"], S["path"], S["exclude"])
    if key not in _discovery_cache:
        _discovery_cache[key] = _discover(S)
    return _discovery_cache[key]


def _discover(S):
    found = {"samples": [], "error": "", "no_membrane": [], "protein": []}
    if not S["path"]:
        return found
    try:
        found["samples"] = W.discover_samples(
            {"data": _data_section(S), "paths": {"container_sif": "/placeholder"}, "methods": {}})
    except Exception as e:
        found["error"] = str(e)
        return found
    try:
        from utils.data_io import inspect_morphology
        info = [(s, inspect_morphology(str(s.sample_dir))) for s in found["samples"]]
        # per-channel (proteomics-kit) files are loaded as DAPI only, so no membrane there either
        found["no_membrane"] = [s.sample_id for s, i in info
                                if i["channels"] or not any(k in n.lower() for n in i["stains"]
                                                            for k in W.MEMBRANE_STAINS)]
        found["protein"] = [(s.sample_id, i["protein"]) for s, i in info if i["protein"]]
    except Exception:
        pass
    return found


def derive(S):
    """Everything that follows from the answers: effective methods, problems, notes."""
    d = discover(S)
    samples = d["samples"]
    eff = list(S["methods"])
    notes, problems, warns = [], {}, {}

    if not S["path"]:
        problems["path"] = "required"
    elif not os.path.exists(S["path"]):
        warns["path"] = "not found from this machine"
    elif d["error"]:
        warns["path"] = d["error"]
    if "mesmer" in eff and d["no_membrane"]:
        if len(d["no_membrane"]) == len(samples):
            eff.remove("mesmer")
            notes.append(("warn", "No membrane stain, so whole-cell Mesmer is left out. "
                                  "Pick Mesmer under Nuclei instead."))
        else:
            notes.append(("warn", f"Whole-cell Mesmer cannot run on: {', '.join(d['no_membrane'])}"))
    if "fastreseg" in eff or "bering" in eff:
        notes.append(("info", "FastReseg and Bering use the 10x cells and 10x graph clusters."))

    if not S["container"]:
        problems["container"] = "required"
    elif not os.path.exists(S["container"]):
        warns["container"] = "not found from this machine"
    need_ref = "bidcell" in eff
    if need_ref and not S["ref"]:
        problems["ref"] = "required: BIDCell trains with it"
    elif S["ref"] and not os.path.exists(S["ref"]):
        warns["ref"] = "not found from this machine"
    if "baysor" in eff and not re.fullmatch(r"\d+[MGT]", S["baysor_mem"]):
        problems["baysor_mem"] = "a number plus M/G/T, e.g. 400G"

    run_classifier = bool(S["ref"]) and S["annotate"]
    nuclear = [] if S["nuclei"] == "xenium" else [f"{S['nuclei']}_nuclear"]
    need_export = run_classifier or "fastreseg" in eff
    existing = {}
    if samples:
        for m in (["xenium_export"] if need_export else []) + nuclear + eff:
            n = sum(W.has_results(x, m, S["output"]) for x in samples)
            if n:
                existing[m] = n
    return {"samples": samples, "eff": eff, "nuclear": nuclear, "notes": notes,
            "problems": problems, "warns": warns, "run_classifier": run_classifier,
            "run_qc": True if run_classifier else S["qc"], "need_export": need_export,
            "existing": existing, "no_membrane": d["no_membrane"], "protein": d["protein"]}


def build_cfg(S, D=None):
    """The same config dict the step-by-step wizard builds."""
    D = D or derive(S)
    cfg = {"data": _data_section(S), "paths": {}, "methods": {}}
    if D["protein"]:
        cfg["data"]["extract_protein"] = S["extract_protein"]
    cfg["data"]["nuclei"] = S["nuclei"]
    cfg["paths"]["container_sif"] = S["container"]
    cfg["paths"]["output_base_override"] = S["output"]
    cfg["data"]["reference_path"] = S["ref"]
    cfg["data"]["reference_celltype_col"] = S["ref_col"] if S["ref"] else ""
    cfg["data"]["label_source"] = "xenium_clusters"

    for m in D["nuclear"] + D["eff"]:
        cfg["methods"][m] = {"enabled": True, **copy.deepcopy(W.METHODS[m])}
    if "baysor" in D["eff"]:
        cfg["methods"]["baysor"]["slurm"]["mem"] = S["baysor_mem"]
    cfg["methods"]["classifier"] = {
        "enabled": D["run_classifier"], "slurm": W._job("100G", time="1-00:00:00"),
        "params": {"retrain": False, "use_rank": True},
    }
    cfg["methods"]["xenium_export"] = {
        "enabled": D["need_export"], "slurm": W._job("50G", cpus=4, time="0-02:00:00"), "params": {},
    }
    for m in D["existing"]:
        cfg["methods"][m].setdefault("params", {})["rerun"] = m in S["rerun"]
    cfg["methods"]["cellspa_qc"] = {
        "enabled": D["run_qc"], "slurm": W._job("100G", cpus=4, time="0-12:00:00"),
        "params": {"methods_to_qc": D["eff"]},
    }
    cfg["slurm"] = {"partition": "", "account": "", "email": "", "mail_type": "END,FAIL",
                    "default": {"nodes": 1, "ntasks": 1, **W._job("100G")}}
    cfg["notifications"] = {"email": S["email"]}
    return cfg


# ============================================================================
# Rows
# ============================================================================

def _short(text, n):
    return text if len(text) <= n else text[:n // 2 - 1] + "…" + text[-(n - n // 2):]


def build_rows(S, D):
    rows = []

    def add(key, label, value, kind="text", **kw):
        rows.append({"key": key, "label": label, "value": value, "kind": kind, **kw})

    yn = lambda b: "yes" if b else "no"
    add("mode", "Data mode", S["mode"], "choice")
    n = len(D["samples"])
    add("path", "Data path", S["path"] or "required",
        info=f"{n} sample(s)" if n else "")
    if n > 1:
        add("exclude", "Exclude", S["exclude"] or "none")
    if D["protein"]:
        add("extract_protein", "Protein image", yn(S["extract_protein"]), "choice")
    add("container", "Container", S["container"] or "required")
    add("output", "Output", S["output"] or "next to the raw data")
    add("nuclei", "Nuclei", NUCLEI_LABEL[S["nuclei"]], "choice")
    add("methods", "Methods", ", ".join(D["eff"]) or "none", "multi")
    if "baysor" in D["eff"]:
        add("baysor_mem", "Baysor memory", S["baysor_mem"])
    add("ref", "Reference", S["ref"] or "none (no annotation)")
    if S["ref"]:
        add("ref_col", "Label column", S["ref_col"])
        add("annotate", "Annotate", yn(S["annotate"]), "choice")
    if D["existing"]:
        add("rerun", "Re-run", ", ".join(S["rerun"]) or "none, keep existing results", "multi")
    if D["run_classifier"]:
        add("qc", "QC", "on (annotation needs it)", "fixed")
    else:
        add("qc", "QC", yn(S["qc"]), "choice")
    add("email", "Alerts", S["email"] or "none")
    for r in rows:
        k = r["key"]
        r["status"] = "bad" if k in D["problems"] else "warn" if k in D["warns"] else "ok"
        r["msg"] = D["problems"].get(k) or D["warns"].get(k) or r.get("info", "")
    return rows


ACTIONS = [("run", "Generate and run"), ("gen", "Generate only"), ("cancel", "Cancel")]


def summary_lines(S, D):
    """A few lines on what would run. The full plan is printed before anything is submitted."""
    jobs = []
    for m in D["nuclear"] + D["eff"]:
        mem = W.METHODS[m]["slurm"]["mem"] if m != "baysor" else S["baysor_mem"]
        jobs.append(f"{m} {mem}{'+GPU' if W.METHODS[m]['slurm']['gpu'] else ''}")
    extra = [x for x, on in (("annotation", D["run_classifier"]), ("QC", D["run_qc"])) if on]
    lines = [f"{len(D['samples'])} sample(s) · {len(jobs)} method(s)" + (f" · {', '.join(extra)}" if extra else "")]
    if jobs:
        lines.append(", ".join(jobs))
    return lines


# ============================================================================
# Keys and drawing
# ============================================================================

class TtyKeys:
    """Reads one key at a time from the terminal."""

    def __init__(self):
        import termios, tty
        self.fd = sys.stdin.fileno()
        self._termios = termios
        self._old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)

    def restore(self):
        self._termios.tcsetattr(self.fd, self._termios.TCSADRAIN, self._old)

    def __call__(self):
        b = os.read(self.fd, 1)
        if not b:
            raise EOFError
        c = b.decode("utf-8", errors="ignore")
        if c == "\x1b":
            if not select.select([self.fd], [], [], 0.05)[0]:
                return "ESC"
            seq = os.read(self.fd, 2).decode(errors="ignore")
            if seq == "[3" and select.select([self.fd], [], [], 0.05)[0]:
                os.read(self.fd, 1)
                return "DELETE"
            return {"[A": "UP", "[B": "DOWN", "[C": "RIGHT", "[D": "LEFT",
                    "[H": "HOME", "[F": "END", "OA": "UP", "OB": "DOWN"}.get(seq, "")
        if c in "\r\n":
            return "ENTER"
        if c == "\t":
            return "TAB"
        if c in "\x7f\b":
            return "BACKSPACE"
        if c == "\x15":
            return "CTRL_U"
        if c == "\x03":
            raise KeyboardInterrupt
        return c


def banner_lines():
    """The wizard's logo, as lines (the step-by-step wizard prints it)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        W.banner()
    return buf.getvalue().rstrip("\n").split("\n")


class Screen:
    def __init__(self, out, height=None):
        self.out, self.height = out, height

    def draw(self, lines):
        rows = self.height or shutil.get_terminal_size().lines
        text = "\n".join(lines[:max(rows - 1, 5)])
        self.out.write("\033[H\033[J" + text)
        self.out.flush()


# ============================================================================
# Inline editors. Each takes `draw(extra_lines)` to redraw the form with itself under the row.
# ============================================================================

def edit_choice(options, current, keys, draw):
    i = options.index(current) if current in options else 0
    while True:
        draw([f"      {GREEN + '●' + RESET if j == i else '○'} {o}" for j, o in enumerate(options)]
             + [f"      {DIM}↑/↓ choose · Enter accept · Esc cancel{RESET}"])
        k = keys()
        if k in ("UP", "LEFT"):
            i = (i - 1) % len(options)
        elif k in ("DOWN", "RIGHT"):
            i = (i + 1) % len(options)
        elif k == "ENTER":
            return options[i]
        elif k == "ESC":
            return None
        elif len(k) == 1:                    # a letter jumps to the first option starting with it
            hit = [j for j, o in enumerate(options) if o.lower().startswith(k.lower())]
            if hit:
                i = hit[0]


def edit_multi(options, current, keys, draw, note=None):
    chosen, i = list(current), 0
    while True:
        lines = [f"      {'>' if j == i else ' '} [{GREEN + 'x' + RESET if o in chosen else ' '}] {o}"
                 for j, o in enumerate(options)]
        draw(lines + [f"      {DIM}↑/↓ move · Space tick · a all · n none · Enter accept · Esc cancel{RESET}"])
        k = keys()
        if k == "UP":
            i = (i - 1) % len(options)
        elif k == "DOWN":
            i = (i + 1) % len(options)
        elif k == " ":
            o = options[i]
            chosen.remove(o) if o in chosen else chosen.append(o)
        elif k == "a":
            chosen = list(options)
        elif k == "n":
            chosen = []
        elif k == "ENTER":
            return [o for o in options if o in chosen]
        elif k == "ESC":
            return None


def _complete(buf):
    text = os.path.expanduser("".join(buf))
    matches = sorted(glob.glob(text + "*"))
    if not matches:
        return buf, []
    shown = [os.path.basename(m) + ("/" if os.path.isdir(m) else "") for m in matches]
    common = os.path.commonprefix(matches)
    if len(matches) == 1 and os.path.isdir(matches[0]):
        common += "/"
    return (list(common) if len(common) >= len(text) else buf), shown


def edit_text(initial, keys, draw, paths=False, validate=None):
    buf, pos, msg, hints = list(initial), len(initial), "", []
    while True:
        before, at, after = "".join(buf[:pos]), (buf[pos] if pos < len(buf) else " "), "".join(buf[pos + 1:])
        lines = [f"      {CYAN}›{RESET} {before}\033[7m{at}\033[0m{after}"]
        if msg:
            lines.append(f"      {RED}{msg}{RESET}")
        elif hints:
            lines.append(f"      {DIM}{'  '.join(hints[:8])}{' …' if len(hints) > 8 else ''}{RESET}")
        lines.append(f"      {DIM}Enter accept · Esc cancel{' · Tab complete' if paths else ''}{RESET}")
        draw(lines)
        k = keys()
        msg, hints = "", []
        if k == "ENTER":
            value = "".join(buf).strip().strip("'\"")
            if paths and value:
                value = os.path.realpath(os.path.expanduser(value))
            err = validate(value) if validate else ""
            if err:
                msg = err
                continue
            return value
        elif k == "ESC":
            return None
        elif k == "LEFT":
            pos = max(0, pos - 1)
        elif k == "RIGHT":
            pos = min(len(buf), pos + 1)
        elif k == "HOME":
            pos = 0
        elif k == "END":
            pos = len(buf)
        elif k == "BACKSPACE" and pos:
            del buf[pos - 1]
            pos -= 1
        elif k == "DELETE" and pos < len(buf):
            del buf[pos]
        elif k == "CTRL_U":
            buf, pos = [], 0
        elif k == "TAB" and paths:
            buf, hints = _complete(buf)
            pos = len(buf)
        elif len(k) == 1 and k >= " ":
            buf.insert(pos, k)
            pos += 1


# ============================================================================
# The form
# ============================================================================

def edit_row(S, D, row, keys, draw):
    """Open the editor for one row and write the answer into S. Esc leaves it as it was."""
    k = row["key"]
    if k == "mode":
        v = edit_choice(MODES, S["mode"], keys, draw)
        if v is not None:
            S["mode"] = v
    elif k == "nuclei":
        v = edit_choice(list(NUCLEI), NUCLEI_LABEL[S["nuclei"]], keys, draw)
        if v is not None:
            S["nuclei"] = NUCLEI[v]
    elif k in ("extract_protein", "annotate", "qc"):
        v = edit_choice(["yes", "no"], "yes" if S[k] else "no", keys, draw)
        if v is not None:
            S[k] = v == "yes"
    elif k == "methods":
        v = edit_multi(W.CELL_METHODS, S["methods"], keys, draw)
        if v is not None:
            S["methods"] = v
    elif k == "rerun":
        v = edit_multi(list(D["existing"]), S["rerun"], keys, draw)
        if v is not None:
            S["rerun"] = v
    elif k == "baysor_mem":
        v = edit_text(S[k], keys, draw,
                      validate=lambda s: "" if re.fullmatch(r"\d+[MGT]", s.upper()) else
                      "use a number plus M/G/T, e.g. 400G")
        if v is not None:
            S[k] = v.upper()
    elif k in ("path", "container", "output", "ref"):
        v = edit_text(S[k], keys, draw, paths=True)
        if v is not None:
            S[k] = v
    elif k in ("exclude", "ref_col", "email"):
        v = edit_text(S[k], keys, draw)
        if v is not None:
            S[k] = v
    # "fixed" rows have nothing to edit


def run_form(S, keys, out, height=None):
    """Draw the form and handle keys. Returns "run", "gen" or None (cancelled)."""
    screen = Screen(out, height)
    cursor, status = 0, ""
    full = banner_lines()
    # same logo without the star rows, for terminals that cannot fit the full one
    small = [l for l in full if re.search(r"[█╔╚]|ProSeg", l)] + [""]

    def frame(editing=None):
        D = derive(S)
        rows = build_rows(S, D)
        n = len(rows) + len(ACTIONS)
        lines = [f"{BOLD}Spatial Segmentation Wizard{RESET}  {DIM}↑/↓ move · Enter edit · Ctrl-C quit{RESET}", ""]
        for i, r in enumerate(rows):
            icon = {"bad": f"{RED}✗{RESET}", "warn": f"{YELLOW}⚠{RESET}", "ok": f"{GREEN}✓{RESET}"}[r["status"]]
            mark = f"{CYAN}▸{RESET}" if i == cursor else " "
            value = _short(r["value"], max(20, W.width() - LABEL_W - 16))
            tail = f"  {DIM}{_short(r['msg'], 40)}{RESET}" if r["msg"] else ""
            lines.append(f" {mark} {BOLD if i == cursor else ''}{r['label']:<{LABEL_W}}{RESET}{value} {icon}{tail}")
            if editing is not None and i == cursor:
                lines += editing
        lines.append("")
        lines += [f"   {DIM}{t}{RESET}" for t in summary_lines(S, D)]
        for level, text in D["notes"]:
            lines.append(f"   {YELLOW + '⚠' if level == 'warn' else DIM + '·'} {text}{RESET}")
        lines.append("")
        for j, (_, label) in enumerate(ACTIONS):
            i = len(rows) + j
            lines.append(f" {CYAN + '▸' + RESET if i == cursor else ' '} {BOLD if i == cursor else ''}{label}{RESET}")
        if status:
            lines += ["", f"   {RED}{status}{RESET}"]
        # the logo goes on top only if it fits with room left for the longest list editor
        base = len(lines) - (len(editing) if editing else 0)
        room = (screen.height or shutil.get_terminal_size().lines) - base - 12
        logo = full if room >= len(full) else small if room >= len(small) else None
        if logo:
            lines = logo + lines
        return D, rows, n, lines

    while True:
        D, rows, n, lines = frame()
        cursor = min(cursor, n - 1)
        screen.draw(lines)
        k = keys()
        status = ""
        if k == "UP":
            cursor = (cursor - 1) % n
        elif k == "DOWN":
            cursor = (cursor + 1) % n
        elif k == "ENTER":
            if cursor < len(rows):
                row = rows[cursor]
                edit_row(S, D, row, keys, lambda extra: screen.draw(frame(extra)[3]))
            else:
                action = ACTIONS[cursor - len(rows)][0]
                if action == "cancel":
                    return None
                if D["problems"]:
                    status = "Fix the rows marked ✗ first: " + ", ".join(
                        r["label"] for r in rows if r["status"] == "bad")
                else:
                    return action


# ============================================================================
# Launch
# ============================================================================

def main():
    argparse.ArgumentParser(description="Spatial Segmentation Wizard, live form").parse_args()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("Not a terminal, so the step-by-step wizard runs instead.")
        return W.main()

    S = new_state()
    keys = TtyKeys()
    try:
        while True:
            sys.stdout.write("\033[?1049h\033[?25l")           # own screen, hide the cursor
            try:
                action = run_form(S, keys, sys.stdout)
            finally:
                sys.stdout.write("\033[?25h\033[?1049l")
                sys.stdout.flush()
            if action is None:
                print("\n  Cancelled.\n")
                return
            D = derive(S)
            cfg = build_cfg(S, D)
            W.print_config_review(cfg)
            W.print_run_plan(cfg, D["samples"])
            keys.restore()
            if action == "run" and input("  Submit these jobs to SLURM now? [y/N]: ").strip().lower() != "y":
                import tty
                tty.setcbreak(keys.fd)
                continue                                       # back to the form, answers kept
            break
    except KeyboardInterrupt:
        print("\n  Cancelled.\n")
        return
    finally:
        keys.restore()

    config_path = os.path.realpath(f"config/pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml")
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    print()
    W.generate_and_submit(cfg, config_path, do_submit=(action == "run"))
    if action == "gen":
        print(f"  {DIM}To submit later: python segmentation_wizard.py --config {config_path}{RESET}\n")


if __name__ == "__main__":
    main()
