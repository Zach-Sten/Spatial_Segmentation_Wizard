"""Tests for segmentation_wizard_live.py. Run from the repo root: python test_scripts/tests/test_live_wizard.py"""
import builtins, io, os, re, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.getcwd())
import segmentation_wizard as W
import segmentation_wizard_live as L

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
tmp = Path(tempfile.mkdtemp()).resolve()
slide = tmp / "slide"
for s in ("output-A", "output-B"):
    (slide / s).mkdir(parents=True)
    (slide / s / "experiment.xenium").touch()
sif, ref, out = tmp / "c.sif", tmp / "ref.h5ad", tmp / "out"
sif.touch(); ref.touch(); out.mkdir()


def run_original(answers):
    it = iter(answers)
    real_in, real_out = builtins.input, sys.stdout
    builtins.input, sys.stdout = (lambda *_: next(it)), io.StringIO()
    try:
        return W.wizard()
    finally:
        builtins.input, sys.stdout = real_in, real_out


def filled(**kw):
    S = L.new_state()
    S.update({"path": str(slide), "container": str(sif), "output": str(out), **kw})
    return S


def drive(S, keys):
    """Run the form on scripted keys. Returns (result, text of the last frame, text of every frame)."""
    buf, it = io.StringIO(), iter(keys)
    result = L.run_form(S, lambda: next(it), buf, height=80)
    frames = [ANSI.sub("", f) for f in buf.getvalue().split("\033[H\033[J")]
    return result, frames[-1], frames


# 1. same answers -> same config as the step-by-step wizard
orig = run_original(["1", str(slide), "n", str(sif), str(out), "3", "1 2 5 7", "500G",
                     str(ref), "paperLabels", "y", "a@b.c"])
S = filled(nuclei="mesmer", methods=["proseg", "baysor", "segger", "bidcell"], baysor_mem="500G",
           ref=str(ref), ref_col="paperLabels", email="a@b.c")
assert L.build_cfg(S) == orig, [k for k in orig if orig[k] != L.build_cfg(S).get(k)]
print("PASS config matches the step-by-step wizard")

# 2. no reference: classifier off, QC asked about
orig = run_original(["1", str(slide), "n", str(sif), "", "1", "1 2", "400G", "", "y", ""])
live = L.build_cfg(filled(output="", methods=["proseg", "baysor"], baysor_mem="400G"))
assert live == orig, [k for k in orig if orig[k] != live.get(k)]
print("PASS config matches without a reference")

# 3. cancel (Up from the top wraps to the last row)
res, _, _ = drive(L.new_state(), ["UP", "ENTER"])
assert res is None
print("PASS cancel")

# 4. Generate is refused while required rows are empty, and says which
res, _, frames = drive(L.new_state(), ["UP", "UP", "UP", "ENTER", "DOWN", "DOWN", "ENTER"])
assert res is None and any("Fix the rows marked ✗ first: Data path, Container" in f for f in frames)
print("PASS refuses to generate with required rows empty")

# 5. typing a path finds the samples and the row updates
S = L.new_state(); S["container"] = str(sif)
res, last, _ = drive(S, ["DOWN", "ENTER"] + list(str(slide)) + ["ENTER", "UP", "UP", "ENTER"])
assert S["path"] == str(slide) and "2 sample(s)" in last, last
print("PASS typed path discovers 2 samples")

# 6. ticking BIDCell makes the reference required straight away
S = filled()
res, last, _ = drive(S, ["DOWN"] * 6 + ["ENTER"] + ["DOWN"] * 6 + [" ", "ENTER"] + ["UP"] * 7 + ["ENTER"])
assert "bidcell" in S["methods"] and "required: BIDCell trains with it" in last, last
print("PASS BIDCell makes the reference required")

# 7. Esc leaves a row as it was; left and backspace edit inside the text
S = filled()
drive(S, ["DOWN", "ENTER", "x", "x", "ESC", "UP", "UP", "ENTER"])
assert S["path"] == str(slide)
S = filled(email="ab")
drive(S, ["DOWN"] * 10 + ["ENTER", "LEFT", "x", "BACKSPACE", "BACKSPACE", "z", "ENTER", "DOWN", "DOWN", "DOWN", "ENTER"])
assert S["email"] == "zb", S["email"]
print("PASS Esc and in-line editing")

# 8. no membrane stain anywhere: whole-cell Mesmer is dropped but stays in the answers
S = filled(methods=["proseg", "mesmer"])
L._discovery_cache[(L.MODES[0], str(slide), "")] = {
    "samples": L.discover(S)["samples"], "error": "", "no_membrane": [s.sample_id for s in L.discover(S)["samples"]],
    "protein": []}
D = L.derive(S)
assert D["eff"] == ["proseg"] and any("No membrane" in t for _, t in D["notes"]) and "mesmer" in S["methods"]
print("PASS Mesmer dropped without a membrane stain, kept in the answers")

# 9. a complete form returns the chosen action
assert drive(filled(), ["DOWN"] * 11 + ["ENTER"])[0] == "run"
assert drive(filled(), ["DOWN"] * 12 + ["ENTER"])[0] == "gen"
print("PASS complete form returns run / gen")

# 10. the logo shows on a tall screen and gives way to the compact title on a short one
def first_frame(height):
    buf, keys = io.StringIO(), iter(["UP", "ENTER"])
    L.run_form(filled(), lambda: next(keys), buf, height=height)
    return ANSI.sub("", buf.getvalue().split("\033[H\033[J")[1])


assert "✧" in first_frame(80) and "✧" not in first_frame(33) and "██" in first_frame(33)
assert "██" not in first_frame(26)
assert "Spatial Segmentation Wizard" in first_frame(26) and "Generate and run" in first_frame(26)
print("PASS logo on a tall screen, compact title on a short one")
