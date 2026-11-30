"""Tests for the 3D editing pipeline (paper Fig. 7).

Run with::

    /data/conda_envs/gaussian_grouping/bin/python test_edit_ops.py
"""

import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

from reasoneditor.edit_ops import (
    EDIT_OPS,
    EditInstruction,
    apply_edit,
    mask_for_id,
    parse_edit_answer,
)

FAILURES = []


def check(name, cond, detail=""):
    status = "OK  " if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


# --------------------------------------------------------------------------- #
print("=" * 70)
print("GROUP 1: parsing the MLLM answer")
print("=" * 70)

# A well-formed answer with an explicit operation.
ans = json.dumps([{
    "bbox_2d": [111, 222, 333, 444],
    "label": "green toy chair",
    "operation": "replace",
    "new_label": "red apple",
    "new_object_description": "a shiny golden apple",
    "explanation": "the chair on the right",
}])
ins = parse_edit_answer(ans)
check("parses bbox", ins.bbox == [111, 222, 333, 444], str(ins.bbox))
check("parses label", ins.label == "green toy chair", ins.label)
check("parses new_label", ins.new_label == "red apple", ins.new_label)
check("parses new_description",
      ins.new_description == "a shiny golden apple", ins.new_description)
check("parses explicit operation", ins.op == "replace", ins.op)

# Fenced JSON (what the MLLM usually emits).
fenced = "```json\n" + ans + "\n```"
ins2 = parse_edit_answer(fenced)
check("handles ```json fence", ins2.op == "replace" and ins2.label == "green toy chair")

# Truncated answer.
trunc = '[{"bbox_2d": [1,2,3,4], "label": "duck", "operation": "remove"'
ins3 = parse_edit_answer(trunc)
check("handles truncated JSON", ins3.op == "remove", ins3.op)

# No operation field -> infer from the instruction text.
ins4 = parse_edit_answer(
    '[{"bbox_2d": [0,0,1,1], "label": "x"}]',
    fallback_op=None)
check("infers remove from wording", ins4.op == "remove", ins4.op)

# Chinese instruction, no operation field.
ins5 = parse_edit_answer(
    '[{"bbox_2d": [0,0,1,1], "label": "x"}]',
    fallback_op=None)
ins5.raw = "请把桌子上的蓝色玩具移除"
check("infers remove from Chinese", ins5.op == "remove", ins5.op)

# Operation inference table.
from reasoneditor.edit_ops import _infer_op
cases = [
    ("remove the toy chair closer to the apple", "remove"),
    ("delete the duck", "remove"),
    ("replace the blue elephant with a cute toy bear", "replace"),
    ("convert the yellow toy with long legs into a red apple", "replace"),
    ("turn the green apple snow covered", "style"),
    ("change the material of the green toy chair to bronze", "style"),
    ("把桌子收拾一下，去掉蓝色的玩具", "remove"),
    ("把橡皮鸭换成苹果", "replace"),
    ("把椅子的材质改成青铜色", "style"),
]
ok = all(_infer_op(t) == e for t, e in cases)
check("operation inference table", ok,
      "; ".join(f"{t[:28]!r}->{_infer_op(t)}" for t, e in cases
                if _infer_op(t) != e))

check("EDIT_OPS complete", set(EDIT_OPS) == {"remove", "replace", "style"})


# --------------------------------------------------------------------------- #
print()
print("=" * 70)
print("GROUP 2: applying the edits to a real Gaussian model")
print("=" * 70)

from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams, get_combined_args

sys.argv = ["test_edit_ops", "-m", "output/lerf/figurines"]
parser = ArgumentParser()
ModelParams(parser, sentinel=True)
PipelineParams(parser)
args = get_combined_args(parser)
ds = ModelParams(ArgumentParser(), sentinel=True).extract(args)
pipe = PipelineParams(ArgumentParser()).extract(args)

opt = OptimizationParams(ArgumentParser()).extract(args)
_defaults = OptimizationParams(ArgumentParser())
for _k, _v in vars(_defaults).items():
    if not _k.startswith("_") and not hasattr(opt, _k):
        setattr(opt, _k, _v)

from viewer import RealmViewer
from gaussian_renderer import render

v = RealmViewer(ds, pipe)


def fresh_model():
    """Reload the Gaussian model so each test starts from the same state."""
    import scene as scene_mod
    from scene.gaussian_model import GaussianModel
    g = GaussianModel(ds.sh_degree)
    sc = scene_mod.Scene(ds, g, load_iteration=30000, shuffle=False)
    return g, sc


g0, sc = fresh_model()
N0 = g0.get_xyz.shape[0]
print(f"  loaded model: {N0} Gaussians")


def rgb_of(model, sel_mask):
    """The mean rendered RGB colour of the selected Gaussians."""
    from utils.sh_utils import SH2RGB
    with torch.no_grad():
        dc = model._features_dc.data[sel_mask][:, 0, :]
        rgb = SH2RGB(dc)
    return tuple(round(float(x), 3) for x in rgb.mean(dim=0).tolist())


def _is_close(a, b, tol=0.1):
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


# --- mask_for_id -------------------------------------------------------
with torch.no_grad():
    logits3d = v.classifier(g0._objects_dc.permute(2, 0, 1))
    prob3d = torch.softmax(logits3d, dim=0)
    all_ids = prob3d.argmax(0).reshape(-1)
counts = torch.bincount(all_ids)
top_id = int(counts.argmax().item())
mask = mask_for_id(g0, v.classifier, top_id)
check("mask_for_id returns a bool mask", mask.dtype == torch.bool)
check("mask_for_id has one entry per Gaussian", mask.numel() == N0,
      f"{mask.numel()} vs {N0}")
check("mask_for_id selects a non-empty set", int(mask.sum()) > 0,
      f"{int(mask.sum())} Gaussians for id {top_id}")

# --- remove (with fill) ------------------------------------------------
g, sc = fresh_model()
n_target = int(mask.sum())
rep = apply_edit(g, opt, "remove", mask, fill=True)
check("remove: deleted the target", rep["removed"] == n_target, str(rep))
check("remove: filled the hole with the same count",
      rep["added"] == n_target, str(rep))
check("remove: total is unchanged", rep["n_after"] == N0,
      f"{rep['n_after']} vs {N0}")
check("remove: every attribute is consistent",
      all(getattr(g, a).shape[0] == N0 for a in
          ("_xyz", "_features_dc", "_scaling", "_rotation", "_opacity",
           "_objects_dc")))
with torch.no_grad():
    out = render(sc.getTestCameras()[0], g, pipe, v.background)
check("remove: the scene still renders",
      tuple(out["render"].shape) == (3, 728, 986), str(tuple(out["render"].shape)))

# --- remove (without fill) ---------------------------------------------
g, sc = fresh_model()
rep = apply_edit(g, opt, "remove", mask, fill=False)
check("remove(no fill): only deletes", rep["n_after"] == N0 - n_target, str(rep))
check("remove(no fill): adds nothing", rep["added"] == 0)

# --- replace ------------------------------------------------------------
g, sc = fresh_model()
before_rgb = None
with torch.no_grad():
    before_rgb = render(sc.getTestCameras()[0], g, pipe,
                         v.background)["render"].clone()
rep = apply_edit(g, opt, "replace", mask, new_label="red apple", fill=True)
check("replace: removes and refills", rep["n_after"] == N0, str(rep))
with torch.no_grad():
    after_rgb = render(sc.getTestCameras()[0], g, pipe,
                       v.background)["render"]
check("replace: the render actually changed",
      not torch.allclose(before_rgb, after_rgb),
      f"mean abs delta {float((before_rgb - after_rgb).abs().mean()):.5f}")
# The replacement occupies the same instance slot, so it is recoloured.
new_idx = slice(N0 - n_target, N0)
check("replace: the new object got the requested colour",
      _is_close(rgb_of(g, new_idx), (0.80, 0.10, 0.10), tol=0.12),
      f"got {rgb_of(g, new_idx)}")
with torch.no_grad():
    orig_inst = g0._objects_dc.data[mask].mean(dim=0)
    new_inst = g._objects_dc.data[new_idx].mean(dim=0)
check("replace: the new object stays in the original instance slot",
      torch.allclose(orig_inst, new_inst, atol=1e-4),
      f"max delta {float((orig_inst - new_inst).abs().max()):.6f}")

# --- style --------------------------------------------------------------
g, sc = fresh_model()
before_inst = g._objects_dc.data.clone()
before_rgb = render(sc.getTestCameras()[0], g, pipe,
                     v.background)["render"].clone()
rep = apply_edit(g, opt, "style", mask, new_label="golden", fill=False)
check("style: keeps the geometry", rep["n_after"] == N0, str(rep))
check("style: keeps the instance feature (identity preserved)",
      torch.allclose(before_inst, g._objects_dc.data, atol=1e-3),
      "instance features should stay essentially unchanged")
with torch.no_grad():
    after_rgb = render(sc.getTestCameras()[0], g, pipe,
                       v.background)["render"]
check("style: the render changed",
      not torch.allclose(before_rgb, after_rgb),
      f"mean abs delta {float((before_rgb - after_rgb).abs().mean()):.5f}")
check("style: the target really got the golden colour",
      _is_close(rgb_of(g, mask), (0.85, 0.68, 0.25), tol=0.12),
      f"got {rgb_of(g, mask)}")

# --- unknown op ---------------------------------------------------------
try:
    apply_edit(g, opt, "nonsense", mask)
    check("unknown op raises", False)
except ValueError:
    check("unknown op raises ValueError", True)


# --------------------------------------------------------------------------- #
print()
print("=" * 70)
if FAILURES:
    print(f"FAILED {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("ALL CHECKS PASSED")
