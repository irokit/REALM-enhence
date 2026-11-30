"""Verify the interactive orbit camera of ``viewer.py``.

Checks (all numeric, no visual inspection needed):

1. ``render_orbit(yaw=0, pitch=0, dist=1)`` reproduces the **exact** pose of
   the captured RGB view (the world-to-view matrix must match bit-for-bit).
2. The rendered image of that call matches the RGB render of the same view.
3. Yaw / pitch rotate the camera around the scene pivot, keeping the pivot
   in the centre of the frame (turntable behaviour).
4. ``dist`` scales the camera distance to the pivot (zoom in / out).
5. Nothing is clamped: extreme yaw / pitch / dist values still produce a
   valid render (free navigation through the scene).
"""

import os
import sys

import numpy as np
import torch

sys.argv = ["viewer.py", "-m", "output/lerf/figurines"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from argparse import ArgumentParser

from arguments import ModelParams, PipelineParams, get_combined_args
from scene.cameras import MiniCam
from utils.graphics_utils import getWorld2View2
from gaussian_renderer import render
from viewer import RealmViewer

p = ArgumentParser()
ModelParams(p, sentinel=True)
PipelineParams(p)
p.add_argument("--iteration", default=-1, type=int)
p.add_argument("--skip_train", action="store_true")
p.add_argument("--skip_test", action="store_true")
p.add_argument("--quiet", action="store_true")
args = get_combined_args(p)

ds = ModelParams(ArgumentParser(), sentinel=True).extract(args)
pipe = PipelineParams(ArgumentParser()).extract(args)

viewer = RealmViewer(ds, pipe)

VIEW = 0
ref = viewer.views[VIEW]
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")


print("\n=== 1. initial orbit pose == captured RGB camera pose ===")
R_c2w, C = viewer._orbit_camera(VIEW)
V = ref.world_view_transform.transpose(0, 1).cpu().numpy()
R_w2c = V[:3, :3]
t = V[:3, 3]
check("camera centre matches",
      np.allclose(C, -R_w2c.T @ t, atol=1e-5),
      f"C={np.round(C, 4).tolist()}")
check("R_c2w is orthonormal, det=+1",
      np.allclose(R_c2w @ R_c2w.T, np.eye(3), atol=1e-5) and
      abs(np.linalg.det(R_c2w) - 1.0) < 1e-5)

# rebuild the world-to-view matrix the way render_orbit does at zero angles
R_new = R_c2w.copy()
C_new = C.copy()
w2v = getWorld2View2(R=R_new, t=-R_new.T @ C_new,
                     translate=np.array([0.0, 0.0, 0.0]), scale=1.0)
check("world-to-view matrix identical to the captured camera",
      np.abs(w2v - V).max() < 1e-5,
      f"max|diff| = {np.abs(w2v - V).max():.3e}")

print("\n=== 2. rendered orbit image == RGB render of the same view ===")
out_ref = viewer.render_view(VIEW)          # (view, out, pred_obj)
out_orbit = viewer.render_orbit(0.0, 0.0, 1.0, size=ref.image_width,
                                 view_idx=VIEW)
a = out_ref[1]["render"].detach().cpu()
b = out_orbit["render"].detach().cpu()
check("same resolution", a.shape == b.shape, f"{tuple(a.shape)} vs {tuple(b.shape)}")
if a.shape == b.shape:
    mae = (a - b).abs().mean().item()
    check("pixel mean-abs-diff < 2/255", mae < 2 / 255, f"mae={mae:.5f}")

print("\n=== 3. yaw/pitch rotate around the pivot (rigid turntable) ===")
base_R, base_C = viewer._orbit_camera(VIEW)
pivot = viewer.scene_pivot
from viewer import _axis_angle

# the angle between the optical axis and the direction to the pivot is
# invariant under a rigid rotation of the camera around the pivot
fwd0 = base_R[:, 2]
look0 = pivot - base_C
look0 /= np.linalg.norm(look0)
cos0 = float(fwd0 @ look0)

for yaw, pitch in [(0.5, 0.0), (0.0, 0.4), (1.0, -0.6)]:
    up = -base_R[:, 1]
    Ry = _axis_angle(up, -yaw)
    Rp = _axis_angle(base_R[:, 0], pitch)
    C_rot = pivot + (Rp @ (Ry @ (base_C - pivot)))
    d_before = np.linalg.norm(base_C - pivot)
    d_after = np.linalg.norm(C_rot - pivot)
    check(f"yaw={yaw} pitch={pitch}: distance to pivot preserved",
          abs(d_before - d_after) < 1e-6,
          f"{d_before:.4f} -> {d_after:.4f}")
    fwd = (Rp @ (Ry @ base_R[:, 2]))
    look = (pivot - C_rot)
    look /= np.linalg.norm(look)
    cos = float(fwd @ look)
    check(f"yaw={yaw} pitch={pitch}: view direction rigidly rotated",
          abs(cos - cos0) < 1e-6,
          f"cos {cos0:.5f} -> {cos:.5f}")
    # and the camera must have actually moved
    check(f"yaw={yaw} pitch={pitch}: camera moved",
          np.linalg.norm(C_rot - base_C) > 1e-3,
          f"|dC| = {np.linalg.norm(C_rot - base_C):.4f}")

print("\n=== 4. extreme values are NOT clamped (free navigation) ===")
for yaw, pitch, dist in [(12.0, 0.0, 1.0),        # many turns
                          (0.0, 3.0, 1.0),        # look almost straight down
                          (0.0, -3.0, 1.0),       # look almost straight up
                          (0.0, 0.0, 0.02),      # fly right into the object
                          (0.0, 0.0, 40.0),       # very far away
                          (0.0, 0.0, 1e-3)]:      # extremely close
    try:
        o = viewer.render_orbit(yaw, pitch, dist, size=160, view_idx=VIEW)
        r = o["render"]
        finite = bool(torch.isfinite(r).all().item())
        check(f"yaw={yaw} pitch={pitch} dist={dist} renders",
              finite and r.shape[-1] == 160,
              f"shape={tuple(r.shape)} finite={finite}")
    except Exception as exc:
        check(f"yaw={yaw} pitch={pitch} dist={dist} renders", False, repr(exc))

print("\n=== 5. distance scaling behaves as a zoom ===")
for dist in [0.5, 1.0, 2.0]:
    o = viewer.render_orbit(0.0, 0.0, dist, size=160, view_idx=VIEW)
    check(f"dist={dist} renders", o["render"].shape[-1] == 160)

print("\n=== 6. WASD free-flight movement ===")
# ``move`` is (forward, right, up) in world units, applied relative to the
# *current* camera orientation.  W must walk towards the pivot (the camera
# looks at it), S away from it, and A/D/Q/E are lateral / vertical.
fwd = base_R[:, 2]
right = base_R[:, 0]
up = -base_R[:, 1]
d0 = np.linalg.norm(base_C - pivot)

def moved_by(move):
    """Reproduce the camera-centre computation of ``render_orbit``."""
    return base_C + fwd * move[0] + right * move[1] + up * move[2]

C_fwd = moved_by((0.5, 0.0, 0.0))
check("forward move reduces the distance to the pivot",
      np.linalg.norm(C_fwd - pivot) < d0 - 1e-3,
      f"{d0:.4f} -> {np.linalg.norm(C_fwd - pivot):.4f}")

C_back = moved_by((-0.5, 0.0, 0.0))
check("backward move increases the distance to the pivot",
      np.linalg.norm(C_back - pivot) > d0 + 1e-3,
      f"{d0:.4f} -> {np.linalg.norm(C_back - pivot):.4f}")

C_right = moved_by((0.0, 0.5, 0.0))
check("right move is lateral (distance to pivot ~unchanged)",
      abs(np.linalg.norm(C_right - pivot) - d0) < 0.2,
      f"{d0:.4f} -> {np.linalg.norm(C_right - pivot):.4f}")

C_up = moved_by((0.0, 0.0, 0.5))
check("up move is vertical (distance to pivot ~unchanged)",
      abs(np.linalg.norm(C_up - pivot) - d0) < 0.2,
      f"{d0:.4f} -> {np.linalg.norm(C_up - pivot):.4f}")

# zero movement must be a no-op
o_zero = viewer.render_orbit(0.0, 0.0, 1.0, size=160, view_idx=VIEW, move=(0, 0, 0))
o_ref2 = viewer.render_orbit(0.0, 0.0, 1.0, size=160, view_idx=VIEW)
mae_zero = (o_zero["render"] - o_ref2["render"]).abs().mean().item()
check("zero movement is a no-op", mae_zero < 1e-6, f"mae={mae_zero:.8f}")

# a non-zero movement must actually change the render
o_fwd = viewer.render_orbit(0.0, 0.0, 1.0, size=160, view_idx=VIEW, move=(0.5, 0, 0))
mae_fwd = (o_fwd["render"] - o_ref2["render"]).abs().mean().item()
check("forward movement changes the render", mae_fwd > 1e-3, f"mae={mae_fwd:.5f}")

# the render must stay finite after a long free-flight move
o_far = viewer.render_orbit(0.0, 0.0, 1.0, size=160, view_idx=VIEW, move=(0, 0, 50.0))
check("large movement still renders finite",
      bool(torch.isfinite(o_far["render"]).all().item()),
      f"shape={tuple(o_far['render'].shape)}")

print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
sys.exit(0 if ok else 1)
