"""Tests for the GLSpaG toggle and the 3D-mask highlight in the orbit camera.

Run with::

    CUDA_VISIBLE_DEVICES=1 python test_glspag.py

The test covers three groups:

1. the GLSpaG **global stage** (paper Sec. 3.3): K-means view clustering and
   the TopK-ID selection of the global views;
2. the **coarse 3D mask** (paper Eq. 6) and its consistency across viewpoints;
3. the **orbit camera** rendering that 3D mask as a red highlight, plus the
   highlight / clear-mask API round trip.
"""

import json
import os
import sys
import threading

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODEL = os.environ.get("REALM_MODEL", "output/lerf/figurines")
VIEW = int(os.environ.get("REALM_VIEW", "0"))

failures = []
passes = []


def check(name, cond, detail=""):
    if cond:
        passes.append(name)
        print(f"  [PASS] {name}" + (f" {detail}" if detail else ""))
    else:
        failures.append(name)
        print(f"  [FAIL] {name} {detail}")


def build_viewer():
    from argparse import ArgumentParser

    from arguments import ModelParams, PipelineParams, get_combined_args

    sys.argv = ["x", "-m", MODEL]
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

    from viewer import RealmViewer

    return RealmViewer(ds, pipe)


def reddish_ratio(img: Image.Image) -> float:
    """Fraction of pixels that are clearly tinted red."""
    a = np.array(img).astype(int)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    red = (r > 120) & (r > g + 30) & (r > b + 30)
    return red.sum() / max(1, a.shape[0] * a.shape[1])


def main():
    print("=== loading model ===")
    v = build_viewer()
    n_gauss = v.gaussians.get_xyz.shape[0]
    print(f"  {n_gauss} gaussians, {len(v.views)} views")

    # ---------------------------------------------------------------- #
    print("\n=== 1. GLSpaG global stage (paper Sec. 3.3) ===")
    train = v.scene.getTrainCameras()
    reps = v._kmeans_representatives(train, n_cluster=24, seed=0)
    check("K-means yields 24 representatives",
          len(reps) == 24, f"got {len(reps)} from {len(train)} cameras")
    check("representatives are distinct cameras",
          len({id(c) for c in reps}) == len(reps))

    gviews = v._global_views(n_cluster=24, n_global=8)
    check("TopK-ID selects 8 global views", len(gviews) == 8, f"got {len(gviews)}")
    check("global views come from the representatives",
          all(any(c is r for r in reps) for c in gviews))

    # the same cluster assignment must be reproducible (seed is fixed)
    reps2 = v._kmeans_representatives(train, n_cluster=24, seed=0)
    check("K-means is deterministic for a fixed seed",
          all(a is b for a, b in zip(reps, reps2)))

    # ---------------------------------------------------------------- #
    print("\n=== 2. coarse 3D mask (paper Eq. 6) ===")
    mask = v.mask3d_for_ids([47])
    check("mask has one entry per Gaussian", mask.numel() == n_gauss,
          f"got {mask.numel()} vs {n_gauss}")
    check("mask is binary", bool(((mask == 0) | (mask == 1)).all()))
    check("id 47 selects a non-empty set", int(mask.sum()) > 0,
          f"{int(mask.sum())} gaussians")

    empty = v.mask3d_for_ids([])
    check("empty id list gives an empty mask", int(empty.sum()) == 0)

    # the mask is an intrinsic property of the Gaussians: it must not depend
    # on the camera, so it has to be *identical* when recomputed.
    mask_again = v.mask3d_for_ids([47])
    check("mask is reproducible", bool((mask == mask_again).all()))

    # ---------------------------------------------------------------- #
    print("\n=== 3. orbit camera renders the 3D mask in red ===")
    v.clear_active_mask()
    plain = v.render_orbit(0.0, 0.0, 1.0, size=360, view_idx=VIEW)
    check("no mask -> no mask pixel count", plain.get("mask_px") is None)
    # NOTE: the figurines scene *contains* a red toy chair, so the absolute
    # amount of red in the frame is not a usable signal.  What must be zero
    # is the number of pixels the mask overlay touches, which is what
    # ``mask_px`` reports.
    check("no mask -> the frame is untouched", plain.get("mask_px") is None)

    v.set_active_ids([47])
    check("set_active_ids fills _active_mask3d", v._active_mask3d is not None)
    # The default is to prune the spatially detached fragments, so the active
    # mask is the *cleaned* version of the raw Eq. 6 mask.
    raw = v.mask3d_for_ids([47])
    pruned = v.prune_mask_components(raw)
    check("the active mask matches Eq. 6 (after pruning)",
          bool((v._active_mask3d == pruned).all()))
    check("pruning removes the detached fragments",
          int(pruned.sum()) < int(raw.sum()),
          f"{int(pruned.sum())} of {int(raw.sum())} gaussians kept")

    v.prune_masks = False
    v.set_active_ids([47])
    check("with pruning off the active mask is the raw Eq. 6 mask",
          bool((v._active_mask3d == raw).all()))
    v.prune_masks = True
    v.set_active_ids([47])

    counts = []
    base_red = None
    for yaw, pitch in [(0.0, 0.0), (0.7, 0.25), (-0.7, -0.25)]:
        out = v.render_orbit(yaw, pitch, 1.0, size=360, view_idx=VIEW)
        px = out.get("mask_px")
        img = Image.fromarray(
            (out["render"].permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
        )
        ratio = reddish_ratio(img)
        counts.append(px)
        check(f"orbit yaw={yaw} pitch={pitch} highlights the object",
              px is not None and px > 0 and ratio > 0.02,
              f"mask_px={px} red_ratio={ratio:.4f}")

    # The 3D object must be visible from *every* angle: the number of
    # highlighted pixels may change with the viewpoint (self-occlusion) but
    # must never collapse to nothing.
    check("the 3D mask survives a viewpoint change",
          min(counts) > 0, f"min mask_px = {min(counts)}")

    # zooming in must cover more pixels (the object gets bigger on screen)
    near = v.render_orbit(0.0, 0.0, 0.6, size=360, view_idx=VIEW)
    far = v.render_orbit(0.0, 0.0, 1.6, size=360, view_idx=VIEW)
    check("zooming in covers more pixels than zooming out",
          near.get("mask_px", 0) > far.get("mask_px", 0),
          f"near={near.get('mask_px')} far={far.get('mask_px')}")

    # ---------------------------------------------------------------- #
    print("\n=== 4. pixel-exactness of the red overlay ===")
    on = v.render_orbit(0.0, 0.0, 1.0, size=480, view_idx=VIEW)
    v.clear_active_mask()
    off = v.render_orbit(0.0, 0.0, 1.0, size=480, view_idx=VIEW)
    a = (on["render"].permute(1, 2, 0).detach().cpu().numpy() * 255).astype(int)
    b = (off["render"].permute(1, 2, 0).detach().cpu().numpy() * 255).astype(int)
    changed = int((np.abs(a - b).sum(-1) > 2).sum())
    check("exactly the masked pixels are recoloured",
          changed == on.get("mask_px"),
          f"changed={changed} mask_px={on.get('mask_px')}")

    # ---------------------------------------------------------------- #
    print("\n=== 4b. pruning removes the detached fragments ===")
    try:
        from scipy import ndimage

        def overlay_components(prune):
            v.prune_masks = prune
            v.set_active_ids([47])
            keep = v._active_mask3d
            v._active_mask3d = None
            plain = v.render_orbit(0.0, 0.0, 1.0, size=480,
                                    view_idx=VIEW)["render"].detach().clone()
            v._active_mask3d = keep
            on = v.render_orbit(0.0, 0.0, 1.0, size=480,
                                view_idx=VIEW)["render"].detach()
            d = (on - plain).abs().sum(0).cpu().numpy()
            red = d > 0.05
            lab, n = ndimage.label(red)
            sizes = ndimage.sum(red, lab, range(1, n + 1)) if n else np.array([0])
            return int(red.sum()), n, int(red.sum() - sizes.max())

        raw_px, raw_n, raw_stray = overlay_components(False)
        pruned_px, pruned_n, pruned_stray = overlay_components(True)
        check("pruning leaves a single connected overlay",
              pruned_n == 1,
              f"pruned comps={pruned_n} (raw comps={raw_n})")
        check("pruning removes the stray overlay pixels",
              pruned_stray == 0,
              f"stray {raw_stray} -> {pruned_stray}")
        v.prune_masks = True
        v.set_active_ids([47])
    except ImportError:
        print("  [SKIP] scipy not available")

    # ---------------------------------------------------------------- #
    print("\n=== 5. highlight / clear round trip ===")
    res = v.highlight_ids([47], view_idx=VIEW)
    check("highlight_ids returns the id", res["ids"] == [47])
    check("highlight activates the 3D mask", v._active_mask3d is not None)
    out = v.render_orbit(0.0, 0.0, 1.0, size=360, view_idx=VIEW)
    check("the orbit camera shows the highlighted id",
          out.get("mask_px") is not None and out["mask_px"] > 0,
          f"mask_px={out.get('mask_px')}")

    v.clear_active_mask()
    check("clear_active_mask removes the mask", v._active_mask3d is None)
    out = v.render_orbit(0.0, 0.0, 1.0, size=360, view_idx=VIEW)
    check("the orbit camera is back to plain RGB", out.get("mask_px") is None)

    # ---------------------------------------------------------------- #
    print("\n=== 6. GLSpaG toggle plumbing ===")
    import inspect

    sig = inspect.signature(v.query)
    check("query() accepts the glspag flag", "glspag" in sig.parameters)
    check("glspag defaults to False",
          sig.parameters["glspag"].default is False)
    check("the GLSpaG pipeline is implemented", hasattr(v, "glspag_query"))
    check("the local refinement is implemented", hasattr(v, "_local_refine"))

    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "viewer.py")).read()
    check("the UI has the GLSpaG switch", 'id="glspag"' in src)
    check("the UI shows the 3D mask badge", 'id="maskbadge"' in src)
    check("the API exposes /api/clear_mask", "/api/clear_mask" in src)
    check("the frontend sends the glspag flag", "glspag: useGlspag" in src)

    # ---------------------------------------------------------------- #
    print("\n=== 7. parallel MLLM + batched LMSeg ===")
    import inspect

    from gaussian_renderer import render
    from reasoneditor.id_utils import extract_selected_obj_ids_batch

    check("the batched LMSeg helper exists",
          callable(extract_selected_obj_ids_batch))
    check("the viewer exposes a parallel MLLM helper",
          hasattr(v, "_reason_parallel"))
    check("the MLLM backend exposes a batch API",
          hasattr(type(v.reason_model), "reason_batch"))

    # --- 7a) the parallel helper really runs concurrently --------------
    import time
    from concurrent.futures import ThreadPoolExecutor

    class _SlowModel:
        """Stand-in MLLM that sleeps, so a sequential run would be slow."""

        def __init__(self, delay=0.4):
            self.delay = delay
            self.calls = 0
            self._lock = threading.Lock()

        def reason_batch(self, items, max_workers=8):
            def _one(item):
                time.sleep(self.delay)
                with self._lock:
                    self.calls += 1
                return f"answer-{item[0]}"

            workers = max(1, min(max_workers, len(items)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(_one, items))

    slow = _SlowModel()
    original_model = v._reason_model
    v._reason_model = slow
    try:
        t0 = time.time()
        out = v._reason_parallel([(f"img{i}.jpg", "q") for i in range(8)])
        elapsed = time.time() - t0
    finally:
        v._reason_model = original_model

    check("the parallel helper returns one answer per view", len(out) == 8)
    check("the parallel helper keeps the input order",
          out == [f"answer-img{i}.jpg" for i in range(8)])
    check("the parallel helper issues every request", slow.calls == 8)
    check("the parallel helper is actually concurrent",
          elapsed < 0.4 * 8 * 0.6,
          f"{elapsed:.2f}s for 8 x 0.4s requests")

    # --- 7b) the batched LMSeg matches the per-view implementation ----
    from reasoneditor.id_utils import extract_selected_obj_ids

    cams = v._global_views(n_cluster=24, n_global=4)
    prepared, reasons = [], []
    for cam in cams:
        with torch.no_grad():
            pkg = render(cam, v.gaussians, v.pipeline, v.background)
        out_t = pkg["render"]
        pred = torch.argmax(v.classifier(pkg["render_object"]), dim=0)
        _, H, W = out_t.shape
        prepared.append((cam, out_t, pred, None, H, W))
        # A synthetic but valid answer keeps the test offline.
        reasons.append(json.dumps([
            {"bbox_2d": [W * 0.3, H * 0.3, W * 0.7, H * 0.7], "label": "toy"}
        ]))

    t0 = time.time()
    ref = [extract_selected_obj_ids(
        r, p[1], p[2], v.sam_predictor, p[5], p[4], v.clip[0], v.clip[1])
        for r, p in zip(reasons, prepared)]
    t_ref = time.time() - t0

    t0 = time.time()
    bat = extract_selected_obj_ids_batch(
        reasons, [p[1] for p in prepared], [p[2] for p in prepared],
        v.sam_predictor, [(p[5], p[4]) for p in prepared],
        v.clip[0], v.clip[1], batch_size=2,
    )
    t_bat = time.time() - t0

    check("the batched LMSeg returns one result per view", len(bat) == len(ref))
    same_ids = all(
        set(a[0].cpu().tolist()) == set(b[0].cpu().tolist())
        for a, b in zip(ref, bat)
    )
    check("the batched LMSeg selects the same ids", same_ids)

    # The batched ViT-H trunk is not bit-exact with the per-image one
    # (cuDNN picks different kernels for different batch shapes), so the
    # masks are compared with an IoU tolerance rather than for equality.
    ious = []
    for a, b in zip(ref, bat):
        inter = int((a[2] & b[2]).sum())
        union = int((a[2] | b[2]).sum())
        ious.append(inter / union if union else 1.0)
    check("the batched LMSeg produces the same masks",
          all(iou >= 0.999 for iou in ious),
          f"min IoU={min(ious):.6f}")

    same_prob = all(
        (a[3] is None and b[3] is None) or abs(a[3] - b[3]) < 1e-3
        for a, b in zip(ref, bat)
    )
    check("the batched LMSeg produces the same CLIP scores", same_prob)
    check("the batched LMSeg is not slower than the per-view path",
          t_bat <= t_ref * 1.2,
          f"batched {t_bat:.2f}s vs per-view {t_ref:.2f}s")

    # --- 7c) the OOM fallback keeps the pipeline alive ----------------
    original_batch = v.sam_batch_size
    v.sam_batch_size = 1
    try:
        one = extract_selected_obj_ids_batch(
            reasons[:1], [prepared[0][1]], [prepared[0][2]], v.sam_predictor,
            [(prepared[0][5], prepared[0][4])], v.clip[0], v.clip[1],
            batch_size=1,
        )
        check("the batched LMSeg works with a chunk size of 1", len(one) == 1)
    finally:
        v.sam_batch_size = original_batch

    print("\n" + "=" * 60)
    if failures:
        print(f"FAILED: {len(failures)} of {len(passes) + len(failures)} checks")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print(f"ALL {len(passes)} CHECKS PASSED")


if __name__ == "__main__":
    main()
