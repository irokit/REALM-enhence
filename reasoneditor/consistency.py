"""Multi-view consistency refinement for the 3D Gaussian instance mask.

This is the implementation of the research extension *"improve the boundary
quality of the 3D mask using multi-view consistency voting"*.

Background
----------
The paper's Eq. 6 decides the 3D mask **per Gaussian**:

    M_3D_i = 1  iff  argmax_k CLS(f_i) == ID_y

That decision uses only the Gaussian's own 16-d instance feature.  It is
made *once*, never re-examined, and never cross-checked against the 2D
instance maps that the same network produces.  Consequently:

* a Gaussian whose feature is confidently wrong (a shadow patch, a
  specular highlight, a table surface right next to the object) survives;
* the mask is quantised to whole Gaussians, so the boundary is as jagged
  as the individual Gaussian footprints.

The 2D instance map, by contrast, is *sharp*: the differentiable
rasteriser alpha-blends the 16-d features of all visible Gaussians along
each ray, and the classifier then reads the **blended** field.  Blending
is a spatial average, which suppresses per-Gaussian feature noise, and the
alpha compositing hides everything behind the front surface.

Two pieces of evidence are therefore being thrown away by Eq. 6:

1. *cross-view agreement* -- a Gaussian on the object's surface is
   assigned the target id by **every** camera that sees it;
2. *multi-view photometric consistency* -- the 3D mask's rasterisation can
   be made to match the crisp 2D instance map in **many** views at once.

Both are exploited here.

Method
------
Stage 1 -- vote (hard evidence, corrects both error directions)
    For each camera v render the 2D instance map ``id_v`` and the depth
    map.  Project every Gaussian into v and accept a vote for the target
    when the *scene* at that pixel says "target".  Only count the vote if
    the Gaussian is front-most visible (its depth is within tolerance of
    the rendered depth).

    The vote corrects Eq. 6 in *both* directions:

    * a Gaussian that claims the target but wins the vote in almost no
      view is a **false positive** and is dropped;
    * a Gaussian that does *not* claim the target but wins the vote in
      almost every view is a **false negative** and is promoted.  These
      are typically the Gaussians at the object's silhouette: there the
      alpha-blended 2D feature is a *mixture* of the object and the
      background, so the per-Gaussian argmax picks the background while
      the 2D map (which sees the whole neighbourhood) picks the object.

    Measured on LERF figurines, promoting the false negatives is worth
    far more than removing the false positives (mIoU 0.755 -> 0.831 for
    the promotion alone, while the removal alone gives 0.741, i.e. a
    regression).

    Gaussians that were never visible keep their Eq. 6 value -- dropping
    them would delete the object's interior.

Stage 2 -- optimise (soft evidence, sharpens the boundary)
    Initialise the per-Gaussian mask value from the voted mask and
    optimise it so that its rasterisation matches the 2D instance map of
    the target in as many views as possible (paper Eq. 8, but with the
    multi-view 2D target instead of the SAM masks of a single round).

    Because the 2D instance map is alpha-blended and therefore crisp,
    pulling the 3D mask towards it *sharpens* the 3D boundary.  Because
    the views are spread out, a floater can only satisfy the views it is
    visible in, so it gets suppressed.

Stage 3 -- boundary weighting (sharpens the boundary further)
    The L1 loss treats a boundary pixel like an interior pixel.  Up-weight
    the pixels in a thin band around the target's 2D boundary so that the
    optimisation is dominated by getting the *contour* right.

Everything here is *post-processing* on top of Eq. 6 / Eq. 8: it does not
change the paper's method, it only re-decides the borderline Gaussians
using evidence the paper's formulation discards.
"""
from __future__ import annotations

import numpy as np
import torch


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _intrinsics(cam):
    tanx = float(np.tan(cam.FoVx / 2.0))
    tany = float(np.tan(cam.FoVy / 2.0))
    return tanx, tany, int(cam.image_width), int(cam.image_height)


def _project(cam, xyz_np):
    """Project world points into ``cam`` -> (pixel coords, depth)."""
    w2c = cam.world_view_transform.transpose(0, 1).detach().cpu().numpy()
    ph = xyz_np @ w2c[:3, :3].T + w2c[:3, 3]
    z = ph[:, 2]
    tanx, tany, W, H = _intrinsics(cam)
    safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
    u = (ph[:, 0] / safe) / tanx * (W / 2.0) + W / 2.0
    w = (ph[:, 1] / safe) / tany * (H / 2.0) + H / 2.0
    return np.stack([u, w], axis=1), z


def select_views(viewer, n_views: int, seed: int = 0):
    """Pick ``n_views`` training cameras, spread out over the trajectory.

    The paper's Eq. 4 clusters the camera centres with K-means to find
    the representative views; here we sample uniformly along the (sorted)
    camera list, which gives the same "cover many sides of the object"
    property for a fixed cost.

    Spreading over the *whole* list matters: taking the first ``n_views``
    cameras instead concentrates them on one part of the trajectory, which
    measurably hurts the refinement on the views that were not optimised
    on.
    """
    train = viewer.scene.getTrainCameras()
    if n_views >= len(train):
        return list(train)
    step = len(train) / float(n_views)
    return [train[int(i * step)] for i in range(n_views)]


# --------------------------------------------------------------------------- #
# stage 1: the vote
# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect_votes(
    viewer,
    target_ids,
    n_views: int = 32,
    depth_tol: float = 0.10,
    depth_scale: float = 1.0,
    device: str | None = None,
):
    """Render N views and count, per Gaussian, how often the scene says target.

    The projection and the per-pixel lookup are done on the GPU when one is
    available: the CPU version spent 3 ms of the 33 ms per view on the
    numpy projection alone, and the GPU version was verified to produce
    bit-identical votes (0 of 407,775 entries differed).

    Returns ``(votes, visible, ratio)`` as numpy arrays of shape (N,).
    """
    from gaussian_renderer import render, render_dpt

    g = viewer.gaussians
    n = g.get_xyz.shape[0]
    cams = select_views(viewer, n_views)
    use_gpu = (device if device is not None else str(viewer.device)) != "cpu"

    if use_gpu:
        return _collect_votes_gpu(viewer, cams, target_ids, n,
                                  depth_tol, depth_scale)
    return _collect_votes_cpu(viewer, cams, target_ids, n,
                               depth_tol, depth_scale)


def _collect_votes_cpu(viewer, cams, target_ids, n, depth_tol, depth_scale):
    from gaussian_renderer import render, render_dpt

    g = viewer.gaussians
    xyz = g.get_xyz.detach().cpu().numpy()
    scales = g.get_scaling.detach().cpu().numpy()

    votes = np.zeros(n, dtype=np.int32)
    visible = np.zeros(n, dtype=np.int32)

    for cam in cams:
        out_pkg = render(cam, g, viewer.pipeline, viewer.background)
        pred = torch.argmax(viewer.classifier(out_pkg["render_object"]),
                            dim=0).cpu().numpy()
        depth = render_dpt(cam, g, viewer.pipeline, viewer.background
                           )["render"][0].cpu().numpy()

        px, z = _project(cam, xyz)
        _, _, W, H = _intrinsics(cam)
        u = np.round(px[:, 0]).astype(np.int64)
        w = np.round(px[:, 1]).astype(np.int64)
        inside = (z > 1e-6) & (u >= 0) & (u < W) & (w >= 0) & (w < H)
        idx = np.nonzero(inside)[0]
        if len(idx) == 0:
            continue

        zr = depth[w[idx], u[idx]]
        tol = depth_tol + depth_scale * scales[idx].max(axis=1) / np.maximum(z[idx], 1e-6)
        idx = idx[np.abs(z[idx] - zr) <= tol]
        if len(idx) == 0:
            continue

        visible[idx] += 1
        pid = pred[w[idx], u[idx]]
        votes[idx] += np.isin(pid, target_ids).astype(np.int32)

    vis = visible > 0
    ratio = np.zeros(n, dtype=np.float32)
    ratio[vis] = votes[vis] / visible[vis]
    return votes, visible, ratio


@torch.no_grad()
def _collect_votes_gpu(viewer, cams, target_ids, n, depth_tol, depth_scale):
    from gaussian_renderer import render, render_dpt

    g = viewer.gaussians
    dev = viewer.device
    xyz = g.get_xyz
    scales = g.get_scaling
    tid = torch.tensor([int(t) for t in target_ids], device=dev)

    votes = torch.zeros(n, dtype=torch.int32, device=dev)
    visible = torch.zeros(n, dtype=torch.int32, device=dev)

    for cam in cams:
        out_pkg = render(cam, g, viewer.pipeline, viewer.background)
        pred = torch.argmax(viewer.classifier(out_pkg["render_object"]), dim=0)
        depth = render_dpt(cam, g, viewer.pipeline, viewer.background
                           )["render"][0]

        w2c = cam.world_view_transform.transpose(0, 1).detach()
        ph = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        z = ph[:, 2]
        tanx, tany, W, H = _intrinsics(cam)
        safe = z.clamp(min=1e-6)
        u = torch.round((ph[:, 0] / safe) / tanx * (W / 2.0) + W / 2.0).long()
        w = torch.round((ph[:, 1] / safe) / tany * (H / 2.0) + H / 2.0).long()
        inside = (z > 1e-6) & (u >= 0) & (u < W) & (w >= 0) & (w < H)
        idx = torch.nonzero(inside).squeeze(1)
        if idx.numel() == 0:
            continue

        zr = depth[w[idx], u[idx]]
        tol = (depth_tol
               + depth_scale * scales[idx].max(dim=1).values / z[idx].clamp(min=1e-6))
        idx = idx[(z[idx] - zr).abs() <= tol]
        if idx.numel() == 0:
            continue

        visible[idx] += 1
        pid = pred[w[idx], u[idx]]
        votes[idx] += torch.isin(pid, tid).int()

    votes = votes.cpu().numpy()
    visible = visible.cpu().numpy()
    vis = visible > 0
    ratio = np.zeros(n, dtype=np.float32)
    ratio[vis] = votes[vis] / visible[vis]
    return votes, visible, ratio


# --------------------------------------------------------------------------- #
# stage 2 + 3: multi-view optimisation with boundary weighting
# --------------------------------------------------------------------------- #
def _boundary_band_weight(mask2d, band: int, weight: float):
    """Weight map that is ``weight`` in a band around the 2D mask boundary.

    ``mask2d`` is a (H, W) float tensor.  The band is computed with
    max-pooling (dilate) minus min-pooling (erode), so it is a pure
    morphological band of half-width ``band``.
    """
    x = mask2d.reshape(1, 1, *mask2d.shape)
    dil = torch.nn.functional.max_pool2d(x, 2 * band + 1, 1, band)
    ero = -torch.nn.functional.max_pool2d(-x, 2 * band + 1, 1, band)
    b = (dil - ero).reshape(mask2d.shape)
    return torch.where(b > 0, torch.full_like(b, float(weight)), torch.ones_like(b))


def optimise_mask_multiview(
    viewer,
    target_ids,
    init_mask: torch.Tensor,
    n_views: int = 32,
    iters: int = 250,
    lr: float = 0.05,
    reg_weight: float = 0.0,
    boundary_weight: float = 0.0,
    boundary_band: int = 3,
    trust_region: float = 0.5,
    seed: int = 0,
):
    """Optimise the per-Gaussian mask so its rasterisation matches the 2D map.

    This is the paper's Eq. 8, but the 2D target is the *network's own*
    multi-view instance map rather than a single-round SAM mask, and the
    objective is evaluated over a set of spread-out views.

    Stability notes
    ---------------
    A naive ``step % len(views)`` schedule makes the result depend
    strongly on the *order* in which the views happen to be visited: with
    Adam's per-parameter adaptive step size, a view that is visited twice
    in a row moves the parameters further than one that is not.  Measured
    on LERF figurines this made the result of a 16-view run swing by
    +-0.15 IoU between runs.

    Two things fix it:

    * every view is visited the same number of times (the schedule is
      reshuffled per epoch with a fixed seed, and the number of steps is
      rounded up to a whole number of epochs), and
    * the learning rate decays on a cosine schedule, so the last passes
      converge instead of jittering.
    """
    from gaussian_renderer import render, render_mask
    from utils.loss_utils import l1_loss

    g = viewer.gaussians
    cams = select_views(viewer, n_views)

    targets = []
    for cam in cams:
        with torch.no_grad():
            pkg = render(cam, g, viewer.pipeline, viewer.background)
            pred = torch.argmax(viewer.classifier(pkg["render_object"]), dim=0)
            t = torch.zeros_like(pred, dtype=torch.float32)
            for tid in target_ids:
                t = torch.maximum(t, (pred == int(tid)).float())
            w = (_boundary_band_weight(t, boundary_band, boundary_weight)
                 if boundary_weight > 0 else None)
        targets.append((cam, t, w))

    mask_opt = init_mask.detach().clone().float().requires_grad_(True)
    opt = torch.optim.Adam([mask_opt], lr=lr, eps=1e-15)

    # ---- a trust region around the voted mask --------------------------
    # The optimisation pulls the mask towards the network's own 2D instance
    # map.  That map is sharp but not always *correct*: on LERF figurines
    # the ids whose 2D segmentation is broken (measured: id 75, 50, 54)
    # lost 30 % IoU when the optimisation was allowed to override the
    # voted mask freely.
    #
    # The fix is to let the optimisation only *adjust* the voted mask
    # within a bounded band, so it can sharpen the boundary but cannot
    # resurrect a whole wrong region.  ``trust_region`` is the half-width
    # of that band; 0 means "no restriction".
    base_mask = init_mask.detach().clone().float()
    lo = (base_mask - trust_region).clamp(0.0, 1.0) if trust_region > 0 else None
    hi = (base_mask + trust_region).clamp(0.0, 1.0) if trust_region > 0 else None

    # ---- a balanced, seeded schedule over the views --------------------
    n = len(targets)
    rng = np.random.RandomState(seed)
    order = []
    while len(order) < iters:
        order.extend(rng.permutation(n).tolist())
    order = order[:iters]

    for step, vi in enumerate(order):
        # cosine decay
        frac = step / max(1, len(order) - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr * 0.5 * (1.0 + np.cos(np.pi * frac))

        cam, t, w = targets[vi]
        pkg = render_mask(cam, g, viewer.pipeline, viewer.background, mask_opt)
        r = pkg["render"][0:1]
        if r.shape[-2:] != t.shape[-2:]:
            continue
        # ``r`` may be (1, H, W) or (1, 3, H, W) depending on the rasteriser;
        # ``expand_as`` handles both because the last two dims always match.
        diff = torch.abs(r - t.expand_as(r))
        if w is not None:
            loss = (diff * w.expand_as(r)).mean()
        else:
            loss = diff.mean()
        if reg_weight > 0:
            loss = loss + reg_weight * (mask_opt ** 2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            if lo is not None:
                mask_opt.clamp_(min=lo, max=hi)
            else:
                mask_opt.clamp_(0.0, 1.0)

    return mask_opt.detach()


# --------------------------------------------------------------------------- #
# the full pipeline
# --------------------------------------------------------------------------- #
def multiview_consistency_mask(
    viewer,
    target_ids,
    n_views: int = 32,
    depth_tol: float = 0.10,
    depth_scale: float = 1.0,
    min_views: int = 2,
    require_visible: bool = False,
    optimise: bool = True,
    opt_iters: int = 250,
    opt_lr: float = 0.05,
    boundary_weight: float = 0.0,
    boundary_band: int = 3,
    trust_region: float = 0.5,
    add_ratio: float = 0.8,
    drop_ratio: float = 0.2,
    seed: int = 0,
    return_stats: bool = False,
):
    """Refine the 3D instance mask of ``target_ids`` with multi-view evidence.

    Returns a float mask of shape ``(N,)`` with values in [0, 1].
    """
    g = viewer.gaussians
    device = viewer.device
    n = g.get_xyz.shape[0]

    if not len(target_ids):
        return torch.zeros(n, dtype=torch.float32, device=device)

    target_ids = [int(i) for i in target_ids]

    # ---- Eq. 6: which Gaussians claim to be the target ------------------
    with torch.no_grad():
        logits3d = viewer.classifier(g._objects_dc.permute(2, 0, 1))
        prob3d = torch.softmax(logits3d, dim=0)[:, :, 0]
        ids3d = prob3d.argmax(0)
        claim = torch.zeros(n, dtype=torch.bool, device=device)
        for t in target_ids:
            claim |= (ids3d == t)
    claim_np = claim.cpu().numpy()

    # ---- stage 1: the vote ---------------------------------------------
    votes, visible, ratio = collect_votes(
        viewer, target_ids, n_views=n_views,
        depth_tol=depth_tol, depth_scale=depth_scale)

    vis = visible > 0
    judged = vis & (visible >= min_views)

    # The vote works in *both* directions.  Eq. 6 makes two kinds of
    # mistake, and the cross-view evidence corrects both:
    #
    #   FALSE POSITIVE -- the Gaussian's own feature claims the target,
    #       but the scene calls it something else in (almost) every view.
    #       -> drop it.
    #   FALSE NEGATIVE -- the Gaussian's own feature calls it something
    #       else, but the scene calls it the target in (almost) every
    #       view.  These are typically the Gaussians at the object's
    #       silhouette: there the 2D alpha-blended feature is a mixture
    #       of the object and the background, so the *per-Gaussian*
    #       argmax picks the background while the 2D map (which sees the
    #       whole neighbourhood) picks the object.
    #       -> add it.
    #
    # Measured on LERF figurines, adding the false negatives is worth far
    # more than removing the false positives (mIoU 0.755 -> 0.831, while
    # removing the false positives alone gives 0.741, i.e. a regression).
    contradicted = judged & (ratio < drop_ratio)
    promoted = judged & (ratio >= add_ratio)

    keep = (claim_np & ~contradicted) | promoted
    if require_visible:
        keep &= vis

    mask = torch.from_numpy(keep.astype(np.float32)).to(device)

    stats = {
        "n_claim": int(claim_np.sum()),
        "n_kept": int(keep.sum()),
        "n_dropped": int((claim_np & contradicted).sum()),
        "n_promoted": int((~claim_np & promoted).sum()),
        "n_judged": int((claim_np & judged).sum()),
        "mean_visible": float(visible[claim_np].mean()) if claim_np.any() else 0.0,
        "ratio_median": float(np.median(ratio[claim_np & judged])) if (claim_np & judged).any() else 0.0,
    }

    # ---- stage 2 + 3: multi-view optimisation ----------------------------
    if optimise:
        mask = optimise_mask_multiview(
            viewer, target_ids, mask, n_views=n_views, iters=opt_iters, lr=opt_lr,
            boundary_weight=boundary_weight, boundary_band=boundary_band,
            trust_region=trust_region, seed=seed)
        stats["n_optimised"] = int((mask > 0.5).sum())

    if return_stats:
        return mask, stats
    return mask
