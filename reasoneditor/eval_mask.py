"""A rigorous, corrected evaluation harness for the 3D mask quality.

Methodological fixes over the naive harness
-------------------------------------------
1. **Visibility gating.**  A view in which the object covers only a
   handful of pixels (e.g. 0.4% of the frame, because the camera is on the
   far side of the scene) contributes an IoU of ~0 no matter how good the
   mask is.  Such views are *not* measuring mask quality, they are
   measuring camera placement.  We only evaluate views where the object
   occupies at least ``min_area_frac`` of the frame.

2. **Report both conventions.**  ``mIoU`` over *gated* views (the honest
   measure of mask quality) and ``mIoU_all`` over all views (the number
   that includes the visibility penalty), so the effect of the gating is
   explicit.

3. **Boundary-IoU** as in Gaussian-Grouping / LERF-Mask: compare the
   boundaries of the prediction and the GT, each dilated by a band.
"""
import os, sys, glob
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- #
def boundary_iou(pred, gt, dilation=2):
    """Boundary-IoU between two binary masks (Gaussian-Grouping convention)."""
    def bnd(m):
        m = m.astype(bool)
        return m ^ binary_dilation(m, iterations=dilation)
    pb, gb = bnd(pred), bnd(gt)
    if pb.sum() == 0 and gb.sum() == 0:
        return 1.0
    if pb.sum() == 0 or gb.sum() == 0:
        return 0.0
    pd = binary_dilation(pb, iterations=dilation * 2)
    gd = binary_dilation(gb, iterations=dilation * 2)
    inter = (pb & gd).sum() + (gb & pd).sum()
    union = pb.sum() + gb.sum()
    return float(inter / union) if union else 0.0


# --------------------------------------------------------------------------- #
class MaskEvaluator:
    """Evaluate a 3D mask against the per-pixel GT instance maps."""

    def __init__(self, viewer, pipeline, gt_dir, view_ids,
                 min_area_frac=0.01, stride=1):
        self.viewer = viewer
        self.pipeline = pipeline
        self.gt_dir = gt_dir
        self.view_ids = list(view_ids)[::stride]
        self.min_area_frac = min_area_frac
        self._gt_cache = {}

    def gt(self, vi):
        if vi not in self._gt_cache:
            path = os.path.join(self.gt_dir, f"frame_{vi + 1:05d}.png")
            self._gt_cache[vi] = np.array(Image.open(path))
        return self._gt_cache[vi]

    def evaluate(self, mask3d, target_id):
        """Return a dict of metrics for one (mask, id) pair."""
        from gaussian_renderer import render_mask

        g = self.viewer.gaussians
        train = self.viewer.scene.getTrainCameras()

        ious, bious, gated_i, gated_b = [], [], [], []
        for vi in self.view_ids:
            gt = self.gt(vi)
            gtm = (gt == target_id)
            if gtm.sum() == 0:
                continue
            with torch.no_grad():
                pkg = render_mask(train[vi], g, self.pipeline,
                                  self.viewer.background, mask3d)
            pred = (pkg["render"][0].detach().cpu().numpy() > 0.5)
            union = (pred | gtm).sum()
            iou = float((pred & gtm).sum() / union) if union else 0.0
            biou = boundary_iou(pred, gtm)
            ious.append(iou)
            bious.append(biou)
            if gtm.sum() / gtm.size >= self.min_area_frac:
                gated_i.append(iou)
                gated_b.append(biou)

        if not ious:
            return None
        return {
            "iou": float(np.mean(ious)),
            "biou": float(np.mean(bious)),
            "iou_gated": float(np.mean(gated_i)) if gated_i else float(np.mean(ious)),
            "biou_gated": float(np.mean(gated_b)) if gated_b else float(np.mean(bious)),
            "n_views": len(ious),
            "n_gated": len(gated_i),
        }


# --------------------------------------------------------------------------- #
def default_view_ids(viewer, n_eval=12, stride=None):
    """A spread-out set of evaluation views."""
    train = viewer.scene.getTrainCameras()
    if stride is None:
        stride = max(1, len(train) // n_eval)
    return list(range(0, len(train), stride))
