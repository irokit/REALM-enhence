"""Attribute the gap between the agent result and the feature-field ceiling.

For a given prompt this script compares three ways of turning the selected
instance id into a 2D mask:

1. **argmax**  -- the pixel-wise argmax of the classifier over the rendered
   feature map.  This is the best the feature field can do, and it is what
   ``eval_lerf_mask.py`` reports as the open-vocabulary ceiling.
2. **vote**    -- the 3D mask of Eq. (6): gaussians whose class probability
   exceeds 0.5, rasterised into the view.
3. **vote|hull** -- the same, plus the convex-hull expansion that
   ``reason_seg.py`` adds on top (not part of the paper).

Reporting all three separates two very different sources of error:

* a gap between (1) and (2) is the cost of moving from a 2D argmax to the
  3D-consistent mask -- this is what the paper's local refinement repairs;
* a gap between (2) and (3) is the cost of the extra hull step.

Usage:
    python tools/attribute_gap.py -m output/lerf/figurines --prompt "red apple"
"""

import argparse
import os

import numpy as np
import torch
from argparse import ArgumentParser
from PIL import Image

from scene import Scene
from gaussian_renderer import GaussianModel, render, render_mask
from arguments import ModelParams, PipelineParams, get_combined_args
from reasoneditor.id_utils import points_inside_convex_hull


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--target-id", type=int, default=0,
                        help="instance id; if 0 the oracle id is searched")
    args = get_combined_args(parser)

    dataset = model.extract(args)
    pipe = pipeline.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)

    classifier = torch.nn.Conv2d(gaussians.num_objects, dataset.num_classes, kernel_size=1)
    classifier.cuda()
    ckpt = os.path.join(
        dataset.model_path, "point_cloud", f"iteration_{scene.loaded_iter}", "classifier.pth"
    )
    classifier.load_state_dict(torch.load(ckpt))

    bg = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg, dtype=torch.float32, device="cuda")

    gt_root = os.path.join(dataset.source_path, "test_mask")
    views = scene.getTestCameras()

    with torch.no_grad():
        # ---- per-view predictions and ground truth --------------------- #
        per_view = []
        for vi, view in enumerate(views):
            gt_path = os.path.join(gt_root, str(vi), f"{args.prompt}.png")
            if not os.path.exists(gt_path):
                continue
            gt = np.array(Image.open(gt_path).convert("L")) > 128
            out = render(view, gaussians, pipe, background)
            pred = torch.argmax(classifier(out["render_object"]), dim=0).cpu().numpy()
            per_view.append((vi, view, gt, pred))

        if not per_view:
            print(f"No GT masks found for '{args.prompt}'")
            return

        # ---- pick the id ----------------------------------------------- #
        target_id = args.target_id
        if not target_id:
            best = None
            for cand in np.unique(np.concatenate([p[3].ravel() for p in per_view])):
                scores = []
                for _, _, gt, pred in per_view:
                    scores.append(iou(gt, pred == cand))
                mean = float(np.mean(scores))
                if best is None or mean > best[1]:
                    best = (int(cand), mean)
            target_id = best[0]
            print(f"oracle id for '{args.prompt}': {target_id} (argmax mIoU {best[1]*100:.2f}%)")
        else:
            print(f"using id {target_id}")

        # ---- the three mask variants ----------------------------------- #
        logits3d = classifier(gaussians._objects_dc.permute(2, 0, 1))
        prob3d = torch.softmax(logits3d, dim=0)
        vote = (prob3d[target_id, :, :] > 0.5).reshape(-1)
        hull = points_inside_convex_hull(gaussians._xyz.detach(), vote, outlier_factor=1.0)
        vote_hull = torch.logical_or(vote, hull)

        print(f"\n  gaussians in vote       : {int(vote.sum())} ({vote.float().mean()*100:.2f}%)")
        print(f"  gaussians added by hull : {int((vote_hull & ~vote).sum())} "
              f"({(vote_hull & ~vote).float().mean()*100:.2f}%)")

        rows = {"argmax": [], "vote": [], "vote|hull": []}
        for vi, view, gt, pred in per_view:
            rows["argmax"].append(iou(gt, pred == target_id))

            for key, m in (("vote", vote), ("vote|hull", vote_hull)):
                pkg = render_mask(view, gaussians, pipe, background,
                                  m.reshape(-1).float())
                pm = (pkg["render"][0] >= 0.5).cpu().numpy()
                rows[key].append(iou(gt, pm))

    print(f"\n  {'variant':12s} {'mIoU':>8s}   per-view")
    for key in ("argmax", "vote", "vote|hull"):
        vals = rows[key]
        per = "  ".join(f"{v*100:5.1f}" for v in vals)
        print(f"  {key:12s} {np.mean(vals)*100:7.2f}%   {per}")

    a = np.mean(rows["argmax"]) * 100
    b = np.mean(rows["vote"]) * 100
    c = np.mean(rows["vote|hull"]) * 100
    print(f"\n  cost of 2D->3D consistency (argmax -> vote) : {a-b:+6.2f} pts")
    print(f"  cost of the convex-hull expansion (vote -> vote|hull): {b-c:+6.2f} pts")
    print(f"  total (argmax -> vote|hull)                  : {a-c:+6.2f} pts")


if __name__ == "__main__":
    main()
