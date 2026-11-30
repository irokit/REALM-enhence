"""Compare the 3D mask variants used by ``reason_seg.py`` on one id.

``reason_seg.py`` builds the final 3D mask as

    mask3d = (prob_3d[id] > 0.5)                       # classifier vote
    mask3d = mask3d | points_inside_convex_hull(...)  # hull expansion

The second step is not part of the paper (Eq. 6 only uses the classifier
vote).  This script reports how much area each step adds, so the effect of
the hull expansion can be judged instead of guessed.

Usage:
    python tools/compare_mask_variants.py -m output/lerf/figurines --id 32
"""

import argparse
import os

import numpy as np
import torch
from argparse import ArgumentParser

from scene import Scene
from gaussian_renderer import GaussianModel, render, render_mask
from arguments import ModelParams, PipelineParams, get_combined_args
from reasoneditor.id_utils import points_inside_convex_hull


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--id", type=int, required=True)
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

    n = gaussians._xyz.shape[0]
    with torch.no_grad():
        # Exactly the expression used by ``reason_seg.py``.
        logits3d = classifier(gaussians._objects_dc.permute(2, 0, 1))
        prob_obj3d = torch.softmax(logits3d, dim=0)
        mask = prob_obj3d[args.id, :, :] > 0.5
        vote = mask.any(dim=0).squeeze()
        hull = points_inside_convex_hull(gaussians._xyz.detach(), vote, outlier_factor=1.0)
        both = torch.logical_or(vote, hull)

        print(f"\nid {args.id}")
        print(f"  gaussians                 : {n}")
        print(f"  classifier vote  (p>0.5)  : {int(vote.sum())}  ({vote.float().mean()*100:.2f}%)")
        print(f"  convex hull (new points)  : {int((hull & ~vote).sum())}  "
              f"({(hull & ~vote).float().mean()*100:.2f}%)")
        print(f"  vote | hull               : {int(both.sum())}  ({both.float().mean()*100:.2f}%)")

        for name, m in (("vote", vote), ("vote|hull", both)):
            m3 = m.reshape(-1).float()
            for vi, view in enumerate(scene.getTestCameras()):
                pkg = render_mask(view, gaussians, pipe, background, m3)
                area = float((pkg["render"][0] >= 0.5).float().mean() * 100)
                print(f"  {name:10s} view{vi}: {area:6.2f}% of pixels")


if __name__ == "__main__":
    main()
