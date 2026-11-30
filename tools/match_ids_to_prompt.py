"""Which predicted instance id matches a given ground-truth prompt mask?

For every novel test view this prints, for each candidate id, the IoU between
the rendered id mask and the GT prompt mask.  The best-scoring id is the
"oracle" answer that the MLLM agent is supposed to recover.

Usage:
    python tools/match_ids_to_prompt.py -m output/lerf/figurines \
        --prompt "green apple"
"""

import argparse
import os

import numpy as np
import torch
from argparse import ArgumentParser

from scene import Scene
from gaussian_renderer import GaussianModel, render
from arguments import ModelParams, PipelineParams, get_combined_args


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--prompt", default="green apple")
    parser.add_argument("--top", type=int, default=6)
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

    # Aggregate the IoU of each id over all test views.
    per_id_iou = {}
    per_id_biou = {}
    id_views = {}

    with torch.no_grad():
        for vi, view in enumerate(scene.getTestCameras()):
            gt_path = os.path.join(gt_root, str(vi), f"{args.prompt}.png")
            if not os.path.exists(gt_path):
                continue
            from PIL import Image

            gt = np.array(Image.open(gt_path).convert("L")) > 128
            out = render(view, gaussians, pipe, background)
            pred = torch.argmax(classifier(out["render_object"]), dim=0).cpu().numpy()
            if pred.shape != gt.shape:
                continue

            ids = np.unique(pred)
            for oid in ids:
                pm = pred == oid
                union = np.logical_or(gt, pm).sum()
                iou = float(np.logical_and(gt, pm).sum() / union) if union else 0.0
                per_id_iou.setdefault(int(oid), []).append(iou)
                id_views.setdefault(int(oid), []).append(vi)

    print(f"\n=== ids matching GT prompt '{args.prompt}' (mean IoU over views) ===")
    ranked = sorted(per_id_iou.items(), key=lambda kv: -np.mean(kv[1]))
    for oid, ious in ranked[: args.top]:
        print(f"  id {oid:4d}: mIoU {np.mean(ious)*100:6.2f}%   views {id_views[oid]}")

    if ranked:
        best = ranked[0][0]
        print(f"\nOracle id for this prompt: {best}")


if __name__ == "__main__":
    main()
