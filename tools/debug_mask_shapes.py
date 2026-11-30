"""Print the tensor shapes involved in the 3D mask construction.

``reason_seg.py`` builds the 3D mask with

    logits3d   = classifier(gaussians._objects_dc.permute(2, 0, 1))
    prob_obj3d = torch.softmax(logits3d, dim=0)
    mask       = prob_obj3d[best_id, :, :] > 0.5
    mask3d     = mask.any(dim=0).squeeze()

This script prints the shape after every step so that an axis mistake is
visible instead of silently collapsing the mask.

Usage:
    python tools/debug_mask_shapes.py -m output/lerf/figurines --id 32
"""

import argparse
import os

import torch
from argparse import ArgumentParser

from scene import Scene
from gaussian_renderer import GaussianModel
from arguments import ModelParams, PipelineParams, get_combined_args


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

    n = gaussians._xyz.shape[0]
    with torch.no_grad():
        print(f"\n_objects_dc            : {tuple(gaussians._objects_dc.shape)}")
        print(f"permute(2,0,1)         : {tuple(gaussians._objects_dc.permute(2, 0, 1).shape)}")

        logits3d = classifier(gaussians._objects_dc.permute(2, 0, 1))
        print(f"logits3d               : {tuple(logits3d.shape)}")

        prob_obj3d = torch.softmax(logits3d, dim=0)
        print(f"prob_obj3d             : {tuple(prob_obj3d.shape)}")

        sel = prob_obj3d[args.id, :, :]
        print(f"prob_obj3d[id]         : {tuple(sel.shape)}")

        mask = sel > 0.5
        print(f"mask (bool)            : {tuple(mask.shape)}")

        upstream = mask.any(dim=0).squeeze()
        print(f"mask.any(0).squeeze()  : {tuple(upstream.shape)}   <-- upstream result")
        print(f"   -> True gaussians   : {int(upstream.sum()) if upstream.ndim else int(upstream)} "
              f"(expected {n})")

        correct = mask.reshape(-1)
        print(f"mask.reshape(-1)       : {tuple(correct.shape)}   <-- correct")
        print(f"   -> True gaussians   : {int(correct.sum())}")

        # What the convex-hull helper then receives.
        from reasoneditor.id_utils import points_inside_convex_hull

        hull_upstream = points_inside_convex_hull(gaussians._xyz.detach(), upstream, outlier_factor=1.0)
        print(f"\nhull(upstream mask)    : {int(hull_upstream.sum())} points")
        hull_correct = points_inside_convex_hull(gaussians._xyz.detach(), correct, outlier_factor=1.0)
        print(f"hull(correct mask)     : {int(hull_correct.sum())} points")

        merged_upstream = torch.logical_or(upstream, hull_upstream)
        merged_correct = torch.logical_or(correct, hull_correct)
        print(f"\nfinal upstream mask    : {int(merged_upstream.sum())} / {n} "
              f"({merged_upstream.float().mean() * 100:.2f}%)")
        print(f"final correct mask     : {int(merged_correct.sum())} / {n} "
              f"({merged_correct.float().mean() * 100:.2f}%)")


if __name__ == "__main__":
    main()
