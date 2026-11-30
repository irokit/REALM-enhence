"""Diagnose the 3D feature field of a trained REALM model.

Reports, for the novel test views:

* the id histogram of the predicted instance map,
* how many 3D Gaussians each candidate id owns (probability > 0.5),
* the resulting mask area when that id is rendered into the view.

This is the tool used to check whether an id selected by the MLLM agent is a
compact object or a background-like blob.

Usage:
    python tools/inspect_feature_field.py -m output/lerf/figurines
"""

import argparse
import os

import numpy as np
import torch

from scene import Scene
from gaussian_renderer import GaussianModel, render
from arguments import ModelParams, PipelineParams, get_combined_args


def main():
    parser = argparse.ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--ids", nargs="*", type=int, default=None)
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

    n_points = gaussians._xyz.shape[0]
    print(f"\nmodel      : {dataset.model_path}")
    print(f"iteration  : {scene.loaded_iter}")
    print(f"gaussians  : {n_points}")
    print(f"num classes: {dataset.num_classes}\n")

    with torch.no_grad():
        logits3d = classifier(gaussians._objects_dc.permute(2, 0, 1))
        prob3d = torch.softmax(logits3d, dim=0)

        test_views = scene.getTestCameras()
        for vi, view in enumerate(test_views):
            out = render(view, gaussians, pipe, background)
            pred = torch.argmax(classifier(out["render_object"]), dim=0).cpu().numpy()
            ids, counts = np.unique(pred, return_counts=True)
            total = pred.size
            order = np.argsort(-counts)[:8]
            print(f"--- test view {vi} ---")
            for i in order:
                oid = int(ids[i])
                frac = counts[i] / total * 100
                owner = int((prob3d[oid] > 0.5).sum().item())
                print(
                    f"  id {oid:4d}: {frac:6.2f}% of view | "
                    f"owns {owner:7d} gaussians ({owner / n_points * 100:5.2f}% of scene)"
                )

        if args.ids:
            print("\n=== requested ids ===")
            for oid in args.ids:
                owner = int((prob3d[oid] > 0.5).sum().item())
                print(f"  id {oid:4d}: owns {owner} gaussians ({owner / n_points * 100:.2f}%)")


if __name__ == "__main__":
    main()
