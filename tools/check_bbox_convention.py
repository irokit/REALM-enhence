"""Check how the MLLM's bbox relates to the rendered view.

Two questions:

1. Is the ``bbox_2d`` the MLLM returns in **absolute pixels** of the image it
   saw, or in a **normalized** scale (0-1 or 0-1000)?
2. ``reason_seg.py`` unpacks the render shape as
   ``_, input_width, input_height = out.shape`` with ``out`` being
   ``(C, H, W)``.  That means ``input_width`` actually receives the *height*
   and ``input_height`` the *width* -- a swap.

This script renders the global views, computes the pixel bounding box of the
instance that the agent picked, and compares it against the bbox the MLLM
reported.  A match in one interpretation and not the other identifies the
convention.

Usage:
    python tools/check_bbox_convention.py -m output/lerf/figurines \
        --prompt "a green apple"
"""

import argparse
import os

import numpy as np
import torch
from argparse import ArgumentParser
from PIL import Image

from scene import Scene
from gaussian_renderer import GaussianModel, render
from arguments import ModelParams, PipelineParams, get_combined_args
from utils.camera_utils import sample_reason_cameras_cluster_then_topk
from reasoneditor.id_utils import _parse_reason_json


def bbox_of(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--prompt", default="a green apple")
    parser.add_argument("--n", type=int, default=4)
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

    views = scene.getTrainCameras()
    reason_cameras = sample_reason_cameras_cluster_then_topk(
        views, gaussians, pipe, background, classifier
    )
    print(f"global views: {len(reason_cameras)}")

    from utils.reason_utils import ReasonModelAPI

    reason_model = ReasonModelAPI()
    reason_model.sys_prompt = (
        'Identify and outline the most appropriate region containing the target object. '
        'Your output must strictly follow the JSON format: '
        '[{"bbox_2d": [x1, y1, x2, y2], "label": "...", "explanation":"..."}]'
    )

    print(f"\nrender shape convention: out.shape = (C, H, W) = (3, {reason_cameras[0].image_height}, {reason_cameras[0].image_width})")
    print("reason_seg.py unpacks it as  _, input_width, input_height = out.shape")
    print(f"  -> input_width  = {reason_cameras[0].image_height}   (actually the HEIGHT)")
    print(f"  -> input_height = {reason_cameras[0].image_width}   (actually the WIDTH)\n")

    for idx, view in enumerate(reason_cameras[: args.n]):
        with torch.no_grad():
            out = render(view, gaussians, pipe, background)
            pred = torch.argmax(classifier(out["render_object"]), dim=0).cpu().numpy()

        H, W = pred.shape
        path = "tmp_add/_conv_check.jpg"
        Image.fromarray(
            (out["render"].permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
        ).save(path)

        answer = reason_model.reason(path, args.prompt)
        entries = _parse_reason_json(answer)
        if not entries:
            print(f"[view {idx}] could not parse the answer")
            continue
        bbox = entries[0].get("bbox_2d")
        print(f"[view {idx}]  MLLM bbox = {bbox}   (image {W}x{H})")

        # Which ids sit under the three candidate interpretations?
        for name, (x1, y1, x2, y2) in {
            "absolute px": (bbox[0], bbox[1], bbox[2], bbox[3]),
            "norm 0-1   ": (bbox[0] * W, bbox[1] * H, bbox[2] * W, bbox[3] * H),
            "norm 0-1000": (bbox[0] / 1000 * W, bbox[1] / 1000 * H,
                            bbox[2] / 1000 * W, bbox[3] / 1000 * H),
        }.items():
            xi1, yi1 = int(np.clip(x1, 0, W - 1)), int(np.clip(y1, 0, H - 1))
            xi2, yi2 = int(np.clip(x2, 0, W - 1)), int(np.clip(y2, 0, H - 1))
            region = pred[yi1: yi2 + 1, xi1: xi2 + 1]
            if region.size == 0:
                print(f"    {name}: empty region")
                continue
            ids, counts = np.unique(region, return_counts=True)
            order = np.argsort(-counts)[:3]
            top = ", ".join(f"id{int(ids[o])}({counts[o]/region.size*100:.0f}%)" for o in order)
            print(f"    {name}: region {xi2-xi1+1}x{yi2-yi1+1} -> {top}")
        print()


if __name__ == "__main__":
    main()
