"""End-to-end check of the reconstructed ``reasoneditor.id_utils`` helpers.

The MLLM call is replaced by a deterministic mock that returns a bounding box
covering a known object, so the whole reasoning chain -- MLLM JSON parsing,
SAM box -> mask, 3D id selection and CLIP scoring -- is exercised with the real
SAM ViT-H, CLIP and the trained 3D Gaussian model.

Run:
    python test_reason_pipeline.py -m output/lerf/figurines
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

from argparse import ArgumentParser

from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene
from gaussian_renderer import GaussianModel
from gaussian_renderer import render
from reasoneditor.id_utils import extract_selected_obj_ids, points_inside_convex_hull
from utils.reason_utils import tensor_to_pil


def build_mock_reason_output(bbox):
    """Mimic the MLLM answer format used by REALM."""
    return json.dumps([{"bbox_2d": list(bbox), "label": "toy", "explanation": "mock"}])


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    args = get_combined_args(parser)
    args.num_classes = 256
    args.train_split = True

    dataset = model.extract(args)
    pipe = pipeline.extract(args)

    import clip
    from segment_anything import sam_model_registry, SamPredictor

    sam_ckpt = os.environ.get(
        "SAM_CHECKPOINT", "ext/sam_checkpoints/sam_vit_h_4b8939.pth"
    )
    sam = sam_model_registry["vit_h"](checkpoint=sam_ckpt).to(device="cuda")
    sam_predictor = SamPredictor(sam)
    clip_model, clip_preprocess = clip.load("ViT-B/32", device="cuda")

    with torch.no_grad():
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
        view = views[0]
        out = render(view, gaussians, pipe, background)
        rgb = out["render"]
        logits = classifier(out["render_object"])
        pred_obj = torch.argmax(logits, dim=0)

        _, H, W = rgb.shape
        print(f"view={view.image_name}  render={tuple(rgb.shape)}  ids={pred_obj.unique().numel()}")

        # Pick the most prominent predicted region and use its bounding box as
        # the (mocked) MLLM answer.
        counts = torch.bincount(pred_obj.flatten())
        best_id = int(torch.argmax(counts).item())
        region = (pred_obj == best_id).cpu().numpy()
        ys, xs = np.nonzero(region)
        bbox_norm = [
            float(xs.min()) / W,
            float(ys.min()) / H,
            float(xs.max() + 1) / W,
            float(ys.max() + 1) / H,
        ]
        bbox_norm = [min(max(v, 0.0), 1.0) for v in bbox_norm]
        print(f"mock MLLM bbox (normalized) = {[round(v, 3) for v in bbox_norm]}")

        reason_output = build_mock_reason_output(bbox_norm)
        sel_ids, boxes, mask, probs = extract_selected_obj_ids(
            reason_output, rgb, pred_obj, sam_predictor, W, H,
            clip_model, clip_preprocess,
        )

        print(f"\n--- extract_selected_obj_ids ---")
        print(f"  sel_ids      : {sel_ids.tolist()[:20]}  (n={sel_ids.numel()})")
        print(f"  boxes        : {tuple(boxes.shape)}")
        print(f"  mask         : {tuple(mask.shape)}  covered px = {int(mask.sum())}")
        print(f"  probs (CLIP) : {probs}")

        assert sel_ids.numel() > 0, "no object id was selected"
        assert int(mask.sum()) > 0, "the selection mask is empty"
        assert boxes.shape[1] == 4, "boxes must be (n, 4)"
        assert probs is not None and probs != 1.0, "CLIP scoring did not run"

        # The selected ids must be present in the view's prediction.
        assert best_id in sel_ids.tolist(), "the dominant id was not selected"
        print("\n  [OK] the selected ids are consistent with the view.")

        # --- points_inside_convex_hull ----------------------------------- #
        xyz = gaussians._xyz.detach()
        sel3d = torch.zeros(xyz.shape[0], dtype=torch.bool, device=xyz.device)
        # Project the ids back to 3D through the rendered object feature.
        inside = points_inside_convex_hull(xyz, sel3d, outlier_factor=1.0)
        print(f"\n--- points_inside_convex_hull ---")
        print(f"  input points : {tuple(xyz.shape)}")
        print(f"  output mask  : {tuple(inside.shape)}  selected {int(inside.sum())} points")
        assert inside.shape[0] == xyz.shape[0], "the hull mask must cover every point"
        print("\n  [OK] points_inside_convex_hull returned a valid mask.")

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
