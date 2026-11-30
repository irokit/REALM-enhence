"""Evaluate a trained REALM model on the LERF-Mask test views.

Two complementary measurements are reported.

1. **Object-id IoU on the training views.**  The training frames ship a dense
   ``object_mask/`` PNG holding the ground-truth 3D object id of every pixel.
   Comparing it with the id map predicted by the trained classifier measures
   the quality of the learned 3D feature field directly.

2. **Open-vocabulary IoU on the novel (test) views.**  The test views only ship
   binary masks per text prompt (``test_mask/<view>/<prompt>.png``).  The
   predicted id map is matched to the prompts with a one-to-one Hungarian
   assignment on the IoU matrix, and the IoU of the final assignment is
   reported -- mirroring the protocol of Gaussian Grouping's
   ``script/eval_lerf_mask.py`` (which additionally reports Boundary IoU).

Usage:
    python eval_lerf_mask.py -m output/lerf/figurines [--data_folder data/lerf/figurines]
"""

import os
from argparse import ArgumentParser
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene
from gaussian_renderer import GaussianModel
from gaussian_renderer import render


# --------------------------------------------------------------------------- #
# Boundary IoU (same definition as Gaussian Grouping's eval_lerf_mask.py)
# --------------------------------------------------------------------------- #
def mask_to_boundary(mask, dilation_ratio=0.02):
    """Convert a binary mask into its boundary mask."""
    h, w = mask.shape
    img_diag = np.sqrt(h ** 2 + w ** 2)
    dilation = int(round(dilation_ratio * img_diag))
    if dilation < 1:
        dilation = 1
    new_mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    new_mask_erode = cv2.erode(new_mask, kernel, iterations=dilation)
    mask_erode = new_mask_erode[1: h + 1, 1: w + 1]
    return mask - mask_erode


def boundary_iou(gt, dt, dilation_ratio=0.02):
    """Boundary IoU between two binary masks."""
    dt = (dt > 128).astype("uint8")
    gt = (gt > 128).astype("uint8")

    gt_boundary = mask_to_boundary(gt, dilation_ratio)
    dt_boundary = mask_to_boundary(dt, dilation_ratio)
    intersection = ((gt_boundary * dt_boundary) > 0).sum()
    union = ((gt_boundary + dt_boundary) > 0).sum()
    if union == 0:
        return 0.0
    return float(intersection) / float(union)


def load_mask(path):
    if os.path.exists(path):
        return np.array(Image.open(path).convert("L"))
    return None


def resize_mask(mask, target_shape):
    return np.array(
        Image.fromarray(mask).resize((target_shape[1], target_shape[0]), resample=Image.NEAREST)
    )


def main():
    parser = ArgumentParser(description="Evaluate a trained REALM model on LERF-Mask")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--data_folder", type=str, default=None)
    parser.add_argument("--skip_train_eval", action="store_true",
                        help="Skip the object-id IoU measured on the training views")

    args = get_combined_args(parser)
    if getattr(args, "data_folder", None) is None:
        args.data_folder = args.source_path

    dataset = model.extract(args)
    pipe = pipeline.extract(args)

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

        # ---------------------------------------------------------------- #
        # 1) Object-id IoU on the training views
        # ---------------------------------------------------------------- #
        if not args.skip_train_eval:
            inter = defaultdict(float)
            union = defaultdict(float)
            train_views = scene.getTrainCameras()
            print(f"\n=== Object-id IoU on {len(train_views)} training views ===")

            for view in tqdm(train_views, desc="train views"):
                out = render(view, gaussians, pipe, background)
                pred_obj = torch.argmax(classifier(out["render_object"]), dim=0).cpu().numpy()

                gt_obj = view.objects.cpu().numpy()
                if gt_obj.ndim == 3:
                    gt_obj = gt_obj[0]

                for oid in np.unique(gt_obj[gt_obj >= 0]):
                    gt_m = gt_obj == oid
                    pr_m = pred_obj == oid
                    inter[int(oid)] += float(np.logical_and(gt_m, pr_m).sum())
                    union[int(oid)] += float(np.logical_or(gt_m, pr_m).sum())

            ious = {k: inter[k] / union[k] for k in inter if union[k] > 0}
            if ious:
                print(f"  ids evaluated : {len(ious)}")
                print(f"  mean IoU      : {np.mean(list(ious.values()))*100:.2f}%")
                print(f"  median IoU    : {np.median(list(ious.values()))*100:.2f}%")
                best = sorted(ious.items(), key=lambda x: -x[1])[:5]
                print("  best ids      : " + ", ".join(f"#{k}:{v*100:.1f}%" for k, v in best))

        # ---------------------------------------------------------------- #
        # 2) Open-vocabulary IoU on the novel views
        # ---------------------------------------------------------------- #
        test_views = scene.getTestCameras()
        print(f"\n=== Open-vocabulary IoU on {len(test_views)} novel views ===")

        iou_scores = defaultdict(list)
        biou_scores = defaultdict(list)

        for idx, view in enumerate(tqdm(test_views, desc="test views")):
            out = render(view, gaussians, pipe, background)
            pred_obj = torch.argmax(classifier(out["render_object"]), dim=0).cpu().numpy()

            mask_dir = os.path.join(args.data_folder, "test_mask", str(idx))
            if not os.path.isdir(mask_dir):
                continue

            prompts = sorted(
                os.path.splitext(f)[0] for f in os.listdir(mask_dir) if f.endswith(".png")
            )
            gt_masks = {}
            for prompt in prompts:
                m = load_mask(os.path.join(mask_dir, f"{prompt}.png"))
                if m is None:
                    continue
                if m.shape != pred_obj.shape:
                    m = resize_mask(m, pred_obj.shape)
                gt_masks[prompt] = (m > 128).astype(np.uint8)

            if not gt_masks:
                continue

            # Candidate predicted ids: those that actually appear in the view.
            cand_ids = np.unique(pred_obj)
            cand_ids = cand_ids[cand_ids >= 0]

            # IoU matrix between prompts and candidate ids.
            iou_mat = np.zeros((len(gt_masks), len(cand_ids)), dtype=np.float64)
            prompt_list = list(gt_masks.keys())
            for pi, prompt in enumerate(prompt_list):
                gt_m = gt_masks[prompt].astype(bool)
                for ci, oid in enumerate(cand_ids):
                    pr_m = pred_obj == oid
                    union = np.logical_or(gt_m, pr_m).sum()
                    iou_mat[pi, ci] = (
                        np.logical_and(gt_m, pr_m).sum() / union if union else 0.0
                    )

            # One-to-one assignment.
            rows, cols = linear_sum_assignment(-iou_mat)
            for pi, ci in zip(rows, cols):
                prompt = prompt_list[pi]
                oid = cand_ids[ci]
                gt_m = gt_masks[prompt].astype(bool)
                pr_m = pred_obj == oid
                iou_scores[prompt].append(iou_mat[pi, ci])
                biou_scores[prompt].append(
                    boundary_iou(gt_m.astype(np.uint8) * 255, pr_m.astype(np.uint8) * 255)
                )

        if iou_scores:
            print("\n  prompt                          IoU      Boundary-IoU")
            mean_iou, mean_biou = [], []
            for prompt in sorted(iou_scores):
                iou = float(np.mean(iou_scores[prompt]))
                biou = float(np.mean(biou_scores[prompt]))
                mean_iou.append(iou)
                mean_biou.append(biou)
                print(f"  {prompt:30s} {iou*100:6.2f}%   {biou*100:6.2f}%")
            print(f"\n  Overall Mean IoU          : {np.mean(mean_iou)*100:.2f}%")
            print(f"  Overall Mean Boundary IoU : {np.mean(mean_biou)*100:.2f}%")
        else:
            print("  (no test_mask/ folder found -- skipping open-vocabulary IoU)")


if __name__ == "__main__":
    main()
