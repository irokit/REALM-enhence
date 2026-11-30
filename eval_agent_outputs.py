"""Evaluate the MLLM-agent segmentation outputs against the LERF-Mask GT.

``reason_seg.py`` writes, for every novel view and every prompt:

* ``<model_path>/<out_repo>/reason_mask/<view>/<object>.png`` -- the binary
  mask of the selected object (0/255),
* ``<model_path>/<out_repo>/target_obj/<view>/<object>.png``  -- the render
  with the selection highlighted in red.

This script compares those masks with the ground-truth prompt masks in
``<data_folder>/test_mask/<view>/<prompt>.png`` and reports IoU and
Boundary-IoU, using the same Boundary-IoU definition as Gaussian Grouping's
``script/eval_lerf_mask.py``.

Usage:
    python eval_agent_outputs.py \
        --data_folder data/lerf/figurines \
        --model_dir  output/lerf/figurines \
        --out_repo   test
"""

import argparse
import os
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_folder", type=str, required=True,
                        help="Dataset folder containing test_mask/")
    parser.add_argument("--model_dir", type=str, required=True,
                        help="Trained model folder (contains the out_repo sub-folder)")
    parser.add_argument("--out_repo", type=str, default="test",
                        help="Sub-folder of model_dir where reason_seg.py saved its masks")
    parser.add_argument("--mask_subdir", type=str, default="reason_mask")
    args = parser.parse_args()

    pred_root = os.path.join(args.model_dir, args.out_repo, args.mask_subdir)
    gt_root = os.path.join(args.data_folder, "test_mask")

    if not os.path.isdir(pred_root):
        raise SystemExit(
            f"Prediction folder not found: {pred_root}\n"
            "Run reason_seg.py first (e.g. bash script/run_seg.sh)."
        )

    iou_scores = defaultdict(list)
    biou_scores = defaultdict(list)

    views = sorted(
        d for d in os.listdir(gt_root) if os.path.isdir(os.path.join(gt_root, d))
    )
    print(f"Evaluating {len(views)} views from {pred_root}\n")

    for view in tqdm(views):
        gt_view_dir = os.path.join(gt_root, view)
        pred_view_dir = os.path.join(pred_root, view)
        if not os.path.isdir(pred_view_dir):
            print(f"[WARN] no predictions for view {view}, skipping")
            continue

        for gt_file in sorted(os.listdir(gt_view_dir)):
            if not gt_file.endswith(".png"):
                continue
            prompt = os.path.splitext(gt_file)[0]

            gt_mask = load_mask(os.path.join(gt_view_dir, gt_file))
            pred_mask = load_mask(os.path.join(pred_view_dir, gt_file))
            if gt_mask is None or pred_mask is None:
                print(f"[WARN] missing mask for {view}/{prompt}")
                continue

            if pred_mask.shape != gt_mask.shape:
                pred_mask = resize_mask(pred_mask, gt_mask.shape)

            g = gt_mask > 128
            p = pred_mask > 128
            union = np.logical_or(g, p).sum()
            iou = float(np.logical_and(g, p).sum() / union) if union else 0.0
            biou = boundary_iou(gt_mask, pred_mask)

            iou_scores[prompt].append(iou)
            biou_scores[prompt].append(biou)

    if not iou_scores:
        raise SystemExit("No matching predictions were found.")

    print("\n  prompt                          IoU      Boundary-IoU")
    mean_iou, mean_biou = [], []
    for prompt in sorted(iou_scores):
        iou = float(np.mean(iou_scores[prompt]))
        biou = float(np.mean(biou_scores[prompt]))
        mean_iou.append(iou)
        mean_biou.append(biou)
        n = len(iou_scores[prompt])
        print(f"  {prompt:30s} {iou*100:6.2f}%   {biou*100:6.2f}%   (n={n})")

    print(f"\n  Overall Mean IoU          : {np.mean(mean_iou)*100:.2f}%")
    print(f"  Overall Mean Boundary IoU : {np.mean(mean_biou)*100:.2f}%")


if __name__ == "__main__":
    main()
