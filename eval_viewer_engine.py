"""Validate the viewer's MLLM engine against the LERF-Mask GT.

Runs the *interactive* query path on every novel test view for every prompt
and reports IoU / Boundary-IoU against ``test_mask/``.

The viewer follows the paper's pipeline (Sec. 3.2, LMSeg): the MLLM returns a
bounding box, SAM turns it into a 2D mask, and the mask is mapped onto 3D
object ids.  This requires ``DASHSCOPE_API_KEY``.

Usage:
    python eval_viewer_engine.py -m output/lerf/figurines
"""

import argparse
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from argparse import ArgumentParser

from arguments import ModelParams, PipelineParams, get_combined_args
from viewer import RealmViewer, overlay_mask
from eval_agent_outputs import boundary_iou


def main():
    parser = ArgumentParser(description="Evaluate the viewer's MLLM engine")
    ModelParams(parser, sentinel=True)
    PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    dataset = ModelParams(ArgumentParser(), sentinel=True).extract(args)
    pipe = PipelineParams(ArgumentParser()).extract(args)

    viewer = RealmViewer(dataset, pipe)

    n_train = len(viewer.scene.getTrainCameras())
    test_views = viewer.scene.getTestCameras()
    gt_root = os.path.join(dataset.source_path, "test_mask")

    prompts = sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(os.path.join(gt_root, "0"))
        if f.endswith(".png")
    )

    iou_scores = defaultdict(list)
    biou_scores = defaultdict(list)
    n_hit = 0
    n_total = 0

    for v_idx, view in enumerate(test_views):
        global_idx = n_train + v_idx
        gt_dir = os.path.join(gt_root, str(v_idx))

        for prompt in prompts:
            gt_path = os.path.join(gt_dir, f"{prompt}.png")
            if not os.path.exists(gt_path):
                continue

            res = viewer.query(prompt, view_idx=global_idx)
            pred = res["mask"].astype(np.uint8) * 255

            gt = np.array(Image.open(gt_path).convert("L"))
            if gt.shape != pred.shape:
                pred = np.array(
                    Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), Image.NEAREST)
                )

            g = gt > 128
            p = pred > 128
            union = np.logical_or(g, p).sum()
            iou = float(np.logical_and(g, p).sum() / union) if union else 0.0
            biou = boundary_iou(gt, pred)

            iou_scores[prompt].append(iou)
            biou_scores[prompt].append(biou)
            n_total += 1
            if iou > 0.0:
                n_hit += 1
            print(f"  view {v_idx} | {prompt:28s} IoU {iou*100:6.2f}%  B-IoU {biou*100:6.2f}%")

    if not iou_scores:
        raise SystemExit("No results.")

    print("\n  prompt                          IoU      Boundary-IoU")
    m_iou, m_biou = [], []
    for prompt in sorted(iou_scores):
        iou = float(np.mean(iou_scores[prompt]))
        biou = float(np.mean(biou_scores[prompt]))
        m_iou.append(iou)
        m_biou.append(biou)
        print(f"  {prompt:30s} {iou*100:6.2f}%   {biou*100:6.2f}%")

    print(f"\n  Overall Mean IoU          : {np.mean(m_iou)*100:.2f}%")
    print(f"  Overall Mean Boundary IoU : {np.mean(m_biou)*100:.2f}%")
    print(f"  Non-empty predictions     : {n_hit}/{n_total}")


if __name__ == "__main__":
    main()
