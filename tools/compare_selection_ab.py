"""Compare confidence A, projection-voting B and A+B against fixed ID GT."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_glspag import build_viewer
from reasoneditor.sagd_eval import gt_instance_masks
from reasoneditor.selection_compare import selection_variants
from eval_lerf_mask import boundary_iou


def main():
    viewer = build_viewer()
    train = viewer.scene.getTrainCameras()
    # Separate evaluation cameras from the uniformly sampled voting cameras.
    vote_indices = set(torch.linspace(0, len(train)-1, min(40, len(train))).round().long().tolist())
    remaining = [v for i, v in enumerate(train) if i not in vote_indices]
    eval_views = [remaining[i] for i in np.linspace(0, len(remaining)-1, 24).round().astype(int)]
    results = {}
    for oid in [15, 20, 25, 32, 37, 40, 47, 49]:
        variants = selection_variants(viewer.gaussians, viewer.classifier, train,
                                      viewer.pipeline, viewer.background, [oid])
        records = {name: [] for name in variants['masks']}
        for view in eval_views:
            gt = gt_instance_masks(view).get(oid)
            if gt is None or gt.sum() < 100:
                continue
            for name, mask in variants['masks'].items():
                viewer._active_mask3d = mask.float()
                pred = viewer._render_mask_silhouette(view)
                tp = np.logical_and(pred, gt).sum()
                records[name].append({
                    'iou': float(tp / max(np.logical_or(pred, gt).sum(), 1)),
                    'biou': float(boundary_iou(gt.astype(np.uint8)*255, pred.astype(np.uint8)*255)),
                    'precision': float(tp / max(pred.sum(), 1)),
                    'recall': float(tp / max(gt.sum(), 1)),
                })
        results[oid] = {'vote_seconds': variants['vote_seconds'], 'variants': {}}
        for name, mask in variants['masks'].items():
            rows = records[name]
            results[oid]['variants'][name] = {
                'n_gaussians': int(mask.sum()), 'n_eval': len(rows),
                **{k: float(np.mean([r[k] for r in rows])) if rows else None
                   for k in ['iou', 'biou', 'precision', 'recall']},
            }
        print('RESULT', oid, json.dumps(results[oid]), flush=True)
    output = {'confidence': 0.85, 'vote_threshold': 0.6, 'vote_views': 40,
              'eval_views': 24, 'silhouette_alpha_threshold': 0.01,
              'note': 'Training dense instance masks; distinct voting/evaluation cameras, not independent semantic annotations or 3D point GT.',
              'instances': results}
    with open('output/selection_ab_comparison.json', 'w') as handle:
        json.dump(output, handle, indent=2)
    print('SAVED output/selection_ab_comparison.json', flush=True)


if __name__ == '__main__':
    main()
