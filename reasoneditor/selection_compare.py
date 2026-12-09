"""Reproducible A/B selection experiments; never mutate Gaussian parameters."""
import time

import torch

from reasoneditor.vote_select import VoteConfig, vote_ratio


def selection_variants(gaussians, classifier, views, pipeline, background, ids,
                       confidence=0.85, vote_threshold=0.6, n_views=40):
    ids = sorted(set(int(i) for i in ids))
    with torch.no_grad():
        probabilities = classifier(gaussians._objects_dc.permute(2, 0, 1)).softmax(0)
        score = torch.zeros(gaussians.get_xyz.shape[0], device=gaussians.get_xyz.device)
        for oid in ids:
            if 0 <= oid < probabilities.shape[0]:
                score = torch.maximum(score, probabilities[oid, :, 0])
        base = score > 0.5
        a = score > confidence
        count = min(n_views, len(views))
        if count == 0:
            raise ValueError('没有用于多视角投票的训练相机')
        indices = torch.linspace(0, len(views) - 1, count).round().long().tolist()
        selected_views = [views[i] for i in indices]
        started = time.perf_counter()
        ratio, support = vote_ratio(gaussians, classifier, selected_views,
                                    pipeline, background, ids, VoteConfig(dilate=0))
        # No reliable observations means no evidence for rejection.
        vote_keep = (ratio > vote_threshold) | (support < 2)
        return {
            'masks': {'base': base, 'a': a, 'b': base & vote_keep,
                      'ab': a & vote_keep},
            'confidence': confidence, 'vote_threshold': vote_threshold,
            'n_views': count, 'vote_seconds': time.perf_counter() - started,
        }
