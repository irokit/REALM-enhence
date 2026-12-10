"""Tests for the confidence threshold of the 3D mask (the slider)."""
import ast
from pathlib import Path
import unittest

import torch


def _mask3d_for_ids():
    tree = ast.parse(Path(__file__).with_name('viewer.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RealmViewer')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'mask3d_for_ids')
    ns = {'torch': torch}
    module = ast.Module(body=[ast.ClassDef(name='Harness', bases=[], keywords=[],
                                         body=[method], decorator_list=[])], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), 'viewer_method', 'exec'), ns)
    return ns['Harness']


class MaskThresholdTests(unittest.TestCase):
    def setUp(self):
        self.viewer = _mask3d_for_ids()()
        # 4 classes x 3 Gaussians: class 2 has probabilities 0.6, 0.3, 0.9.
        probs = torch.tensor([
            [[0.2], [0.2], [0.05]],
            [[0.1], [0.1], [0.02]],
            [[0.6], [0.3], [0.9]],
            [[0.1], [0.4], [0.03]],
        ])
        logits = probs.log()
        self.viewer.classifier = lambda x: logits
        self.viewer.gaussians = type('G', (), {'_objects_dc': torch.zeros(1, 1, 3)})()
        self.viewer.device = 'cpu'
        self.viewer.mask_threshold = 0.5

    def test_default_threshold_is_argmax_equivalent(self):
        mask = self.viewer.mask3d_for_ids([2])
        self.assertEqual(mask.tolist(), [1.0, 0.0, 1.0])

    def test_lower_threshold_admits_less_confident_gaussians(self):
        mask = self.viewer.mask3d_for_ids([2], threshold=0.25)
        self.assertEqual(mask.tolist(), [1.0, 1.0, 1.0])

    def test_higher_threshold_keeps_only_the_confident_core(self):
        mask = self.viewer.mask3d_for_ids([2], threshold=0.7)
        self.assertEqual(mask.tolist(), [0.0, 0.0, 1.0])

    def test_explicit_threshold_overrides_the_slider_value(self):
        self.viewer.mask_threshold = 0.95
        self.assertEqual(self.viewer.mask3d_for_ids([2]).tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(self.viewer.mask3d_for_ids([2], threshold=0.5).tolist(),
                         [1.0, 0.0, 1.0])


if __name__ == '__main__':
    unittest.main()
