"""CPU regression tests for ID-prompted SAM refinement (no scene load)."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch
from PIL import Image


class IdSamRefineTests(unittest.TestCase):
    def setUp(self):
        tree = ast.parse(Path(__file__).with_name('viewer.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RealmViewer')
        names = {'_refine_ids_with_sam', 'highlight_ids'}
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
        projection = torch.zeros((24, 32), dtype=torch.long)
        projection[6:18, 10:22] = 7
        projection[0, 0] = 7  # A detached speck must not expand the box.
        self.cam = object()
        self.predictor = SimpleNamespace(set_image=Mock(), predict=Mock())
        wrong = np.zeros((24, 32), dtype=bool)
        wrong[:3, :3] = True
        correct = projection.numpy() == 7
        correct[0, 0] = False
        self.predictor.predict.return_value = (np.stack([wrong, correct]), np.array([.99, .5]), None)
        self.namespace = {
            'torch': torch, 'np': np,
            'render': Mock(return_value={'render': torch.zeros(3, 24, 32), 'render_object': projection}),
            'to_np': lambda t: np.zeros((24, 32, 3), dtype=np.uint8),
            'tensor_to_pil': lambda t: Image.new('RGB', (32, 24)),
            'overlay_mask': lambda rgb, mask: mask,
            'render_mask': Mock(return_value={'render': torch.ones(3, 24, 32)}),
        }
        module = ast.Module(body=[ast.ClassDef(name='Harness', bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), 'viewer_methods', 'exec'), self.namespace)
        self.viewer = self.namespace['Harness']()
        v = self.viewer
        v.scene = SimpleNamespace(getTrainCameras=lambda: [self.cam])
        v.views = [self.cam]
        v.current_view_idx = 0
        v._kmeans_representatives = lambda *a, **kw: [self.cam]
        v.gaussians = v.pipeline = v.background = None
        v.classifier = lambda pred: torch.nn.functional.one_hot(pred, 8).permute(2, 0, 1).float()
        v.sam_predictor = self.predictor
        v._optimise_mask3d = Mock(return_value=1)
        v.prune_masks = False
        v._last_mask3d = torch.ones(5)
        v.set_active_ids = Mock(return_value=torch.zeros(5))
        v.render_view = lambda idx: (self.cam, {'render': torch.zeros(3, 24, 32)}, projection)

    def test_projection_prompts_ignore_detached_noise_and_choose_matching_mask(self):
        self.assertEqual(self.viewer._refine_ids_with_sam([7], torch.zeros(5), 0), 1)
        kwargs = self.predictor.predict.call_args.kwargs
        np.testing.assert_array_equal(kwargs['box'], [8, 4, 23, 19])
        x, y = kwargs['point_coords'][0].astype(int)
        self.assertTrue(10 <= x < 22 and 6 <= y < 18)
        masks = self.viewer._optimise_mask3d.call_args.args[2]
        np.testing.assert_array_equal(masks[0].numpy(), self.predictor.predict.return_value[0][1])

    def test_no_visible_id_falls_back_without_sam(self):
        self.viewer._optimise_mask3d = lambda coarse, views, masks, steps: len(views)
        self.assertEqual(self.viewer._refine_ids_with_sam([99], torch.zeros(5), 0), 0)
        self.predictor.predict.assert_not_called()

    def test_highlight_uses_refined_mask_for_overlay_and_orbit(self):
        result = self.viewer.highlight_ids([7], glspag=True)
        self.assertTrue(result['glspag'])
        self.assertEqual(result['n_local_views'], 1)
        self.assertEqual(result['pixels'], 24 * 32)
        self.assertIs(self.viewer._active_mask3d, self.viewer._last_mask3d)

    def test_switch_off_preserves_coarse_path(self):
        self.viewer._refine_ids_with_sam = Mock()
        result = self.viewer.highlight_ids([7])
        self.assertFalse(result['glspag'])
        self.viewer._refine_ids_with_sam.assert_not_called()
        self.assertEqual(result['pixels'], 145)


if __name__ == '__main__':
    unittest.main()
