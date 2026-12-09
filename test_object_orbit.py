"""CPU tests for the selected-Gaussians object inspector."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch


class _Cam:
    image_height, image_width = 72, 100
    FoVx, FoVy = math.radians(60), math.radians(45)

    def __init__(self):
        self.world_view_transform = torch.eye(4)
        self.camera_center = torch.zeros(3)


class SubsetGaussiansTests(unittest.TestCase):
    def test_subset_exposes_only_indexed_tensors(self):
        from viewer import _SubsetGaussians
        n, idx = 10, torch.tensor([2, 5, 9])
        pc = SimpleNamespace(
            active_sh_degree=1, max_sh_degree=3,
            get_xyz=torch.arange(n * 3).float().reshape(n, 3),
            get_features=torch.arange(n * 12).float().reshape(n, 12),
            get_scaling=torch.arange(n).float()[:, None].repeat(1, 3),
            get_rotation=torch.arange(n * 4).float().reshape(n, 4),
            get_opacity=torch.arange(n).float()[:, None],
            get_objects=torch.arange(n * 16).float().reshape(n, 16),
            _rotation=torch.arange(n * 4).float().reshape(n, 4),
        )
        pc.covariance_activation = lambda scaling, modifier, rotation: (
            scaling.sum(-1) + modifier + rotation.sum(-1))
        sub = _SubsetGaussians(pc, idx)
        self.assertEqual(sub.get_xyz.shape, (3, 3))
        torch.testing.assert_close(sub.get_xyz, pc.get_xyz[idx])
        torch.testing.assert_close(sub.get_features, pc.get_features[idx])
        torch.testing.assert_close(sub.get_opacity, pc.get_opacity[idx])
        torch.testing.assert_close(sub.get_objects, pc.get_objects[idx])
        torch.testing.assert_close(sub.get_covariance(1.0),
                                   pc.get_scaling[idx].sum(-1) + 1.0 + pc._rotation[idx].sum(-1))
        self.assertEqual(sub.active_sh_degree, 1)


class ObjectOrbitTests(unittest.TestCase):
    def setUp(self):
        tree = ast.parse(Path(__file__).with_name('viewer.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RealmViewer')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                      and n.name == 'render_object_orbit')
        self.render = Mock(return_value={'render': torch.ones(3, 72, 100)})
        self.cam_cls = Mock()
        from viewer import _SubsetGaussians
        ns = {'torch': torch, 'np': np,
              '_SubsetGaussians': _SubsetGaussians,
              'render': self.render,
              'MiniCam': self.cam_cls,
              'getWorld2View2': lambda R, t, translate, scale: np.eye(4),
              'getProjectionMatrix': lambda **kw: torch.eye(4),
              '_axis_angle': lambda axis, angle: np.eye(3, dtype=np.float32)}
        module = ast.Module(body=[ast.ClassDef(name='Harness', bases=[], keywords=[],
                                             body=[method], decorator_list=[])], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), 'viewer_method', 'exec'), ns)
        self.viewer = ns['Harness']()
        xyz = torch.tensor([[0., 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [100, 100, 100]])
        self.viewer.gaussians = SimpleNamespace(get_xyz=xyz, active_sh_degree=0,
                                               max_sh_degree=0)
        self.viewer._active_mask3d = torch.tensor([1, 1, 1, 1, 0], dtype=torch.float32)
        self.viewer.views = [_Cam()]
        self.viewer.current_view_idx = 0
        self.viewer._orbit_camera = lambda i: (np.eye(3, dtype=np.float32),
                                              np.zeros(3, dtype=np.float32))
        self.viewer.pipeline = SimpleNamespace()
        self.viewer.background = torch.ones(3)
        self.viewer.device = 'cpu'

    def test_renders_only_selected_gaussians_on_white_background(self):
        out = self.viewer.render_object_orbit(0.0, 0.0, 1.0, size=100)
        self.assertEqual(out['n_gaussians'], 4)
        subset = self.render.call_args.args[1]
        self.assertEqual(subset.get_xyz.shape[0], 4)
        bg = self.render.call_args.args[3]
        torch.testing.assert_close(bg, torch.ones(3))
        # 98th percentile of the four points ignores the far speckle.
        self.assertTrue(0.5 < out['radius'] < 2.5)
        # Camera starts at radius-based distance from the object centre.
        centre = out['centre']
        self.assertAlmostEqual(centre[0], 0.5, places=5)

    def test_without_selection_nothing_is_rendered(self):
        self.viewer._active_mask3d = None
        self.assertIsNone(self.viewer.render_object_orbit(0, 0, 1))
        self.render.assert_not_called()


if __name__ == '__main__':
    unittest.main()
