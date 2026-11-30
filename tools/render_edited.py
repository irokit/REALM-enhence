"""Render a saved (possibly edited) Gaussian scene to PNGs.

Usage::

    python tools/render_edited.py output/lerf/figurines/realm_edit_test/edited/point_cloud.ply tmp_add/edited_scene
"""

import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from argparse import ArgumentParser

from arguments import ModelParams, PipelineParams, get_combined_args
# ``scene`` must be imported before ``gaussian_renderer``: the scene package
# pulls in ``utils.camera_utils``, which imports the renderer, so importing
# the renderer first would create a circular import.
from scene import Scene
from gaussian_renderer import GaussianModel, render
from utils.reason_utils import tensor_to_pil


def main():
    ply = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "tmp_add/edited_scene"
    model_dir = sys.argv[3] if len(sys.argv) > 3 else "output/lerf/figurines"

    p = ArgumentParser()
    ModelParams(p, sentinel=True)
    PipelineParams(p)
    sys.argv = ["render_edited", "-m", model_dir]
    a = get_combined_args(p)

    ds = ModelParams(ArgumentParser(), sentinel=True).extract(a)
    pipe = PipelineParams(ArgumentParser()).extract(a)

    g = GaussianModel(ds.sh_degree)
    sc = Scene(ds, g, load_iteration=30000, shuffle=False)
    bg = torch.tensor([1, 1, 1] if ds.white_background else [0, 0, 0],
                      dtype=torch.float32, device="cuda")

    os.makedirs(out_dir, exist_ok=True)
    for i, cam in enumerate(sc.getTestCameras()):
        with torch.no_grad():
            out = render(cam, g, pipe, bg)
        tensor_to_pil(out["render"]).save(os.path.join(out_dir, f"orig_{i}.png"))
    print(f"saved {len(sc.getTestCameras())} renders to {out_dir}")

    # Now load the edited PLY into a fresh model and render the same views.
    g2 = GaussianModel(ds.sh_degree)
    g2.load_ply(ply)
    print(f"loaded edited ply: {g2.get_xyz.shape[0]} Gaussians")
    for i, cam in enumerate(sc.getTestCameras()):
        with torch.no_grad():
            out = render(cam, g2, pipe, bg)
        tensor_to_pil(out["render"]).save(os.path.join(out_dir, f"edited_{i}.png"))
    print(f"saved edited renders to {out_dir}")


if __name__ == "__main__":
    main()
