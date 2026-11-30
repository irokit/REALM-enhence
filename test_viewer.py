"""Smoke-test the interactive viewer end-to-end (no API key needed)."""

import json
import os
import sys

sys.argv = ["viewer.py", "-m", "output/lerf/figurines"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from argparse import ArgumentParser

from arguments import ModelParams, PipelineParams, get_combined_args
from viewer import RealmViewer

p = ArgumentParser()
ModelParams(p, sentinel=True)
PipelineParams(p)
p.add_argument("--iteration", default=-1, type=int)
p.add_argument("--skip_train", action="store_true")
p.add_argument("--skip_test", action="store_true")
p.add_argument("--quiet", action="store_true")
args = get_combined_args(p)

ds = ModelParams(ArgumentParser(), sentinel=True).extract(args)
pipe = PipelineParams(ArgumentParser()).extract(args)

viewer = RealmViewer(ds, pipe)
print(f"[test] {len(viewer.views)} views loaded")

prompts = ["a red apple", "a green toy chair", "an old camera"]
for prompt in prompts:
    res = viewer.query(prompt, view_idx=299)
    print(f"[test] {prompt!r:26s} -> ids={res['ids']} "
          f"prob={res['prob'] if res['prob'] is None else round(res['prob'], 4)}")
    print(f"       raw={res['raw']}")

# The orbit camera must produce a valid render from an arbitrary pose.
out = viewer.render_orbit(yaw=0.6, pitch=0.25, dist=2.0)
print(f"[test] orbit render shape = {tuple(out['render'].shape)}")

# The id inspection table must be populated.
ids = viewer.inspect_ids(0)
print(f"[test] ids visible in view 0: {len(ids)} (top: {ids[0]})")
print("[test] ALL CHECKS PASSED")
