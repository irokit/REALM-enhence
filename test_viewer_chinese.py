"""Regression test for the interactive viewer's Chinese (and English) queries.

The viewer now uses the **MLLM** exclusively (the paper's LMSeg pipeline), so
this test covers:

1. **Chinese detection** -- the helper that recognises CJK queries.
2. **Chinese label -> English** -- CLIP ViT-B/32 is an English-only model, so
   a Chinese ``label`` produced by the MLLM must be translated before scoring
   (this alone cost ~30 mIoU on the Chinese benchmark).
3. **Chinese and English queries** both select the right 3D object id.
4. **No GroundingDINO remnants** -- the local detector was removed, so the
   viewer must not import or reference it any more.

Usage:
    python test_viewer_chinese.py
"""

import json
import os
import sys

sys.argv = ["viewer.py", "-m", "output/lerf/figurines"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from argparse import ArgumentParser

from arguments import ModelParams, PipelineParams, get_combined_args
from viewer import RealmViewer, contains_chinese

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

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")


print("\n=== 1. Chinese detection ===")
check("'绿色的玩具椅子' is Chinese", contains_chinese("绿色的玩具椅子"))
check("'a green toy chair' is not Chinese", not contains_chinese("a green toy chair"))
check("mixed '绿色的 toy chair' is Chinese", contains_chinese("绿色的 toy chair"))
check("empty string is not Chinese", not contains_chinese(""))

print("\n=== 2. GroundingDINO has been fully removed ===")
import viewer as viewer_mod

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer.py")).read()
check("no 'GroundingDINO' in viewer.py", "GroundingDINO" not in src)
check("no 'gino' engine in viewer.py", '"gino"' not in src and "'gino'" not in src)
check("no load_groundingdino()", not hasattr(viewer_mod, "load_groundingdino"))
check("no _detect_with_gino()", not hasattr(viewer_mod.RealmViewer, "_detect_with_gino"))
check("no 'gino' property", not hasattr(viewer_mod.RealmViewer, "gino"))
check("MLLM available", viewer._mllm_available())

VIEW = 0

# The figurines scene: id 47 = green toy chair, id 15 = old camera.
CASES = [
    ("绿色的玩具椅子", 47),
    ("绿色的椅子", 47),
    ("旧相机", 15),
    ("a green toy chair", 47),
    ("an old camera", 15),
]

for prompt, expect in CASES:
    print(f"\n--- query {prompt!r} ---")
    try:
        res = viewer.query(prompt, view_idx=VIEW)
    except Exception as exc:
        check(f"{prompt!r} runs", False, repr(exc))
        continue
    ids = res["ids"]
    print(f"    ids={ids} prob={res['prob']} error={res.get('error')}")
    print(f"    raw={str(res['raw'])[:150]}")
    check(f"{prompt!r} selects id {expect}", expect in ids, f"got {ids}")

print("\n=== 3. Chinese label is translated to English for CLIP ===")
res = viewer.query("绿色的玩具椅子", view_idx=VIEW)
raw = res["raw"]
print(f"    raw={str(raw)[:200]}")
try:
    entries = json.loads(raw.replace("```json", "").replace("```", "").strip())
except Exception:
    entries = []
label = entries[0].get("label") if entries else ""
print(f"    label={label!r}")
check("label is not Chinese", not contains_chinese(label), f"label={label!r}")

print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
sys.exit(0 if ok else 1)
