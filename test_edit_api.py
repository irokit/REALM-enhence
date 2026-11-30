"""End-to-end check of the ``/api/edit`` endpoint (paper Fig. 7).

Runs against the live viewer on port 7860: it applies a
``remove`` / ``replace`` / ``style`` edit, checks that the render
changed, and then **restores the scene** so the viewer's session is left
exactly as it was found.

The restore is mandatory, not a nicety: an edit is applied in place on
the live model, so a test that edited and exited would leave the user's
scene mangled.  ``/api/edit/reset`` restores the pristine snapshot that
the viewer takes on the first edit; ``/api/edit/undo`` steps back one
edit at a time.

Usage::

    /data/conda_envs/gaussian_grouping/bin/python test_edit_api.py
"""

import base64
import io
import json
import os
import sys
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REPO, "tmp_add", "edit_api")
os.makedirs(OUT, exist_ok=True)
BASE = "http://127.0.0.1:7860"

FAILURES = []


def check(name, cond, detail=""):
    print(f"[{'OK  ' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def post(path, payload, timeout=600):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=120) as r:
        return json.loads(r.read().decode())


def save(data_url, path):
    raw = base64.b64decode(data_url.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img.save(path)
    return img


def diff(a, b):
    return float(np.abs(np.asarray(a, dtype=float)
                         - np.asarray(b, dtype=float)).mean())


print("=" * 70)
print("API smoke test")
print("=" * 70)

state = get("/api/state")
check("the viewer is up", state.get("n_views", 0) > 0,
      f"{state.get('n_views')} views")

ids = state["ids"]
big = sorted(ids, key=lambda r: -r["pixels"])[0]
print(f"  largest id = #{big['id']} ({big['pixels']} px)")

before = save(state["rgb"], os.path.join(OUT, "00_before.png"))

# The scene must be restored at the end no matter what happens.
restore_ok = False
try:
    print()
    print("=" * 70)
    print("EDIT 1: remove  (#%d)" % big["id"])
    print("=" * 70)
    res = post("/api/edit", {
        "prompt": "remove this object",
        "op": "remove",
        "target_id": big["id"],
        "fill": True,
    })
    check("remove succeeded", res.get("ok") is True, str(res.get("error")))
    if res.get("ok"):
        rep = res["report"]
        check("remove deleted the target", rep["removed"] > 0, str(rep))
        check("remove filled the hole", rep["added"] == rep["removed"], str(rep))
        check("remove kept the point count",
              rep["n_after"] == rep["n_before"], str(rep))
        after = save(res["rgb"], os.path.join(OUT, "01_after_remove.png"))
        d = diff(after, before)
        check("the render changed after the removal", d > 0.5,
              f"mean abs diff {d:.3f}")

    print()
    print("=" * 70)
    print("EDIT 2: style  (golden)")
    print("=" * 70)
    res = post("/api/edit", {
        "prompt": "make this object golden",
        "op": "style",
        "target_id": big["id"],
        "new_label": "golden",
    })
    check("style succeeded", res.get("ok") is True, str(res.get("error")))
    if res.get("ok"):
        rep = res["report"]
        check("style kept the geometry",
              rep["n_after"] == rep["n_before"], str(rep))
        after = save(res["rgb"], os.path.join(OUT, "02_after_style.png"))
        d = diff(after, before)
        check("the render changed after the restyle", d > 0.2,
              f"mean abs diff {d:.3f}")

    print()
    print("=" * 70)
    print("EDIT 3: replace  (red apple)")
    print("=" * 70)
    res = post("/api/edit", {
        "prompt": "replace this object with a red apple",
        "op": "replace",
        "target_id": big["id"],
        "new_label": "red apple",
    })
    check("replace succeeded", res.get("ok") is True, str(res.get("error")))
    if res.get("ok"):
        rep = res["report"]
        check("replace deleted and refilled",
              rep["removed"] > 0 and rep["added"] == rep["removed"], str(rep))
        save(res["rgb"], os.path.join(OUT, "03_after_replace.png"))

    print()
    print("=" * 70)
    print("ERROR handling")
    print("=" * 70)
    try:
        post("/api/edit", {"prompt": "", "op": "remove"})
        check("empty prompt is rejected", False)
    except urllib.error.HTTPError as e:
        check("empty prompt is rejected", e.code == 400, str(e.code))

    try:
        post("/api/edit", {"prompt": "x", "op": "remove", "target_id": 99999})
        check("an unknown id is rejected", False)
    except urllib.error.HTTPError as e:
        body = json.loads(e.read().decode())
        check("an unknown id is rejected", e.code == 400, body.get("error", ""))

finally:
    # -------------------------------------------------------------- #
    # ALWAYS put the scene back.
    # -------------------------------------------------------------- #
    print()
    print("=" * 70)
    print("RESTORING the scene")
    print("=" * 70)
    try:
        # Undo every edit the test made, then reset to the pristine state.
        for _ in range(8):
            r = post("/api/edit/undo", {})
            if not r.get("ok"):
                break
        r = post("/api/edit/reset", {})
        restore_ok = bool(r.get("ok"))
        after_reset = get("/api/state")
        restored = save(after_reset["rgb"], os.path.join(OUT, "04_restored.png"))
        d = diff(restored, before)
        check("the scene was restored", restore_ok)
        check("the restored render matches the original", d < 0.05,
              f"mean abs diff {d:.5f}")
        top = [(i["id"], i["pixels"]) for i in after_reset["ids"][:3]]
        print(f"  restored id distribution: {top}")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] could not restore the scene: {exc}")
        FAILURES.append("restore the scene")

print()
print("=" * 70)
print(f"saved images to {OUT}")
if FAILURES:
    print(f"FAILED {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("ALL CHECKS PASSED")
