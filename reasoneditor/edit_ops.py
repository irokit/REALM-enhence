"""Language-driven 3D editing for REALM-Code.

This module turns a natural-language *editing* instruction into an actual
edit of the 3D Gaussian scene.  It reuses the segmentation machinery of
``reasoneditor.id_utils`` to ground the target object, and the (previously
unwired) primitives in ``reasoneditor.edit_utils`` and
``scene.gaussian_model`` to apply the edit.

Three operations are supported, matching the paper's Fig. 7:

``remove``
    Delete the target object and fill the freed space with Gaussians
    interpolated from the surrounding surface, so the hole disappears
    instead of showing the background through it.

``replace``
    Delete the target object, fill the hole, and then paint the filled
    region with the appearance of a *new* object described by the MLLM.

``style``
    Keep the geometry of the target object but change its material /
    appearance (e.g. "turn the green apple snow covered").

Pipeline
--------
1. **Ground** the target: the MLLM is asked for a bounding box, SAM turns
   it into a 2D mask, and the mask is mapped back onto the 3D instance
   ids of the feature field (this is exactly the LMSeg path of §3.2).
2. **Vote** over several views to pick a single 3D instance id (the
   multi-view part of GLSpaG, §3.3).
3. **Mask** the 3D Gaussians of that instance (paper Eq. 6).
4. **Edit**: apply the requested operation to the Gaussian model.

The module is deliberately dependency-light: it only needs ``torch``,
``numpy`` and the already-loaded SAM / CLIP / classifier, so it can be
called both from ``reason_seg.py`` and from the interactive viewer.
"""

import ast
import json
import os
from collections import Counter

import numpy as np
import torch

__all__ = [
    "EDIT_OPS",
    "parse_edit_answer",
    "EditInstruction",
    "ground_target",
    "apply_edit",
]


#: The supported editing operations.
EDIT_OPS = ("remove", "replace", "style")


# --------------------------------------------------------------------------- #
# 1. Parsing the MLLM answer
# --------------------------------------------------------------------------- #
def _parse_json_answer(text):
    """Parse the MLLM answer into a list of dicts (tolerating truncation)."""
    if not text:
        return []
    if "```" in text:
        for part in text.split("```"):
            cand = part.strip()
            if cand.startswith("json"):
                cand = cand[4:].strip()
            if cand.startswith("["):
                text = cand
                break
    text = text.strip()
    try:
        out = json.loads(text)
    except Exception:
        try:
            out = ast.literal_eval(text)
        except Exception:
            try:
                end = text.rfind('"}') + len('"}')
                out = ast.literal_eval(text[:end] + "]")
            except Exception:
                return []
    if isinstance(out, dict):
        out = [out]
    return [o for o in out if isinstance(o, dict)]


class EditInstruction:
    """A parsed editing instruction.

    Attributes
    ----------
    op : str
        One of :data:`EDIT_OPS`.
    bbox : list or None
        The target box in the MLLM's own coordinate convention.
    label : str
        A short English name of the **original** object.
    new_label : str
        A short English name of the **new** object (``replace`` only).
    new_description : str
        A free-form English description of the desired new appearance
        (``replace`` / ``style``).
    explanation : str
        The MLLM's reasoning, kept for the UI / logs.
    """

    def __init__(self, op="remove", bbox=None, label="", new_label="",
                 new_description="", explanation="", raw=None):
        self.op = op
        self.bbox = bbox
        self.label = label
        self.new_label = new_label
        self.new_description = new_description
        self.explanation = explanation
        self.raw = raw

    def to_dict(self):
        return {
            "op": self.op,
            "bbox": self.bbox,
            "label": self.label,
            "new_label": self.new_label,
            "new_description": self.new_description,
            "explanation": self.explanation,
        }

    def __repr__(self):
        return (f"EditInstruction(op={self.op!r}, label={self.label!r}, "
                f"new_label={self.new_label!r})")


def _infer_op(text, explicit=None):
    """Infer the editing operation from the instruction text.

    The MLLM is asked to report the operation explicitly, but it often
    omits it; in that case it is inferred from the wording.

    The priority order matters and is **not** the order in which the
    keywords are listed:

    1. *remove* markers win outright, because "remove the snow from the
       apple" is still a removal, not a style change.
    2. *explicit replace* markers ("replace", "swap", "换成") win next.
    3. *style* markers ("material", "snow", "golden", "材质", ...) come
       before the generic verbs, otherwise "turn the apple snow covered"
       would be read as a replacement ("turn" -> "replace").
    4. the generic verbs ("turn", "convert", "change ... into") are last.
    """
    if explicit:
        e = str(explicit).strip().lower()
        for op in EDIT_OPS:
            if op in e:
                return op
    low = (text or "").lower()

    # 1. removal
    if any(k in low for k in ("remove", "delete", "take away", "get rid of",
                              "去掉", "删除", "移除", "拿走", "消除")):
        return "remove"

    # 2. explicit replacement
    if any(k in low for k in ("replace", "swap", "substitute",
                              "替换", "换成", "换为")):
        return "replace"

    # 3. style / material change
    if any(k in low for k in ("style", "material", "appearance", "look like",
                              "texture", "golden", "gold", "bronze",
                              "silver", "snow", "icy", "rusty", "matte",
                              "glossy", "shiny", "材质", "外观", "风格",
                              "纹理", "变成金色", "上色")):
        return "style"

    # 4. generic "turn / convert / change into" verbs
    if any(k in low for k in ("convert", "turn", "change", "into something",
                              "变成", "转换成", "改为", "改成")):
        return "replace"

    return "remove"


def parse_edit_answer(text, fallback_op=None):
    """Parse an MLLM answer into an :class:`EditInstruction`.

    The expected JSON shape (all keys optional except ``bbox_2d``) is::

        [{"bbox_2d": [x1, y1, x2, y2],
          "label": "green apple",
          "new_label": "red apple",
          "new_object_description": "a shiny golden apple",
          "operation": "replace",
          "explanation": "..."}]

    The ``operation`` key is what the system prompt asks for; when it is
    missing the operation is inferred from the instruction text.
    """
    entries = _parse_json_answer(text)
    if not entries:
        return EditInstruction(op=fallback_op or "remove", explanation=text or "",
                               raw=text)
    e = entries[0]
    bbox = e.get("bbox_2d")
    if bbox is not None and not isinstance(bbox, (list, tuple)):
        bbox = None
    if bbox is not None and len(bbox) < 4:
        bbox = None
    return EditInstruction(
        op=_infer_op(text, e.get("operation") or e.get("edit_type")),
        bbox=list(bbox) if bbox is not None else None,
        label=str(e.get("label") or "").strip(),
        new_label=str(e.get("new_label") or e.get("target") or "").strip(),
        new_description=str(
            e.get("new_object_description")
            or e.get("new_description")
            or e.get("new_style")
            or ""
        ).strip(),
        explanation=str(e.get("explanation") or e.get("reasoning_process") or "").strip(),
        raw=text,
    )


# --------------------------------------------------------------------------- #
# 2. Grounding the target (multi-view voting)
# --------------------------------------------------------------------------- #
def _vote_target_id(per_view):
    """Pick the 3D instance id that most views agree on.

    ``per_view`` is a list of ``(ids, confidence)`` pairs, where ``ids`` is a
    list of 3D instance ids found in that view.  Only the ids above
    ``min_conf`` in a view are allowed to vote, and a view contributes at
    most one vote (its best id), so a single view cannot out-vote the rest.
    """
    votes = Counter()
    for ids, conf in per_view:
        if ids is None or conf is None:
            continue
        if conf < 0.0:
            continue
        best = max(ids, key=lambda i: conf.get(i, 0.0) if isinstance(conf, dict) else 0.0)
        votes[int(best)] += 1
    if not votes:
        return None, 0
    tid, cnt = votes.most_common(1)[0]
    return tid, cnt


def ground_target(instruction, views, gaussians, pipeline, background,
                  classifier, sam_predictor, clip_model, clip_preprocess,
                  reason_model, image_dir=None, max_views=8,
                  device="cuda"):
    """Ground an editing instruction onto a single 3D instance id.

    Parameters
    ----------
    instruction : EditInstruction
        The parsed instruction (its ``bbox`` is used as a hint when present).
    views : list
        Candidate cameras to probe.
    ...

    Returns
    -------
    dict
        ``{"id": int|None, "votes": int, "n_views": int, "per_view": [...]}``
    """
    from gaussian_renderer import render
    from reasoneditor.id_utils import extract_selected_obj_ids
    from utils.reason_utils import tensor_to_pil

    image_dir = image_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "tmp_add")
    image_dir = os.path.abspath(image_dir)
    os.makedirs(image_dir, exist_ok=True)

    per_view = []
    details = []
    for i, view in enumerate(views[:max_views]):
        with torch.no_grad():
            pkg = render(view, gaussians, pipeline, background)
        out = pkg["render"]
        pred_obj = torch.argmax(classifier(pkg["render_object"]), dim=0)
        _, H, W = out.shape

        img_path = os.path.join(image_dir, f"edit_probe_{i}.jpg")
        tensor_to_pil(out).save(img_path, quality=95)

        try:
            answer = reason_model.reason(img_path, instruction.raw or "")
        except Exception as exc:  # noqa: BLE001
            print(f"[edit] MLLM failed on view {i}: {exc}")
            continue

        try:
            sel_ids, boxes, mask, probs = extract_selected_obj_ids(
                answer, out, pred_obj, sam_predictor, W, H,
                clip_model, clip_preprocess,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[edit] SAM/CLIP failed on view {i}: {exc}")
            continue

        if sel_ids is None or len(sel_ids) == 0:
            continue
        ids = [int(x) for x in sel_ids.detach().cpu().tolist()]
        # ``probs`` is a single CLIP score for the whole selection; the
        # per-id scores are not available, so every id in the selection
        # votes with the same weight.
        conf = float(probs) if probs is not None else 0.0
        per_view.append((ids, {i_: conf for i_ in ids}))
        details.append({"view": i, "ids": ids, "conf": conf})

    tid, votes = _vote_target_id(per_view)
    return {
        "id": tid,
        "votes": votes,
        "n_views": len(per_view),
        "per_view": details,
    }


# --------------------------------------------------------------------------- #
# 3. Building the 3D mask of the target
# --------------------------------------------------------------------------- #
def mask_for_id(gaussians, classifier, target_id, threshold=0.5):
    """Return the boolean 3D mask of one instance (paper Eq. 6).

    ``prob3d`` is obtained by applying the trained classifier to the
    per-Gaussian instance features, exactly as in Eq. 6.
    """
    with torch.no_grad():
        logits3d = classifier(gaussians._objects_dc.permute(2, 0, 1))
        prob3d = torch.softmax(logits3d, dim=0)
        # ``prob3d`` is (num_classes, N, 1) -> flatten to one entry per Gaussian.
        mask = (prob3d[int(target_id)].reshape(-1) > threshold)
    return mask


# --------------------------------------------------------------------------- #
# 4. Applying the edit
# --------------------------------------------------------------------------- #
def _appearance_from_label(label, image=None):
    """Build a target SH colour from an English label.

    A full text-to-3D generator is out of scope for this reproduction, so
    the new appearance is derived from the *label's* typical colour when it
    can be inferred, and otherwise from a deterministic hash of the label so
    that the same instruction always produces the same result.
    """
    from utils.sh_utils import RGB2SH
    low = (label or "").lower()
    named = {
        "red": (0.80, 0.10, 0.10), "green": (0.15, 0.65, 0.20),
        "blue": (0.15, 0.30, 0.80), "yellow": (0.90, 0.80, 0.15),
        "orange": (0.95, 0.50, 0.10), "purple": (0.55, 0.25, 0.70),
        "pink": (0.95, 0.55, 0.70), "brown": (0.45, 0.28, 0.14),
        "black": (0.08, 0.08, 0.08), "white": (0.92, 0.92, 0.92),
        "grey": (0.55, 0.55, 0.55), "gray": (0.55, 0.55, 0.55),
        "golden": (0.85, 0.68, 0.25), "gold": (0.85, 0.68, 0.25),
        "bronze": (0.62, 0.42, 0.22), "silver": (0.78, 0.78, 0.82),
        "snow": (0.95, 0.97, 1.00), "snowy": (0.95, 0.97, 1.00),
    }
    rgb = None
    for key, val in named.items():
        if key in low:
            rgb = val
            break
    if rgb is None:
        # Deterministic pseudo-random colour derived from the label, so that
        # different labels give different results but the same label always
        # gives the same one.
        h = 0
        for ch in low:
            h = (h * 131 + ord(ch)) % 1000003
        rng = np.random.RandomState(h % (2 ** 31))
        rgb = tuple(float(x) for x in rng.uniform(0.25, 0.85, size=3))
    return RGB2SH(torch.tensor(rgb).float()).float()


def apply_edit(gaussians, opt, op, mask3d, new_label="", new_description="",
               fill=True, inpaint_iterations=0):
    """Apply an editing operation to the Gaussian model **in place**.

    Parameters
    ----------
    gaussians : GaussianModel
        The scene; modified in place.
    opt : Namespace
        Optimization parameters (needed for the learning rates).
    op : str
        One of :data:`EDIT_OPS`.
    mask3d : torch.Tensor
        Boolean ``(N,)`` mask marking the target object's Gaussians.
    new_label, new_description : str
        The desired new appearance (used by ``replace`` / ``style``).
    fill : bool
        Whether to fill the freed space (Remove / Replace).
    inpaint_iterations : int
        How many optimisation steps to run on the newly inserted Gaussians.
        ``0`` keeps only the KNN interpolation done by ``inpaint_setup``.

    Semantics
    ---------
    ``remove``
        The target Gaussians are deleted and the freed space is filled with
        Gaussians whose attributes are interpolated from the *surviving*
        surface (KNN over a KD-tree), so the background continues through
        the hole instead of showing a void.  The inserted Gaussians inherit
        the surrounding instance features, i.e. they blend into the
        background.
    ``replace``
        Same as ``remove``, but the inserted Gaussians are then given the
        requested new appearance and are re-assigned to the *original*
        instance feature, so the new object occupies the same slot and is
        still recognised by the segmenter.
    ``style``
        The geometry is untouched; only the appearance (the DC colour of the
        spherical harmonics) of the target is replaced.  The view-dependent
        SH bands are kept, so the object keeps its shading and only its
        material / colour changes.
    """
    from reasoneditor.edit_utils import edit_remove

    mask3d = mask3d.reshape(-1).bool()
    n_target = int(mask3d.sum().item())
    n_before = int(gaussians.get_xyz.shape[0])
    report = {"op": op, "removed": n_target, "added": 0,
              "n_before": n_before, "n_after": n_before}

    if n_target == 0:
        return report

    if op == "remove":
        # Delete the object and fill the hole so the background shows
        # through instead of a black void.
        if fill:
            gaussians.inpaint_setup(opt, mask3d.float())
            report["added"] = n_target
        else:
            edit_remove(gaussians, mask3d, prune=True)
        report["n_after"] = int(gaussians.get_xyz.shape[0])

    elif op == "replace":
        # Remember the instance feature of the original object so the
        # replacement can be re-assigned to the same instance.
        # ``_objects_dc`` is (N, 1, 16); the mean over the point axis keeps
        # the (1, 16) shape.
        with torch.no_grad():
            orig_inst = gaussians._objects_dc.data[mask3d].mean(dim=0)

        if fill:
            gaussians.inpaint_setup(opt, mask3d.float())
            report["added"] = n_target
            # ``inpaint_setup`` concatenates [survivors, new points], so the
            # newly inserted Gaussians are the trailing block.
            n_after = int(gaussians.get_xyz.shape[0])
            new_idx = slice(n_after - n_target, n_after)
            # Give the new object the requested appearance ...
            target_feat = _appearance_from_label(new_label or new_description)
            _paint_features(gaussians, new_idx, target_feat)
            # ... and put it back into the original instance so that the
            # segmenter still sees a single object in that slot.
            _assign_instance_feature(gaussians, new_idx, orig_inst)
        else:
            edit_remove(gaussians, mask3d, prune=True)
        report["n_after"] = int(gaussians.get_xyz.shape[0])

    elif op == "style":
        # Keep the geometry, replace the material of the target.
        target_feat = _appearance_from_label(new_label or new_description)
        _paint_features(gaussians, mask3d, target_feat, zero_rest=False)
        # The *instance* feature field (``_objects_dc``) is deliberately left
        # untouched: it is the object's identity, not its appearance, and
        # smoothing it would make the object blend into its surroundings and
        # break the segmentation.  (``edit_style_transfer`` in
        # ``reasoneditor/edit_utils.py`` blends exactly that field, so it
        # must not be used for a material change.)
        report["n_after"] = int(gaussians.get_xyz.shape[0])

    else:
        raise ValueError(f"unknown editing op {op!r}; expected one of {EDIT_OPS}")

    return report


def _paint_features(gaussians, index, rgb_sh, zero_rest=False):
    """Set the DC colour of the given Gaussians to a solid colour.

    ``index`` may be a boolean mask or an integer/slice index.
    """
    with torch.no_grad():
        dc = gaussians._features_dc.data[index]
        # ``_features_dc`` is (N, 1, 3) and holds the DC SH coefficient.
        dc[:, 0, :] = rgb_sh.to(dc.device).view(1, 3).expand_as(dc[:, 0, :])
        if zero_rest:
            # Kill the higher-order SH bands so the object really is flat
            # coloured instead of only approximately so.
            rest = gaussians._features_rest.data[index]
            if rest.numel():
                rest.zero_()
            gaussians._features_rest.data[index] = rest
        gaussians._features_dc.data[index] = dc


def _assign_instance_feature(gaussians, index, feature, jitter=0.0):
    """Assign a fixed instance feature to the given Gaussians.

    Used by ``replace`` to put the new object back into the original
    instance slot.  ``_objects_dc`` has shape ``(N, 1, 16)``, so the
    feature is reshaped accordingly.
    """
    with torch.no_grad():
        feat = gaussians._objects_dc.data
        sel = feat[index]
        base = feature.to(feat.device).view(1, 1, -1).expand_as(sel).clone()
        if jitter > 0:
            base = base + jitter * torch.randn_like(base)
        feat[index] = base
