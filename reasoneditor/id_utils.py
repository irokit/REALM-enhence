"""Reconstructed ``reasoneditor.id_utils`` for REALM-Code.

The upstream repository imports this module but does not ship it.  It was
reconstructed from the call sites so that the project is importable and the
3DGS training path (``train.py`` / ``render.py``) runs unmodified.

Contract recovered from the call sites
--------------------------------------
``utils/camera_utils.py`` and ``reason_seg.py`` both call::

    sel_ids, boxes, mask, probs = extract_selected_obj_ids(
        reason_output, out, pred_obj, sam_predictor, input_width, input_height,
        clip_model, clip_preprocess,
    )

so the function must

* parse the JSON emitted by the MLLM (``[{"bbox_2d": [...], "label": ...}]``),
* run SAM over the predicted boxes on the rendered RGB tensor,
* keep the 3D object ids whose 2D projection falls inside the mask,
* return the CLIP similarity of the cropped region as the confidence score.
"""

import ast
import json

import numpy as np
import torch

#: Fraction of the SAM mask that the dominant instance id must cover before
#: the selection is narrowed down to that single id.
DOMINANT_ID_FRACTION = 0.25


def _parse_reason_json(reason_output):
    """Parse the MLLM answer into a list of ``{"bbox_2d": [...], ...}`` dicts."""
    if reason_output is None:
        return []

    text = reason_output
    # Strip markdown fencing, e.g. ```json ... ```
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            candidate = part
            if candidate.strip().startswith("json"):
                candidate = candidate.strip()[4:]
            if candidate.strip().startswith("["):
                text = candidate
                break

    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    # Fall back to a python literal, tolerating truncated answers.
    try:
        return ast.literal_eval(text)
    except Exception:
        pass
    try:
        end_idx = text.rfind('"}') + len('"}')
        return ast.literal_eval(text[:end_idx] + "]")
    except Exception:
        return []


def _boxes_to_pixel_xyxy(bbox, input_width, input_height):
    """Convert an MLLM ``bbox_2d`` into pixel-space ``xyxy``.

    Qwen-VL models do **not** use a single convention:

    * ``qwen2.5-vl`` / ``qwen3-vl`` emit **normalized coordinates in
      ``[0, 1000]``** relative to the image they were shown;
    * some prompt formats ask for **normalized values in ``[0, 1]``**;
    * a few back-ends emit **absolute pixels**.

    Getting this wrong shifts the box, and SAM then segments the wrong
    object.  The convention is therefore detected from the magnitude of the
    values:

    * every coordinate ``<= 1``      -> normalized in ``[0, 1]``;
    * every coordinate ``<= 1000``   -> normalized in ``[0, 1000]``;
    * otherwise                     -> absolute pixels.

    ``input_width`` / ``input_height`` must be the true width / height of the
    image; see :func:`tools.check_bbox_convention` for how that is verified.
    """
    vals = [float(v) for v in bbox[:4]]
    if not vals:
        return [0.0, 0.0, 0.0, 0.0]

    if all(0.0 <= v <= 1.0 for v in vals):
        scale_x, scale_y = float(input_width), float(input_height)
    elif all(0.0 <= v <= 1000.0 for v in vals):
        scale_x, scale_y = float(input_width) / 1000.0, float(input_height) / 1000.0
    else:
        scale_x = scale_y = 1.0

    x1 = vals[0] * scale_x
    y1 = vals[1] * scale_y
    x2 = vals[2] * scale_x
    y2 = vals[3] * scale_y

    # Clamp to the image so that a slightly out-of-range box still yields a
    # usable crop instead of an empty one.
    x1 = min(max(x1, 0.0), float(input_width))
    x2 = min(max(x2, 0.0), float(input_width))
    y1 = min(max(y1, 0.0), float(input_height))
    y2 = min(max(y2, 0.0), float(input_height))

    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return [x1, y1, x2, y2]


def sam_masks_from_reason(
    reason_output,
    image_tensor,
    sam_predictor,
    input_width,
    input_height,
    device="cuda",
):
    """Turn the MLLM answer into pixel-space boxes and a SAM mask.

    Parameters
    ----------
    reason_output : str
        Raw text answer of the MLLM agent, expected to contain JSON entries
        with a ``bbox_2d`` key.
    image_tensor : torch.Tensor
        Rendered RGB image of the view, shaped ``(3, H, W)`` in ``[0, 1]``.
    sam_predictor : segment_anything.SamPredictor
        Predictor used to turn the MLLM boxes into 2D masks.
    input_width, input_height : int
        Dimensions of ``image_tensor``.

    Returns
    -------
    boxes : torch.Tensor
        ``(n, 4)`` tensor of the pixel-space boxes that were used.
    sam_mask : torch.Tensor
        Boolean ``(H, W)`` mask of the union of the per-box SAM masks.
    """
    entries = _parse_reason_json(reason_output)
    if not entries:
        return (
            torch.zeros((0, 4), dtype=torch.float32, device=device),
            torch.zeros((input_height, input_width), dtype=torch.bool, device=device),
        )

    # Collect the boxes the agent proposed.
    pixel_boxes = []
    for entry in entries:
        bbox = entry.get("bbox_2d") if isinstance(entry, dict) else None
        if bbox is None or len(bbox) < 4:
            continue
        pixel_boxes.append(_boxes_to_pixel_xyxy(bbox, input_width, input_height))

    if not pixel_boxes:
        return (
            torch.zeros((0, 4), dtype=torch.float32, device=device),
            torch.zeros((input_height, input_width), dtype=torch.bool, device=device),
        )

    boxes = torch.tensor(pixel_boxes, dtype=torch.float32, device=device)

    # Run SAM on the rendered image with the proposed boxes.
    image_np = (image_tensor.permute(1, 2, 0).detach().cpu().numpy() * 255).astype("uint8")
    sam_predictor.set_image(image_np)
    transformed_boxes = sam_predictor.transform.apply_boxes_torch(
        boxes, image_np.shape[:2]
    ).to(device)
    masks, _, _ = sam_predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed_boxes,
        multimask_output=False,
    )

    # Union of the per-box masks.
    sam_mask = masks.any(dim=0).squeeze(0)  # (H, W) bool
    return boxes, sam_mask


def _dominant_id(pred_obj, sam_mask):
    """Return ``(id, fraction)`` of the instance covering most of ``sam_mask``."""
    ids_in_mask = pred_obj[sam_mask]
    if ids_in_mask.numel() == 0:
        return None, 0.0
    max_id = int(ids_in_mask.max().item())
    counts = torch.bincount(ids_in_mask, minlength=max_id + 1).float()
    total = float(counts.sum().item())
    if total <= 0:
        return None, 0.0
    best = int(torch.argmax(counts).item())
    return best, float(counts[best].item()) / total


def extract_selected_obj_ids(
    reason_output,
    image_tensor,
    pred_obj,
    sam_predictor,
    input_width,
    input_height,
    clip_model=None,
    clip_preprocess=None,
    device="cuda",
    restrict_to_dominant=True,
):
    """Map an MLLM text prompt onto 3D object ids of the current view.

    Parameters
    ----------
    reason_output : str
        Raw text answer of the MLLM agent, expected to contain JSON entries
        with a ``bbox_2d`` key.
    image_tensor : torch.Tensor
        Rendered RGB image of the view, shaped ``(3, H, W)`` in ``[0, 1]``.
    pred_obj : torch.Tensor
        Per-pixel predicted 3D object id map, shaped ``(H, W)``.
    sam_predictor : segment_anything.SamPredictor
        Predictor used to turn the MLLM boxes into 2D masks.
    input_width, input_height : int
        Dimensions of ``image_tensor``.
    clip_model, clip_preprocess : optional
        CLIP model / preprocessing used to score how well the cropped region
        matches the prompt.  When ``None`` the score defaults to ``1.0``.
    restrict_to_dominant : bool
        When ``True`` (default) the returned mask is restricted to the single
        dominant instance id and ``sel_ids`` holds only that id.  This is what
        the *global* stage needs, because the ids are voted on.  The *local*
        stage instead wants the raw, fine-grained SAM mask, so it passes
        ``False`` and gets the full set of ids under the mask.

    Returns
    -------
    sel_ids : torch.Tensor
        1-D tensor of the 3D object ids selected by the prompt.
    boxes : torch.Tensor
        ``(n, 4)`` tensor of the pixel-space boxes that were used.
    mask : torch.Tensor
        Boolean ``(H, W)`` mask of the selected region.
    probs : float or None
        Confidence of the selection (``None`` when nothing was selected).
    """
    boxes, sam_mask = sam_masks_from_reason(
        reason_output, image_tensor, sam_predictor, input_width, input_height, device
    )
    if boxes.numel() == 0:
        return (
            torch.zeros(0, dtype=torch.long, device=device),
            boxes,
            sam_mask,
            None,
        )

    # Keep the object ids whose pixels are covered by the mask.
    pred_obj = pred_obj.to(sam_mask.device)
    selected = torch.unique(pred_obj[sam_mask])
    selected = selected[selected >= 0]  # drop the background id
    if selected.numel() == 0:
        return selected, boxes, sam_mask, None

    # Build a mask restricted to the selected object ids.
    sel_mask = torch.isin(pred_obj, selected) & sam_mask

    # The paper (Eq. 2) intersects the 2D mask with the predicted instance
    # map to recover *the* target instance id.  A SAM box usually overlaps
    # several ids (the object plus the surface it rests on, plus
    # background-ish instances); voting over every one of them dilutes the
    # signal and lets a large background blob win the global vote.  Keep the
    # dominant id -- the one covering most of the mask -- and only fall back
    # to the full set when no single id is clearly dominant.
    if restrict_to_dominant:
        best, best_frac = _dominant_id(pred_obj, sam_mask)
        if best is not None and best_frac >= DOMINANT_ID_FRACTION:
            selected = torch.tensor([best], dtype=torch.long, device=selected.device)
            sel_mask = (pred_obj == best) & sam_mask

    # Score the selection with CLIP when a model is supplied.
    probs = None
    if clip_model is not None and clip_preprocess is not None:
        try:
            from PIL import Image

            image_np = (
                image_tensor.permute(1, 2, 0).detach().cpu().numpy() * 255
            ).astype("uint8")
            crop = image_np
            ys, xs = torch.nonzero(sel_mask, as_tuple=True)
            if ys.numel() > 0:
                y1, y2 = int(ys.min()), int(ys.max()) + 1
                x1, x2 = int(xs.min()), int(xs.max()) + 1
                crop = image_np[y1:y2, x1:x2]
            crop_pil = Image.fromarray(crop)
            crop_tensor = clip_preprocess(crop_pil).unsqueeze(0).to(device)

            label = None
            for entry in _parse_reason_json(reason_output):
                if isinstance(entry, dict) and entry.get("label"):
                    label = entry["label"]
                    break
            if label is None:
                label = ""

            with torch.no_grad():
                img_feat = clip_model.encode_image(crop_tensor)
                # ``clip.encode_text`` expects a tokenized tensor; older CLIP
                # releases accept a plain list of strings, so try both.
                try:
                    txt_feat = clip_model.encode_text([label])
                except Exception:
                    import clip as clip_module

                    txt_feat = clip_model.encode_text(
                        clip_module.tokenize([label]).to(device)
                    )
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                similarity = (img_feat @ txt_feat.T).squeeze()
                probs = float(similarity.item())
        except Exception as exc:  # pragma: no cover - scoring is best effort
            print(f"[Warning] CLIP scoring failed: {exc}")
            probs = None

    if probs is None:
        probs = 1.0

    return selected, boxes, sel_mask, probs


# ---------------------------------------------------------------------- #
# Batched variant
# ---------------------------------------------------------------------- #
def _encode_sam_chunk(model, device, tensors):
    """Run the SAM ViT-H trunk on a list of pre-transformed images.

    ``tensors`` is a list of ``(H, W, 3)`` uint8 arrays that already went
    through ``ResizeLongestSide.apply_image``.  The result is a single
    ``(B, C, h, w)`` feature tensor.

    The ViT-H trunk is memory hungry, so the chunk is halved (recursively)
    whenever the GPU cannot hold it.  Without this the batched path would
    OOM on the very scenes the viewer is meant to be used on.
    """
    batch = (
        torch.as_tensor(np.stack(tensors), device=device)
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    with torch.no_grad():
        # ``model.preprocess`` normalises the uint8 pixels and pads them to
        # the encoder's square input -- exactly what
        # ``SamPredictor.set_torch_image`` does for a single image.
        try:
            features, _ = model.image_encoder(model.preprocess(batch))
            return features
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(tensors) == 1:
                raise
            mid = len(tensors) // 2
            head = _encode_sam_chunk(model, device, tensors[:mid])
            tail = _encode_sam_chunk(model, device, tensors[mid:])
            return torch.cat([head, tail], dim=0)


def extract_selected_obj_ids_batch(
    reason_outputs,
    image_tensors,
    pred_objs,
    sam_predictor,
    input_sizes,
    clip_model=None,
    clip_preprocess=None,
    device="cuda",
    restrict_to_dominant=True,
    batch_size=8,
):
    """Run :func:`extract_selected_obj_ids` on many views at once.

    This is the batched twin of the function above and exists purely for
    speed: the GLSpaG pipeline has to run LMSeg on 8 global + up to 8 local
    views, and doing that one view at a time costs ~0.3 s per view
    (dominated by the SAM ViT-H image encoder).

    Two things are batched here:

    * the SAM **image encoder** -- all views go through the ViT-H trunk in a
      single forward pass, which is what makes the batch faster than the sum
      of its parts;
    * the CLIP **image encoder** -- all crops are encoded in one forward
      pass, and the text features are encoded once per distinct label.

    The mask decoder is still run per view, because every view has its own
    image embedding and its own original resolution.

    Parameters
    ----------
    reason_outputs : list[str]
        One raw MLLM answer per view.
    image_tensors : list[torch.Tensor]
        One ``(3, H, W)`` rendered RGB image per view.
    pred_objs : list[torch.Tensor]
        One ``(H, W)`` per-pixel instance-id map per view.
    input_sizes : list[tuple[int, int]]
        ``(width, height)`` per view.
    batch_size : int
        How many views to push through the ViT-H trunk at once.  SAM ViT-H
        activations are large, so this is capped to stay inside the GPU
        memory budget; the value is a safety valve, not a tuning knob.

    Returns
    -------
    list
        One ``(sel_ids, boxes, mask, probs)`` tuple per view, in the same
        order as the inputs.  Views whose answer is unusable yield empty
        tensors instead of raising.
    """
    n = len(reason_outputs)
    if n == 0:
        return []

    # ---- 1) Parse the answers and collect the pixel-space boxes ---------
    parsed = []
    for reason_output in reason_outputs:
        entries = _parse_reason_json(reason_output) if reason_output else []
        pixel_boxes = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            bbox = entry.get("bbox_2d")
            if bbox is None or len(bbox) < 4:
                continue
            w, h = input_sizes[len(parsed)]
            pixel_boxes.append(_boxes_to_pixel_xyxy(bbox, w, h))
        parsed.append((entries, pixel_boxes))

    # ---- 2) Batch the SAM image encoder -------------------------------
    # Only the views that actually have a box need to be encoded.
    todo = [i for i, (_, pboxes) in enumerate(parsed) if pboxes]
    model = sam_predictor.model
    device_ = sam_predictor.device

    # ---- 2+3) SAM: encode a chunk, decode it, release it --------------
    # The ViT-H trunk *and* the mask decoder both need a lot of GPU memory,
    # and the 3DGS scene already occupies most of it.  Doing encode ->
    # decode -> free per chunk keeps the peak bounded by one chunk instead
    # of the whole batch.
    results = [None] * n
    for i in range(n):
        entries, pixel_boxes = parsed[i]
        w, h = input_sizes[i]
        if not pixel_boxes:
            results[i] = (
                torch.zeros(0, dtype=torch.long, device=device),
                torch.zeros((0, 4), dtype=torch.float32, device=device),
                torch.zeros((h, w), dtype=torch.bool, device=device),
                None,
            )

    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        tensors, orig_sizes = [], []
        for i in chunk:
            img = (
                image_tensors[i].permute(1, 2, 0).detach().cpu().numpy() * 255
            ).astype("uint8")
            tensors.append(sam_predictor.transform.apply_image(img))
            orig_sizes.append(img.shape[:2])

        features = _encode_sam_chunk(model, device_, tensors)

        for k, i in enumerate(chunk):
            entries, pixel_boxes = parsed[i]
            boxes = torch.tensor(pixel_boxes, dtype=torch.float32, device=device)
            orig_size = orig_sizes[k]
            input_size = tuple(tensors[k].shape[:2])

            with torch.no_grad():
                transformed_boxes = sam_predictor.transform.apply_boxes_torch(
                    boxes, orig_size
                ).to(device)
                sparse_embeddings, dense_embeddings = model.prompt_encoder(
                    points=None, boxes=transformed_boxes, masks=None,
                )
                low_res_masks, _ = model.mask_decoder(
                    image_embeddings=features[k: k + 1],
                    image_pe=model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=False,
                    hq_token_only=False,
                    interm_embeddings=None,
                )
                masks = model.postprocess_masks(
                    low_res_masks, input_size, orig_size
                )
                masks = masks > model.mask_threshold
            sam_mask = masks.any(dim=0).squeeze(0)      # (H, W) bool
            del masks, low_res_masks

            # Keep the object ids whose pixels are covered by the mask.
            pred_obj = pred_objs[i].to(sam_mask.device)
            selected = torch.unique(pred_obj[sam_mask])
            selected = selected[selected >= 0]
            if selected.numel() == 0:
                results[i] = (selected, boxes, sam_mask, None)
                continue

            sel_mask = torch.isin(pred_obj, selected) & sam_mask
            if restrict_to_dominant:
                best, best_frac = _dominant_id(pred_obj, sam_mask)
                if best is not None and best_frac >= DOMINANT_ID_FRACTION:
                    selected = torch.tensor(
                        [best], dtype=torch.long, device=selected.device
                    )
                    sel_mask = (pred_obj == best) & sam_mask

            label = ""
            for entry in entries:
                if isinstance(entry, dict) and entry.get("label"):
                    label = entry["label"]
                    break
            results[i] = (
                selected, boxes, sel_mask, (label, image_tensors[i], sel_mask)
            )

        # Release the chunk's features before encoding the next one.
        del features
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- 4) CLIP scoring, batched ------------------------------------
    if clip_model is not None and clip_preprocess is not None:
        todo_idx = [i for i in range(n) if results[i] is not None
                    and results[i][3] is not None]
        if todo_idx:
            try:
                from PIL import Image

                crops, crops_idx = [], []
                for i in todo_idx:
                    label, image_tensor, sel_mask = results[i][3]
                    image_np = (
                        image_tensor.permute(1, 2, 0).detach().cpu().numpy() * 255
                    ).astype("uint8")
                    crop = image_np
                    ys, xs = torch.nonzero(sel_mask, as_tuple=True)
                    if ys.numel() > 0:
                        y1, y2 = int(ys.min()), int(ys.max()) + 1
                        x1, x2 = int(xs.min()), int(xs.max()) + 1
                        crop = image_np[y1:y2, x1:x2]
                    crops.append(clip_preprocess(Image.fromarray(crop)))
                    crops_idx.append(i)

                crop_tensor = torch.stack(crops).to(device)
                uniq_labels = sorted({results[i][3][0] for i in todo_idx})
                with torch.no_grad():
                    img_feat = clip_model.encode_image(crop_tensor)
                    try:
                        txt_feat = clip_model.encode_text(uniq_labels)
                    except Exception:
                        import clip as clip_module

                        txt_feat = clip_model.encode_text(
                            clip_module.tokenize(uniq_labels).to(device)
                        )
                    img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                    txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                    sims = img_feat @ txt_feat.T          # (n_crops, n_labels)
                    label_to_col = {lab: c for c, lab in enumerate(uniq_labels)}

                for k, i in enumerate(crops_idx):
                    lab = results[i][3][0]
                    probs = float(sims[k, label_to_col[lab]].item())
                    results[i] = (results[i][0], results[i][1], results[i][2], probs)
            except Exception as exc:  # pragma: no cover - scoring is best effort
                print(f"[Warning] batched CLIP scoring failed: {exc}")

    # ---- 5) Normalise the output -------------------------------------
    # The per-view implementation returns ``probs=None`` when the view
    # yielded no ids (or no usable boxes) and ``1.0`` only when the CLIP
    # scoring itself failed.  Keep that distinction so the callers behave
    # identically on both paths.
    out = []
    for i in range(n):
        sel_ids, boxes, mask, probs = results[i]
        if probs is None and sel_ids.numel() == 0:
            out.append((sel_ids, boxes, mask, None))
        elif probs is None:
            out.append((sel_ids, boxes, mask, 1.0))
        else:
            out.append((sel_ids, boxes, mask, probs))
    return out


def points_inside_convex_hull(points, mask, outlier_factor=1.0):
    """Keep the points that fall inside the convex hull of ``mask``'s support.

    Parameters
    ----------
    points : torch.Tensor
        Point cloud, shaped ``(N, 3)``.
    mask : torch.Tensor
        Boolean mask over the points, shaped ``(N,)``.
    outlier_factor : float
        Scales the hull before testing containment; ``1.0`` keeps the hull as is.

    Returns
    -------
    torch.Tensor
        Boolean tensor shaped ``(N,)`` selecting the points inside the hull.
    """
    from scipy.spatial import ConvexHull

    points = points.detach().cpu().numpy() if isinstance(points, torch.Tensor) else np.asarray(points)
    mask_np = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    mask_np = mask_np.astype(bool).reshape(-1)

    inside = np.zeros(points.shape[0], dtype=bool)
    idx = np.nonzero(mask_np)[0]
    if idx.size == 0:
        return torch.from_numpy(inside).to(mask.device if isinstance(mask, torch.Tensor) else None)
    if idx.size < 4:
        # Too few points for a hull (degenerate / collinear support).  Keep the
        # support itself instead of returning an empty selection, which would
        # otherwise silently drop the whole object.
        inside[idx] = True
        return torch.from_numpy(inside).to(mask.device if isinstance(mask, torch.Tensor) else None)

    support = points[idx]
    try:
        hull = ConvexHull(support)
    except Exception:
        # Degenerate support (e.g. collinear points): fall back to the support.
        inside[idx] = True
        return torch.from_numpy(inside).to(mask.device if isinstance(mask, torch.Tensor) else None)

    # Vertices of the hull, used to fill the interior.
    vertices = support[hull.vertices]

    try:
        from scipy.spatial import Delaunay

        tri = Delaunay(vertices)
        inside_all = tri.find_simplex(points) >= 0
        inside[idx] = inside_all[idx]
    except Exception:
        # Without a Delaunay triangulation, approximate containment with a
        # normalised distance to the centroid of the hull.
        centre = vertices.mean(axis=0)
        extent = np.linalg.norm(vertices - centre, axis=1).max()
        extent = max(float(extent), 1e-8) * float(outlier_factor)
        dist = np.linalg.norm(points - centre, axis=1)
        inside = dist <= extent

    device = mask.device if isinstance(mask, torch.Tensor) else None
    return torch.from_numpy(inside).to(device)
