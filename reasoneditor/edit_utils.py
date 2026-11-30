"""Reconstructed ``reasoneditor.edit_utils`` for REALM-Code.

The upstream repository imports these helpers but never publishes the package
and never calls the functions in the shipped code path (the optional
``guidance.EditGuidance`` stage is commented out in ``reason_seg.py``).  They
were reconstructed to keep the import graph valid and to provide the editing
operations described in the REALM paper.

All three helpers operate on a 3D Gaussian model:

* :func:`edit_remove`    -- delete the gaussians belonging to the selected objects
* :func:`edit_replace`   -- remove the selection and inpaint the freed space
* :func:`edit_style_transfer` -- blend the selection towards a new appearance
"""

import torch


def _select_gaussians(gaussians, mask):
    """Return the boolean selection over gaussians for a ``(N,)`` mask."""
    if mask is None:
        return None
    if not torch.is_tensor(mask):
        mask = torch.as_tensor(mask)
    mask = mask.reshape(-1).bool()

    xyz = getattr(gaussians, "_xyz", None)
    if xyz is None:
        raise AttributeError("gaussians object does not expose _xyz")
    if mask.numel() != xyz.shape[0]:
        raise ValueError(
            f"mask has {mask.numel()} entries but the model has {xyz.shape[0]} gaussians"
        )
    return mask.to(device=xyz.device)


def edit_remove(gaussians, mask, prune: bool = True):
    """Remove the gaussians selected by ``mask`` from the model.

    Parameters
    ----------
    gaussians : GaussianModel
        The model to modify in place.
    mask : torch.Tensor
        Boolean ``(N,)`` tensor marking the gaussians to delete.
    prune : bool
        When ``True`` the densification bookkeeping is updated so that the
        removed points are not re-grown.

    Returns
    -------
    int
        The number of gaussians that were removed.
    """
    sel = _select_gaussians(gaussians, mask)
    if sel is None:
        return 0

    n_before = gaussians.get_xyz.shape[0]
    keep = ~sel
    n_removed = int((~keep).sum().item())
    if n_removed == 0:
        return 0

    # Remove the selected gaussians from every per-point attribute.
    for attr in (
        "_xyz",
        "_features_dc",
        "_scaling",
        "_rotation",
        "_opacity",
        "_objects_dc",
        "_mask3d",
    ):
        tensor = getattr(gaussians, attr, None)
        if tensor is None:
            continue
        setattr(gaussians, attr, tensor[keep])

    # ``_features_rest`` is empty for the 16-dim feature field but handle it.
    rest = getattr(gaussians, "_features_rest", None)
    if rest is not None and rest.numel() > 0:
        gaussians._features_rest = rest[keep]

    if prune:
        # Keep the max-radii bookkeeping consistent with the new point count.
        max_radii = getattr(gaussians, "max_radii2D", None)
        if max_radii is not None and max_radii.numel() == n_before:
            gaussians.max_radii2D = max_radii[keep]

    return n_removed


def edit_replace(gaussians, mask, inpaint_fn=None):
    """Replace the selected objects, optionally inpainting the freed region.

    Parameters
    ----------
    gaussians : GaussianModel
        The model to modify in place.
    mask : torch.Tensor
        Boolean ``(N,)`` tensor marking the gaussians to replace.
    inpaint_fn : callable, optional
        Called as ``inpaint_fn(gaussians, mask)`` and expected to fill the
        removed region.  When omitted the objects are only removed.

    Returns
    -------
    int
        The number of gaussians that were removed.
    """
    removed = edit_remove(gaussians, mask, prune=True)

    if inpaint_fn is not None:
        inpaint_fn(gaussians, mask)

    return removed


def edit_style_transfer(gaussians, mask, style_feature=None, alpha: float = 0.5):
    """Blend the selected gaussians towards a new appearance.

    Parameters
    ----------
    gaussians : GaussianModel
        The model to modify in place.
    mask : torch.Tensor
        Boolean ``(N,)`` tensor marking the gaussians to restyle.
    style_feature : torch.Tensor, optional
        Target feature of shape ``(D,)`` or ``(N, D)``.  When omitted the mean
        feature of the selection is used, which smooths the selection towards
        its own appearance.
    alpha : float
        Blend factor in ``[0, 1]``; ``0`` keeps the original appearance.

    Returns
    -------
    torch.Tensor
        The feature tensor after the blend.
    """
    sel = _select_gaussians(gaussians, mask)
    if sel is None:
        return getattr(gaussians, "_objects_dc", None)

    features = getattr(gaussians, "_objects_dc", None)
    if features is None:
        raise AttributeError("gaussians object does not expose _objects_dc")

    if style_feature is None:
        target = features[sel].mean(dim=0, keepdim=True)
    else:
        target = torch.as_tensor(style_feature, device=features.device, dtype=features.dtype)
        if target.dim() == 1:
            target = target[None, :]

    alpha = float(min(max(alpha, 0.0), 1.0))
    # ``features`` is an ``nn.Parameter``, so an in-place assignment on a
    # slice raises "a leaf Variable that requires grad is being used in an
    # in-place operation".  The blend is computed under ``no_grad`` and the
    # result is written back through the parameter's ``.data``.
    with torch.no_grad():
        blended = (1.0 - alpha) * features[sel] + alpha * target.expand_as(features[sel])
        features.data[sel] = blended

    return features
