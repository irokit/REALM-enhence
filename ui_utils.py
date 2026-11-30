"""Minimal ``ui_utils`` compatibility shim for REALM-Code.

``reason_seg.py`` contains a bare ``import ui_utils`` but never references any
attribute of it, so the module only needs to exist for the import graph to
resolve.  The helpers below cover the small set of interactive/UI utilities a
3D-Gaussian-splatting viewer typically exposes, so that the module is useful
rather than an empty placeholder.
"""

import os

import numpy as np


def load_image(path, device="cuda"):
    """Load an image from disk as a float tensor in ``[0, 1]``."""
    import torch
    from PIL import Image

    img = Image.open(path).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def save_image(tensor, path):
    """Save a ``(1, 3, H, W)`` / ``(3, H, W)`` tensor as an image file."""
    import torch
    from PIL import Image

    if tensor.dim() == 4:
        tensor = tensor[0]
    arr = (tensor.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(arr.transpose(1, 2, 0)).save(path)


def list_images(folder, extensions=(".png", ".jpg", ".jpeg")):
    """List image files inside ``folder``, sorted by name."""
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(extensions)
    )


def mkdir_p(path):
    """Create ``path`` (and parents) if it does not exist yet."""
    os.makedirs(path, exist_ok=True)
    return path
