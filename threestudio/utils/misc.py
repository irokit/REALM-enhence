"""Stand-ins for the ``threestudio.utils.misc`` helpers imported by REALM-Code.

These reproduce the small utilities that ``reason_seg.py`` pulls in.  They are
not exercised by the segmentation pipeline itself, but they keep the module
import graph valid.
"""

import torch


def get_device() -> torch.device:
    """Return the CUDA device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def step_check(step: int, milestones, milestone_step: int = 1000) -> bool:
    """Return ``True`` when ``step`` is a multiple of ``milestone_step``."""
    if step <= 0:
        return False
    if milestones and step in milestones:
        return True
    return step % milestone_step == 0


def dilate_mask(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Binary dilation of a ``(1, 1, H, W)`` or ``(H, W)`` mask."""
    if kernel_size % 2 == 0:
        kernel_size += 1
    mask = mask.float()
    if mask.dim() == 2:
        mask = mask[None, None]
    elif mask.dim() == 3:
        mask = mask[None]

    pad = kernel_size // 2
    dilated = torch.nn.functional.max_pool2d(
        mask, kernel_size=kernel_size, stride=1, padding=pad
    )
    return (dilated > 0.5).float()


def erode_mask(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Binary erosion of a ``(1, 1, H, W)`` or ``(H, W)`` mask."""
    if kernel_size % 2 == 0:
        kernel_size += 1
    mask = mask.float()
    if mask.dim() == 2:
        mask = mask[None, None]
    elif mask.dim() == 3:
        mask = mask[None]

    pad = kernel_size // 2
    eroded = -torch.nn.functional.max_pool2d(
        -mask, kernel_size=kernel_size, stride=1, padding=pad
    )
    return (eroded > 0.5).float()


def fill_closed_areas(mask: torch.Tensor) -> torch.Tensor:
    """Fill holes in a binary mask using a flood fill from the border."""
    import cv2
    import numpy as np

    arr = mask.detach().cpu().numpy()
    if arr.ndim == 4:
        arr = arr[0, 0]
    elif arr.ndim == 3:
        arr = arr[0]

    binary = (arr > 0.5).astype(np.uint8)
    h, w = binary.shape
    flood = binary.copy()
    mask_ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, mask_ff, (0, 0), 1)
    holes = (flood == 0).astype(np.uint8)
    filled = np.logical_or(binary, holes).astype(np.float32)

    out = torch.from_numpy(filled).to(mask.device)
    if mask.dim() == 4:
        return out[None, None]
    if mask.dim() == 3:
        return out[None]
    return out
