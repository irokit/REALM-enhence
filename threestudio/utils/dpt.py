"""Shim for ``threestudio.utils.dpt`` used by REALM-Code's ``reason_seg.py``.

The DPT (dense prediction transformer) depth estimator is imported but never
instantiated by REALM's segmentation pipeline, so only the class symbol needs
to exist for the import graph to resolve.
"""

import torch.nn as nn


class DPT(nn.Module):
    """Placeholder for threestudio's DPT depth estimator.

    Instantiating this class raises, since the real implementation (and its
    pretrained weights) are not part of REALM-Code.
    """

    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError(
            "The real threestudio DPT module is required for depth estimation; "
            "install the upstream threestudio project to enable it."
        )

    def forward(self, *args, **kwargs):  # pragma: no cover - never reached
        raise NotImplementedError
