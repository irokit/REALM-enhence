"""Reconstructed ``reasoneditor`` package for REALM-Code.

The upstream REALM-Code repository (https://github.com/ChangyueShi/REALM-Code)
imports ``reasoneditor.id_utils`` but never publishes the package, so it is
missing from a fresh clone.  The functions below were reconstructed from the
call sites in ``utils/camera_utils.py`` and ``reason_seg.py`` so that the
project becomes importable and the 3DGS training path runs.

Only the public API that the repository actually relies on is provided:

* :func:`extract_selected_obj_ids`
* :func:`points_inside_convex_hull`
"""
