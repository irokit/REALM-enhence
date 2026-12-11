"""Interactive viewer / reasoning UI for a trained REALM model.

The upstream repository ships **no interactive front-end**: ``ui_utils.py`` is
a stub that is never called, and every entry point (``train.py``,
``render.py``, ``reason_seg.py``) is a batch CLI script.  This module adds a
small local web UI on top of the trained 3DGS feature field so that the
scene can actually be *inspected* and *queried*.

The query path follows the paper's method exactly (Sec. 3.2, LMSeg): the
**MLLM** (``qwen3-vl-plus`` via DashScope, or Moonshot's Kimi) is asked for a
bounding box, **SAM** turns that box into a 2D mask, and the mask is mapped
onto 3D object ids with the *exact* upstream logic
(``reasoneditor.id_utils.extract_selected_obj_ids``) before being scored with
CLIP.  Requires ``DASHSCOPE_API_KEY`` (or ``MOONSHOT_API_KEY``).

Usage:
    python viewer.py -m output/lerf/figurines --port 7860
"""
import argparse
import base64
import io
import json
import os
import sys
import threading

import numpy as np
import torch
from argparse import ArgumentParser
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from scene import Scene  # noqa: E402
from gaussian_renderer import GaussianModel, render, render_mask  # noqa: E402


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def to_png_bytes(img: Image.Image) -> str:
    """Encode a PIL image as a base64 data-URI."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def to_jpeg_bytes(img: Image.Image, quality: int = 85) -> str:
    """Encode a PIL image as a base64 JPEG data-URI.

    PNG encoding of a 480x369 frame costs ~72 ms, which dominates the
    orbit-camera latency (the actual GPU render is only ~2.5 ms).  JPEG
    encodes the same frame in ~0.6 ms, so the interactive path uses this.
    """
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def to_np(tensor: torch.Tensor) -> np.ndarray:
    """(3, H, W) float tensor in [0, 1] -> (H, W, 3) uint8 array."""
    return (tensor.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    return Image.fromarray(to_np(tensor))


class _SubsetGaussians:
    """Read-only view of a subset of a ``GaussianModel``.

    The object inspector renders *only* the selected Gaussians.  Instead of
    rasterising the whole scene with the opacity of everything else zeroed
    (which still pays for every Gaussian), this exposes just the indexed
    tensors with the same interface ``gaussian_renderer.render`` expects.
    """

    def __init__(self, pc, indices):
        self._pc = pc
        self._idx = indices
        self.active_sh_degree = pc.active_sh_degree
        self.max_sh_degree = pc.max_sh_degree

    @property
    def get_xyz(self):
        return self._pc.get_xyz[self._idx]

    @property
    def get_features(self):
        return self._pc.get_features[self._idx]

    @property
    def get_scaling(self):
        return self._pc.get_scaling[self._idx]

    @property
    def get_rotation(self):
        return self._pc.get_rotation[self._idx]

    @property
    def get_opacity(self):
        return self._pc.get_opacity[self._idx]

    @property
    def get_objects(self):
        return self._pc.get_objects[self._idx]

    def get_covariance(self, scaling_modifier=1):
        return self._pc.covariance_activation(
            self.get_scaling, scaling_modifier, self._pc._rotation[self._idx])


# --------------------------------------------------------------------------- #
# language helpers
# --------------------------------------------------------------------------- #
#: Unicode ranges that contain CJK ideographs (and the CJK punctuation that
#: usually surrounds them).  A query that contains any of these is treated as
#: a Chinese query.
_CJK_RANGES = (
    (0x4E00, 0x9FFF),    # CJK Unified Ideographs
    (0x3400, 0x4DBF),    # CJK Extension A
    (0xF900, 0xFAFF),    # CJK Compatibility Ideographs
    (0x3000, 0x303F),    # CJK symbols and punctuation
    (0xFF00, 0xFF65),    # Full-width forms
)


def contains_chinese(text: str) -> bool:
    """Return ``True`` when ``text`` contains CJK characters."""
    if not text:
        return False
    for ch in text:
        cp = ord(ch)
        for lo, hi in _CJK_RANGES:
            if lo <= cp <= hi:
                return True
    return False


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix of ``angle`` radians around ``axis``."""
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3)
    axis = axis / n
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C,     x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C,     y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float64)


def overlay_mask(rgb: Image.Image, mask: np.ndarray, color=(255, 40, 40)) -> Image.Image:
    """Blend a binary mask onto an RGB image."""
    out = np.array(rgb).astype(np.float32)
    m = mask > 0
    col = np.array(color, dtype=np.float32)
    out[m] = 0.55 * out[m] + 0.45 * col
    return Image.fromarray(out.astype(np.uint8))


def _clip_tokenize(texts):
    """Tokenize text for CLIP, tolerating both the old and new CLIP APIs."""
    import clip as clip_module

    try:
        return clip_module.tokenize(texts)
    except Exception:
        return clip_module.tokenize(texts, truncate=True)


# --------------------------------------------------------------------------- #
# the viewer
# --------------------------------------------------------------------------- #
class RealmViewer:
    """Holds the trained model and answers text queries in 3D."""

    def __init__(self, dataset, pipeline):
        self.device = "cuda"

        self.dataset = dataset
        self.pipeline = pipeline

        gaussians = GaussianModel(dataset.sh_degree)
        self.scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
        self.gaussians = gaussians

        num_classes = dataset.num_classes
        self.classifier = torch.nn.Conv2d(gaussians.num_objects, num_classes, kernel_size=1).cuda()
        ckpt = os.path.join(
            dataset.model_path, "point_cloud", f"iteration_{self.scene.loaded_iter}", "classifier.pth"
        )
        self.classifier.load_state_dict(torch.load(ckpt))
        self.classifier.eval()

        bg = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        self.background = torch.tensor(bg, dtype=torch.float32, device="cuda")

        self.views = self.scene.getTrainCameras() + self.scene.getTestCameras()
        self.current_view_idx = 0

        # ------------------------------------------------------------- #
        # Free-orbit camera frame
        # ------------------------------------------------------------- #
        # The orbit camera must use the *same* convention as the captured
        # cameras, otherwise the scene appears rotated/tilted in a strange
        # way.  In this repo the world-to-view matrix ``V`` is stored
        # transposed, so the camera axes in world are the ROWS of
        # ``V[:3, :3]``:
        #     row0 = camera right, row1 = camera up, row2 = camera backward.
        self._init_orbit_frame()

        self._sam = None
        self._sam_predictor = None
        self._clip = None
        self._reason_model = None

        # The 3D mask that is currently highlighted (paper Eq. 6).  It is a
        # per-Gaussian 0/1 vector; the free-orbit camera renders it so the
        # user can fly around the object and inspect its true 3D extent.
        self._active_mask3d = None
        self._active_ids = []
        # The refined mask produced by the GLSpaG local stage (paper Eq. 8).
        self._last_mask3d = None
        # Whether to drop spatially detached fragments of the 3D mask.
        self.prune_masks = True
        # Fragment-cleanup method used by prune_mask_components():
        #   "off"      – no cleaning
        #   "scale"    – ① scale-aware connectivity (centre distance vs. the
        #                two Gaussians' own extents)
        #   "adaptive" – ② connectivity radius derived from the mask's own
        #                kNN distances (density-adaptive)
        #   "bridge"   – ③ fixed-radius connectivity, but components separated by
        #                only 1–2 non-mask "bridge" Gaussians are merged back
        # Kept as a mode (not just a bool) so the UI can A/B-compare the
        # methods on the same selection.
        self.prune_mode = "scale"
        # Confidence threshold applied to the class softmax when building a
        # 3D mask (paper Eq. 6 uses argmax, i.e. an implicit 0.5 cut).  The
        # viewer exposes it as a slider so the mask's confidence range can be
        # tuned live.
        self.mask_threshold = 0.5
        # How many MLLM requests may be in flight at once.  The GLSpaG
        # pipeline issues 8 global + up to 8 local requests; they are
        # network-bound, so running them concurrently is what removes the
        # latency.
        self.mllm_max_workers = int(os.getenv("REALM_MLLM_WORKERS", "8"))
        # How many views go through the SAM ViT-H trunk at once.  SAM's
        # activations are large, so this is deliberately conservative.
        self.sam_batch_size = int(os.getenv("REALM_SAM_BATCH", "2"))

        print(f"[viewer] loaded {len(self.views)} views "
              f"({len(self.scene.getTrainCameras())} train / "
              f"{len(self.scene.getTestCameras())} test)")

    def _init_orbit_frame(self):
        """Derive the orbit pivot / up / forward axes from the captured cameras.

        Conventions (verified numerically against the real cameras, see
        ``REPRODUCTION_REPORT.md`` §6.2.4):

        The stored ``world_view_transform`` ``S`` (a 4x4 matrix) satisfies

            ``S[:3, :3] = R``   rows of ``R`` are the camera axes in world:
                                row0 = image +x, row1 = image +y (down),
                                row2 = the optical axis (camera -> scene).
            ``S[3, :3] = T``   with ``T = -R^T @ C`` where ``C`` is the
                                camera centre.

        A camera space point is ``R @ X + T``, and the rasteriser keeps points
        with ``z_cam = (R @ (X - C))[2] > 0`` (the projection matrix uses
        ``z_sign = +1``).  Consequently **row2 is the forward direction** and
        the camera looks *along* ``+row2``.

        * ``scene_pivot`` -- the 3D point the orbit rotates around.  It is the
          median of the dense, opaque Gaussians, i.e. the centre of the
          reconstructed object itself, not an average of camera centres (which
          is meaningless for an arc capture) and not the least-squares optical
          ray intersection (which is dominated by the background wall/table and
          sits noticeably above the figurines).

        The orbit is a **rigid-body rotation of the captured camera** around
        that pivot (see :meth:`render_orbit`), so no separate "mean camera
        basis" is needed any more: the initial orbit pose is *exactly* the
        pose of the RGB render, and the scene keeps turning around the object
        like a normal turntable.
        """
        centres = []
        for cam in self.views:
            centres.append(cam.camera_center.cpu().numpy())
        centres = np.stack(centres)                # (N, 3)

        # ---- pivot: centre of the reconstructed object ----
        pivot = self._estimate_object_centre()
        self.scene_pivot = pivot

        # ---- radius: distance from the pivot to the captured cameras ----
        dists = np.linalg.norm(centres - pivot, axis=1)
        self.orbit_radius = float(dists.mean())

        # Legacy alias kept for the report / API.
        self.scene_centre = centres.mean(axis=0)

        # ``scene_up`` / ``scene_forward`` / ``scene_right`` are kept for
        # backwards compatibility with older reports; the orbit camera no
        # longer uses them (it rotates the captured camera directly).
        right, down, forward = self._reference_basis(self.current_view_idx)
        self.scene_up = -down
        self.scene_forward = forward
        self.scene_right = right

        print(f"[viewer] orbit pivot={np.round(pivot, 3).tolist()} "
              f"radius={self.orbit_radius:.3f}")

    def _reference_basis(self, view_idx: int):
        """Rows of the world-to-camera rotation of a captured camera.

        Returns ``(right, down, forward)`` as unit vectors in world space.
        """
        cam = self.views[view_idx]
        V = cam.world_view_transform.transpose(0, 1).cpu().numpy()
        R = V[:3, :3]
        return (R[0] / np.linalg.norm(R[0]),
                R[1] / np.linalg.norm(R[1]),
                R[2] / np.linalg.norm(R[2]))

    def _estimate_object_centre(self):
        """Median position of the dense, opaque Gaussians == the object centre.

        The reconstruction contains a large, sparse background (table + wall)
        and a few stray "floaters".  Those have low opacity and/or a large
        scale, so filtering on ``opacity`` and ``scale`` isolates the actual
        foreground object.  The median (rather than the mean) is used because
        it is robust against the remaining outliers.
        """
        xyz = self.gaussians.get_xyz.detach().cpu().numpy()
        opacity = self.gaussians.get_opacity.detach().cpu().numpy().ravel()
        scaling = self.gaussians.get_scaling.detach().cpu().numpy()
        radius = np.linalg.norm(scaling, axis=1)

        # Keep the dense, confident part of the reconstruction.
        keep = (opacity > 0.3) & (radius < np.percentile(radius, 50))
        if keep.sum() < 100:                       # fall back to everything
            keep = opacity > 0.1
        if keep.sum() < 100:
            keep = np.ones(len(xyz), dtype=bool)

        return np.median(xyz[keep], axis=0)

    # ------------------------------------------------------------------ #
    # lazy-loaded heavy models
    # ------------------------------------------------------------------ #
    @property
    def sam_predictor(self):
        if self._sam_predictor is None:
            from segment_anything import sam_model_registry, SamPredictor

            ckpt = os.environ.get(
                "SAM_CHECKPOINT",
                os.path.join(REPO_ROOT, "ext", "sam_checkpoints", "sam_vit_h_4b8939.pth"),
            )
            sam = sam_model_registry["vit_h"](checkpoint=ckpt)
            sam.to(device=self.device)
            self._sam_predictor = SamPredictor(sam)
            print("[viewer] SAM ViT-H ready")
        return self._sam_predictor

    @property
    def clip(self):
        if self._clip is None:
            import clip
            self._clip = clip.load("ViT-B/32", device=self.device)
            print("[viewer] CLIP ViT-B/32 ready")
        return self._clip

    @property
    def reason_model(self):
        if self._reason_model is None:
            from utils.reason_utils import ReasonModelAPI, KIMIAPI

            if os.getenv("MOONSHOT_API_KEY") and os.getenv("REALM_ENGINE_FORCE_KIMI"):
                self._reason_model = KIMIAPI()
            else:
                self._reason_model = ReasonModelAPI()
            self._reason_model.sys_prompt = (
                'I am working on a task that involves finding an object within a scene. '
                'You are a helpful assistant. I will provide an implicit description of the '
                'editing intention, and your task is to identify and outline the most appropriate '
                'region containing the target object. Then, generate a label for the original '
                'object and provide a clear, explicit description of the new style that will '
                'replace it. Your output must strictly follow the JSON format (Strictly follow, '
                'very important!!!): [{"bbox_2d": [x1, y1, x2, y2], "label": "...", '
                '"explanation":"..."}] The bbox_2d must be a list of FOUR numeric values..'
                'You should only include one single dict in the list. The value in the dict should '
                'not be empty. Any reasoning process or explanation should only appear in the '
                '"explanation" field. The "label" should specify the object. The "label" MUST '
                'be written in English, using lowercase English words only, even when the query '
                'or the image content is in another language (e.g. "green toy chair", never '
                '"绿色玩具椅子"). The "explanation" may be written in any language. For example, given '
                'the prompt "Where is the fruit that is yellow", you should return the bounding '
                'box of the banana, set "label": "banana", and explain your reasoning process in '
                '"explanation".'
            )
            print("[viewer] MLLM agent ready")
        return self._reason_model

    # ------------------------------------------------------------------ #
    # rendering
    # ------------------------------------------------------------------ #
    def render_view(self, view_idx: int):
        view = self.views[view_idx]
        with torch.no_grad():
            out = render(view, self.gaussians, self.pipeline, self.background)
        pred_obj = torch.argmax(self.classifier(out["render_object"]), dim=0)
        return view, out, pred_obj

    def _orbit_camera(self, view_idx: int):
        """Return ``(R_c2w, C)`` of the captured camera ``view_idx``.

        ``R_c2w`` has the columns (right, down, forward) expressed in world
        coordinates and ``C`` is the camera centre.  This is the *exact* pose
        used by the RGB render, so the interactive camera can start from it
        without any re-derivation.
        """
        cam = self.views[view_idx]
        V = cam.world_view_transform.transpose(0, 1).cpu().numpy()
        R_w2c = V[:3, :3]
        t = V[:3, 3]
        C = -R_w2c.T @ t
        return R_w2c.T.copy(), C

    def render_orbit(self, yaw: float, pitch: float, dist: float, size=480,
                     view_idx: int | None = None, pan: tuple | None = None,
                     move: tuple | None = None):
        """Render the scene from a free camera rigidly attached to a capture.

        The camera is obtained by **rotating the captured camera around the
        scene pivot** (a pure rigid-body transform of the reference pose):

        * ``yaw``   -- rotation around the scene's up axis (radians),
        * ``pitch`` -- elevation above the horizon (radians),
        * ``dist``  -- distance factor relative to the reference camera
          (``1.0`` == the distance of the captured view from the pivot),
        * ``pan``   -- optional ``(right, up)`` offset in world units that
          slides the camera sideways/vertically, which is what makes it
          possible to *fly through* the scene instead of just circling it.
        * ``move``  -- optional ``(forward, right, up)`` **free-flight** offset
          in world units, applied *after* the rotation.  This is what the
          WASD keys drive: ``W``/``S`` move along the camera's forward/back
          axis, ``A``/``D`` along its right/left axis and ``Q``/``E`` (or
          ``Space``/``Shift``) along the world up/down axis.  Unlike ``pan``
          the movement is relative to the *current* (already rotated) camera,
          so it always feels like walking in the direction you are looking.

        Because the starting pose is the captured camera's own pose, the
        initial view is pixel-identical to the RGB render and every rotation
        happens around the reconstructed object.

        The camera matrix follows the convention of ``scene/cameras.py``:
        ``R_c2w`` has columns (right, down, forward) and the world-to-camera
        translation is ``t = -R_c2w @ C``.
        """
        from scene.cameras import MiniCam
        from utils.graphics_utils import getWorld2View2, getProjectionMatrix

        if view_idx is None:
            view_idx = self.current_view_idx
        ref = self.views[view_idx]
        # Keep the *aspect ratio of the captured image* so that the orbit
        # view is a pure crop-free rescale of the RGB render (and therefore
        # pixel-identical to it when yaw=pitch=0, dist=1).
        aspect = ref.image_height / ref.image_width
        W = int(size)
        H = max(1, int(round(W * aspect)))

        R_c2w, C = self._orbit_camera(view_idx)

        pivot = self.scene_pivot
        right0 = R_c2w[:, 0]
        down0 = R_c2w[:, 1]
        up = -down0                                  # world "up" of the scene

        # ---- rotation around the pivot -------------------------------
        # Yaw is applied around `up`, pitch around the camera's right axis.
        # The signs match the original spherical implementation so that the
        # drag direction feels exactly the same as before.
        #
        # Both angles are *unbounded*: the user is free to look straight up
        # or straight down, nothing is clamped.  Because the rotation is a
        # rigid-body rotation of the camera (position *and* orientation at
        # once) there is no gimbal lock either -- the camera always keeps
        # looking at the pivot.
        R_yaw = _axis_angle(up, -yaw)
        R_pitch = _axis_angle(right0, pitch)

        # Rotate the camera *position* around the pivot and the *orientation*
        # with the same rotation, so the camera always keeps looking at the
        # pivot (a classic turntable).
        offset = C - pivot
        offset = R_pitch @ (R_yaw @ offset)
        C_new = pivot + offset

        # Orientation: apply the same rotations to the camera axes.
        R_new = R_pitch @ (R_yaw @ R_c2w)
        right = R_new[:, 0]

        # ---- distance scaling along the view direction -----------------
        # ``dist`` scales the distance to the pivot: ``dist > 1`` pulls the
        # camera away (zoom out), ``dist < 1`` pushes it in (zoom in) with
        # no lower bound, so one can fly right into the object.
        if dist != 1.0:
            C_new = pivot + (C_new - pivot) * dist

        # ---- optional lateral / vertical panning -----------------------
        if pan is not None:
            pan_r, pan_u = float(pan[0]), float(pan[1])
            C_new = C_new + right * pan_r + up * pan_u

        # ---- optional free-flight movement (WASD) ---------------------
        # ``move`` is ``(forward, right, up)`` in world units and is applied
        # relative to the *current* camera orientation, so "W" always walks in
        # the direction the camera is looking -- even after the user has
        # rotated or zoomed.  The camera's forward axis is column 2 of
        # ``R_c2w`` (right = col 0, down = col 1, forward = col 2).
        if move is not None:
            mv_f, mv_r, mv_u = (float(v) for v in move)
            forward = R_new[:, 2]
            C_new = C_new + forward * mv_f + right * mv_r + up * mv_u

        # ---- build the world-to-view matrix ---------------------------
        # ``getWorld2View2`` expects the *camera-to-world* rotation (whose
        # columns are right / down / forward) and the world-to-camera
        # translation ``t = -R_w2c @ C``; it transposes the rotation itself.
        R_w2c = R_new.T
        t = -R_w2c @ C_new
        w2v = getWorld2View2(R=R_new, t=t, translate=np.array([0.0, 0.0, 0.0]), scale=1.0)

        wvt = torch.tensor(w2v).transpose(0, 1).cuda()
        proj = getProjectionMatrix(
            znear=0.01, zfar=100.0, fovX=ref.FoVx, fovY=ref.FoVy
        ).transpose(0, 1).cuda()
        full = (wvt.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)

        cam = MiniCam(W, H, ref.FoVy, ref.FoVx, 0.01, 100.0, wvt, full)
        with torch.no_grad():
            out = render(cam, self.gaussians, self.pipeline, self.background)

        # ---- overlay the current 3D mask, if any ----------------------
        # When a 3D mask is active (from a query or from clicking an id),
        # render it from *this* free camera and blend it onto the RGB so
        # the user can fly around the object and inspect its 3D extent.
        #
        # ``render_mask`` paints *every* Gaussian (masked ones white, the
        # others black), which would hide the scene behind the object.  To
        # get a clean silhouette we instead zero the opacity of the
        # non-masked Gaussians and rasterise only the masked ones, so the
        # result is the object's outline over a transparent background.
        if self._active_mask3d is not None:
            m = self._render_mask_silhouette(cam)
            if m is not None and m.any():
                # Blend in float, and do **not** clamp: the raw render can
                # exceed 1.0 (the 3DGS radiance is unbounded), and clamping
                # the whole frame would change the *un-highlighted* pixels
                # too.  The final clamp happens later, in ``tensor_to_pil``.
                mt = torch.from_numpy(m.astype(np.float32)).to(self.device)
                rgb = out["render"]
                # Same red as the 2D overlay (overlay_mask's default colour):
                # the mask highlight stays red, only the UI chrome is blue.
                col = torch.tensor([1.0, 0.157, 0.157], device=rgb.device,
                                   dtype=rgb.dtype).view(3, 1, 1)
                blended = rgb * (1 - mt.unsqueeze(0)) + \
                    (0.55 * rgb + 0.45 * col) * mt.unsqueeze(0)
                out = dict(out)
                out["render"] = blended
                out["mask_px"] = int(m.sum())
        return out

    def _render_mask_silhouette(self, cam) -> np.ndarray | None:
        """Rasterise only the masked Gaussians -> a clean silhouette.

        The opacity of every Gaussian outside the mask is set to zero before
        rasterising, so the result contains *only* the selected object (the
        background stays fully transparent).  This is what makes the free
        orbit camera show the object's true 3D silhouette from any angle
        instead of a black wall.
        """
        from gaussian_renderer import GaussianRasterizer
        from gaussian_renderer import GaussianRasterizationSettings
        from utils.graphics_utils import getProjectionMatrix
        import math

        ref = self.views[self.current_view_idx] if cam is None else cam
        opacity = self.gaussians.get_opacity.detach().clone()
        keep = self._active_mask3d > 0.5
        if keep.shape[0] != opacity.shape[0]:
            return None
        opacity[~keep] = 0.0

        tanfovx = math.tan(ref.FoVx * 0.5)
        tanfovy = math.tan(ref.FoVy * 0.5)
        settings = GaussianRasterizationSettings(
            image_height=int(ref.image_height),
            image_width=int(ref.image_width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=torch.zeros(3, dtype=torch.float32, device=opacity.device),
            scale_modifier=1.0,
            viewmatrix=cam.world_view_transform,
            projmatrix=cam.full_proj_transform,
            sh_degree=self.gaussians.active_sh_degree,
            campos=cam.camera_center,
            prefiltered=False,
            debug=False,
        )
        rasterizer = GaussianRasterizer(raster_settings=settings)
        means2D = torch.zeros_like(self.gaussians.get_xyz, requires_grad=False,
                                   device="cuda") + 0
        with torch.no_grad():
            img, _, _ = rasterizer(
                means3D=self.gaussians.get_xyz,
                means2D=means2D,
                shs=None,
                sh_objs=self.gaussians.get_objects,
                colors_precomp=torch.ones(
                    (self.gaussians.get_xyz.shape[0], 3), dtype=torch.float32,
                    device=opacity.device),
                opacities=opacity,
                scales=self.gaussians.get_scaling,
                rotations=self.gaussians.get_rotation,
                cov3D_precomp=None,
            )
        return (img[0].detach().cpu().numpy() > 0.01)

    def render_object_orbit(self, yaw: float, pitch: float, dist: float, size=480,
                            view_idx: int | None = None, pan: tuple | None = None,
                            move: tuple | None = None):
        """Render only the selected Gaussians, orbiting around their centre.

        Unlike the silhouette in ``render_orbit`` (the whole scene rasterised
        with every other Gaussian's opacity set to zero), the rasteriser here
        receives *only* the selected Gaussians, so the cost scales with the
        size of the selected object and nothing else can contribute colour.

        The camera is fitted to the object: it starts at
        ``radius / tan(fov/2)`` from the object centre and is then rotated
        with the same yaw/pitch convention as the scene orbit camera.
        """
        from scene.cameras import MiniCam
        from utils.graphics_utils import getWorld2View2, getProjectionMatrix
        import math

        if self._active_mask3d is None:
            return None
        indices = torch.nonzero(self._active_mask3d > 0.5, as_tuple=False).flatten()
        if indices.numel() == 0:
            return None

        if view_idx is None:
            view_idx = self.current_view_idx
        ref = self.views[view_idx]
        aspect = ref.image_height / ref.image_width
        W = int(size)
        H = max(1, int(round(W * aspect)))

        xyz = self.gaussians.get_xyz[indices].detach()
        centre_t = xyz.mean(dim=0)
        # The 98th percentile ignores far-away sprinkles when fitting the view.
        radius = float(torch.quantile((xyz - centre_t).norm(dim=1), 0.98).item())
        radius = max(radius, 1e-3)
        # Camera math below is numpy (same convention as ``_orbit_camera``).
        centre = centre_t.cpu().numpy()

        R_c2w, _ = self._orbit_camera(view_idx)
        right0, down0 = R_c2w[:, 0], R_c2w[:, 1]
        forward0 = R_c2w[:, 2]
        up = -down0
        fov = min(ref.FoVx, ref.FoVy)
        base = 1.5 * radius / math.tan(fov * 0.5)

        # Start looking at the object from the captured view's direction.
        C_new = centre - forward0 * base
        R_yaw = _axis_angle(up, -yaw)
        R_pitch = _axis_angle(right0, pitch)
        offset = R_pitch @ (R_yaw @ (C_new - centre))
        C_new = centre + offset
        R_new = R_pitch @ (R_yaw @ R_c2w)
        right = R_new[:, 0]
        if dist != 1.0:
            C_new = centre + (C_new - centre) * dist
        if pan is not None:
            C_new = C_new + right * float(pan[0]) + up * float(pan[1])
        if move is not None:
            mv_f, mv_r, mv_u = (float(v) for v in move)
            C_new = C_new + R_new[:, 2] * mv_f + right * mv_r + up * mv_u

        R_w2c = R_new.T
        t = -R_w2c @ C_new
        w2v = getWorld2View2(R=R_new, t=t, translate=np.array([0.0, 0.0, 0.0]), scale=1.0)
        wvt = torch.tensor(w2v).transpose(0, 1).cuda()
        proj = getProjectionMatrix(
            znear=0.01, zfar=100.0, fovX=ref.FoVx, fovY=ref.FoVy
        ).transpose(0, 1).cuda()
        full = (wvt.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)
        cam = MiniCam(W, H, ref.FoVy, ref.FoVx, 0.01, 100.0, wvt, full)

        subset = _SubsetGaussians(self.gaussians, indices)
        # White background: the object is usually dark, so it stays readable
        # from every angle (the scene backdrop may be black).
        bg = torch.ones(3, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            out = render(cam, subset, self.pipeline, bg)
        return {
            "render": out["render"],
            "n_gaussians": int(indices.numel()),
            "centre": centre.tolist(),
            "radius": radius,
        }

    # ------------------------------------------------------------------ #
    # querying
    # ------------------------------------------------------------------ #
    def _mllm_available(self) -> bool:
        """Whether the cloud MLLM backend can be used right now."""
        if os.getenv("DASHSCOPE_API_KEY"):
            return True
        key_file = os.path.expanduser("~/.dashscope/api_key")
        return os.path.exists(key_file)

    def query(self, prompt: str, view_idx: int = 0, glspag: bool = False):
        """Run the open-vocabulary pipeline for ``prompt`` on the given view.

        With ``glspag=False`` (default) this is the paper's LMSeg (Sec. 3.2)
        applied to a **single** view: the MLLM returns a bounding box, SAM
        turns it into a 2D mask, and the mask is mapped onto 3D object ids by
        the upstream ``extract_selected_obj_ids`` logic.

        With ``glspag=True`` the full **GLSpaG** pipeline (paper Sec. 3.3 +
        3.4) is run: multiple diverse global views are reasoned about in
        parallel, the instance ids are voted on, the coarse 3D mask is built
        (Eq. 6) and then refined against the fine SAM masks of the local
        views (Eq. 8).  This is much more accurate (paper Tab. 3a: 0.78 ->
        0.95 mIoU) but costs ``N_global`` MLLM calls and ~10 s.

        Parameters
        ----------
        prompt : str
            The (possibly Chinese) implicit query.
        view_idx : int
            Which captured view to render.
        glspag : bool
            Whether to run the full GLSpaG pipeline.
        """
        from reasoneditor.id_utils import extract_selected_obj_ids

        if glspag:
            return self._query_glspag(prompt, view_idx=view_idx)

        view, out, pred_obj = self.render_view(view_idx)
        rgb = tensor_to_pil(out["render"])
        H, W = out["render"].shape[1], out["render"].shape[2]

        if not self._mllm_available():
            return {
                "rgb": rgb,
                "mask": np.zeros((H, W), dtype=bool),
                "overlay": overlay_mask(rgb, np.zeros((H, W), dtype=bool)),
                "ids": [],
                "boxes": [],
                "prob": None,
                "raw": (
                    "查询需要 MLLM Agent，但未配置 DASHSCOPE_API_KEY。"
                    "请设置该环境变量（或写入 ~/.dashscope/api_key）后重试。"
                ),
                "engine": "mllm",
                "error": "mllm_unavailable",
            }

        # The real agent: ask the cloud MLLM for a box.
        tmp_img = os.path.join(REPO_ROOT, "tmp_add", "viewer_query.jpg")
        os.makedirs(os.path.dirname(tmp_img), exist_ok=True)
        rgb.save(tmp_img, quality=95)
        reason_output = self.reason_model.reason(tmp_img, prompt)
        reason_output = _extract_json_block(reason_output)
        # The MLLM may answer in Chinese; CLIP (an English-only model) can
        # only score an English label, so translate it before scoring.
        reason_output = self._ensure_english_label(reason_output)

        sel_ids, boxes, mask, probs = extract_selected_obj_ids(
            reason_output, out["render"], pred_obj, self.sam_predictor, W, H,
            self.clip[0], self.clip[1],
        )

        # The 2D detector can miss the object entirely (it may return only the
        # background id).  The trained 3D feature field provides a fallback:
        # score every visible object id with CLIP and keep the best one.
        #
        # Measured on LERF-Mask (4 novel views x 7 prompts), the strategies
        # compare as follows:
        #   detector mask as-is          69.15% mIoU   <- best
        #   best id by CLIP (all ids)    56.93% mIoU
        #   best id by CLIP (det. ids)   60.53% mIoU
        # So the detector answer is kept whenever it produced a real object;
        # the 3D fallback only rescues the queries the detector failed.
        det_ids = sel_ids.detach().cpu().tolist()
        det_useful = bool([i for i in det_ids if i > 0]) and int(mask.sum().item()) > 0
        if not det_useful:
            # CLIP is English-only, so the fallback must score an English
            # text -- a raw Chinese prompt would give a meaningless score.
            fb_text = prompt
            if contains_chinese(prompt):
                fb_text = self._translate_to_english(prompt) or prompt
            fb_ids, fb_mask, fb_prob = self._clip_fallback(fb_text, rgb, pred_obj)
            if fb_ids is not None:
                sel_ids, mask, probs = fb_ids, fb_mask, fb_prob
                reason_output = json.dumps([
                    {
                        "bbox_2d": [],
                        "label": fb_text,
                        "explanation": (
                            f"2D detector found nothing usable; selected 3D id "
                            f"{fb_ids.tolist()} by CLIP ({fb_prob:.3f})"
                        ),
                    }
                ])

        mask_np = mask.detach().cpu().numpy()
        # Activate the 3D mask of the selected ids so that the free-orbit
        # camera shows the object's true 3D extent (paper Eq. 6).
        self.set_active_ids(sel_ids.detach().cpu().tolist())
        return {
            "rgb": rgb,
            "mask": mask_np,
            "overlay": overlay_mask(rgb, mask_np),
            "ids": sel_ids.detach().cpu().tolist(),
            "boxes": boxes.detach().cpu().tolist(),
            "prob": float(probs) if probs is not None else None,
            "raw": reason_output,
            "engine": "mllm",
            "glspag": False,
            "error": None,
        }

    # ------------------------------------------------------------------ #
    # GLSpaG query wrapper + 3D mask management
    # ------------------------------------------------------------------ #
    def _query_glspag(self, prompt: str, view_idx: int = 0):
        """Run GLSpaG and build the response payload."""
        view, out, pred_obj = self.render_view(view_idx)
        rgb = tensor_to_pil(out["render"])
        H, W = out["render"].shape[1], out["render"].shape[2]

        if not self._mllm_available():
            return {
                "rgb": rgb,
                "mask": np.zeros((H, W), dtype=bool),
                "overlay": overlay_mask(rgb, np.zeros((H, W), dtype=bool)),
                "ids": [],
                "boxes": [],
                "prob": None,
                "raw": "GLSpaG 需要 MLLM Agent，但未配置 DASHSCOPE_API_KEY。",
                "engine": "mllm",
                "glspag": True,
                "error": "mllm_unavailable",
            }

        res = self.glspag_query(prompt, view_idx=view_idx)
        if res is None:
            return {
                "rgb": rgb,
                "mask": np.zeros((H, W), dtype=bool),
                "overlay": overlay_mask(rgb, np.zeros((H, W), dtype=bool)),
                "ids": [],
                "boxes": [],
                "prob": None,
                "raw": "GLSpaG 未能在全局视角中找到目标物体。",
                "engine": "mllm",
                "glspag": True,
                "error": "glspag_no_result",
            }

        target_id = res["id"]
        mask3d = res["mask3d"]
        # The refined mask (Eq. 8) is preferred over the coarse one (Eq. 6).
        if self._last_mask3d is not None:
            mask3d = self._last_mask3d
        # Drop the spatially detached fragments (see prune_mask_components).
        if self.prune_masks:
            mask3d = self.prune_mask_components(mask3d)
        self._active_mask3d = mask3d
        self._active_ids = [target_id]

        # The 2D overlay shows the 3D mask as seen from the *current* view.
        with torch.no_grad():
            pkg = render_mask(self.views[view_idx], self.gaussians, self.pipeline,
                              self.background, mask3d)
            m3d = (pkg["render"][0].detach().cpu().numpy() > 0.5)

        raw = json.dumps([{
            "bbox_2d": [],
            "label": prompt,
            "explanation": (
                f"GLSpaG: {res['n_global_views']} 个全局视角投票，"
                f"id {target_id} 获得 {res['votes']} 票；"
                f"局部精修使用 {res['n_local_views']} 个视角"
            ),
        }], ensure_ascii=False)

        return {
            "rgb": rgb,
            "mask": m3d,
            "overlay": overlay_mask(rgb, m3d),
            "ids": [target_id],
            "boxes": [],
            "prob": None,
            "raw": raw,
            "engine": "mllm",
            "glspag": True,
            "votes": res["votes"],
            "n_global_views": res["n_global_views"],
            "n_local_views": res["n_local_views"],
            "error": None,
        }

    def set_active_ids(self, ids: list, prune: bool | None = None):
        """Set the 3D mask that the free-orbit camera renders as red.

        The mask is built from the *instance feature field* (paper Eq. 6),
        so it is a genuine 3D object mask that stays consistent across
        viewpoints.

        Parameters
        ----------
        ids : list
            The instance ids to highlight.
        prune : bool, optional
            Whether to drop the spatially detached fragments of the mask
            (see ``prune_mask_components``).  ``None`` uses the global
            default ``self.prune_masks``.
        """
        ids = [int(i) for i in ids if int(i) >= 0]
        self._active_ids = ids
        # A new selection invalidates any previously refined mask.
        self._last_mask3d = None
        if not ids:
            self._active_mask3d = None
            return None
        mask = self.mask3d_for_ids(ids)
        if self.prune_masks if prune is None else prune:
            mask = self.prune_mask_components(mask)
        self._active_mask3d = mask
        return self._active_mask3d

    def clear_active_mask(self):
        """Remove the highlighted 3D mask."""
        self._active_mask3d = None
        self._active_ids = []
        self._last_mask3d = None

    # ------------------------------------------------------------------ #
    # Chinese <-> English helpers
    # ------------------------------------------------------------------ #
    def _translate_to_english(self, text: str) -> str | None:
        """Translate a Chinese string into English using the cloud MLLM.

        Returns ``None`` when the translation is unavailable (no API key or
        the call failed), in which case the caller must not use the English
        path with the original Chinese text.
        """
        if not contains_chinese(text):
            return text
        if not self._mllm_available():
            return None
        try:
            out = self.reason_model.translate(text, target="English")
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"[Warning] translation failed: {exc}")
            return None
        out = (out or "").strip()
        if not out:
            return None
        # The model sometimes wraps the answer in quotes or markdown.
        out = out.strip().strip("`").strip()
        if out.startswith('"') and out.endswith('"') and len(out) > 1:
            out = out[1:-1].strip()
        return out or None

    def _ensure_english_label(self, reason_output: str) -> str:
        """Rewrite the ``label`` of an MLLM answer into English.

        CLIP ViT-B/32 is an English-only model: scoring a Chinese label gives
        noisy similarity values, which breaks the tie-break between the
        candidate 3D ids (this alone cost ~30 mIoU on the Chinese benchmark).
        The MLLM is asked for an English label in the system prompt, but it
        still sometimes answers in Chinese, so the label is translated here
        as a safety net.  The ``explanation`` is left untouched.
        """
        from reasoneditor.id_utils import _parse_reason_json

        entries = _parse_reason_json(reason_output)
        if not entries:
            return reason_output

        changed = False
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            label = entry.get("label")
            if isinstance(label, str) and contains_chinese(label):
                english = self._translate_to_english(label)
                if english:
                    entry["label"] = english.lower()
                    changed = True

        if not changed:
            return reason_output
        return json.dumps(entries, ensure_ascii=False)

    def _ensure_english_labels_batch(self, reason_outputs: list) -> list:
        """``_ensure_english_label`` for many answers, translating in parallel.

        The translation is another network round-trip, and GLSpaG issues one
        per view.  Translating all the Chinese labels concurrently removes
        that cost from the critical path.
        """
        from reasoneditor.id_utils import _parse_reason_json

        # 1) Collect the labels that need translating.
        pending = []          # (view_index, entry_index, chinese_label)
        parsed = []
        for vi, raw in enumerate(reason_outputs):
            entries = _parse_reason_json(raw) if raw else []
            parsed.append(entries)
            if not entries:
                continue
            for ei, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    continue
                label = entry.get("label")
                if isinstance(label, str) and contains_chinese(label):
                    pending.append((vi, ei, label))

        if not pending:
            return list(reason_outputs)

        # 2) Translate them all at once (one network round-trip in parallel).
        def _translate(item):
            try:
                return self._translate_to_english(item[2])
            except Exception as exc:  # pragma: no cover - network dependent
                print(f"[Warning] translation failed: {exc}")
                return None

        from concurrent.futures import ThreadPoolExecutor

        workers = max(1, min(self.mllm_max_workers, len(pending)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            translated = list(pool.map(_translate, pending))

        # 3) Write the translations back.
        for (vi, ei, _), english in zip(pending, translated):
            if english:
                parsed[vi][ei]["label"] = english.lower()

        out = []
        for raw, entries in zip(reason_outputs, parsed):
            if entries:
                out.append(json.dumps(entries, ensure_ascii=False))
            else:
                out.append(raw)
        return out

    def _clip_fallback(self, prompt: str, rgb: Image.Image, pred_obj: torch.Tensor):
        """Pick the 3D object id whose rendered region best matches ``prompt``.

        Each distinct object id in the current view is *isolated* in the
        render (all other pixels become neutral grey), scored against the
        text prompt with CLIP, and the best scoring id is returned with its
        pixel mask.

        Isolating the pixels matters: without it CLIP simply prefers the
        largest region, which is the background.  Measured on the LERF-Mask
        queries the 2D detector fails, isolated scoring recovers 28.8% mean
        IoU vs. 21.8% for the plain crop.
        """
        ids = torch.unique(pred_obj)
        ids = ids[ids >= 0].cpu().tolist()
        if not ids:
            return None, None, None

        arr = np.array(rgb)
        model, preprocess = self.clip
        texts = _clip_tokenize([prompt]).to(self.device)
        pred_np = pred_obj.cpu().numpy()

        with torch.no_grad():
            text_feat = model.encode_text(texts)
            text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

            best_id, best_score, best_mask = None, -1.0, None
            for oid in ids:
                m = pred_np == oid
                if m.sum() < 50:  # ignore specks
                    continue
                ys, xs = np.nonzero(m)
                y1, y2 = ys.min(), ys.max() + 1
                x1, x2 = xs.min(), xs.max() + 1

                # Isolate the object: everything else becomes neutral grey.
                isolated = np.full_like(arr, 128)
                isolated[m] = arr[m]
                crop = Image.fromarray(isolated[y1:y2, x1:x2])

                feat = model.encode_image(preprocess(crop).unsqueeze(0).to(self.device))
                feat = feat / feat.norm(dim=-1, keepdim=True)
                score = float((feat @ text_feat.T).item())
                if score > best_score:
                    best_id, best_score = oid, score
                    best_mask = m

        if best_id is None:
            return None, None, None

        mask = torch.from_numpy(best_mask).to(pred_obj.device)
        return torch.tensor([best_id], device=pred_obj.device), mask, best_score

    def _clip_score(self, prompt: str, rgb: Image.Image, mask: torch.Tensor):
        """CLIP similarity between the text prompt and the masked region."""
        import clip as clip_module

        m = mask.detach().cpu().numpy() > 0
        if m.sum() < 50:
            return None

        arr = np.array(rgb)
        ys, xs = np.nonzero(m)
        y1, y2 = ys.min(), ys.max() + 1
        x1, x2 = xs.min(), xs.max() + 1
        crop = Image.fromarray(arr[y1:y2, x1:x2])

        model, preprocess = self.clip
        texts = clip_module.tokenize([prompt]).to(self.device)
        with torch.no_grad():
            img_feat = model.encode_image(preprocess(crop).unsqueeze(0).to(self.device))
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = model.encode_text(texts)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            return float((img_feat @ txt_feat.T).item())

    # ------------------------------------------------------------------ #
    # 3D mask clean-up
    # ------------------------------------------------------------------ #
    # Fragment-cleanup methods selectable in the UI (``self.prune_mode``):
    #   "off"      – return the mask unchanged
    #   "scale"    – ① connect when the centre distance is within the two
    #                Gaussians' own extents (2·max-scale each), not just
    #                inside the fixed radius
    #   "adaptive" – ② radius set from the mask's own kNN distances, so
    #                sparse-but-real parts are not split for being sparse
    #   "bridge"   – ③ keep the fixed radius, but merge back components that
    #                are only separated by 1–2 non-mask "bridge" Gaussians
    PRUNE_MODES = ("off", "scale", "adaptive", "bridge")

    def set_prune_mode(self, mode) -> str:
        """Validate and store the fragment-cleanup method; returns it."""
        if mode is None:
            return self.prune_mode
        mode = str(mode).strip().lower()
        if mode in ("", "none", "false"):
            mode = "off"
        if mode not in self.PRUNE_MODES:
            mode = "scale"
        self.prune_mode = mode
        self.prune_masks = mode != "off"
        return mode

    def prune_mask_components(self, mask: torch.Tensor, radius: float = 0.03,
                              keep_ratio: float = 0.02, method: str = None) -> torch.Tensor:
        """Drop spatially detached fragments of a 3D mask.

        The per-Gaussian instance feature field (paper Eq. 6) is a *per-point
        classification*, so an object can end up with a few detached
        "sprinkles" far away from its body -- the classifier assigned them to
        the same instance id, but they are spatially isolated (measured on
        figurines/id 47: 117 Gaussians beyond the 98th percentile radius, and
        the mask's spatial extent was 4.64 units vs. 0.53 for the body).

        All methods below only differ in how *connectivity* between masked
        Gaussians is decided; afterwards a component is kept when it is not
        smaller than ``keep_ratio`` of the largest component (the "bridge"
        method additionally rescues components joined to the largest one
        through at most two non-mask bridge Gaussians):

        * ``scale``    – centres closer than the sum of the two Gaussians'
          own extents (``2 * max(scaling)`` each, i.e. roughly their
          2-sigma ellipsoid reach), with the fixed radius as a floor.
          Large Gaussians at an object's edge are no longer orphaned just
          because their *centres* are far apart.
        * ``adaptive`` – radius derived from the mask itself:
          ``2 * median(distance to the 5th nearest masked neighbour)``,
          clamped to ``[0.5, 6] * radius``.  Sparse regions of a real
          object get a larger radius; dense sprinkles get a smaller one.
        * ``bridge``   – fixed radius, but a component separated from the
          largest one by only 1–2 non-mask Gaussians (e.g. a few points
          the classifier assigned elsewhere, breaking the surface) is
          merged back instead of deleted.

        This is a *post-processing* step on top of Eq. 6 / Eq. 8; it does not
        change the paper's method, it only removes spatial outliers.
        ``method=None`` uses ``self.prune_mode`` (the UI selector).
        """
        from scipy.spatial import cKDTree

        method = self.set_prune_mode(method) if method is not None else self.prune_mode
        if method == "off":
            return mask

        m = mask.detach().cpu().numpy() > 0.5
        idx = np.nonzero(m)[0]
        if len(idx) < 2:
            return mask

        xyz = self.gaussians.get_xyz.detach().cpu().numpy()
        pts = xyz[idx]
        n = len(pts)
        tree = cKDTree(pts)

        def find(x, parent):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def components_from_pairs(pairs):
            parent = np.arange(n)

            def _find(x):
                return find(x, parent)

            for a, b in pairs:
                ra, rb = _find(int(a)), _find(int(b))
                if ra != rb:
                    parent[ra] = rb
            roots = np.array([_find(i) for i in range(n)])
            _, labels = np.unique(roots, return_inverse=True)
            return labels, np.bincount(labels)

        rescued = np.zeros(n, dtype=bool)  # bridge method only

        if method == "scale":
            # Each Gaussian reaches ~2 sigma along its longest axis.
            try:
                scales = self.gaussians.get_scaling.detach().cpu().numpy()[idx]
                eff_r = 2.0 * scales.max(axis=1)
            except Exception:
                eff_r = np.full(n, radius)
            k = int(min(16, n - 1))
            dists, nbrs = tree.query(pts, k=k + 1)
            pairs = []
            for i in range(n):
                for d, j in zip(np.atleast_1d(dists[i])[1:], np.atleast_1d(nbrs[i])[1:]):
                    thr = max(radius, eff_r[i] + eff_r[j])
                    if d <= thr:
                        pairs.append((i, int(j)))
            labels, sizes = components_from_pairs(pairs)
        elif method == "adaptive":
            kk = int(min(6, n))
            dists, _ = tree.query(pts, k=kk)
            d_k = np.atleast_2d(dists)[:, -1] if kk > 1 else np.full(n, radius)
            r_eff = float(np.clip(2.0 * np.median(d_k), 0.5 * radius, 6.0 * radius))
            labels, sizes = components_from_pairs(
                tree.query_pairs(r_eff, output_type="ndarray"))
        elif method == "bridge":
            labels, sizes = components_from_pairs(
                tree.query_pairs(radius, output_type="ndarray"))
            largest = int(sizes.max())
            main_label = int(sizes.argmax())
            # Candidate bridge points: non-mask Gaussians adjacent (within
            # `radius`) to some masked Gaussian.
            all_tree = cKDTree(xyz)
            neigh_lists = all_tree.query_ball_point(pts, r=radius)
            is_masked = np.zeros(len(xyz), dtype=bool)
            is_masked[idx] = True
            _cand = [np.asarray(v, dtype=int) for v in neigh_lists if len(v)]
            bridge_idx = (np.unique(np.concatenate(_cand)) if _cand
                          else np.empty(0, dtype=int))
            bridge_idx = bridge_idx[~is_masked[bridge_idx]] if bridge_idx.size else bridge_idx
            if bridge_idx.size:
                # Local graph over masked points + bridge candidates.
                local_pts = np.concatenate([pts, xyz[bridge_idx]], axis=0)
                local_tree = cKDTree(local_pts)
                lpairs = local_tree.query_pairs(radius, output_type="ndarray")
                adj = [[] for _ in range(len(local_pts))]
                for a, b in lpairs:
                    adj[int(a)].append(int(b))
                    adj[int(b)].append(int(a))
                # BFS from the largest masked component; a path may pass
                # through at most 2 consecutive bridge nodes before it
                # must reach masked points again (streak resets there).
                from collections import deque
                reached_masked = set(np.nonzero(labels == main_label)[0].tolist())
                dq = deque((int(v), 0) for v in reached_masked)
                seen = {(int(v), 0) for v in reached_masked}
                while dq:
                    node, streak = dq.popleft()
                    for nb in adj[node]:
                        if nb < n:  # masked neighbour: streak resets
                            reached_masked.add(nb)
                            state = (nb, 0)
                        else:
                            if streak + 1 > 2:
                                continue
                            state = (nb, streak + 1)
                        if state not in seen:
                            seen.add(state)
                            dq.append(state)
                rescued[list(reached_masked)] = True

        largest = int(sizes.max())
        # Keep the dominant component and anything comparable in size to it.
        min_size = max(1, int(round(keep_ratio * largest)))
        keep_labels = np.nonzero(sizes >= min_size)[0]
        keep = np.isin(labels, keep_labels) | rescued

        out = mask.detach().clone()
        drop = idx[~keep]
        if len(drop):
            out[torch.from_numpy(drop).to(out.device)] = 0.0
        return out

    # ------------------------------------------------------------------ #
    # GLSpaG: Global-to-Local Spatial Grounding (paper Sec. 3.3 / 3.4)
    # ------------------------------------------------------------------ #
    def mask3d_for_ids(self, ids: list, threshold: float | None = None) -> torch.Tensor:
        """Build the 3D Gaussian mask of the given instance ids (paper Eq. 6).

        ``M_3D_i = 1`` iff ``CLS(f_i) == ID_y`` with softmax confidence above
        ``threshold`` -- i.e. the Gaussian's instance feature is classified
        into the target instance.  This is the *coarse* 3D mask; the local
        stage refines it afterwards.

        ``threshold`` defaults to ``self.mask_threshold`` (0.5 == argmax).
        Lowering it admits Gaussians the classifier is less sure about,
        raising it keeps only the confident core of the object.
        """
        if not len(ids):
            return torch.zeros(self.gaussians.get_xyz.shape[0],
                               dtype=torch.float32, device=self.device)
        thr = self.mask_threshold if threshold is None else float(threshold)
        with torch.no_grad():
            logits3d = self.classifier(self.gaussians._objects_dc.permute(2, 0, 1))
            # ``logits3d`` is (num_classes, N, 1) -> softmax over the class axis.
            prob3d = torch.softmax(logits3d, dim=0)
            n = prob3d.shape[1]
            mask = torch.zeros(n, dtype=torch.bool, device=prob3d.device)
            for i in ids:
                i = int(i)
                if i < 0 or i >= prob3d.shape[0]:
                    continue
                mask |= prob3d[i, :, 0] > thr
            return mask.reshape(-1).float()

    def _kmeans_representatives(self, views, n_cluster: int = 24, seed: int = 0):
        """Paper Eq. 4: K-means over the training camera centres."""
        from sklearn.cluster import KMeans

        n_cluster = min(n_cluster, len(views))
        centers = np.stack([v.camera_center.cpu().numpy() for v in views])
        kmeans = KMeans(n_clusters=n_cluster, random_state=seed, n_init=10)
        kmeans.fit(centers)
        labels = kmeans.labels_
        centroids = kmeans.cluster_centers_

        rep_idx = []
        for k in range(n_cluster):
            idxs = np.where(labels == k)[0]
            if len(idxs) == 0:
                continue
            dists = np.linalg.norm(centers[idxs] - centroids[k], axis=1)
            rep_idx.append(int(idxs[np.argmin(dists)]))
        rep_idx.sort()
        return [views[i] for i in rep_idx]

    def _global_views(self, n_cluster: int = 24, n_global: int = 8, seed: int = 0):
        """Paper Eq. 4 + 5: cluster the cameras, keep the most diverse ones.

        The paper keeps the ``N_global`` views that observe the **largest
        number of distinct instances** (TopK-ID).
        """
        train_views = self.scene.getTrainCameras()
        reps = self._kmeans_representatives(train_views, n_cluster=n_cluster, seed=seed)

        scored = []
        for cam in reps:
            with torch.no_grad():
                out = render(cam, self.gaussians, self.pipeline, self.background)
                pred = torch.argmax(self.classifier(out["render_object"]), dim=0)
            scored.append((int(torch.unique(pred).numel()), cam))
        scored.sort(key=lambda x: -x[0])
        return [cam for _, cam in scored[:n_global]]

    def _extract_ids_batch(self, reason_outputs: list, prepared: list,
                           restrict_to_dominant: bool = True,
                           use_clip: bool = True):
        """Run LMSeg (SAM + CLIP) on many views at once.

        ``prepared`` is the list of ``(cam, out, pred_obj, tmp_img, H, W)``
        tuples produced by the global / local stages.  The batched path
        pushes all the views through the SAM ViT-H trunk in one forward pass
        and encodes all the CLIP crops in one forward pass, which removes
        most of the per-view overhead.

        Falls back to the one-at-a-time implementation when the batched
        helper is unavailable or fails, so a bug in the fast path can never
        break the pipeline.
        """
        from reasoneditor.id_utils import extract_selected_obj_ids_batch

        outs = [p[1] for p in prepared]
        preds = [p[2] for p in prepared]
        sizes = [(p[5], p[4]) for p in prepared]   # (W, H)

        try:
            return extract_selected_obj_ids_batch(
                reason_outputs, outs, preds, self.sam_predictor, sizes,
                self.clip[0] if use_clip else None,
                self.clip[1] if use_clip else None,
                restrict_to_dominant=restrict_to_dominant,
                batch_size=self.sam_batch_size,
            )
        except Exception as exc:  # pragma: no cover - safety net
            print(f"[viewer] batched LMSeg failed, falling back: {exc}")
            from reasoneditor.id_utils import extract_selected_obj_ids

            # A GPU that is out of memory will also fail on the per-view
            # path, so free the cache before retrying.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            out = []
            for reason_output, (_, out_t, pred_obj, _, H, W) in zip(
                    reason_outputs, prepared):
                if not reason_output:
                    out.append(None)
                    continue
                try:
                    out.append(extract_selected_obj_ids(
                        reason_output, out_t, pred_obj, self.sam_predictor,
                        W, H,
                        self.clip[0] if use_clip else None,
                        self.clip[1] if use_clip else None,
                        restrict_to_dominant=restrict_to_dominant,
                    ))
                except Exception as exc2:
                    print(f"[viewer] LMSeg failed for one view: {exc2}")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    out.append(None)
            return out

    def glspag_query(self, prompt: str, view_idx: int = 0,
                     n_cluster: int = 24, n_global: int = 8,
                     refine: bool = True, itr_finetune: int = 50):
        """Run the full GLSpaG pipeline (paper Sec. 3.3 + 3.4).

        1. **Global**: sample ``n_global`` diverse views, run LMSeg on each,
           vote on the 3D instance id, and build the coarse 3D mask (Eq. 6).
        2. **Local**: pick the views that observe the winning id, run LMSeg
           again on them to obtain fine SAM masks, and refine the 3D mask so
           that its rendering matches those masks (Eq. 8).

        This is what ``reason_seg.py`` does, but exposed interactively.
        """
        from collections import Counter

        from reasoneditor.id_utils import (
            extract_selected_obj_ids,
            extract_selected_obj_ids_batch,
        )

        # ---------------- global stage -------------------------------
        global_cams = self._global_views(n_cluster=n_cluster, n_global=n_global)

        # 1) Render every global view and write it out for the MLLM.
        rendered = []
        for cam in global_cams:
            with torch.no_grad():
                out_pkg = render(cam, self.gaussians, self.pipeline, self.background)
            out = out_pkg["render"]
            pred_obj = torch.argmax(self.classifier(out_pkg["render_object"]), dim=0)
            _, H, W = out.shape

            tmp_img = os.path.join(REPO_ROOT, "tmp_add", f"viewer_glspag_{id(cam)}.jpg")
            os.makedirs(os.path.dirname(tmp_img), exist_ok=True)
            tensor_to_pil(out).save(tmp_img, quality=95)
            rendered.append((cam, out, pred_obj, tmp_img, H, W))

        # 2) Ask the MLLM about all of them **in parallel**.  The call is
        #    network-bound (~7 s per view), so issuing the requests
        #    concurrently is what turns the linear cost into the cost of the
        #    slowest single request.
        raw_outputs = self._reason_parallel(
            [(tmp, prompt) for _, _, _, tmp, _, _ in rendered]
        )

        # 3) Translate + run SAM/CLIP per view (GPU work, done serially).
        #    The Chinese -> English translation is a network call, so it is
        #    batched across the views before the serial SAM/CLIP part.
        english_outputs = self._ensure_english_labels_batch(
            [_extract_json_block(r) if r else "" for r in raw_outputs]
        )

        per_view = []          # (prob, view, sel_ids, reason_output, mask)
        batched = self._extract_ids_batch(
            english_outputs, rendered, restrict_to_dominant=True,
            use_clip=True,
        )
        for (cam, out, pred_obj, _, H, W), reason_output, res in zip(
                rendered, english_outputs, batched):
            if not reason_output:
                continue
            if res is None:
                print("[viewer] GLSpaG global view failed")
                continue
            sel_ids, boxes, mask, probs = res
            if probs is None or len(sel_ids) == 0:
                continue
            per_view.append((float(probs), cam, sel_ids, reason_output, mask))

        if not per_view:
            return None

        # Vote: keep the top-10 views by CLIP confidence, then take the most
        # frequently voted instance id (paper Sec. 3.3).
        top_k = sorted(per_view, key=lambda x: -x[0])[:10]
        votes = Counter()
        for _, _, sel_ids, _, _ in top_k:
            votes.update(int(i) for i in sel_ids.cpu().tolist())
        if not votes:
            return None
        best_id, n_votes = votes.most_common(1)[0]

        mask3d = self.mask3d_for_ids([best_id])

        # ---------------- local stage --------------------------------
        n_local = 0
        if refine:
            n_local = self._local_refine(prompt, best_id, mask3d,
                                         n_cluster=n_cluster, seed=0)

        return {
            "id": int(best_id),
            "votes": int(n_votes),
            "n_global_views": len(per_view),
            "n_local_views": n_local,
            "mask3d": mask3d,
            "per_view": [
                {"id": int(i), "prob": float(p)}
                for p, _, sel, _, _ in per_view
                for i in [int(sel[0].item())] if len(sel)
            ],
        }

    def _reason_parallel(self, items: list) -> list:
        """Ask the MLLM about several views concurrently.

        ``items`` is a list of ``(image_path, prompt)`` pairs.  The result is
        a list of raw answers in the same order; a view whose request failed
        yields ``None`` instead of aborting the whole batch.

        The MLLM backend may or may not provide a batch API (the local
        Qwen2.5-VL backend cannot be driven from several threads because it
        shares one CUDA model).  When no batch API is available the calls
        are issued from a thread pool anyway -- they are network-bound, so
        the GIL is not the bottleneck.
        """
        if not items:
            return []

        model = self.reason_model
        batch = getattr(model, "reason_batch", None)
        if callable(batch):
            try:
                return batch(items, max_workers=self.mllm_max_workers)
            except TypeError:
                # Older signature without ``max_workers``.
                return batch(items)

        from concurrent.futures import ThreadPoolExecutor

        def _one(item):
            try:
                return model.reason(item[0], item[1])
            except Exception as exc:  # pragma: no cover - network dependent
                print(f"[viewer] MLLM call failed: {exc}")
                return None

        workers = max(1, min(self.mllm_max_workers, len(items)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_one, items))

    def _local_refine(self, prompt: str, target_id: int, mask3d: torch.Tensor,
                      n_cluster: int = 24, seed: int = 0, itr_finetune: int = 50):
        """Local stage (paper Sec. 3.4): refine the coarse 3D mask.

        The views that observe ``target_id`` are rendered, LMSeg is run on
        each to get a *fine* SAM mask, and the 3D mask is optimised so that
        its rasterisation matches those masks (Eq. 8).  Only the mask is
        optimised -- geometry and appearance stay frozen.
        """
        from reasoneditor.id_utils import extract_selected_obj_ids

        train_views = self.scene.getTrainCameras()
        reps = self._kmeans_representatives(train_views, n_cluster=n_cluster, seed=seed)

        # Eq. 7: keep the representative views whose instance map contains
        # ID_y, ranked by how many pixels of ID_y they show (top-8, the same
        # rule as ``sample_reason_cameras_cluster_then_find_id``).
        candidates = []
        for cam in reps:
            with torch.no_grad():
                out_pkg = render(cam, self.gaussians, self.pipeline, self.background)
            out = out_pkg["render"]
            pred_obj = torch.argmax(self.classifier(out_pkg["render_object"]), dim=0)
            pix = int((pred_obj == target_id).sum().item())
            if pix > 0:
                candidates.append((pix, cam, out, pred_obj))
        candidates.sort(key=lambda x: -x[0])
        candidates = candidates[:8]

        selected_views, selected_masks = [], []

        # 1) Render + write out the candidate views.
        prepared = []
        for _, cam, out, pred_obj in candidates:
            _, H, W = out.shape
            tmp_img = os.path.join(REPO_ROOT, "tmp_add", f"viewer_local_{id(cam)}.jpg")
            os.makedirs(os.path.dirname(tmp_img), exist_ok=True)
            tensor_to_pil(out).save(tmp_img, quality=95)
            prepared.append((cam, out, pred_obj, tmp_img, H, W))

        # 2) Ask the MLLM about all of them in parallel (network-bound).
        raw_outputs = self._reason_parallel(
            [(tmp, prompt) for _, _, _, tmp, _, _ in prepared]
        )

        # 3) SAM per view (GPU work, serial).  The Chinese -> English
        #    translation is batched across the views first.
        english_outputs = self._ensure_english_labels_batch(
            [_extract_json_block(r) if r else "" for r in raw_outputs]
        )

        for (cam, out, pred_obj, _, H, W), reason_output, res in zip(
                prepared, english_outputs, self._extract_ids_batch(
                    english_outputs, prepared, restrict_to_dominant=False,
                    use_clip=False,
                )):
            if not reason_output:
                continue
            if res is None:
                print("[viewer] GLSpaG local view failed")
                continue

            sel_ids, _, mask, _ = res
            if target_id in sel_ids.cpu().tolist() and int(mask.sum().item()) > 0:
                selected_views.append(cam)
                selected_masks.append(mask.clone().cpu())

        return self._optimise_mask3d(mask3d, selected_views, selected_masks, itr_finetune)

    def _refine_ids_with_sam(self, ids, mask3d, view_idx, n_cluster=24, itr_finetune=50):
        """Use ID projections as SAM prompts, without language inference."""
        import cv2

        reps = self._kmeans_representatives(
            self.scene.getTrainCameras(), n_cluster=n_cluster, seed=0)
        # Include the displayed camera even when clustering did not select it.
        current = self.views[view_idx]
        if all(cam is not current for cam in reps):
            reps = list(reps) + [current]
        selected_views, selected_masks = [], []
        for target_id in ids:
            candidates = []
            for cam in reps:
                with torch.no_grad():
                    pkg = render(cam, self.gaussians, self.pipeline, self.background)
                    pred = self.classifier(pkg["render_object"]).argmax(dim=0)
                projection = (pred == target_id).detach().cpu().numpy().astype(np.uint8)
                # Detached ID noise must not inflate the SAM box to the full image.
                count, labels, stats, _ = cv2.connectedComponentsWithStats(projection, 8)
                if count <= 1:
                    continue
                component = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
                area = int(stats[component, cv2.CC_STAT_AREA])
                if area < 16:
                    continue
                component_mask = (labels == component).astype(np.uint8)
                candidates.append((area, cam, component_mask))
            candidates.sort(key=lambda item: -item[0])
            for _, cam, projection in candidates[:8]:
                with torch.no_grad():
                    rgb = render(cam, self.gaussians, self.pipeline, self.background)["render"]
                    ys, xs = np.nonzero(projection)
                    height, width = projection.shape
                    padding = max(2, round(0.05 * max(xs.max() - xs.min(), ys.max() - ys.min())))
                    box = np.array([max(0, xs.min() - padding), max(0, ys.min() - padding),
                                    min(width - 1, xs.max() + padding),
                                    min(height - 1, ys.max() + padding)], dtype=np.float32)
                    distance = cv2.distanceTransform(
                        np.pad(projection, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
                    py, px = np.unravel_index(distance.argmax(), distance.shape)
                    self.sam_predictor.set_image(to_np(rgb))
                    masks, scores, _ = self.sam_predictor.predict(
                        point_coords=np.array([[px, py]], dtype=np.float32),
                        point_labels=np.array([1], dtype=np.int32),
                        box=box, multimask_output=True)
                # Pick the proposal that best agrees with the selected instance.
                masks = np.asarray(masks, dtype=bool)
                intersection = (masks & projection.astype(bool)).sum(axis=(1, 2))
                union = (masks | projection.astype(bool)).sum(axis=(1, 2))
                best = int(np.argmax(intersection / np.maximum(union, 1)))
                mask = masks[best]
                if not mask[py, px] or intersection[best] == 0:
                    continue
                selected_views.append(cam)
                selected_masks.append(torch.from_numpy(mask.copy()))
        # For multiple IDs, merge per-view SAM masks before fitting their union.
        merged = {}
        for cam, mask in zip(selected_views, selected_masks):
            key = id(cam)
            if key in merged:
                merged[key][1] |= mask
            else:
                merged[key] = [cam, mask.clone()]
        return self._optimise_mask3d(
            mask3d, [item[0] for item in merged.values()],
            [item[1] for item in merged.values()], itr_finetune)

    def _optimise_mask3d(self, mask3d, selected_views, selected_masks, itr_finetune=50):
        """Shared Eq. 8 fitting for language and ID-prompted SAM masks."""
        if not selected_views:
            return 0

        # Eq. 8: minimise ||render(M_3D) - M_2D||_1 over the selected views.
        mask_opt = mask3d.detach().clone().float().requires_grad_(True)
        opt = torch.optim.Adam([mask_opt], lr=0.05, eps=1e-15)

        from utils.loss_utils import l1_loss

        for step in range(itr_finetune):
            idx = step % len(selected_views)
            cam = selected_views[idx]
            target = selected_masks[idx].to(self.device).float()
            with torch.no_grad():
                out_pkg = render(cam, self.gaussians, self.pipeline, self.background)
            pkg = render_mask(cam, self.gaussians, self.pipeline, self.background, mask_opt)
            rendered = pkg["render"][0:1]
            if target.dim() == 2:
                target = target.unsqueeze(0)
            if rendered.shape[-2:] != target.shape[-2:]:
                continue
            loss = l1_loss(rendered, target.expand_as(rendered))
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                mask_opt.clamp_(0.0, 1.0)

        self._last_mask3d = mask_opt.detach()
        return len(selected_views)

    # ------------------------------------------------------------------ #
    # id inspection
    # ------------------------------------------------------------------ #
    def inspect_ids(self, view_idx: int = 0):
        """Return the per-id pixel statistics of the current view."""
        view, out, pred_obj = self.render_view(view_idx)
        ids, counts = torch.unique(pred_obj, return_counts=True)
        ids = ids.cpu().numpy()
        counts = counts.cpu().numpy()
        total = counts.sum()

        rows = []
        for oid, c in zip(ids, counts):
            if oid < 0:
                continue
            rows.append({"id": int(oid), "pixels": int(c), "ratio": float(c / total)})
        rows.sort(key=lambda r: -r["pixels"])
        return rows

    # ------------------------------------------------------------------ #
    # id inspection
    # ------------------------------------------------------------------ #
    def highlight_ids(self, ids: list, view_idx: int | None = None, glspag: bool = False):
        """Render ``view_idx`` with the given 3D object ids highlighted in red.

        This is what the "当前视角中的 3D 物体 id" table uses: clicking an id
        highlights that object without MLLM calls. With ``glspag=True``,
        ID projections prompt SAM in multiple views before Eq. 8 refinement.

        Returns a dict with the highlighted ``overlay`` image, the ids that
        were actually found in the view and their pixel statistics.
        """
        if view_idx is None:
            view_idx = self.current_view_idx

        wanted = []
        for i in ids:
            try:
                i = int(i)
            except (TypeError, ValueError):
                continue
            if i >= 0 and i not in wanted:
                wanted.append(i)

        view, out, pred_obj = self.render_view(view_idx)
        rgb = tensor_to_pil(out["render"])

        if not wanted:
            return {
                "rgb": rgb,
                "overlay": overlay_mask(rgb, np.zeros(rgb.size[1::-1], dtype=bool)),
                "ids": [],
                "missing": [],
                "pixels": 0,
                "glspag": False,
                "n_local_views": 0,
            }

        mask = torch.zeros_like(pred_obj, dtype=torch.bool)
        missing = []
        for i in wanted:
            hit = (pred_obj == i)
            if not bool(hit.any()):
                missing.append(i)
            mask |= hit

        mask_np = mask.detach().cpu().numpy()

        # Also activate the *3D* mask of this id so that the free-orbit
        # camera shows the object's true 3D extent from any viewpoint.
        n_local = 0
        if wanted:
            coarse = self.set_active_ids(wanted)
            if glspag:
                n_local = self._refine_ids_with_sam(wanted, coarse, view_idx)
                if n_local and self._last_mask3d is not None:
                    refined = self._last_mask3d
                    if self.prune_masks:
                        refined = self.prune_mask_components(refined)
                    self._active_mask3d = refined
                    with torch.no_grad():
                        pkg = render_mask(view, self.gaussians, self.pipeline,
                                          self.background, refined)
                    mask_np = pkg["render"][0].detach().cpu().numpy() > 0.5
        else:
            self.clear_active_mask()

        return {
            "rgb": rgb,
            "overlay": overlay_mask(rgb, mask_np),
            "ids": [i for i in wanted if i not in missing],
            "missing": missing,
            "pixels": int(mask_np.sum()),
            "glspag": bool(n_local),
            "n_local_views": n_local,
            "refinement_requested": glspag,
        }


def _extract_json_block(text: str) -> str:
    """Keep only the JSON part of an MLLM answer."""
    if text is None:
        return ""
    if "```" in text:
        for part in text.split("```"):
            cand = part.strip()
            if cand.startswith("json"):
                cand = cand[4:]
            if cand.startswith("["):
                return cand
    return text


# --------------------------------------------------------------------------- #
# web server
# --------------------------------------------------------------------------- #
def build_app(viewer: RealmViewer):
    from flask import Flask, jsonify, request, send_file

    app = Flask(__name__)
    lock = threading.Lock()

    @app.route("/")
    def index():
        return INDEX_HTML

    @app.route("/api/state")
    def state():
        with lock:
            view, out, pred_obj = viewer.render_view(viewer.current_view_idx)
        rgb = tensor_to_pil(out["render"])
        return jsonify({
            "n_views": len(viewer.views),
            "n_train": len(viewer.scene.getTrainCameras()),
            "n_test": len(viewer.scene.getTestCameras()),
            "view_idx": viewer.current_view_idx,
            "orbit_radius": viewer.orbit_radius,
            "rgb": to_png_bytes(rgb),
            # The selected-object panel is *always* populated: without a
            # selection it simply shows the plain render (no red highlight).
            "overlay": to_png_bytes(rgb),
            "feature": to_png_bytes(
                Image.fromarray(_feature_to_rgb(out["render_object"]))
            ),
            "ids": viewer.inspect_ids(viewer.current_view_idx),
        })

    @app.route("/api/highlight", methods=["POST"])
    def highlight():
        """Highlight one or more 3D object ids in the selected-object panel.

        Called when the user clicks a row in the "当前视角中的 3D 物体 id"
        table. Optional GLSpaG refinement uses ID-prompted SAM without MLLM calls.
        """
        data = request.get_json(force=True) or {}
        raw_ids = data.get("ids")
        if raw_ids is None:
            raw_ids = [data.get("id")]
        if not isinstance(raw_ids, (list, tuple)):
            raw_ids = [raw_ids]
        view_idx = int(data.get("view_idx", viewer.current_view_idx))
        if data.get("prune_mode") is not None:
            viewer.set_prune_mode(data.get("prune_mode"))
        elif data.get("prune") is not None:
            viewer.set_prune_mode("scale" if data.get("prune") else "off")
        threshold = data.get("threshold")
        if threshold is not None:
            viewer.mask_threshold = min(1.0, max(0.0, float(threshold)))

        try:
            with lock:
                res = viewer.highlight_ids(list(raw_ids), view_idx=view_idx,
                                           glspag=bool(data.get("glspag", False)))
        except Exception as exc:  # pragma: no cover
            return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

        return jsonify({
            "overlay": to_png_bytes(res["overlay"]),
            "rgb": to_png_bytes(res["rgb"]),
            "ids": res["ids"],
            "missing": res["missing"],
            "pixels": res["pixels"],
            "glspag": res["glspag"],
            "n_local_views": res["n_local_views"],
            "refinement_requested": res.get("refinement_requested", False),
        })

    @app.route("/api/query", methods=["POST"])
    def query():
        data = request.get_json(force=True) or {}
        prompt = (data.get("prompt") or "").strip()
        if not prompt:
            return jsonify({"error": "prompt is required"}), 400

        view_idx = int(data.get("view_idx", viewer.current_view_idx))
        # Whether to run the full GLSpaG pipeline (paper Sec. 3.3/3.4) or
        # the single-view LMSeg (Sec. 3.2).
        glspag = bool(data.get("glspag", False))
        # Fragment-cleanup method for the 3D mask (see prune_mask_components).
        if data.get("prune_mode") is not None:
            viewer.set_prune_mode(data.get("prune_mode"))
        elif data.get("prune") is not None:
            viewer.set_prune_mode("scale" if data.get("prune") else "off")

        try:
            with lock:
                res = viewer.query(prompt, view_idx=view_idx, glspag=glspag)
        except Exception as exc:  # pragma: no cover
            return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

        payload = {
            "rgb": to_png_bytes(res["rgb"]),
            "overlay": to_png_bytes(res["overlay"]),
            "ids": res["ids"],
            "boxes": res["boxes"],
            "prob": res["prob"],
            "raw": res["raw"],
            "glspag": res.get("glspag", False),
        }
        if res.get("error"):
            payload["error"] = res["error"]
        if res.get("votes") is not None:
            payload["votes"] = res["votes"]
            payload["n_global_views"] = res.get("n_global_views")
            payload["n_local_views"] = res.get("n_local_views")
        return jsonify(payload)

    @app.route("/api/prune_mask", methods=["POST"])
    def prune_mask():
        """Set the fragment-cleanup method and re-apply it to the selection.

        Accepts ``prune_mode`` in {off, scale, adaptive, bridge}
        (the UI buttons); the legacy boolean ``prune`` is still honoured
        (True -> scale, False -> off) for older clients/tests.
        """
        data = request.get_json(force=True) or {}
        ids = data.get("ids") or []
        with lock:
            if data.get("prune_mode") is not None:
                mode = viewer.set_prune_mode(data.get("prune_mode"))
            elif data.get("prune") is not None:
                mode = viewer.set_prune_mode(
                    "scale" if data.get("prune") else "off")
            else:
                mode = viewer.prune_mode
            prune = mode != "off"
            if ids:
                if (viewer._last_mask3d is not None and
                        set(map(int, ids)) == set(viewer._active_ids)):
                    mask = viewer._last_mask3d
                    viewer._active_mask3d = (viewer.prune_mask_components(mask)
                                             if prune else mask)
                else:
                    viewer.set_active_ids(list(ids), prune=prune)
            kept = (int((viewer._active_mask3d > 0.5).sum())
                    if viewer._active_mask3d is not None else None)
        return jsonify({"ok": True, "prune": prune, "prune_mode": mode,
                        "kept_gaussians": kept})

    @app.route("/api/mask_threshold", methods=["POST"])
    def mask_threshold():
        """Set the 3D-mask confidence threshold and rebuild the selection.

        The slider in the query panel drives this: dragging it re-derives the
        coarse mask of the currently selected ids with the new cut, so the
        highlighted object and its inspector update live.
        """
        data = request.get_json(force=True) or {}
        thr = min(1.0, max(0.0, float(data.get("threshold", 0.5))))
        ids = [int(i) for i in (data.get("ids") or [])]
        view_idx = int(data.get("view_idx", viewer.current_view_idx))
        if data.get("prune_mode") is not None:
            viewer.set_prune_mode(data.get("prune_mode"))
        elif data.get("prune") is not None:
            viewer.set_prune_mode("scale" if data["prune"] else "off")
        payload = {"threshold": thr, "ids": ids}
        try:
            with lock:
                viewer.mask_threshold = thr
                if ids:
                    # Rebuilds the mask from the classifier probabilities at
                    # the new cut.
                    res = viewer.highlight_ids(ids, view_idx=view_idx)
                    # Show the *3D* mask (not the instance-id map) in the
                    # overlay, so the slider's effect is visible in 2D too.
                    if viewer._active_mask3d is not None:
                        with torch.no_grad():
                            pkg = render_mask(viewer.views[view_idx], viewer.gaussians,
                                              viewer.pipeline, viewer.background,
                                              viewer._active_mask3d)
                        m3d = pkg["render"][0].detach().cpu().numpy() > 0.5
                        payload["overlay"] = to_png_bytes(overlay_mask(res["rgb"], m3d))
                        payload["pixels"] = int(m3d.sum())
                    else:
                        payload["overlay"] = to_png_bytes(res["overlay"])
                        payload["pixels"] = res["pixels"]
                else:
                    viewer.clear_active_mask()
        except Exception as exc:  # pragma: no cover
            return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500
        return jsonify(payload)

    @app.route("/api/clear_mask", methods=["POST"])
    def clear_mask():
        """Remove the highlighted 3D mask (the orbit camera goes back to plain RGB)."""
        with lock:
            viewer.clear_active_mask()
        return jsonify({"ok": True})

    @app.route("/api/orbit", methods=["POST"])
    def orbit():
        data = request.get_json(force=True) or {}
        object_only = bool(data.get("object_only", False))
        yaw = float(data.get("yaw", 0.0))
        pitch = float(data.get("pitch", 0.0))
        dist = float(data.get("dist", 1.0))
        pan = data.get("pan") or [0.0, 0.0]
        # Free-flight movement (WASD): (forward, right, up) in world units,
        # relative to the current camera orientation.
        move = data.get("move") or [0.0, 0.0, 0.0]
        # The interactive camera follows the *current* RGB view so that the
        # two panels always start from the very same viewpoint.
        view_idx = int(data.get("view_idx", viewer.current_view_idx))
        # Interactive previews use a smaller frame + JPEG (PNG encoding alone
        # costs ~72 ms and dominates the perceived latency).
        size = int(data.get("size", 480))
        quality = int(data.get("quality", 82))

        try:
            with lock:
                if object_only:
                    out = viewer.render_object_orbit(
                        yaw, pitch, dist, size=size, view_idx=view_idx,
                        pan=(float(pan[0]), float(pan[1])),
                        move=(float(move[0]), float(move[1]), float(move[2])))
                else:
                    out = viewer.render_orbit(yaw, pitch, dist, size=size,
                                              view_idx=view_idx,
                                              pan=(float(pan[0]), float(pan[1])),
                                              move=(float(move[0]), float(move[1]),
                                                    float(move[2])))
            if out is None:
                rgb = Image.new("RGB", (size, int(size * 0.75)))
                return jsonify({"rgb": to_jpeg_bytes(rgb, quality), "empty": True})
        except Exception as exc:  # pragma: no cover
            return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

        img = tensor_to_pil(out["render"])
        if quality >= 100:
            encoded = to_png_bytes(img)
        else:
            encoded = to_jpeg_bytes(img, quality=quality)
        payload = {"rgb": encoded}
        if object_only:
            payload["n_gaussians"] = out["n_gaussians"]
            payload["radius"] = out["radius"]
        return jsonify(payload)

    @app.route("/api/set_view", methods=["POST"])
    def set_view():
        data = request.get_json(force=True) or {}
        idx = int(data.get("view_idx", 0))
        idx = max(0, min(idx, len(viewer.views) - 1))
        viewer.current_view_idx = idx
        return jsonify({"view_idx": idx})

    return app


def _feature_to_rgb(features: torch.Tensor) -> np.ndarray:
    """PCA colourisation of the 16-D feature field (same as ``render.py``)."""
    from sklearn.decomposition import PCA

    f = features.detach()
    H, W = f.shape[1], f.shape[2]
    flat = f.view(f.shape[0], -1).T.cpu().numpy()
    pca = PCA(n_components=3)
    out = pca.fit_transform(flat).reshape(H, W, 3)
    out = 255 * (out - out.min()) / (out.max() - out.min())
    return out.astype(np.uint8)


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>REALM · 3D 高斯泼溅开放世界推理查看器</title>
<style>
  :root {
    --bg: #f4f6fa; --panel: #ffffff; --line: #dde2ea;
    --fg: #1b1f27; --dim: #6a7383; --accent: #2563eb; --ok: #2563eb;
    --hover: #eef1f6; --field: #fbfcfe;
    /* 板块之间的缝隙。JS 里算板块高度时也用这个值，两边必须一致。 */
    --gap: 8px;
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font:14px/1.5 -apple-system,"Segoe UI",Roboto,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif; }
  header { padding:9px 14px; border-bottom:1px solid var(--line);
           display:flex; align-items:baseline; gap:12px; }
  header h1 { margin:0; font-size:16px; letter-spacing:.3px; }
  header .sub { color:var(--dim); font-size:12.5px; }
  main { display:grid; grid-template-columns: 1fr 380px; gap:var(--gap);
         padding:10px; align-items:start; }
  @media (max-width: 1100px) { main { grid-template-columns: 1fr; } }

  /* ------------------------------------------------------------------ *
   * 左栏顶部的统计条：统计信息在左，「视角编号」选择器固定在最右边。
   * ------------------------------------------------------------------ */
  .statbar { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
  .viewpicker { margin-left:auto; display:flex; align-items:center; gap:6px; }
  .viewpicker label { margin:0; white-space:nowrap; }
  .viewpicker input { width:82px; }

  /* ------------------------------------------------------------------ *
   * 右栏：每个板块高度固定，内容变长时在板块内部滚动。
   * ------------------------------------------------------------------ *
   * 板块高度由 syncAsideHeight() 按左栏（四个视口）的高度换算后写进
   * --r1..--r4，整体再由 --aside-max 约束，于是两栏底边对齐。
   */
  aside { height:var(--aside-max, auto); overflow:hidden;
          display:grid; gap:var(--gap);
          grid-template-rows:var(--r1,auto) var(--r2,auto) var(--r3,auto); }
  aside > .panel { display:flex; flex-direction:column; min-height:0;
                   overflow:hidden; margin:0 !important; }
  /* 板块标题固定，body 区域可滚动。 */
  aside > .panel > h3 { flex:0 0 auto; }
  .pbody { flex:1 1 auto; min-height:0; overflow-y:auto; overflow-x:hidden;
           padding-right:4px; scrollbar-width:thin;
           scrollbar-color:#cfd6e0 transparent; }
  .pbody::-webkit-scrollbar { width:7px; }
  .pbody::-webkit-scrollbar-track { background:transparent; }
  .pbody::-webkit-scrollbar-thumb { background:#cfd6e0; border-radius:4px; }
  .pbody::-webkit-scrollbar-thumb:hover { background:#b6bfcd; }
  /* 面板底部固定的操作区（按钮 / 状态）。 */
  .pfoot { flex:0 0 auto; margin-top:8px; }
  /* 原始输出 textarea 跟着板块高度伸缩（板块本身不高，所以窗口也小）。 */
  .pbody textarea { width:100%; height:100%; min-height:36px; resize:none; }
  /* id 列表在 .pbody 里滚动，不再需要单独的 .scroll 限高。 */
  .scroll { max-height:none; overflow:visible; }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:10px;
           padding:11px 12px; }
  .row { display:flex; gap:10px; flex-wrap:wrap; }
  /* 四个视口合并到同一个板块里，用一个 2x2 grid 排布，缝隙尽量小。 */
  .imgs { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
  .imgs figure { margin:0; position:relative; }
  .imgs img { width:100%; border-radius:8px; display:block; background:#e9edf3;
              aspect-ratio:986 / 620; object-fit:cover; }
  /* 视口板块本身内边距收紧，省出空间给图像本身。 */
  .panel.viewports { padding:8px; }
  /* 标题 / 徽标浮在图像下方，不占用额外行高 —— 这样 2x2 的四格
     高度完全一致，视觉上更紧凑。 */
  .imgs figcaption { color:var(--dim); font-size:12px; margin-top:3px; }
  .imgs .cap { position:absolute; left:0; right:0; bottom:0;
               padding:3px 8px; font-size:12px; color:#fff;
               background:linear-gradient(transparent, rgba(0,0,0,.62));
               border-radius:0 0 8px 8px; pointer-events:none; }
  .imgs .maskbadge { position:absolute; left:6px; top:6px; max-width:calc(100% - 12px);
                     pointer-events:none; }
  /* 键位提示浮在图像上（轨道相机视口），用半透明深色底保证可读性。 */
  .imgs .keyhint { position:absolute; left:6px; right:6px; bottom:24px;
                   margin:0; padding:3px 6px; border-radius:6px;
                   background:rgba(0,0,0,.45); color:#fff; font-size:11px;
                   line-height:1.55; }
  .imgs .keyhint kbd { background:rgba(255,255,255,.16); color:#fff;
                       border-color:rgba(255,255,255,.3); }
  label { display:block; color:var(--dim); font-size:12px; margin:9px 0 4px; }
  input, select, textarea, button {
    width:100%; background:var(--field); color:var(--fg); border:1px solid var(--line);
    border-radius:7px; padding:7px 9px; font-size:13.5px; font-family:inherit;
  }
  input:focus, select:focus, textarea:focus {
    outline:none; border-color:var(--accent); box-shadow:0 0 0 3px rgba(37,99,235,.12);
  }
  textarea { min-height:72px; resize:vertical; font-family:ui-monospace,Menlo,monospace; font-size:12px; }
  button { cursor:pointer; background:var(--hover); border-color:var(--line); color:var(--fg); }
  button:hover { background:#e4e9f0; }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }
  button.primary:hover { filter:brightness(1.08); }
  .chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; }
  .chip { padding:4px 9px; border-radius:20px; background:var(--hover); border:1px solid var(--line);
          font-size:12px; cursor:pointer; color:var(--fg); }
  .chip:hover { background:#e4e9f0; }
  .prune-btns { display:flex; flex-wrap:wrap; gap:5px; margin-top:4px; }
  .prune-btns button { width:auto; flex:1 1 auto; padding:5px 7px; font-size:11.5px; border-radius:16px; }
  .prune-btns button.active { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th,td { text-align:left; padding:5px 6px; border-bottom:1px solid var(--line); }
  th { color:var(--dim); font-weight:500; }
  /* 键值表（如选择结果）固定首列宽度并禁止换行，避免长 JSON 把首列
     挤到最小宽度、把中文标签压成竖排。 */
  table.kv { table-layout:fixed; }
  table.kv td.k { width:78px; white-space:nowrap; color:var(--dim); }
  table.kv td.v { word-break:break-word; }
  table.kv td.v code { font-family:ui-monospace,Menlo,monospace; font-size:11.5px; }
  table.kv td.v .bx { display:block; }
  .scroll { max-height:290px; overflow:auto; }
  .hint { color:var(--dim); font-size:12px; margin-top:6px; }
  .ok { color:var(--ok); } .warn { color:#d97706; }
  /* 置信度滑块：用强调色统一轨道与滑块，而不是浏览器默认的蓝/灰。 */
  input[type=range] { width:100%; -webkit-appearance:none; appearance:none;
                      height:4px; border-radius:2px; background:#cdd4de;
                      outline:none; margin:2px 0 0; padding:0; border:none; }
  input[type=range]::-webkit-slider-thumb { -webkit-appearance:none; appearance:none;
                      width:14px; height:14px; border-radius:50%;
                      background:var(--accent); border:2px solid #fff;
                      box-shadow:0 1px 3px rgba(0,0,0,.3); cursor:pointer; }
  input[type=range]::-moz-range-thumb { width:12px; height:12px; border-radius:50%;
                      background:var(--accent); border:2px solid #fff;
                      box-shadow:0 1px 3px rgba(0,0,0,.3); cursor:pointer; }
  .dim { color:var(--dim); }
  .stat { display:flex; gap:12px; flex-wrap:wrap; color:var(--dim); font-size:12.5px; }
  .stat b { color:var(--fg); font-weight:600; }
  .orbit { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; }
  /* ---- 轨道相机交互 ---- */
  .orbitimg { cursor:grab; touch-action:none; user-select:none; }
  .orbitimg.dragging { cursor:grabbing; }
  #img_orbit.keyboard { cursor:move; }
  /* 物体视察视口的角标：显示高斯数量，未选物体时给出提示。 */
  .imgs .objbadge { position:absolute; right:6px; top:6px; max-width:calc(100% - 12px);
                    padding:4px 8px; border-radius:6px; pointer-events:none;
                    background:rgba(255,255,255,.92); border:1px solid var(--line);
                    color:var(--dim); font-size:11.5px; }
  .imgs .objbadge.on { color:var(--accent); border-color:rgba(37,99,235,.45); }
  /* ---- WASD 键位提示 ---- */
  .keyhint { margin-top:6px; color:var(--dim); font-size:11.5px; line-height:1.6;
             opacity:.35; transition:opacity .18s ease; }
  .keyhint kbd { display:inline-block; padding:1px 5px; margin:0 1px;
                 border:1px solid var(--line); border-bottom-width:2px;
                 border-radius:4px; background:var(--hover); color:var(--fg);
                 font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
                 font-size:10.5px; }
  /* ---- GLSpaG 开关 ---- */
  .switchrow { display:flex; align-items:flex-start; gap:8px; cursor:pointer;
               color:var(--fg); font-size:12.5px; margin-bottom:1px; }
  .switchrow input { display:none; }
  .switch { position:relative; flex:0 0 auto; width:34px; height:19px; margin-top:1px;
            border-radius:10px; background:#cdd4de; transition:background .18s ease; }
  .switch::after { content:""; position:absolute; top:2px; left:2px; width:15px; height:15px;
                   border-radius:50%; background:#fff; box-shadow:0 1px 2px rgba(0,0,0,.25);
                   transition:transform .18s ease; }
  .switchrow input:checked + .switch { background:var(--accent); }
  .switchrow input:checked + .switch::after { transform:translateX(15px); }
  .switchlabel em { display:block; font-style:normal; color:var(--dim); font-size:11px;
                    line-height:1.5; margin-top:2px; }
  /* ---- 3D 掩码状态徽标 ---- */
  /* 浮在轨道相机图像顶部（.imgs .maskbadge 定位在图像上方）。 */
  .maskbadge { display:none; padding:4px 8px; border-radius:6px;
               background:rgba(255,255,255,.92); border:1px solid rgba(37,99,235,.45);
               color:var(--accent); font-size:11.5px; }
  .maskbadge.on { display:block; }
  /* ---- 可点击的 3D 物体 id 列表 ---- */
  #idlist tr { cursor:pointer; }
  #idlist tr:hover { background:var(--hover); }
  #idlist tr.active { background:rgba(37,99,235,.12); }
  #idlist tr.active td:first-child { color:var(--accent); font-weight:700; }
  #idlist tr.active td:first-child::before {
    content:"\25CF"; color:var(--accent); margin-right:4px; font-size:9px; vertical-align:middle;
  }
  .idhint { color:var(--dim); font-size:11.5px; margin-top:7px; }
</style>
</head>
<body>
<header>
  <h1>REALM</h1>
  <span class="sub">3D 高斯泼溅 · 开放世界推理与编辑</span>
  <span class="sub" id="badge" style="margin-left:auto"></span>
</header>

<main>
  <section>
    <div class="panel" style="margin-bottom:8px">
      <div class="statbar">
      <div class="stat" id="stats">加载中…</div>
        <div class="viewpicker">
          <label for="view_idx">视角编号</label>
          <input id="view_idx" type="number" value="0" min="0">
    </div>
      </div>
    </div>

    <!-- 四个视口合并在同一个板块内（2x2），缝隙收紧 -->
    <div class="panel viewports" style="margin-bottom:0">
      <div class="imgs">
        <figure>
          <img id="img_overlay">
          <figcaption class="cap">选中物体（红色高亮）</figcaption>
          <div class="maskbadge" id="maskbadge"></div>
        </figure>
        <figure>
          <img id="img_feat">
          <figcaption class="cap">特征场（PCA 可视化）</figcaption>
        </figure>
        <figure>
          <img id="img_obj" class="orbitimg">
          <figcaption class="cap">选中 3DGS 实例（仅渲染选中高斯 · 绕物体中心轨道）</figcaption>
          <div class="objbadge" id="objbadge">选择一个物体后可查看</div>
        </figure>
        <figure>
          <img id="img_orbit" class="orbitimg">
          <figcaption class="cap">自由轨道相机</figcaption>
          <div class="keyhint" id="keyhint">
            <kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> 前后左右移动 ·
            <kbd>Q</kbd><kbd>E</kbd> 升降 · <kbd>Shift</kbd> 加速 ·
            拖拽旋转 · 滚轮缩放 · 右键平移
          </div>
        </figure>
      </div>
    </div>
  </section>

  <aside>
    <!-- 板块 1：提问 -->
    <div class="panel">
      <h3 style="margin:0 0 6px;font-size:13.5px">向场景提问</h3>
      <div class="pbody">
        <label>文本提示词（隐式/显式）</label>
        <input id="prompt"
               placeholder="例如：有个孩子喜欢蓝色,找什么玩具她会开心？"
               value="有个孩子喜欢蓝色,找什么玩具她会开心？">
      <div class="chips" id="chips"></div>
        <label class="switchrow" style="margin-top:14px">
          <input type="checkbox" id="glspag" checked>
          <span class="switch"></span>
          <span class="switchlabel">
            启用 GLSpaG
            <em>多视角全局推理 + 局部精修（论文 §3.3 / §3.4）</em>
          </span>
        </label>
        <label>清理方法</label>
        <div class="prune-btns" id="prune_modes">
          <button type="button" data-mode="off">关闭</button>
          <button type="button" data-mode="scale" class="active">①尺度感知</button>
          <button type="button" data-mode="adaptive">②自适应半径</button>
          <button type="button" data-mode="bridge">③桥接合并</button>
        </div>
        <label for="confidence">3D 掩码置信度阈值
          <span id="confidence_val" class="dim">0.50</span></label>
        <input id="confidence" type="range" min="0.05" max="0.95" step="0.05" value="0.5">
      </div>
      <div class="pfoot">
        <button class="primary" onclick="query()">开始分割</button>
      <div class="hint" id="qstatus"></div>
      </div>
    </div>

    <!-- 板块 3：当前视角中的 3D 物体 id -->
    <div class="panel">
      <h3 style="margin:0 0 6px;font-size:13.5px">当前视角中的 3D 物体 id</h3>
      <div class="pbody">
        <table>
          <thead><tr><th>id</th><th>像素数</th><th>占比</th></tr></thead>
          <tbody id="idlist"></tbody>
        </table>
        <div class="idhint">点击任意 id 行，即可在左侧「选中物体」窗口中红色高亮该物体。</div>
      </div>
    </div>

    <!-- 板块 4：检测器原始输出 -->
    <div class="panel">
      <h3 style="margin:0 0 6px;font-size:13.5px">检测器原始输出</h3>
      <div class="pbody">
      <textarea id="raw" placeholder="检测器 / Agent 的 JSON 输出会显示在这里"></textarea>
      </div>
    </div>
  </aside>
</main>

<script>
const $ = id => document.getElementById(id);

/* 状态栏。query() / highlightId() 都要往里写状态，所以用一个安全的
 * setter：万一元素不存在也不会抛异常中断后面的逻辑（比如轨道相机重绘）。 */
function setStatus(html) {
  const el = $('qstatus');
  if (el) el.innerHTML = html;
}

const CHIPS_ZH = ["红色苹果",
                  "绿色椅子",
                  "有个孩子喜欢蓝色,找什么玩具她会开心？",
                  "桌面上那只白色陶瓷做成的手",
                  "桌上那只戴着红色帽子的小黄鸭",
                  "桌面上那个带着深绿色叶子的水果"];

function addChips(list) {
  list.forEach(c => {
  const d = document.createElement('div');
  d.className = 'chip'; d.textContent = c;
  d.onclick = () => { $('prompt').value = c; query(); };
  $('chips').appendChild(d);
});
}
addChips(CHIPS_ZH);

/* ------------------------------------------------------------------ *
 * 右栏高度跟随左栏
 * ------------------------------------------------------------------ *
 * 左栏是四个可视化视口（统计条 + 选中物体/特征场 + 选中 3DGS/轨道相机），
 * 右栏由 4 个板块组成。这里在运行时测量左栏的实际高度，按比例分配给
 * 4 个板块（写进 --r1..--r4），每个板块内部自己滚动，于是：
 *   - 两栏底边严格对齐；
 *   - 每个板块高度固定，信息变长时在板块内滚动，而不是把整页撑长。
 */
const LEFT = document.querySelector('main > section');
const RIGHT = document.querySelector('main > aside');
const PANELS = Array.from(document.querySelectorAll('aside > .panel'));

/* 每个板块的最小高度（px）与分配权重。
 * 板块 1（提问）内容最多（提示词框 + 提示词卡片 + 两个开关 + 置信度滑块
 * + 按钮），给它大头；板块 2（id 列表）内部可滚动；板块 3（原始输出）
 * 只要一个小窗口即可，JSON 长了在内部滚动。 */
const PANEL_MIN = [210, 124, 88];
const PANEL_WEIGHTS = [2.0, 1.2, 0.5];

function syncAsideHeight() {
  if (!LEFT || !RIGHT) return;
  // 单列布局（窄屏）时右栏直接跟在左栏下面，不需要内部滚动。
  // 用两栏的实际位置来判断，而不是查 media query —— 这样即使
  // 断点变了（比如窗口宽度卡在断点附近）也不会判断错。
  const stacked = RIGHT.getBoundingClientRect().left
                <= LEFT.getBoundingClientRect().left + 1;
  const root = document.documentElement.style;
  if (stacked) {
    root.removeProperty('--aside-max');
    PANELS.forEach((_, i) => root.removeProperty('--r' + (i + 1)));
    document.body.classList.add('stacked');
    return;
  }
  document.body.classList.remove('stacked');

  const total = LEFT.getBoundingClientRect().height;
  if (total <= 0) return;
  root.setProperty('--aside-max', total + 'px');

  // gap 要先扣掉，剩下的高度按保底 + 权重分给 3 个板块。
  // gap 必须和 CSS 里的 --gap 保持一致，否则两栏底边会错开。
  const gap = parseFloat(getComputedStyle(document.documentElement)
                            .getPropertyValue('--gap')) || 8;
  const usable = Math.max(120, total - gap * (PANELS.length - 1));
  const minSum = PANEL_MIN.reduce((a, b) => a + b, 0);
  let heights;
  if (usable <= minSum) {
    // 空间不够（窗口很矮）：按最小高度比例压缩，保证都不为负。
    heights = PANEL_MIN.map(m => usable * m / minSum);
  } else {
    const extra = usable - minSum;
    const wSum = PANEL_WEIGHTS.reduce((a, b) => a + b, 0);
    heights = PANEL_MIN.map((m, i) => m + extra * PANEL_WEIGHTS[i] / wSum);
  }
  heights.forEach((h, i) => root.setProperty('--r' + (i + 1), Math.max(0, h) + 'px'));
}

/* 左栏的高度会随图片加载、窗口缩放、id 列表内容变化，所以要在
 * 这些时机都重新同步一次。 */
if (window.ResizeObserver) {
  new ResizeObserver(syncAsideHeight).observe(LEFT);
} else {
  window.addEventListener('resize', syncAsideHeight);
}
window.addEventListener('resize', syncAsideHeight);
window.addEventListener('load', syncAsideHeight);
syncAsideHeight();

async function refresh() {
  const r = await fetch('/api/state').then(x => x.json());
  $('img_feat').src = r.feature;
  // 选中物体面板常态化显示：没有选中物体时就是普通渲染图（无红色高亮）。
  $('img_overlay').src = r.overlay || r.rgb;
  $('view_idx').value = r.view_idx;
  $('stats').innerHTML =
    `<span>视角总数 <b>${r.n_views}</b></span>` +
    `<span>训练视角 <b>${r.n_train}</b></span>` +
    `<span>新视角 <b>${r.n_test}</b></span>` +
    `<span>当前视角 <b>${r.view_idx}</b></span>` +
    `<span>轨道半径 <b>${(r.orbit_radius ?? 0).toFixed(2)}</b></span>`;
  // id 列表可点击：点击某一行会在"选中物体"窗口里把该 id 标红。
  $('idlist').innerHTML = r.ids.map(i =>
    `<tr data-id="${i.id}" title="点击高亮 #${i.id}">` +
    `<td>#${i.id}</td><td>${i.pixels}</td><td>${(i.ratio*100).toFixed(2)}%</td></tr>`).join('');
  // 视图切换后高亮失效，清除选中态。
  clearHighlight();
  // 图片换新 / id 列表变长都会改变左栏高度，重新同步右栏。
  syncAsideHeight();
}

/* ------------------------------------------------------------------ *
 * 点击 3D 物体 id -> 在"选中物体"窗口里红色高亮
 * ------------------------------------------------------------------ *
 * 这条路径完全绕过 MLLM（不需要 API key、瞬时返回），只是把当前视角的
 * 实例 id 图按 id 取出来做红色混合。
 */
let highlightedIds = [];

function clearHighlight() {
  highlightedIds = [];
  document.querySelectorAll('#idlist tr.active').forEach(tr => tr.classList.remove('active'));
  const b = $('maskbadge');
  if (b) { b.classList.remove('on'); b.textContent = ''; }
  // 通知后端清掉 3D 掩码，轨道相机恢复普通 RGB。
  fetch('/api/clear_mask', { method:'POST' }).catch(() => {});
  // 物体视察视口没有可显示的高斯了：清空图像并回到空状态提示。
  objState.yaw = 0; objState.pitch = 0; objState.dist = 1;
  objState.panR = 0; objState.panU = 0;
  objImg.removeAttribute('src');
  setObjBadge(null);
}

/* 当前碎片清理方法：off / scale / adaptive / bridge（与后端 prune_mode 对应） */
let pruneMode = 'scale';
function syncPruneButtons(mode) {
  pruneMode = mode || pruneMode;
  document.querySelectorAll('#prune_modes button').forEach(b => {
    b.classList.toggle('active', b.dataset.mode === pruneMode);
  });
}
function applyPruneMode(mode) {
  syncPruneButtons(mode);
  return fetch('/api/prune_mask', { method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ prune_mode: pruneMode, prune: pruneMode !== 'off',
                           ids: highlightedIds || [] }) })
    .then(r => r.json())
    .then(j => {
      orbitThrottled(480, 90);
      if (highlightedIds && highlightedIds.length) objOrbitThrottled(480, 88);
      if (j && (j.kept_gaussians !== null && j.kept_gaussians !== undefined)) {
        setStatus(`<span class="dim">清理方法 ${pruneMode}：保留 ${j.kept_gaussians} 个高斯</span>`);
      }
      return j;
    })
    .catch(() => {});
}

let highlightBusy = false;
async function highlightId(id) {
  if (highlightBusy) return;
  highlightBusy = true;
  const useGlspag = $('glspag').checked;
  setStatus(useGlspag ? `正在对 #${id} 进行多视角 SAM 分割和 3D 精修…` : `正在高亮 #${id}…`);
  try {
  const r = await fetch('/api/highlight', { method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ ids: [id], view_idx: +$('view_idx').value || 0,
      glspag: useGlspag, prune_mode: pruneMode, prune: pruneMode !== 'off' }) });
  const j = await r.json();
  if (j.error) { setStatus(`<span class="warn">${j.error}</span>`); return; }

  $('img_overlay').src = j.overlay;
  // 只有当前选中的 id 才参与置信度滑块的实时重建。
  highlightedIds = j.ids || [];

  // 高亮态：命中的行标蓝（蓝点 + 淡蓝底色，与界面强调色一致）。
  document.querySelectorAll('#idlist tr').forEach(tr => {
    tr.classList.toggle('active', +tr.dataset.id === id);
  });
  highlightedIds = j.ids || [];

  if (j.missing && j.missing.length) {
    setStatus(
      `<span class="warn">#${id} 在当前视角不可见</span>`);
  } else {
    setStatus(
      `<span class="ok">已高亮 3D id #${id}</span>` +
      ` · <span class="dim">${j.pixels} 像素</span>`);
  }
  if (j.glspag) {
    setStatus(`<span class="ok">#${id} 已完成 GLSpaG 局部精修</span>` +
      ` · ${j.n_local_views} 个 SAM 视角 · ${j.pixels} 像素`);
  } else if (j.refinement_requested) {
    setStatus(`<span class="warn">#${id} 没有可用的 SAM 精修视角，保留粗掩码</span>`);
  }
  setMaskBadge('#' + id, j.glspag, true);
  // 轨道相机重绘，显示该 id 的 3D 掩码；物体视察视口重新以物体中心架设。
  orbitThrottled(480, 90);
  refreshObjectOrbit();
  } catch (err) {
    setStatus('ID 选择失败：' + err.message);
  } finally {
    highlightBusy = false;
  }
}

// 点击 id 表格中的任意一行
$('idlist').addEventListener('click', e => {
  const tr = e.target.closest('tr');
  if (!tr || tr.dataset.id === undefined) return;
  highlightId(+tr.dataset.id);
});

async function query() {
  const p = $('prompt').value.trim();
  if (!p) { setStatus('<span class="warn">请输入提示词</span>'); return; }
  const useGlspag = $('glspag').checked;
  setStatus(useGlspag
    ? 'GLSpaG 全局推理中…（16 个视角的 MLLM 调用并行发出，约 30–45 秒）'
    : '运行中…');
  const body = { prompt: p, view_idx: +$('view_idx').value, glspag: useGlspag,
                 prune_mode: pruneMode, prune: pruneMode !== 'off' };
  const r = await fetch('/api/query', { method:'POST',
    headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const j = await r.json();
  if (j.error) {
    // Some failures (e.g. a missing API key) still come back with a rendered
    // image, so keep showing it and only flag the problem.
    if (j.overlay) $('img_overlay').src = j.overlay;
    if (j.raw) $('raw').value = j.raw;
    setStatus(`<span class="warn">${j.error}</span>`);
    return;
  }
  $('img_overlay').src = j.overlay;
  $('raw').value = j.raw;
  const ids = j.ids.length ? j.ids.map(i => '#'+i).join(', ') : '—';
  // 文本查询得到的 id 也标到 id 列表里，保持两处状态一致。
  highlightedIds = j.ids;
  document.querySelectorAll('#idlist tr').forEach(tr => {
    tr.classList.toggle('active', j.ids.includes(+tr.dataset.id));
  });
  const p2 = j.prob === null ? '' : ` · CLIP ${j.prob.toFixed(3)}`;
  const gl = j.glspag
    ? ` · <span class="dim">GLSpaG ${j.n_global_views} 视角投票 / ${j.n_local_views} 视角精修</span>`
    : ` · <span class="dim">引擎 MLLM</span>`;
  setStatus(`<span class="ok">3D id ${ids}${p2}</span>${gl}`);
  // 3D 掩码已激活：提示用户轨道相机现在显示的是该物体的 3D 掩码。
  setMaskBadge(ids, j.glspag);
  // 轨道相机需要重绘，才能带上 3D 掩码的红色高亮。
  orbitThrottled(480, 90);
  refreshObjectOrbit();
}

/* ---------------- 置信度滑块 ----------------
 * 拖动时实时重建所选 id 的 3D 掩码（改用新的 softmax 阈值），并刷新
 * 场景轨道相机与物体视察视口。请求做了节流：同一时间最多一个在飞，
 * 期间只保留最新值，避免拖动时把 GPU 压垮。
 */
let confInFlight = false, confQueued = null, confTimer = null;
function setConfidenceLabel() {
  $('confidence_val').textContent = (+$('confidence').value).toFixed(2);
}
async function applyConfidence() {
  const thr = +$('confidence').value;
  if (confInFlight) { confQueued = thr; return; }
  confInFlight = true;
  try {
    const r = await fetch('/api/mask_threshold', { method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ threshold: thr, ids: highlightedIds || [],
                             view_idx: +$('view_idx').value || 0,
                             prune_mode: pruneMode, prune: pruneMode !== 'off' }) });
    const j = await r.json();
    if (j.error) { setStatus(`<span class="warn">${j.error}</span>`); return; }
    if (j.overlay) $('img_overlay').src = j.overlay;
    orbitThrottled(480, 90);
    if (highlightedIds && highlightedIds.length) objOrbitThrottled(480, 88);
  } catch (e) { /* 忽略网络抖动 */ }
  finally {
    confInFlight = false;
    if (confQueued !== null) {
      const next = confQueued; confQueued = null;
      if (next !== thr) { confTimer = setTimeout(applyConfidence, 30); }
    }
  }
}
$('confidence').addEventListener('input', () => {
  setConfidenceLabel();
  clearTimeout(confTimer);
  confTimer = setTimeout(applyConfidence, 80);   // 拖动时约 12 次/秒
});

/* 切换清理方法按钮后，重新对当前选择应用一次 */
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('#prune_modes button').forEach(btn => {
    btn.addEventListener('click', () => applyPruneMode(btn.dataset.mode));
  });
  syncPruneButtons(pruneMode);
});

/* 3D 掩码状态徽标 */
function setMaskBadge(ids, isGlspag, idPrompted = false) {
  const b = $('maskbadge');
  if (!b) return;
  if (!ids || ids === '—') { b.classList.remove('on'); b.textContent = ''; return; }
  b.classList.add('on');
  b.textContent = `3D 掩码已高亮 ${ids}` +
    (isGlspag ? (idPrompted ? '（ID 投影提示 SAM + GLSpaG 局部精修）'
                           : '（GLSpaG 全局投票 + 局部精修，轨道相机显示其 3D 范围）')
              : '（轨道相机显示其 3D 范围）');
}

/* ---------------- 轨道相机：鼠标拖拽 / 滚轮缩放 / 平移 ---------------- */
const orbitImg = $('img_orbit');
let dragging = false, lastX = 0, lastY = 0;

/*
 * 灵敏度。
 * 0.01 rad/px 意味着 100 px 的拖拽就转了 57°，手感非常"飘"。
 * 这里按画布像素尺寸换算：拖过整个画布宽度约等于转 180°，
 * 拖过整个画布高度约等于俯仰 90°，符合常规 3D 查看器的直觉。
 */
function sensYaw()  { return Math.PI / Math.max(120, orbitImg.clientWidth || 400); }
function sensPitch(){ return (Math.PI / 2) / Math.max(120, orbitImg.clientHeight || 300); }

/*
 * 轨道相机的状态保存在 JS 变量里（不再使用输入框），
 * 这样鼠标拖拽 / 滚轮缩放时不需要每次读写 DOM。
 *
 * yaw / pitch 完全没有上下限：可以一直转到头顶，也可以一直看到脚下，
 * 画面不会因为越过极点而"翻转"。
 * dist 同样没有上下限：可以推进物体内部自由穿梭，也可以拉到无穷远。
 */
let curYaw = 0.0, curPitch = 0.0, curDist = 1.0;
let curPanR = 0.0, curPanU = 0.0;
/* Free-flight offset accumulated by the WASD keys, in world units. */
let curMoveF = 0.0, curMoveR = 0.0, curMoveU = 0.0;

async function orbit(size = 480, quality = 82) {
  const body = { yaw: curYaw, pitch: curPitch, dist: curDist,
                 pan: [curPanR, curPanU],
                 move: [curMoveF, curMoveR, curMoveU],
                 view_idx: +$('view_idx').value || 0,
                 size: size, quality: quality };
  try {
    const r = await fetch('/api/orbit', { method:'POST',
      headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
    const j = await r.json();
    if (j.error) return;
    $('img_orbit').src = j.rgb;
  } catch (e) { /* 忽略网络抖动 */ }
}

/*
 * 请求节流。
 * 渲染一帧需要几十毫秒，如果拖拽时每个 mousemove 都发一次请求，请求会
 * 大量堆积在服务端（实测 1 秒内堆积上千个），把 GPU 压垮。
 * 这里保证「同时只有一个请求在飞」，飞行期间的新状态只保留最新一份，
 * 请求结束后再补一次 —— 典型的 trailing-edge 节流。
 */
let inFlight = false;
let queued = false;

async function orbitThrottled(size = 480, quality = 82) {
  if (inFlight) { queued = true; return; }
  inFlight = true;
  try {
    await orbit(size, quality);
  } finally {
    inFlight = false;
    if (queued) { queued = false; await orbitThrottled(size, quality); }
  }
}

/*
 * 拖拽时用低分辨率 + 低 JPEG 质量做预览，松开后再补一张高清图。
 * 高清帧（480px / q82）约 15 KB、耗时 ~1 ms，已经足够快，
 * 但在快速拖拽时先给一张更小的图可以让画面跟手得多。
 */
let lastSent = 0;
let draggingNow = false;
function scheduleOrbit() {
  const now = Date.now();
  if (now - lastSent < 55) return;          // 约 18 FPS 上限
  lastSent = now;
  if (draggingNow) orbitThrottled(320, 65);  // 拖拽中：低清预览
  else orbitThrottled(480, 88);              // 松开后：高清
}

/* --- 鼠标：左键拖拽旋转 --- */
orbitImg.addEventListener('mousedown', e => {
  dragging = true; draggingNow = true;
  lastX = e.clientX; lastY = e.clientY;
  orbitImg.classList.add('dragging');
  e.preventDefault();
});
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  // 无任何角度限制。
  curYaw   += dx * sensYaw();
  curPitch -= dy * sensPitch();
  scheduleOrbit();
});
window.addEventListener('mouseup', () => {
  if (!dragging) return;
  dragging = false; draggingNow = false;
  orbitImg.classList.remove('dragging');
  lastSent = 0;                 // 松手后立即补一张高清图
  orbitThrottled(480, 90);
});

/* ------------------------------------------------------------------ *
 * 键盘自由飞行：WASD 前后左右移动
 * ------------------------------------------------------------------ *
 *   W / S  -- 沿相机的前 / 后方向移动（朝前 = 视线方向）
 *   A / D  -- 沿相机的左 / 右方向移动
 *   Q / E  -- 沿世界坐标的上 / 下方向移动
 *   Shift  -- 按住时加速（×3）
 *
 * 移动量是**累积**的：每次按键给对应的累加器加一个步长，然后把累加器
 * 一起发给后端；后端把它作为「相对当前相机朝向的世界坐标偏移」应用到
 * 相机位置上。因此即使已经旋转过视角，W 永远是"朝着你正在看的方向走"。
 *
 * 键盘事件挂在 window 上，但当焦点在输入框（提示词 / 视角编号）里时
 * 必须放行，否则用户就没法输入中文和数字了。
 */
const keysDown = new Set();
/* 每个键对应 [累加器名称, 每秒步长] */
const MOVE_KEYS = {
  'w': ['F',  1.0], 's': ['F', -1.0],
  'a': ['R', -1.0], 'd': ['R',  1.0],
  'q': ['U', -1.0], 'e': ['U',  1.0],
  'arrowup': ['F',  1.0], 'arrowdown': ['F', -1.0],
  'arrowleft': ['R', -1.0], 'arrowright': ['R', 1.0],
};
/* 步长随缩放一起缩放，这样推近物体后移动速度也相应变慢，手感更自然。 */
function moveStep() { return 0.22 * Math.max(0.15, curDist); }

function isTypingTarget(el) {
  if (!el) return false;
  const tag = (el.tagName || '').toLowerCase();
  return tag === 'input' || tag === 'textarea' || tag === 'select' || el.isContentEditable;
}

window.addEventListener('keydown', e => {
  if (isTypingTarget(document.activeElement)) return;   // 让输入框正常工作
  const k = e.key.toLowerCase();
  if (!(k in MOVE_KEYS)) return;
  e.preventDefault();
  keysDown.add(k);
  orbitImg.classList.add('keyboard');
  $('keyhint').style.opacity = '1';
});

window.addEventListener('keyup', e => {
  const k = e.key.toLowerCase();
  if (!(k in MOVE_KEYS)) return;
  keysDown.delete(k);
  if (keysDown.size === 0) {
    orbitImg.classList.remove('keyboard');
    $('keyhint').style.opacity = '0.35';
  }
});

/* 窗口失焦时清空按键，避免"卡住一直往前走"。 */
window.addEventListener('blur', () => {
  keysDown.clear();
  orbitImg.classList.remove('keyboard');
});

/*
 * 键盘移动用 requestAnimationFrame 驱动，而不是靠 keydown 事件本身。
 * 这样按住一个键时相机会**连续平滑**地移动（而不是每按一次跳一格），
 * 帧率跟随显示器刷新率。
 */
let moveRAF = null, moveLast = 0;
function moveTick(ts) {
  if (!keysDown.size) { moveRAF = null; return; }
  const dt = moveLast ? Math.min(0.1, (ts - moveLast) / 1000) : 0;
  moveLast = ts;

  const boost = keysDown.has('shift') ? 3.0 : 1.0;
  let df = 0, dr = 0, du = 0;
  for (const k of keysDown) {
    const spec = MOVE_KEYS[k];
    if (!spec) continue;
    const v = spec[1] * moveStep() * boost * dt;
    if (spec[0] === 'F') df += v;
    else if (spec[0] === 'R') dr += v;
    else du += v;
  }
  if (df || dr || du) {
    curMoveF += df; curMoveR += dr; curMoveU += du;
    scheduleOrbit();
  }
  moveRAF = requestAnimationFrame(moveTick);
}

/* 在 orbit() 之前确保 rAF 循环在跑。 */
window.addEventListener('keydown', () => {
  if (moveRAF === null) { moveLast = 0; moveRAF = requestAnimationFrame(moveTick); }
}, true);

/* --- 鼠标滚轮：拉近 / 拉远（无上下限，可一直推进到物体内部） --- */
orbitImg.addEventListener('wheel', e => {
  e.preventDefault();
  const step = e.deltaY > 0 ? 1.08 : 0.92;
  curDist *= step;
  if (!isFinite(curDist) || curDist <= 0) curDist = 1e-3;
  scheduleOrbit();
}, { passive: false });

/* --- 右键 / 中键拖拽：平移（在场景中左右上下穿梭） --- */
orbitImg.addEventListener('contextmenu', e => e.preventDefault());
orbitImg.addEventListener('mousedown', e => {
  if (e.button === 0) return;                 // 左键已在上面处理
  e.preventDefault();
  dragging = true; draggingNow = true;
  lastX = e.clientX; lastY = e.clientY;
  orbitImg.dataset.pan = '1';                  // 标记本次拖拽为平移
  orbitImg.classList.add('dragging');
});
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  if (!orbitImg.dataset.pan) return;           // 非平移模式，前面已处理
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  const s = 0.004 * curDist;
  curPanR -= dx * s;
  curPanU += dy * s;
  scheduleOrbit();
});
window.addEventListener('mouseup', () => {
  if (orbitImg.dataset.pan) {
    delete orbitImg.dataset.pan;
    orbitImg.classList.remove('dragging');
  }
});

/* --- 触屏：单指旋转，双指缩放 --- */
let pinchStart = null;
orbitImg.addEventListener('touchstart', e => {
  if (e.touches.length === 1) {
    dragging = true; draggingNow = true;
    lastX = e.touches[0].clientX; lastY = e.touches[0].clientY;
  } else if (e.touches.length === 2) {
    pinchStart = Math.hypot(
      e.touches[0].clientX - e.touches[1].clientX,
      e.touches[0].clientY - e.touches[1].clientY);
  }
}, { passive: true });
orbitImg.addEventListener('touchmove', e => {
  if (e.touches.length === 2 && pinchStart) {
    e.preventDefault();
    const d = Math.hypot(
      e.touches[0].clientX - e.touches[1].clientX,
      e.touches[0].clientY - e.touches[1].clientY);
    const k = pinchStart / Math.max(1, d);
    curDist *= k;
    if (!isFinite(curDist) || curDist <= 0) curDist = 1e-3;
    pinchStart = d;
    scheduleOrbit();
  } else if (e.touches.length === 1 && dragging) {
    e.preventDefault();
    const dx = e.touches[0].clientX - lastX, dy = e.touches[0].clientY - lastY;
    lastX = e.touches[0].clientX; lastY = e.touches[0].clientY;
    curYaw   += dx * sensYaw();
    curPitch -= dy * sensPitch();
    scheduleOrbit();
  }
}, { passive: false });
orbitImg.addEventListener('touchend', () => {
  dragging = false; draggingNow = false; pinchStart = null;
});

/* ---------------- 物体视察相机 ----------------
 * 只渲染选中的高斯，轨道中心是这组高斯的中心（后端按 98% 分位数半径
 * 自动取景）。交互只需要旋转 / 缩放 / 平移，不需要 WASD 自由飞行。
 */
const objImg = $('img_obj');
const objState = { yaw: 0, pitch: 0, dist: 1, panR: 0, panU: 0 };
let objInFlight = false, objQueued = false;
let objDragging = false, objPan = false, objLastX = 0, objLastY = 0, objLastSent = 0;

async function objOrbit(size = 480, quality = 86) {
  const body = { yaw: objState.yaw, pitch: objState.pitch, dist: objState.dist,
                 pan: [objState.panR, objState.panU], move: [0, 0, 0],
                 view_idx: +$('view_idx').value || 0, object_only: true,
                 size: size, quality: quality };
  try {
    const r = await fetch('/api/orbit', { method:'POST',
      headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
    const j = await r.json();
    if (j.error) return;
    objImg.src = j.rgb;
    setObjBadge(j);
  } catch (e) { /* 忽略网络抖动 */ }
}

async function objOrbitThrottled(size = 480, quality = 86) {
  if (objInFlight) { objQueued = true; return; }
  objInFlight = true;
  try {
    await objOrbit(size, quality);
  } finally {
    objInFlight = false;
    if (objQueued) { objQueued = false; await objOrbitThrottled(size, quality); }
  }
}

function scheduleObjOrbit() {
  const now = Date.now();
  if (now - objLastSent < 55) return;
  objLastSent = now;
  objOrbitThrottled(objDragging ? 320 : 480, objDragging ? 65 : 88);
}

const objSensYaw = () => Math.PI / Math.max(120, objImg.clientWidth || 400);
const objSensPitch = () => (Math.PI / 2) / Math.max(120, objImg.clientHeight || 300);

objImg.addEventListener('mousedown', e => {
  e.preventDefault();
  objDragging = true;
  objPan = e.button !== 0;
  objLastX = e.clientX; objLastY = e.clientY;
  objImg.classList.add('dragging');
});
objImg.addEventListener('contextmenu', e => e.preventDefault());
window.addEventListener('mousemove', e => {
  if (!objDragging) return;
  const dx = e.clientX - objLastX, dy = e.clientY - objLastY;
  objLastX = e.clientX; objLastY = e.clientY;
  if (objPan) {
    const s = 0.004 * objState.dist;
    objState.panR -= dx * s;
    objState.panU += dy * s;
  } else {
    objState.yaw += dx * objSensYaw();
    objState.pitch -= dy * objSensPitch();
  }
  scheduleObjOrbit();
});
window.addEventListener('mouseup', () => {
  if (!objDragging) return;
  objDragging = false;
  objImg.classList.remove('dragging');
  objLastSent = 0;
  objOrbitThrottled(480, 88);
});
objImg.addEventListener('wheel', e => {
  e.preventDefault();
  objState.dist *= e.deltaY > 0 ? 1.08 : 0.92;
  if (!isFinite(objState.dist) || objState.dist <= 0) objState.dist = 1e-3;
  scheduleObjOrbit();
}, { passive: false });

/* 选择变化后，以新物体中心重新架设轨道相机。 */
function refreshObjectOrbit() {
  objState.yaw = 0; objState.pitch = 0; objState.dist = 1;
  objState.panR = 0; objState.panU = 0;
  objOrbitThrottled(480, 88);
}

/* --- 视角编号变化 -> 刷新主图 + 复位轨道相机 --- */
$('view_idx').addEventListener('change', async () => {
  await fetch('/api/set_view', { method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ view_idx: +$('view_idx').value }) });
  // 视角切换后轨道相机重新对齐到新的 RGB 视角。
  curYaw = 0.0; curPitch = 0.0; curDist = 1.0; curPanR = 0.0; curPanU = 0.0;
  curMoveF = 0.0; curMoveR = 0.0; curMoveU = 0.0;
  keysDown.clear();
  await refresh();
  orbitThrottled(480, 90);
  objOrbitThrottled(480, 88);
});

/* 首屏渲染一次轨道视角，避免出现空白占位图 */
refresh().then(() => orbitThrottled(480, 90));
</script>
</body>
</html>
"""


def main():
    # ``get_combined_args`` re-parses ``sys.argv[1:]`` and merges the model's
    # ``cfg_args`` on top of it, so every CLI flag has to live on this one
    # parser.
    parser = ArgumentParser(description="Interactive viewer for REALM")
    ModelParams(parser, sentinel=True)
    PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--prompt", type=str, default=None)
    args = get_combined_args(parser)

    dataset = ModelParams(ArgumentParser(), sentinel=True).extract(args)
    pipe = PipelineParams(ArgumentParser()).extract(args)

    viewer = RealmViewer(dataset, pipe)
    app = build_app(viewer)
    print(f"[viewer] open http://127.0.0.1:{args.port}  (engine=mllm)")
    app.run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
