"""自检：「选出的 3D 高斯集」视口（子集渲染 + 物体中心轨道相机）。

验证：
  1. 真的只渲染被选中的高斯（拦截光栅器，检查 means3D 长度）；
  2. **pivot（物体中心）精确投影到画面正中** —— 轨道相机的几何保证；
     投影用与 CUDA 端一致的 GLM 列主序语义计算；
  3. 拖转后画面确实改变；
  4. 缩放改变物体在画面中的大小。
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reasoneditor.sagd_eval import load  # noqa: E402
from viewer import RealmViewer, tensor_to_pil  # noqa: E402


class Shell(RealmViewer):
    def __init__(self, gaussians, scene, pipeline):
        self.gaussians = gaussians
        self.scene = scene
        self.pipeline = pipeline
        self.device = "cuda"
        self._active_mask3d = None
        self._active_ids = []
        self.current_view_idx = 0
        self.views = scene.getTrainCameras()


def glm_project(wvt_np, proj_np, X):
    """与 CUDA 端一致的投影。

    CUDA 端用 GLM 的**列主序**读这些张量，所以行主序 numpy 数组 ``A``
    在那边等价于 ``A.T``。而 ``projmatrix`` 传进去的已经是
    ``full_proj_transform``（= view @ proj），所以这里只乘一次。
    """
    v = np.array([X[0], X[1], X[2], 1.0])
    clip = proj_np.T @ v
    return clip[:3] / clip[3]


def main():
    g, s, cl, pipe, dataset = load()
    v = Shell(g, s, pipe)

    with torch.no_grad():
        prob = torch.softmax(cl(g._objects_dc.permute(2, 0, 1)), dim=0)
    OID = 32
    v._active_mask3d = (prob[OID, :, 0] > 0.5).float()
    n_sel = int(v._active_mask3d.sum())
    n_all = g.get_xyz.shape[0]
    print(f"实例 #{OID}: 选中 {n_sel} / {n_all} 个高斯")

    # --- 1) 子集渲染 ---
    import gaussian_renderer

    real = gaussian_renderer.GaussianRasterizer
    seen = {}

    class Spy(real):
        def __call__(self, means3D=None, means2D=None, **kw):
            seen["n"] = means3D.shape[0]
            return super().__call__(means3D=means3D, means2D=means2D, **kw)

    gaussian_renderer.GaussianRasterizer = Spy
    try:
        comp, n = v.render_gaussian_set(0, size=640)
    finally:
        gaussian_renderer.GaussianRasterizer = real

    print(f"[1] 光栅器收到的 means3D 长度 = {seen.get('n')} (应为 {n_sel})")
    assert seen.get("n") == n_sel, "渲染的高斯数不等于选择数量"
    assert n == n_sel
    arr = comp.detach().cpu().numpy()
    assert arr.shape[0] == 3, f"应为 (3,H,W)，实际 {arr.shape}"

    # --- 2) pivot 精确居中 ---
    idx = v._selected_gaussian_indices()
    centre = v._selected_gaussian_centre(idx)
    radius = v._selected_gaussian_radius(idx, centre)
    print(f"[2] 物体中心(median) = {np.round(centre, 3)}, 半径(p98) = {radius:.4f}")

    captured = {}
    real_settings = gaussian_renderer.GaussianRasterizationSettings

    def spy_settings(*a, **kw):
        st = real_settings(*a, **kw)
        captured["viewmatrix"] = st.viewmatrix
        captured["projmatrix"] = st.projmatrix
        captured["H"] = st.image_height
        captured["W"] = st.image_width
        return st

    gaussian_renderer.GaussianRasterizationSettings = spy_settings
    try:
        for yaw, pitch, dist in [(0.0, 0.0, 1.0), (0.6, 0.0, 1.0),
                                 (0.0, 0.5, 1.0), (1.2, 0.3, 1.0),
                                 (3.0, 0.0, 1.0), (-2.0, -0.4, 1.0)]:
            v.render_gaussian_set(0, size=640, yaw=yaw, pitch=pitch, dist=dist)
            wvt = captured["viewmatrix"].detach().cpu().numpy()
            proj = captured["projmatrix"].detach().cpu().numpy()
            h, w = captured["H"], captured["W"]
            ndc = glm_project(wvt, proj, centre)
            px = (ndc[0] * 0.5 + 0.5) * w
            py = (ndc[1] * 0.5 + 0.5) * h
            ok = abs(px - w / 2) < 2 and abs(py - h / 2) < 2
            print(f"    yaw={yaw:+.1f} pitch={pitch:+.1f}: pivot -> "
                  f"({px:7.2f}, {py:7.2f})  目标 ({w/2:.1f}, {h/2:.1f})  "
                  f"{'OK' if ok else 'FAIL'}")
            assert ok, "pivot 没有落在画面正中"
    finally:
        gaussian_renderer.GaussianRasterizationSettings = real_settings

    # --- 3) 旋转改变画面 ---
    base = arr.copy()
    frames = []
    for yaw, pitch in [(0.6, 0.0), (0.0, 0.5), (1.2, 0.3)]:
        c, _ = v.render_gaussian_set(0, size=640, yaw=yaw, pitch=pitch)
        frames.append((yaw, pitch, c.detach().cpu().numpy()))
    for yaw, pitch, a in frames:
        diff = float(np.abs(a - base).mean())
        cov = float((a.min(axis=0) < 0.99).mean())
        print(f"[3] yaw={yaw:.1f} pitch={pitch:.1f} -> 平均差 {diff:.4f}, "
              f"覆盖率 {cov*100:.1f}%")
    assert float(np.abs(frames[0][2] - base).mean()) > 0.02, "旋转后画面没变化"

    # --- 4) 缩放改变大小 ---
    cs, _ = v.render_gaussian_set(0, size=640, dist=0.5)
    cb, _ = v.render_gaussian_set(0, size=640, dist=2.0)
    cov_s = float((cs.detach().cpu().numpy().min(axis=0) < 0.99).mean())
    cov_b = float((cb.detach().cpu().numpy().min(axis=0) < 0.99).mean())
    print(f"[4] dist=0.5 覆盖率 {cov_s*100:.1f}%  vs  dist=2.0 覆盖率 {cov_b*100:.1f}%")
    assert cov_s > cov_b, "缩小后覆盖率应更大"

    out = "/tmp/viewer_gaussians_check"
    os.makedirs(out, exist_ok=True)
    tensor_to_pil(torch.from_numpy(arr).float()).save(f"{out}/default.png")
    for yaw, pitch, a in frames:
        tensor_to_pil(torch.from_numpy(a).float()).save(
            f"{out}/orbit_yaw{yaw:.1f}_pitch{pitch:.1f}.png")
    print(f"\n图像已保存到 {out}/")
    print("OK")


if __name__ == "__main__":
    main()
