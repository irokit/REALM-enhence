"""关键判别：3D 掩码（高斯级选择）本身准不准？

用户的目标是「只优化 3D 掩码（sil 路径），冻结 2D 掩码（field 路径）」。

要回答：**3D 掩码的问题出在「选择」还是出在「光栅化」？**

如果选择是准的，只是光栅化带晕圈，那「优化 3D 掩码」在**不改高斯**
的意义上就没有可优化空间 —— 该修的是投影。

判别方法（不依赖 GT 的 3D 信息）：
**把高斯中心点投影到 2D，取它们的「凸包」作为边界**。
如果选择准，高斯中心点的凸包应该贴近 GT 边界，
而剪影（含晕圈）应该明显在凸包外面。

三组对照：
  A. 高斯中心点的凸包          —— 「纯 3D 选择」的理想边界
  B. 剪影足迹（阈值 0.5）      —— 现实：3D 选择 + 光栅化
  C. GT 边界                   —— 真值

如果 A ≈ GT 边界（bIoU 高），说明**3D 选择是准的**，
晕圈 100% 是光栅化产物。
如果 A 也很差，说明**3D 选择本身就错**（那才是该优化的地方）。

另外还要测：**多视角一致性**下的 3D 选择质量 ——
即「这个高斯在所有视角都属于该实例吗」。
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene import Scene  # noqa: F401
from eval_lerf_mask import boundary_iou
from reasoneditor.sagd_eval import gt_instance_masks, load

from gaussian_renderer import GaussianRasterizer
from gaussian_renderer import GaussianRasterizationSettings
import math
from scipy.ndimage import binary_fill_holes


def footprint(gaussians, view, idx):
    device = gaussians.get_xyz.device
    opacity = gaussians.get_opacity.detach().clone()
    keep = torch.zeros(gaussians.get_xyz.shape[0], dtype=torch.bool,
                       device=device)
    keep[idx] = True
    opacity[~keep] = 0.0
    tanfovx = math.tan(view.FoVx * 0.5)
    tanfovy = math.tan(view.FoVy * 0.5)
    settings = GaussianRasterizationSettings(
        image_height=int(view.image_height),
        image_width=int(view.image_width),
        tanfovx=tanfovx, tanfovy=tanfovy,
        bg=torch.zeros(3, dtype=torch.float32, device=opacity.device),
        scale_modifier=1.0,
        viewmatrix=view.world_view_transform,
        projmatrix=view.full_proj_transform,
        sh_degree=gaussians.active_sh_degree,
        campos=view.camera_center,
        prefiltered=False, debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=settings)
    means2D = torch.zeros_like(gaussians.get_xyz, requires_grad=False,
                               device=opacity.device)
    with torch.no_grad():
        img, _, _ = rasterizer(
            means3D=gaussians.get_xyz, means2D=means2D, shs=None,
            sh_objs=gaussians.get_objects,
            colors_precomp=torch.ones((gaussians.get_xyz.shape[0], 3),
                                      dtype=torch.float32,
                                      device=opacity.device),
            opacities=opacity, scales=gaussians.get_scaling,
            rotations=gaussians.get_rotation, cov3D_precomp=None,
        )
    return img[0].detach().cpu().numpy()


def centers_hull(gaussians, view, idx):
    """The convex hull of the projected Gaussian centres."""
    from reasoneditor.sags_ref import porject_to_2d
    pts = porject_to_2d(view, gaussians.get_xyz[idx]).detach().cpu().numpy()
    h, w = int(view.image_height), int(view.image_width)
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & \
             (pts[:, 1] < h)
    pts = pts[inside]
    if len(pts) < 3:
        return np.zeros((h, w), dtype=bool)
    from scipy.spatial import ConvexHull
    try:
        hull = ConvexHull(pts)
    except Exception:
        return np.zeros((h, w), dtype=bool)
    import matplotlib.path as mpath
    poly = mpath.Path(pts[hull.vertices])
    yy, xx = np.mgrid[0:h, 0:w]
    inside = poly.contains_points(np.stack([xx.ravel(), yy.ravel()], 1),
                                  radius=1.0).reshape(h, w)
    return inside


def main():
    g, s, cl, pipe, dataset = load()
    train = s.getTrainCameras()

    OID = 32
    with torch.no_grad():
        logits3d = cl(g._objects_dc.permute(2, 0, 1))
        prob3d = torch.softmax(logits3d, dim=0)
    base = prob3d[OID, :, 0] > 0.5
    idx = torch.nonzero(base, as_tuple=True)[0]
    print(f"instance {OID}: {len(idx)} Gaussians\n")

    print("=== 3D 选择的边界 vs 光栅化的边界 vs GT ===\n")
    print(f"{'view':>10s} {'centres hull':>13s} {'footprint 0.5':>13s} "
          f"{'footprint 0.01':>14s} {'GT bIoU':>9s}")
    print("-" * 68)

    a_hull, a_f50, a_f01 = [], [], []
    for view in train[:8]:
        gm = gt_instance_masks(view).get(OID)
        if gm is None or int(gm.sum()) < 2000:
            continue
        gmb = gm.astype(bool)
        gt8 = gmb.astype(np.uint8) * 255

        hull = centers_hull(g, view, idx)
        cov = footprint(g, view, idx)
        f50 = binary_fill_holes(cov > 0.5)
        f01 = binary_fill_holes(cov > 0.01)

        bh = boundary_iou(gt8, hull.astype(np.uint8) * 255)
        b5 = boundary_iou(gt8, f50.astype(np.uint8) * 255)
        b1 = boundary_iou(gt8, f01.astype(np.uint8) * 255)
        a_hull.append(bh); a_f50.append(b5); a_f01.append(b1)

        print(f"{view.image_name[-10:]:>10s} {bh*100:12.2f}% {b5*100:12.2f}% "
              f"{b1*100:13.2f}% {b1*100:8.2f}%")

    print(f"\n  mean          {np.mean(a_hull)*100:12.2f}% "
          f"{np.mean(a_f50)*100:12.2f}% {np.mean(a_f01)*100:13.2f}%")

    print("\n=== 判别 ===")
    print(f"  高斯中心点凸包的 bIoU = {np.mean(a_hull)*100:.2f}%")
    print(f"  光栅化足迹(0.5)的 bIoU = {np.mean(a_f50)*100:.2f}%")
    print(f"  光栅化足迹(0.01)的 bIoU = {np.mean(a_f01)*100:.2f}%")
    print()
    if np.mean(a_hull) > np.mean(a_f01) + 5:
        print("  -> 3D 选择（中心点凸包）**比光栅化足迹更准**。")
        print("     说明 3D 掩码本身没错，晕圈是光栅化的软边产物。")
    else:
        print("  -> 3D 选择本身也偏离 GT，晕圈之外还有选择误差。")

    print("\ndone")


if __name__ == "__main__":
    main()
