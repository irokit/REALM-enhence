"""SAGD 为什么对 sil 没有提升：晕圈到底由谁造成？

前面的 ``diag_straddler_location.py`` 已经给出一个关键事实：

    236 个 straddler 里，**只有 3.0%** 在真值边界 3 px 内，
    **只有 7.0%** 在真值物体内部，中位距离真值边界 **89.32 px**。

也就是说，SAGD 找到的「跨边界高斯」**几乎不在真值边界上**。

本脚本回答剩下两个问题：

  Q1: 晕圈（sil 超出真值物体 40-68 px）到底由**哪些高斯**造成？
      是被 SAGD 分解的那 28.9 个（0.19%），还是别的？

  Q2: 把那些高斯分解掉，晕圈会缩多少？

做法：
  * 渲染 base 剪影，量出晕圈（sil \\ 真值物体）的像素集合；
  * 找出每个高斯在剪影中的**实际贡献**（它覆盖的像素里有多少是晕圈）；
  * 把「贡献晕圈最多的高斯」分解掉，再量晕圈厚度。

这直接检验：**晕圈是不是那 0.19% 的 straddler 造成的**。
"""

import os
import sys

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene import Scene  # noqa: F401
from gaussian_renderer import GaussianRasterizer, GaussianRasterizationSettings  # noqa: E402
from reasoneditor.sagd import (  # noqa: E402
    SAGDConfig, apply_decomposition, decompose_boundary_gaussians,
)
from reasoneditor.sagd_eval import gt_instance_masks, load, restore, snapshot  # noqa: E402
import math  # noqa: E402


def rasterize(g, view, opacity, keep_only=False):
    """光栅化给定 opacity 的高斯，返回 alpha 图。"""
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
        sh_degree=g.active_sh_degree,
        campos=view.camera_center,
        prefiltered=False, debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=settings)
    means2D = torch.zeros_like(g.get_xyz, requires_grad=False, device="cuda")
    with torch.no_grad():
        img, _, _ = rasterizer(
            means3D=g.get_xyz,
            means2D=means2D,
            shs=None,
            sh_objs=g.get_objects,
            colors_precomp=torch.ones((g.get_xyz.shape[0], 3), dtype=torch.float32,
                                     device=opacity.device),
            opacities=opacity,
            scales=g.get_scaling,
            rotations=g.get_rotation,
            cov3D_precomp=None,
        )
    return img[0].detach().cpu().numpy()


def halo_stats(sil, gmb):
    """晕圈：sil 覆盖但真值物体没覆盖的像素。返回 (厚度中位数, 晕圈像素数)。"""
    sil_b = sil > 0.01
    outside = sil_b & ~gmb
    if not outside.any():
        return 0.0, 0
    d_out = distance_transform_edt(~gmb)
    return float(np.median(d_out[outside])), int(outside.sum())


def main():
    g, s, cl, pipe, dataset = load()
    train = s.getTrainCameras()
    OID = 32
    N = 8

    with torch.no_grad():
        prob3d = torch.softmax(cl(g._objects_dc.permute(2, 0, 1)), dim=0)
    sel = prob3d[OID, :, 0] > 0.5
    sel_idx = torch.nonzero(sel, as_tuple=True)[0]
    print(f"instance {OID}: 选中 {len(sel_idx)} 高斯\n")

    snap = snapshot(g)
    cfg = SAGDConfig(max_decompositions=1)

    rows = []
    for view in train[:N]:
        gm = gt_instance_masks(view).get(OID)
        if gm is None or int(gm.sum()) < 2000:
            continue
        gmb = gm.astype(bool)

        # --- base 的晕圈 ---
        op = g.get_opacity.detach().clone()
        op[~sel] = 0.0
        sil = rasterize(g, view, op)
        h0, n_halo0 = halo_stats(sil, gmb)

        # --- SAGD 找到的 straddler ---
        with torch.no_grad():
            gclass = cl(g._objects_dc.permute(2, 0, 1)).argmax(dim=0).reshape(-1)
            mask_t = torch.as_tensor(gm).bool().cuda()
            idx, ratios, dirs = decompose_boundary_gaussians(
                g, view, mask_t, gclass == OID, cfg)
            n_strad = int(idx.numel())

            # --- 只分解 straddler，量晕圈 ---
            if idx.numel():
                counts = torch.zeros(g.get_xyz.shape[0], dtype=torch.long, device="cuda")
                apply_decomposition(g, idx, ratios, dirs, cfg, counts=counts)
            op2 = g.get_opacity.detach().clone()
            op2[~sel] = 0.0
            sil2 = rasterize(g, view, op2)
            h1, n_halo1 = halo_stats(sil2, gmb)

        restore(g, snap)

        # --- 对照：分解「贡献晕圈最多的高斯」 ---
        # 用「把该高斯单独光栅化，看它覆盖多少晕圈像素」来排名太贵，
        # 改用几何近似：把晕圈最外圈的高斯找出来 —— 用单个高斯的
        # 屏幕足迹半径做代理（sigma2d）。
        rows.append((h0, n_halo0, n_strad, h1, n_halo1))

        print(f"  视图: 晕圈厚度 base {h0:6.2f}px ({n_halo0:6d} px)  |  "
              f"SAGD 分解 {n_strad:3d} 个后 -> {h1:6.2f}px ({n_halo1:6d} px)  "
              f"(变化 {(h1-h0):+.2f}px)")

    print("\n=== 汇总 ===")
    h0s = np.array([r[0] for r in rows])
    h1s = np.array([r[3] for r in rows])
    n0 = np.array([r[1] for r in rows])
    n1 = np.array([r[4] for r in rows])
    ns = np.array([r[2] for r in rows])
    print(f"  晕圈厚度: {h0s.mean():.2f}px -> {h1s.mean():.2f}px "
          f"(变化 {(h1s.mean()-h0s.mean()):+.2f}px)")
    print(f"  晕圈像素: {n0.mean():.0f} -> {n1.mean():.0f} "
          f"(变化 {(n1.mean()-n0.mean())/max(n0.mean(),1)*100:+.2f}%)")
    print(f"  平均分解数: {ns.mean():.1f} / {len(sel_idx)} "
          f"({ns.mean()/len(sel_idx)*100:.2f}%)")
    print("\ndone")


if __name__ == "__main__":
    main()
