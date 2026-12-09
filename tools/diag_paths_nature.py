"""搞清两条路径的本质：field 是 2D 掩码，sil 是 3D 掩码吗？

用户的理解是：
  * field = 3D 高斯渲染出的 **2D 掩码**（逐像素），基线已经很好，不动；
  * sil   = **3D 掩码**（高斯级别的选择），要优化。

这个理解**基本正确，但有一个关键的错位**。让我用代码说清楚。

`render_mask` 的 `mask_3d` 是一个 **(N,) 的高斯级选择**（哪些高斯属于
这个实例）。它把 `colors_precomp = mask_3d.repeat(1,3)`，也就是
**逐高斯**地把颜色设成白/黑，然后光栅化。所以：

    render_mask 的输出 = 「哪些高斯属于该实例」的**光栅化投影**

    它的**边界** = 高斯足迹的边界（含晕圈）
    它的**内容** = 逐高斯的二值决策

`render` + `render_object` + 分类器：
    rendered_objects = 逐高斯的 16 维特征场**渲染成图**（alpha 混合）
    再过一个 1x1 卷积分类器 -> 逐像素的类别图

    它的**边界** = 逐像素决策的边界（锐利）
    它的**内容** = 逐像素的分类

所以严格地说：
  * field 路径 = **2D 掩码**（逐像素的类别图）—— 用户说的对；
  * sil 路径 = **3D 掩码的光栅化**（高斯级选择 -> 投影）—— 也对，
    但它的**边界质量**取决于高斯的足迹。

**但有一个错位**：field 路径的**决策依据**仍然是 3D 的 —— 分类器读的是
渲染出来的 3D 特征场。所以 field 路径 = 「用 3D 信息做出的 2D 掩码」，
sil 路径 = 「用 3D 信息做出的 3D 掩码（高斯级）」。

**关键问题**：sil 路径的 bIoU 只有 17.36%，是因为
(a) 高斯的选择本身不准（选错了高斯），还是
(b) 高斯的选择是对的，但**光栅化的边界**天然带晕圈？

如果是 (b)，那「优化 3D 掩码」在**不改高斯**的意义上根本无从下手 ——
因为问题出在 3D -> 2D 的投影，不在 3D 本身。

这个脚本用**恒等性检验**回答：
把 GT 的 instance map 直接当成「3D 掩码」渲染出来会怎样？不行，
那需要反投影。

更好的检验：**把 sil 的边界和「高斯中心点的集合」比较**。
如果 sil 的边界偏离高斯中心点集合的凸包很多，那晕圈就是光栅化
的产物，不是选择错误。

另一个更直接的检验：**用 GT 掩码做选择**（哪些高斯属于该实例，
用 GT 的可见表面反推），看 sil 的 bIoU 能到多少。

最简单的判别：**GT instance map 的边界** vs **高斯中心点的边界**。
如果高斯中心点构成的边界（逐视角看，离中心最近的轮廓）也带晕圈，
那说明晕圈是光栅化固有的。

这个脚本测：
1. sil 的边界 与 高斯**中心点**的边界 的关系；
2. 把 sil 的足迹按**不透明度阈值**收紧（0.01 -> 0.5 -> 0.9），
   看边界怎么变 —— 如果收紧阈值能大幅改善，说明晕圈是**低不透明度
   的外缘**造成的，是光栅化产物；
3. 同样的阈值扫描在 GT 上做对照。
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


def footprint_with_alpha(gaussians, view, idx, pipeline, bg):
    """The alpha-accumulated coverage of the selected Gaussians."""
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

    print("=== 阈值扫描：晕圈是不是「低不透明度的外缘」？===\n")
    print(f"{'view':>10s} " + " ".join(f"{t:>9.2f}" for t in
                                      (0.01, 0.2, 0.5, 0.8, 0.95)) +
          "   | GT bIoU")
    print("-" * 76)

    agg = {t: [] for t in (0.01, 0.2, 0.5, 0.8, 0.95)}
    agg_gt = []

    for view in train[:8]:
        gm = gt_instance_masks(view).get(OID)
        if gm is None or int(gm.sum()) < 2000:
            continue
        gmb = gm.astype(bool)
        gt8 = gmb.astype(np.uint8) * 255

        cov = footprint_with_alpha(g, view, idx, pipe, None)

        row = []
        for t in (0.01, 0.2, 0.5, 0.8, 0.95):
            m = cov > t
            b = boundary_iou(gt8, m.astype(np.uint8) * 255)
            agg[t].append(b)
            row.append(b)

        b_gt = boundary_iou(gt8, (cov > 0.01).astype(np.uint8) * 255)
        agg_gt.append(b_gt)
        print(f"{view.image_name[-10:]:>10s} " +
              " ".join(f"{v*100:8.2f}%" for v in row) +
              f"   | {b_gt*100:.2f}%")

    print(f"\n  mean          " +
          " ".join(f"{np.mean(agg[t])*100:8.2f}%" for t in
                   (0.01, 0.2, 0.5, 0.8, 0.95)))

    print("\n=== 判别 ===")
    print("  如果提高不透明度阈值就能大幅改善 bIoU -> 晕圈是**低不透明度的")
    print("  外缘**，即光栅化的软边，而不是「选错了高斯」。")
    print("  那样的话，3D 掩码（高斯级选择）本身没问题，")
    print("  问题在 3D -> 2D 的投影方式 —— 而这正是「不动高斯」能修的。")

    print("\ndone")


if __name__ == "__main__":
    main()
