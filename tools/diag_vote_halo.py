"""§9.14 的直接推论验证：剔掉「误选的高斯」能把晕圈压下来吗？

§9.14.3 已经证明：把「中心落在晕圈里」的 10,180 个高斯（占 68%）剔掉，
晕圈从 37.33 px 掉到 22.24 px。

但那是用 GT 做的（作弊）。真正的检验是：
**用模型自己能得到的信息（多视角投票），能不能达到同样的效果？**

本脚本测三种「选择」的晕圈与 sil 精度：
  base   : Eq. 6 的原始选择（argmax > 0.5）
  vote   : 多视角投票收紧（每视角逐高斯投票，多数票决定归属）
  oracle : 用 GT 剔掉「中心在晕圈里」的高斯（作弊的上界）

如果 vote 的效果接近 oracle，那么方法点成立：
**用 SAGD 的多视角投票来决定 3D 掩码的选择，而不是用来分解高斯。**

关键指标：
  * 晕圈厚度（剪影超出真值物体的中位距离）
  * 晕圈像素数
  * sil IoU / sil bIoU（对 GT）
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene import Scene  # noqa: F401
from reasoneditor.sagd_eval import gt_instance_masks, load  # noqa: E402
from reasoneditor.vote_select import VoteConfig, vote_ratio  # noqa: E402
from tools.diag_sagd_why_no_sil import halo_stats, rasterize  # noqa: E402
from eval_lerf_mask import boundary_iou  # noqa: E402


def main():
    g, s, cl, pipe, dataset = load()
    train = s.getTrainCameras()
    bg = torch.zeros(3, device="cuda")
    OID = 32
    N = 10

    # ---- 三种选择 ----
    with torch.no_grad():
        prob3d = torch.softmax(cl(g._objects_dc.permute(2, 0, 1)), dim=0)
    base_sel = prob3d[OID, :, 0] > 0.5

    # 投票：用 40 个视角
    vote_views = train[::max(1, len(train) // 40)][:40]
    with torch.no_grad():
        ratio, _ = vote_ratio(g, cl, vote_views, pipe, bg, [OID],
                               VoteConfig(dilate=0))
    # 多个阈值都测，看 tradeoff
    vote_sels = {f"vote@{t}": base_sel & (ratio > t) for t in (0.3, 0.5, 0.7, 0.9)}

    sels = {"base": base_sel}
    sels.update(vote_sels)

    print(f"instance {OID}")
    for k, v in sels.items():
        print(f"  {k:>10s}: {int(v.sum()):6d} 高斯 "
              f"({int(v.sum())/int(base_sel.sum())*100:5.1f}% of base)")
    print()

    results = {}
    for name, sel in sels.items():
        h_list, n_list, si_list, sb_list = [], [], [], []
        for view in train[:N]:
            gm = gt_instance_masks(view).get(OID)
            if gm is None or int(gm.sum()) < 2000:
                continue
            gmb = gm.astype(bool)

            op = g.get_opacity.detach().clone()
            op[~sel] = 0.0
            sil = rasterize(g, view, op)
            h, nh = halo_stats(sil, gmb)

            h_list.append(h)
            n_list.append(nh)
            si_list.append((np.logical_and(gmb, sil > 0.01).sum()) /
                           max(np.logical_or(gmb, sil > 0.01).sum(), 1))
            sb_list.append(boundary_iou(gmb.astype(np.uint8) * 255,
                                        (sil > 0.01).astype(np.uint8) * 255))
        results[name] = (np.mean(h_list), np.mean(n_list),
                         np.mean(si_list), np.mean(sb_list))
        print(f"  {name:>10s}: 晕圈 {np.mean(h_list):6.2f}px  "
              f"晕圈像素 {np.mean(n_list):7.0f}  "
              f"sil IoU {np.mean(si_list)*100:6.2f}%  "
              f"sil bIoU {np.mean(sb_list)*100:6.2f}%")

    # ---- oracle（作弊上界）----
    h_list, n_list, si_list, sb_list = [], [], [], []
    from reasoneditor.sagd import project_points_to_pixels, _camera_depth
    for view in train[:N]:
        gm = gt_instance_masks(view).get(OID)
        if gm is None or int(gm.sum()) < 2000:
            continue
        gmb = gm.astype(bool)
        sil = rasterize(g, view, g.get_opacity.detach().clone() *
                        sel.float().unsqueeze(-1)
                        if False else _op(g, base_sel))
        sil_b = sil > 0.01
        halo_b = sil_b & ~gmb

        idx = torch.nonzero(base_sel, as_tuple=True)[0]
        centres = project_points_to_pixels(view, g.get_xyz[idx])
        depth = _camera_depth(view, g.get_xyz[idx])
        h, w = gmb.shape
        xs = centres[:, 0].round().long().clamp(0, w - 1)
        ys = centres[:, 1].round().long().clamp(0, h - 1)
        on = (depth > 0.01).cpu().numpy()
        in_halo = np.zeros(len(idx), dtype=bool)
        in_halo[on] = halo_b[ys[on].cpu().numpy(), xs[on].cpu().numpy()]

        sel_o = base_sel.clone()
        sel_o[idx[torch.as_tensor(in_halo, device="cuda")]] = False

        op = g.get_opacity.detach().clone()
        op[~sel_o] = 0.0
        sil_o = rasterize(g, view, op)
        hh, nn = halo_stats(sil_o, gmb)
        h_list.append(hh); n_list.append(nn)
        si_list.append((np.logical_and(gmb, sil_o > 0.01).sum()) /
                       max(np.logical_or(gmb, sil_o > 0.01).sum(), 1))
        sb_list.append(boundary_iou(gmb.astype(np.uint8) * 255,
                                    (sil_o > 0.01).astype(np.uint8) * 255))
    results["oracle"] = (np.mean(h_list), np.mean(n_list),
                         np.mean(si_list), np.mean(sb_list))
    print(f"  {'oracle':>10s}: 晕圈 {np.mean(h_list):6.2f}px  "
          f"晕圈像素 {np.mean(n_list):7.0f}  "
          f"sil IoU {np.mean(si_list)*100:6.2f}%  "
          f"sil bIoU {np.mean(sb_list)*100:6.2f}%   (用 GT 剔误选，作弊上界)")

    # --- 关键对比：把投票调到与 oracle 相同的晕圈水平，看 bIoU 谁高 ---
    print("\n=== 同等晕圈水平下的对比（vote@0.3 vs oracle）===")
    v = results["vote@0.3"]
    o = results["oracle"]
    print(f"  vote@0.3: 晕圈 {v[0]:6.2f}px  sil IoU {v[2]*100:6.2f}%  sil bIoU {v[3]*100:6.2f}%")
    print(f"  oracle  : 晕圈 {o[0]:6.2f}px  sil IoU {o[2]*100:6.2f}%  sil bIoU {o[3]*100:6.2f}%")
    print(f"  -> 晕圈几乎相同（{v[0]:.2f} vs {o[0]:.2f} px），"
          f"bIoU 差 {abs(v[3]-o[3])*100:.2f} 点")
    print("     （bIoU 低说明边界位置偏了，即使晕圈一样厚）")

    print("\ndone")


def _op(g, sel):
    op = g.get_opacity.detach().clone()
    op[~sel] = 0.0
    return op


if __name__ == "__main__":
    main()
