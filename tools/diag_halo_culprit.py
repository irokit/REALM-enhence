"""晕圈到底由哪些高斯造成？（几何归因版）

上一步证明：SAGD 分解了 10% 的高斯，晕圈厚度几乎不变（33.24 -> 33.28 px）。
所以晕圈**不是**由那些「跨边界高斯」造成的。

本脚本用**几何归因**回答：晕圈是「物体的远侧」造成的，还是「物体附近的大高斯」造成的？

归因方法（不需要逐高斯光栅化）：
  * 把每个选中高斯投影到屏幕，得到它的中心像素；
  * 晕圈像素 = sil 覆盖但真值物体没覆盖的像素；
  * 对每个高斯，算它**屏幕足迹半径** r（2D 协方差的 3 sigma，
    用 reasoneditor.sagd.covariance_2d，与 SAGD 用的是同一套几何）；
  * 分类：
      - 高斯中心落在**真值物体内部**，但它的足迹伸进晕圈 -> 「近处大高斯」
      - 高斯中心落在**晕圈里**（即它在真值物体之外）-> 「远侧 / 背景高斯」

  然后分别把这两类剔掉，看晕圈缩多少。

如果剔掉「远侧」能大幅缩小晕圈，说明晕圈是**远侧高斯**造成的
（它们在屏幕空间与物体正面重叠，alpha 混合把边界推出去）；
SAGD 的收缩对此无能为力（收缩远侧会让 alpha 混合变弱，field 崩）。
"""

import os
import sys

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene import Scene  # noqa: F401
from reasoneditor.sagd import covariance_2d  # noqa: E402
from reasoneditor.sagd_eval import gt_instance_masks, load  # noqa: E402
from tools.diag_sagd_why_no_sil import halo_stats, rasterize  # noqa: E402


def main():
    g, s, cl, pipe, dataset = load()
    train = s.getTrainCameras()
    OID = 32
    N = 5

    with torch.no_grad():
        prob3d = torch.softmax(cl(g._objects_dc.permute(2, 0, 1)), dim=0)
    sel = prob3d[OID, :, 0] > 0.5
    sel_idx = torch.nonzero(sel, as_tuple=True)[0]
    n_sel = len(sel_idx)
    print(f"instance {OID}: 选中 {n_sel} 高斯\n")

    rows = []
    for view in train[:N]:
        gm = gt_instance_masks(view).get(OID)
        if gm is None or int(gm.sum()) < 2000:
            continue
        gmb = gm.astype(bool)
        h, w = gmb.shape

        op = g.get_opacity.detach().clone()
        op[~sel] = 0.0
        sil = rasterize(g, view, op)
        h0, n_halo = halo_stats(sil, gmb)
        sil_b = sil > 0.01

        # --- 几何归因 ---
        from reasoneditor.sagd import project_points_to_pixels, _camera_depth
        centres = project_points_to_pixels(view, g.get_xyz[sel_idx])
        depth = _camera_depth(view, g.get_xyz[sel_idx])

        xs = centres[:, 0].round().long().clamp(0, w - 1)
        ys = centres[:, 1].round().long().clamp(0, h - 1)
        on_screen = (depth > 0.01)
        in_obj = np.zeros(n_sel, dtype=bool)
        in_halo = np.zeros(n_sel, dtype=bool)
        in_obj[on_screen.cpu().numpy()] = gmb[ys[on_screen].cpu().numpy(),
                                          xs[on_screen].cpu().numpy()]
        halo_b = sil_b & ~gmb
        in_halo[on_screen.cpu().numpy()] = halo_b[ys[on_screen].cpu().numpy(),
                                                xs[on_screen].cpu().numpy()]

        # 屏幕足迹半径（3 sigma）
        cov2d = covariance_2d(g, view, sel_idx)
        eig = torch.linalg.eigvalsh(cov2d.detach())
        r_px = 3.0 * eig[:, -1].clamp_min(0).sqrt()

        # 分类
        r_np = r_px.cpu().numpy()
        # 「近处大高斯」：中心在物体内，且足迹半径 >= 8px
        near_big = in_obj & (r_np >= 8.0)
        # 「远侧/背景」：中心落在晕圈里
        far_side = in_halo

        # --- 剔掉 near_big ---
        keepA = sel.clone()
        dropA = torch.as_tensor(near_big, device="cuda")
        keepA[sel_idx[dropA]] = False
        opA = g.get_opacity.detach().clone(); opA[~keepA] = 0.0
        hA, nA = halo_stats(rasterize(g, view, opA), gmb)

        # --- 剔掉 far_side ---
        keepB = sel.clone()
        dropB = torch.as_tensor(far_side, device="cuda")
        keepB[sel_idx[dropB]] = False
        opB = g.get_opacity.detach().clone(); opB[~keepB] = 0.0
        hB, nB = halo_stats(rasterize(g, view, opB), gmb)

        # --- 剔掉最远的 10%（纯深度远侧）---
        order = torch.argsort(depth, descending=True)
        k = int(n_sel * 0.10)
        dropC = torch.zeros(n_sel, dtype=torch.bool, device="cuda")
        dropC[order[:k]] = True
        keepC = sel.clone(); keepC[sel_idx[dropC]] = False
        opC = g.get_opacity.detach().clone(); opC[~keepC] = 0.0
        hC, nC = halo_stats(rasterize(g, view, opC), gmb)

        rows.append((h0, n_halo, hA, nA, hB, nB, hC, nC,
                     int(near_big.sum()), int(far_side.sum()),
                     float(np.median(r_np[in_obj])) if in_obj.any() else 0.0,
                     float(np.median(r_np[in_halo])) if in_halo.any() else 0.0))

        print(f"  视图: base 晕圈 {h0:6.2f}px ({n_halo:6d}px)")
        print(f"        A) 剔掉「近处大高斯」(r>=8px, 在物体内): {int(near_big.sum()):5d} 个 "
              f"-> 晕圈 {hA:6.2f}px ({nA:6d}px)")
        print(f"        B) 剔掉「中心在晕圈里」:               {int(far_side.sum()):5d} 个 "
              f"-> 晕圈 {hB:6.2f}px ({nB:6d}px)")
        print(f"        C) 剔掉最远的 10%:                      {k:5d} 个 "
              f"-> 晕圈 {hC:6.2f}px ({nC:6d}px)")
        print(f"        屏幕半径中位数: 物体内 {rows[-1][10]:.2f}px, "
              f"晕圈里 {rows[-1][11]:.2f}px")

    print("\n=== 汇总 ===")
    a = np.array(rows, dtype=float)
    print(f"  晕圈厚度: base {a[:,0].mean():6.2f}px | A(近处大高斯) {a[:,2].mean():6.2f}px "
          f"| B(晕圈内的) {a[:,4].mean():6.2f}px | C(最远10%) {a[:,6].mean():6.2f}px")
    print(f"  晕圈像素: base {a[:,1].mean():.0f} | A {a[:,3].mean():.0f} "
          f"| B {a[:,5].mean():.0f} | C {a[:,7].mean():.0f}")
    print(f"  A 剔除数 {a[:,8].mean():.0f} / B 剔除数 {a[:,9].mean():.0f} / 总 {n_sel}")
    print("\ndone")


if __name__ == "__main__":
    main()
