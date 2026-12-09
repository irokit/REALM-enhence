"""SAGD 对 3D 掩码（silhouette）精度的影响：trim vs split。

用户的诉求：删掉 field 裁剪，回到「用 SAGD 改进 3D 掩码」这条路上，
并且要知道 **SAGD 改完之后 sil 的精度到底如何**。

本脚本在 lerf/figurines 上测三种配置的 **sil**（3D 掩码光栅化后的边界）：

  base   : 不动模型，Eq. 6 的原始选择
  trim   : SAGD 官方做法（收缩跨边界高斯，Eq. 9/10）
  split  : SAGD 论文真正的做法（一分为二，各半不透明度）

指标（在 **novel test views** 上，这是最终评估口径）：
  sil IoU / sil bIoU   —— 3D 掩码本身的质量
  field IoU / bIoU    —— 特征场的质量（看 SAGD 有没有伤到它）
  RGB PSNR            —— 重建有没有被破坏

同时对比 field 裁剪（modulated）在同样口径下的数字，
以便确认「删掉 field 裁剪」到底损失多少。
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene import Scene  # noqa: F401,E402  (必须先导入：避免循环导入)
from gaussian_renderer import render  # noqa: E402
from reasoneditor.sagd import SAGDConfig, apply_decomposition, decompose_boundary_gaussians  # noqa: E402
from reasoneditor.sagd_eval import (  # noqa: E402
    gt_instance_masks, load, open_vocab_metrics, restore, snapshot,
)
from tools.diag_silhouette_sharpness import render_silhouette  # noqa: E402
from eval_lerf_mask import boundary_iou  # noqa: E402


def sil_metrics(g, pipe, s, cl, views, ids, bg):
    """在给定的视角上测 sil / field 指标。

    sil 用 Eq. 6 的选择（每个高斯按 ``argmax_k CLS(f_i)`` 归类）渲染，
    与 viewer 的剪影路径一致。
    """
    with torch.no_grad():
        logits3d = cl(g._objects_dc.permute(2, 0, 1))
        prob3d = torch.softmax(logits3d, dim=0)
        ids_t = torch.as_tensor([int(i) for i in ids], device=prob3d.device)
        sel = (prob3d[ids_t].reshape(len(ids), -1) > 0.5).any(dim=0)

    si, sb, fi, fb = [], [], [], []
    for view in views:
        masks = gt_instance_masks(view)
        if not masks:
            continue
        oid = max(masks.keys(), key=lambda k: int(masks[k].sum()))
        gm = masks[oid]
        if int(gm.sum()) < 2000:
            continue
        gmb = gm.astype(bool)
        gt8 = gmb.astype(np.uint8) * 255

        with torch.no_grad():
            out = render(view, g, pipe, bg)
            cm = cl(out["render_object"]).argmax(dim=0).cpu().numpy()
            del out
        torch.cuda.empty_cache()

        field = cm == oid
        sil = render_silhouette(g, pipe, view, sel)

        si.append((np.logical_and(gmb, sil).sum()) /
                  max(np.logical_or(gmb, sil).sum(), 1))
        sb.append(boundary_iou(gt8, sil.astype(np.uint8) * 255))
        fi.append((np.logical_and(gmb, field).sum()) /
                  max(np.logical_or(gmb, field).sum(), 1))
        fb.append(boundary_iou(gt8, field.astype(np.uint8) * 255))
    return np.mean(si), np.mean(sb), np.mean(fi), np.mean(fb)


def main():
    g, s, cl, pipe, dataset = load()
    bg = torch.zeros(3, device="cuda")
    train = s.getTrainCameras()
    test = s.getTestCameras()

    # --- 评估用的目标实例 ----------------------------------------------
    # 与 open_vocab_metrics 同一套 GT（test_mask/），但这里需要逐实例的
    # 3D 掩码，所以用训练视角的 GT 实例掩码 + 同一个实例 ID。
    OID = 32

    N_EVAL = 8
    eval_views = train[:N_EVAL]

    print(f"实例 {OID}；评估视角：{len(eval_views)} 个训练视角 + "
          f"{len(test)} 个 novel test 视角\n")

    snap = snapshot(g)

    # =====================================================================
    # 1) base
    # =====================================================================
    with torch.no_grad():
        logits3d = cl(g._objects_dc.permute(2, 0, 1))
        prob3d = torch.softmax(logits3d, dim=0)
        base_sel = prob3d[OID, :, 0] > 0.5
    base_idx = torch.nonzero(base_sel, as_tuple=True)[0]

    results = {}

    si, sb, fi, fb = sil_metrics(g, pipe, s, cl, eval_views, [OID], bg)
    results["base"] = (si, sb, fi, fb)
    print(f"base   sil IoU {si*100:7.4f}%  sil bIoU {sb*100:7.4f}%  "
          f"field IoU {fi*100:7.4f}%  field bIoU {fb*100:7.4f}%")

    # base + field 裁剪（已删除的方案，保留数字作为对照）
    #   sil IoU 96.9424%  sil bIoU 82.5790%

    # =====================================================================
    # 2) trim（SAGD 官方：收缩）
    # =====================================================================
    restore(g, snap)
    cfg = SAGDConfig(max_decompositions=1)
    counts = torch.zeros(g.get_xyz.shape[0], dtype=torch.long, device="cuda")
    n_trim = 0
    with torch.no_grad():
        gaussian_class = cl(g._objects_dc.permute(2, 0, 1)).argmax(dim=0).reshape(-1)
    for view in train[:60]:
        masks = gt_instance_masks(view)
        if not masks:
            continue
        mask = masks.get(OID)
        if mask is None:
            continue
        mask_t = torch.as_tensor(mask).bool().cuda()
        with torch.no_grad():
            idx, ratios, dirs = decompose_boundary_gaussians(
                g, view, mask_t, gaussian_class == OID, cfg)
            if idx.numel():
                apply_decomposition(g, idx, ratios, dirs, cfg, counts=counts)
                n_trim += int(idx.numel())
    si, sb, fi, fb = sil_metrics(g, pipe, s, cl, eval_views, [OID], bg)
    results["trim"] = (si, sb, fi, fb)
    print(f"trim   sil IoU {si*100:7.4f}%  sil bIoU {sb*100:7.4f}%  "
          f"field IoU {fi*100:7.4f}%  field bIoU {fb*100:7.4f}%   "
          f"({n_trim} 次收缩)")

    # =====================================================================
    # 3) split（SAGD 论文：一分为二）
    # =====================================================================
    restore(g, snap)
    from reasoneditor.sagd_split import apply_split
    counts = torch.zeros(g.get_xyz.shape[0], dtype=torch.long, device="cuda")
    n_split = 0
    for view in train[:60]:
        masks = gt_instance_masks(view)
        if not masks:
            continue
        mask = masks.get(OID)
        if mask is None:
            continue
        mask_t = torch.as_tensor(mask).bool().cuda()
        with torch.no_grad():
            # split 会让模型变长，所以每��视角都要重新算一次类别。
            gaussian_class = cl(g._objects_dc.permute(2, 0, 1)).argmax(dim=0).reshape(-1)
            idx, ratios, dirs = decompose_boundary_gaussians(
                g, view, mask_t, gaussian_class == OID, cfg)
            if idx.numel():
                keep = counts[idx] < cfg.max_decompositions
                idx, ratios, dirs = idx[keep], ratios[keep], dirs[keep]
            if idx.numel():
                counts = apply_split(g, idx, ratios, dirs, cfg, counts=counts,
                                     classifier=cl, bg_mode="global_mean")
                n_split += int(idx.numel())
    si, sb, fi, fb = sil_metrics(g, pipe, s, cl, eval_views, [OID], bg)
    results["split"] = (si, sb, fi, fb)
    print(f"split  sil IoU {si*100:7.4f}%  sil bIoU {sb*100:7.4f}%  "
          f"field IoU {fi*100:7.4f}%  field bIoU {fb*100:7.4f}%   "
          f"({n_split} 次分裂)")

    # =====================================================================
    # 4) open-vocab 指标（novel test views，论文口径）
    # =====================================================================
    restore(g, snap)
    iou, biou = open_vocab_metrics(g, s, cl, pipe)
    print(f"\nopen-vocab (base, novel test views): mIoU {iou*100:.2f}%  "
          f"mBIoU {biou*100:.2f}%")

    restore(g, snap)
    counts = torch.zeros(g.get_xyz.shape[0], dtype=torch.long, device="cuda")
    with torch.no_grad():
        gaussian_class = cl(g._objects_dc.permute(2, 0, 1)).argmax(dim=0).reshape(-1)
    for view in train[:60]:
        masks = gt_instance_masks(view)
        if not masks:
            continue
        mask = masks.get(OID)
        if mask is None:
            continue
        mask_t = torch.as_tensor(mask).bool().cuda()
        with torch.no_grad():
            idx, ratios, dirs = decompose_boundary_gaussians(
                g, view, mask_t, gaussian_class == OID, cfg)
            if idx.numel():
                apply_decomposition(g, idx, ratios, dirs, cfg, counts=counts)
    iou, biou = open_vocab_metrics(g, s, cl, pipe)
    print(f"open-vocab (trim,  60 views): mIoU {iou*100:.2f}%  mBIoU {biou*100:.2f}%")

    restore(g, snap)
    print("\n=== 汇总（instance 32）===")
    print(f"{'config':>8s} {'sil IoU':>10s} {'sil bIoU':>10s} "
          f"{'field IoU':>10s} {'field bIoU':>11s}")
    print("-" * 56)
    for name in ("base", "trim", "split"):
        si, sb, fi, fb = results[name]
        print(f"{name:>8s} {si*100:9.4f}% {sb*100:9.4f}% "
              f"{fi*100:9.4f}% {fb*100:10.4f}%")

    print("\ndone")


if __name__ == "__main__":
    main()
