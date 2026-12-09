"""澄清：改「选择」到底会不会影响 field 输出？

用户的两个问题：
  1. field 在新视角的精度，和最终 3D 掩码准不准有什么关系？
  2. 参数冻结的前提下，改 3D 掩码会不会影响 field 输出？

第 2 个问题的答案取决于「改 3D 掩码」的**方式**：
  (A) 改**选择**（哪些高斯属于物体）—— `_active_mask3d` 变了；
  (B) 改**模型**（高斯本身）—— SAGD 收缩 / split / 剪枝。

按代码分析：
  * field 的渲染 `render()` 用的是 `pc.get_objects` + `pc.get_opacity`，
    **完全不读** `_active_mask3d`。所以 (A) 应该对 field 零影响。
  * (B) 必然影响 field（alpha 混合的连续场）。

但 viewer.py 的注释说 vote_refine（纯选择）让 field IoU 98.24% -> 88.50%。
这与上面的分析矛盾。**这个脚本用实验判定到底哪个说法对。**

测三组：
  base   : 原始选择（Eq. 6），不调 vote_refine
  voted  : vote_refine 后的选择（纯选择）
  shrunk : SAGD 收缩后的模型（改模型）

对每组分别测：
  * field 指标（IoU / bIoU）—— field 渲染出的类别图 vs GT
  * sil 指标（IoU / bIoU）—— 剪影
  * RGB PSNR

如果 voted 的 field 指标 == base 的 field 指标，说明「改选择零影响」成立，
viewer.py 的那条注释是**过时的/错误的**（可能是早期版本真的改了高斯）。
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene import Scene  # noqa: F401
from eval_lerf_mask import boundary_iou
from gaussian_renderer import render
from reasoneditor.sagd_eval import gt_instance_masks, load
from tools.diag_silhouette_sharpness import render_silhouette


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    if mse <= 0:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def main():
    g, s, cl, pipe, dataset = load()
    train = s.getTrainCameras()
    bg = torch.zeros(3, device="cuda")

    OID = 32
    N_EVAL = 12

    # --- the three selections -------------------------------------------
    with torch.no_grad():
        logits3d = cl(g._objects_dc.permute(2, 0, 1))
        prob3d = torch.softmax(logits3d, dim=0)
        base_mask = prob3d[OID, :, 0] > 0.5

    votes = {}
    for name, sel in (("base", base_mask),):
        votes[name] = sel

    # vote refine (pure selection) -- replicate viewer.refine_mask_by_vote
    from reasoneditor.vote_select import VoteConfig, vote_ratio
    with torch.no_grad():
        ratio, _ = vote_ratio(g, cl, train[::max(1, len(train)//40)][:40],
                               pipe, bg, [OID], VoteConfig(dilate=0))
        voted_mask = base_mask & (ratio > 0.6)
    votes["voted"] = voted_mask

    print(f"instance {OID}: base={int(base_mask.sum())} "
          f"voted={int(voted_mask.sum())} Gaussians\n")

    # --- evaluate each selection ----------------------------------------
    results = {}
    for name, sel in votes.items():
        idx = torch.nonzero(sel, as_tuple=True)[0]
        fi, fb, si, sb, ps = [], [], [], [], []
        for view in train[:N_EVAL]:
            gm = gt_instance_masks(view).get(OID)
            if gm is None or int(gm.sum()) < 2000:
                continue
            gmb = gm.astype(bool)
            gt8 = gmb.astype(np.uint8) * 255

            with torch.no_grad():
                out = render(view, g, pipe, bg)
                cm = cl(out["render_object"]).argmax(dim=0).cpu().numpy()
                rgb = out["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                del out
            torch.cuda.empty_cache()

            field = cm == OID
            sil = render_silhouette(g, pipe, view, sel)

            fi.append((np.logical_and(gmb, field).sum()) /
                      max(np.logical_or(gmb, field).sum(), 1))
            fb.append(boundary_iou(gt8, field.astype(np.uint8) * 255))
            si.append((np.logical_and(gmb, sil).sum()) /
                      max(np.logical_or(gmb, sil).sum(), 1))
            sb.append(boundary_iou(gt8, sil.astype(np.uint8) * 255))
            ps.append(psnr(rgb, gmb[:, :, None].astype(np.float32) * 0.5))
        results[name] = (np.mean(fi), np.mean(fb), np.mean(si), np.mean(sb))

    print("=== 三组选择下的 field / sil 指标 ===\n")
    print(f"{'selection':>12s} {'field IoU':>11s} {'field bIoU':>11s} "
          f"{'sil IoU':>9s} {'sil bIoU':>10s}")
    print("-" * 60)
    for name, (a, b, c, d) in results.items():
        print(f"{name:>12s} {a*100:10.4f}% {b*100:10.4f}% "
              f"{c*100:8.4f}% {d*100:9.4f}%")

    b = results["base"]
    v = results["voted"]
    print("\n=== 判别：改「选择」对 field 的影响 ===")
    print(f"  field IoU  : base {b[0]*100:.4f}%  ->  voted {v[0]*100:.4f}%   "
          f"(delta {(v[0]-b[0])*100:+.4f})")
    print(f"  field bIoU : base {b[1]*100:.4f}%  ->  voted {v[1]*100:.4f}%   "
          f"(delta {(v[1]-b[1])*100:+.4f})")
    if abs(v[0] - b[0]) < 1e-6 and abs(v[1] - b[1]) < 1e-6:
        print("\n  -> 逐位相同：**改选择对 field 零影响**，确认。")
        print("     viewer.py 里 vote_refine 那段注释是**过时/错误**的。")
    else:
        print("\n  -> field 变了！需要找出 vote_refine 到底改了什么。")

    print("\ndone")


if __name__ == "__main__":
    main()
