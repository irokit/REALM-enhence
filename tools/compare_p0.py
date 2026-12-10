"""Comprehensive comparison: original REALM training vs P0 training.

Metrics per model
-----------------
2D (rendered, on all train cameras, classifier argmax vs DEVA instance map):
  pixel accuracy, mean IoU over present classes, per-class IoU,
  background false-positive rate (bg pixel predicted as object).
RGB: PSNR / L1 of the rendered image.
3D (per-Gaussian prediction vs depth-buffered multi-view vote reference):
  vote coverage, agreement accuracy, per-class precision/recall/F1
  (vote label = reference, 3D prediction = prediction), mean confidence.
Structure:
  isolated fraction (10-NN majority prediction != own prediction),
  far-from-own-class fraction (no same-class neighbour within radius),
  number of Gaussians, class histogram of predictions.
"""
import argparse, json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

p = argparse.ArgumentParser()
p.add_argument('--models', nargs='+', required=True,
               help='name=MODEL_PATH:ITER entries')
p.add_argument('--out', default='logs/compare_p0.json')
p.add_argument('--cams', type=int, default=-1, help='-1 = all train cams')
A = p.parse_args()

import torch.nn.functional as F
from arguments import ModelParams, PipelineParams, OptimizationParams
from scene import Scene, GaussianModel
from gaussian_renderer import render
from utils.vote_labels import compute_vote_labels
from utils.graphics_utils import geom_transform_points

NC = 256
results = {}

for entry in A.models:
    name, spec = entry.split('=', 1)
    mpath, it = spec.rsplit(':', 1)
    it = int(it)
    print(f'=== {name}: {mpath} @ iter {it} ===', flush=True)
    from types import SimpleNamespace

    # Build dataset params directly (avoid re-registering argparse groups).
    dsx = SimpleNamespace(
        sh_degree=0,
        source_path='',
        model_path='',
        images='images',
        resolution=1,
        white_background=False,
        data_device='cuda',
        eval=False,
        n_views=100,
        random_init=False,
        train_split=False,
        object_path='object_mask',
        num_classes=NC,
    )
    dsx.source_path = '/data/jqg/REALM-Code/data/lerf/figurines'
    dsx.model_path = mpath
    dsx.eval = True
    dsx.train_split = True
    dsx.num_classes = NC
    dsx.images = 'images'
    dsx.object_path = 'object_mask'
    dsx.resolution = 1
    dsx.white_background = False

    g = GaussianModel(0)
    s = Scene(dsx, g, load_iteration=it, shuffle=False)
    clf = torch.nn.Conv2d(g.num_objects, NC, kernel_size=1).cuda()
    clf.load_state_dict(torch.load(f'{mpath}/point_cloud/iteration_{it}/classifier.pth'))
    clf.eval()
    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device='cuda')

    cams = s.getTrainCameras()
    if A.cams > 0:
        step = max(1, len(cams) // A.cams)
        cams_eval = cams[::step][:A.cams]
    else:
        cams_eval = cams

    r = {'n_gaussians': int(g.get_xyz.shape[0]), 'n_cams_eval': len(cams_eval)}
    inter = torch.zeros(NC, device='cuda'); union = torch.zeros(NC, device='cuda')
    correct = total = bg_total = bg_fp = 0
    psnr_sum = l1_sum = 0.0
    with torch.no_grad():
        for cam in cams_eval:
            pkg = render(cam, g, pipe, bg)
            pred = clf(pkg['render_object'].unsqueeze(0)).argmax(1)[0]
            gt = cam.objects.long()
            for c in torch.unique(gt).tolist():
                pm, gm = pred == c, gt == c
                inter[c] += (pm & gm).sum()
                union[c] += (pm | gm).sum()
            correct += int((pred == gt).sum()); total += gt.numel()
            bgm = gt == 0
            bg_total += int(bgm.sum()); bg_fp += int(((pred > 0) & bgm).sum())
            img = pkg['render'].clamp(0, 1); tgt = cam.original_image.clamp(0, 1)
            mse = float(((img - tgt) ** 2).mean())
            psnr_sum += -10 * torch.log10(torch.tensor(max(mse, 1e-12))).item()
            l1_sum += float((img - tgt).abs().mean())
    present = union > 0
    iou = (inter[present] / union[present].clamp(min=1)).cpu().tolist()
    r['2d_pixel_acc'] = correct / max(total, 1)
    r['2d_mIoU_present'] = float(sum(iou) / len(iou)) if iou else 0.0
    r['2d_novel_classes_present'] = int(present.sum())
    r['2d_bg_fp_rate'] = bg_fp / max(bg_total, 1)
    r['rgb_psnr'] = psnr_sum / len(cams_eval)
    r['rgb_l1'] = l1_sum / len(cams_eval)
    r['2d_per_class_iou'] = {int(c): float(inter[c] / union[c].clamp(min=1))
                            for c in torch.nonzero(present).flatten().tolist()}

    # ---- 3D predictions vs vote reference ----
    with torch.no_grad():
        logits = clf(g._objects_dc.permute(2, 0, 1))[:, :, 0]
        prob = torch.softmax(logits, 0)
        pred3d = prob.argmax(0)
        conf3d = prob.max(0).values
    vlab, vconf, vtot = compute_vote_labels(
        g.get_xyz.detach(), s.getTrainCameras(), NC,
        vote_threshold=0.5, min_votes=3)
    valid = vlab >= 0
    r['vote_coverage'] = float(valid.float().mean())
    r['3d_vote_accuracy'] = float((pred3d[valid] == vlab[valid]).float().mean()) if valid.any() else 0.0
    r['3d_mean_confidence'] = float(conf3d.mean())
    # per-class precision/recall against vote reference
    pr = {}
    for c in torch.unique(vlab[valid]).tolist():
        c = int(c)
        tp = int(((pred3d == c) & (vlab == c) & valid).sum())
        pp = int(((pred3d == c) & valid).sum()); rr = int(((vlab == c) & valid).sum())
        prec = tp / max(pp, 1); rec = tp / max(rr, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        pr[str(c)] = {'support': rr, 'precision': prec, 'recall': rec, 'f1': f1}
    r['3d_classes'] = pr
    if pr:
        r['3d_macro_f1'] = float(sum(v['f1'] for v in pr.values()) / len(pr))
    r['pred_hist_top'] = {int(k): int(v) for k, v in
                          zip(*torch.topk(torch.bincount(pred3d, minlength=NC), 10))}

    # ---- structure: isolation of minority predictions ----
    xyz = g.get_xyz.detach()
    extent = float((xyz.max(0).values - xyz.min(0).values).norm())
    iso_num = iso_den = 0
    far_num = far_den = 0
    CH = 1024
    for st in range(0, xyz.shape[0], CH):
        chunk = xyz[st:st + CH]
        d = torch.cdist(chunk, xyz)
        knn = d.topk(11, largest=False).indices[:, 1:]  # drop self
        nb_pred = pred3d[knn]
        # majority neighbour class
        maj = torch.mode(nb_pred, dim=1).values
        m = pred3d[st:st + CH] > 0
        iso_num += int((m & (maj != pred3d[st:st + CH])).sum())
        iso_den += int(m.sum())
        # far: nearest same-class neighbour distance > 1% of extent
        knn_d = d.topk(50, largest=False)
        same = pred3d[knn_d.indices] == pred3d[st:st + CH].unsqueeze(1)
        d_same = torch.where(same, knn_d.values,
                             torch.full_like(knn_d.values, 1e9)).min(1).values
        far_num += int((m & (d_same > 0.01 * extent)).sum())
        far_den += int(m.sum())
    r['isolated_fraction'] = iso_num / max(iso_den, 1)
    r['far_from_own_class_fraction'] = far_num / max(far_den, 1)
    results[name] = r
    print(json.dumps({k: v for k, v in r.items() if k not in ('2d_per_class_iou', '3d_classes')}, indent=1), flush=True)

with open(A.out, 'w') as f:
    json.dump(results, f, indent=2)
print('saved', A.out)
