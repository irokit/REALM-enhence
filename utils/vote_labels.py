"""Per-Gaussian vote labels (P0 for REALM training).

Idea (borrowed from SAGS's multi-view voting): project every Gaussian centre
into the training cameras, sample the DEVA instance id at that pixel, and let
the views vote.  The winning class becomes a *direct* per-Gaussian target --
unlike the rendered-image CE, where a Gaussian contributes only through its
alpha compositing weight, so occluded / low-opacity floaters received almost
no gradient and could be classified into any object at inference time.

Conventions (verified against the trained figurines model by comparing, for
the four flip combinations, per-Gaussian predictions of the trained identity
field with sampled DEVA labels: no flip wins 0.37-0.50 vs <=0.13 flipped):
  * NDC from ``geom_transform_points(xyz, cam.full_proj_transform)``;
  * in front of the camera  <=>  view-space z > 0;
  * pixel = ((ndc + 1) / 2 * (size - 1)) -- NO axis flip.

Only Gaussians that are (nearly) front-most at their pixel vote in a view:
a Gaussian hidden behind a surface would otherwise collect the occluder's
label in every view that sees through it, which is exactly the "unrelated
Gaussian gets selected" failure this supervision is meant to fix.
"""
import torch
import torch.nn.functional as F

from utils.graphics_utils import geom_transform_points


def _project_chunk(xyz, cam):
    """NDC / view-space projection of a point chunk (no label sampling)."""
    ndc = geom_transform_points(xyz, cam.full_proj_transform)
    view = geom_transform_points(xyz, cam.world_view_transform)
    valid = ((ndc[:, 0].abs() <= 1) & (ndc[:, 1].abs() <= 1)
             & (ndc[:, 2] >= -1) & (ndc[:, 2] <= 1) & (view[:, 2] > 0))
    idx = torch.nonzero(valid, as_tuple=False).flatten()
    if idx.numel() == 0:
        empty = torch.empty(0, dtype=torch.long, device=xyz.device)
        return idx, empty, empty, empty
    px = ((ndc[idx, 0] + 1) / 2 * (cam.image_width - 1)).long().clamp(0, cam.image_width - 1)
    py = ((ndc[idx, 1] + 1) / 2 * (cam.image_height - 1)).long().clamp(0, cam.image_height - 1)
    return idx, px, py, view[idx, 2]


def project_and_sample(xyz, cam, labels):
    """Sample the instance-id image at the projection of ``xyz``.

    Returns ``(valid_idx, sampled_labels)`` for the Gaussians that land
    inside this camera's frustum and in front of it.
    """
    idx, px, py, _ = _project_chunk(xyz, cam)
    if idx.numel() == 0:
        return idx, idx.long()
    return idx, labels[py, px].long()


def compute_vote_labels(xyz, cams, num_classes, vote_threshold=0.5,
                        min_votes=3, chunk=32768, device=None,
                        front_tol=1.05):
    """Multi-view vote -> per-Gaussian (label, confidence, n_votes).

    Per view, only (near-)front-most Gaussians at each pixel cast a vote, so
    occluded Gaussians do not inherit their occluder's label.  Points whose
    winning share is below ``vote_threshold`` or that were seen by fewer
    than ``min_votes`` cameras get label ``-1`` (ignored by the loss).
    ``confidence`` is the winning vote share (0 when unseen).
    """
    xyz = xyz.detach()
    device = device or xyz.device
    n = xyz.shape[0]
    labels = torch.full((n,), -1, dtype=torch.long, device=device)
    conf = torch.zeros(n, dtype=torch.float32, device=device)
    total = torch.zeros(n, dtype=torch.long, device=device)
    votes = torch.zeros(n, num_classes, dtype=torch.long, device=device)

    cam_list = [c for c in cams if getattr(c, "objects", None) is not None]
    for cam in cam_list:
        lab_img = cam.objects.to(device).long()
        npix = cam.image_height * cam.image_width
        # Pass 1: front-most (min) depth per pixel over ALL points.
        depth_buf = torch.full((npix,), float("inf"), device=device)
        for start in range(0, n, chunk):
            idx, px, py, dep = _project_chunk(xyz[start:start + chunk], cam)
            if idx.numel():
                depth_buf.scatter_reduce_(
                    0, py * cam.image_width + px, dep,
                    reduce="amin", include_self=True)
        # Pass 2: only front-most points vote.
        for start in range(0, n, chunk):
            idx, px, py, dep = _project_chunk(xyz[start:start + chunk], cam)
            if idx.numel() == 0:
                continue
            front = dep <= depth_buf[py * cam.image_width + px] * front_tol + 1e-6
            fidx = idx[front] + start
            sampled = lab_img[py[front], px[front]]
            ok = (sampled >= 0) & (sampled < num_classes)
            if int(ok.sum()) == 0:
                continue
            votes.index_put_(
                (fidx[ok], sampled[ok]),
                torch.ones(int(ok.sum()), dtype=torch.long, device=device),
                accumulate=True)

    win_val, win_lab = votes.max(dim=1)
    tot = votes.sum(dim=1)
    total = tot
    share = win_val.float() / tot.clamp(min=1).float()
    conf = share
    keep = (tot >= min_votes) & (share >= vote_threshold)
    labels = torch.where(keep, win_lab, torch.full_like(win_lab, -1))
    return labels, conf, total


def boundary_ignore_mask(label_image, radius):
    """Boolean HxW mask of pixels within ``radius`` of a label boundary."""
    if radius <= 0:
        return torch.zeros_like(label_image, dtype=torch.bool)
    lab = label_image.long()
    edge = torch.zeros(lab.shape, dtype=torch.bool, device=lab.device)
    if lab.shape[1] > 1:
        edge[:, :-1] |= lab[:, :-1] != lab[:, 1:]
        edge[:, 1:] |= lab[:, :-1] != lab[:, 1:]
    if lab.shape[0] > 1:
        edge[:-1, :] |= lab[:-1, :] != lab[1:, :]
        edge[1:, :] |= lab[:-1, :] != lab[1:, :]
    k = 2 * int(radius) + 1
    dilated = F.max_pool2d(edge.float().unsqueeze(0).unsqueeze(0), k, stride=1,
                           padding=int(radius))
    return dilated[0, 0] > 0


def vote_feature_init(labels, conf, num_objects, num_classes, device,
                      seed=0, smooth=0.15):
    """Initialise identity features from (possibly soft) vote labels.

    Every class gets a fixed random prototype in the ``num_objects``-dim
    feature space; a Gaussian's feature is the confidence-weighted blend of
    its winning prototype with the mean prototype (uncertain points stay
    near the centre instead of being confidently wrong).  Returns an
    ``(N, 1, num_objects)`` tensor matching ``_objects_dc``.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    proto = torch.randn(num_classes, num_objects, generator=g)
    # Norm 2.0 keeps logits in a sane range for the randomly initialised
    # 1x1 classifier (per-channel std ~0.5, cf. RGB2SH(uniform) ~1.0).
    proto = F.normalize(proto, dim=1) * 2.0
    proto = proto.to(device)
    mean_proto = proto.mean(dim=0, keepdim=True)  # (1, D)
    lab = labels.to(device)
    w = (conf.to(device).clamp(0, 1) * (lab >= 0).float()).unsqueeze(1)  # (N,1)
    safe = lab.clamp(0, num_classes - 1)
    feat = w * proto[safe] + (1 - w) * mean_proto
    feat = feat + smooth * torch.randn(feat.shape, device=device) * 0.1
    # ``_objects_dc`` is stored as (N, 1, num_objects): one SH coefficient
    # per identity channel (see create_from_pcd / load_ply).
    return feat.unsqueeze(1).contiguous()


def class_weights_from_labels(labels, num_classes, device, clip=(0.2, 5.0)):
    valid = labels[labels >= 0]
    if valid.numel() == 0:
        return None
    counts = torch.bincount(valid.long(), minlength=num_classes).float().to(device)
    counts = counts.clamp(min=1)
    w = 1.0 / torch.sqrt(counts)
    w = w / w.mean()
    return w.clamp(*clip)
