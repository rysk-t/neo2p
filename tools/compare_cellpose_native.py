"""neo2p's native Cellpose-SAM against the official implementation, on the same file of weights and the same image.

  python compare_cellpose_native.py official MODEL IMAGE.npy NEW_DIR [cpu|cuda] [fp32|bf16]
      the official cellpose (pip install cellpose==4.2.1.1) on one image (h x w float32) with its default settings:
      normalized.npy, fields.npy (flow y, flow x, cell probability), ends.npy (pixel, end y, end x), labels.npy
  python compare_cellpose_native.py compare A B [OUT.json]
      two such folders; the native one is written by: neo2p_cellpose_test --run MODEL IMAGE.npy NEW_DIR

The image is not sent anywhere. fp32: the network in float32; bf16: the official default on a GPU (bfloat16).
"""
import json, os, sys, time

import numpy as np


def official(model_file, image_file, out, device="cpu", precision="fp32"):
    import torch
    from cellpose import dynamics, models, transforms
    img = np.load(image_file).astype(np.float32)
    os.makedirs(out)
    dev = torch.device(device)
    model = models.CellposeModel(gpu=dev.type == "cuda", device=dev, pretrained_model=model_file, use_bfloat16=precision == "bf16")
    t = time.time()
    masks, flows, _ = model.eval(img.copy())
    print(f"eval {time.time() - t:.1f} s, {int(masks.max())} masks")
    np.save(os.path.join(out, "labels.npy"), masks.astype(np.int32))
    np.save(os.path.join(out, "fields.npy"), np.concatenate([flows[1], flows[2][None]]).astype(np.float32))
    x = transforms.convert_image(img.copy(), channel_axis=None, z_axis=None)[np.newaxis]
    x = transforms.normalize_img(x, **{**models.normalize_default, "normalize": True, "norm3D": False})
    np.save(os.path.join(out, "normalized.npy"), x[0, :, :, 0])
    dP, cellprob = flows[1], flows[2]
    inds = np.nonzero(cellprob > 0)
    p = dynamics.follow_flows(dP * (cellprob > 0) / 5., inds=inds, niter=200, device=dev).int().cpu().numpy()
    np.save(os.path.join(out, "ends.npy"), np.stack([inds[0] * img.shape[1] + inds[1], p[0], p[1]], 1).astype(np.int32))


def compare(a, b, out=None):
    from scipy.optimize import linear_sum_assignment
    load = lambda d, n: np.load(os.path.join(d, n + ".npy"))
    r = {}
    na, nb = load(a, "normalized"), load(b, "normalized")
    r["normalized"] = dict(max_abs_diff=float(np.abs(na - nb).max()), differing=int((na != nb).sum()))
    fa, fb = load(a, "fields"), load(b, "fields")
    for i, n in enumerate(["flow_y", "flow_x", "cellprob"]):
        d = np.abs(fa[i] - fb[i])
        r[n] = dict(max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()), range=[float(fb[i].min()), float(fb[i].max())])
    r["cellprob_positive"] = dict(a=int((fa[2] > 0).sum()), b=int((fb[2] > 0).sum()), differing=int(((fa[2] > 0) != (fb[2] > 0)).sum()))
    ea, eb = load(a, "ends"), load(b, "ends")
    same = ea.shape == eb.shape and bool((ea[:, 0] == eb[:, 0]).all())
    r["end_points"] = dict(pixels=len(ea), differing=int((ea[:, 1:] != eb[:, 1:]).any(1).sum()), max_abs_diff=int(np.abs(ea[:, 1:] - eb[:, 1:]).max())) if same else dict(same_pixels=False)
    la, lb = load(a, "labels"), load(b, "labels")
    ka, kb = int(la.max()), int(lb.max())
    inter = np.zeros((ka + 1, kb + 1), np.int64)
    np.add.at(inter, (la.ravel(), lb.ravel()), 1)
    sa, sb = inter.sum(1), inter.sum(0)
    iou = inter[1:, 1:] / np.maximum(1, sa[1:, None] + sb[None, 1:] - inter[1:, 1:])
    rows, cols = linear_sum_assignment(-iou)
    m = iou[rows, cols]
    pairs = int((m >= .5).sum())
    centre = lambda lab, k: np.array([np.mean(np.nonzero(lab == i + 1), axis=1) for i in k])
    shift = np.abs(centre(la, rows[m >= .5]) - centre(lb, cols[m >= .5])).max() if pairs else 0.
    r["masks"] = dict(a=ka, b=kb, identical_label_images=bool((la == lb).all()), foreground_pixels_differing=int(((la > 0) != (lb > 0)).sum()),
                      pairs_iou_050=pairs, pairs_identical=int((m == 1).sum()), min_matched_iou=float(m[m >= .5].min()) if pairs else 0.,
                      mean_matched_iou=float(m[m >= .5].mean()) if pairs else 0., max_centre_shift_px=float(shift), unmatched_a=ka - pairs, unmatched_b=kb - pairs)
    print(json.dumps(r, indent=1))
    if out:
        with open(out, "w") as f:
            json.dump(r, f, indent=1)
    return r


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "official":
        official(*sys.argv[2:7])
    elif len(sys.argv) in (4, 5) and sys.argv[1] == "compare":
        compare(*sys.argv[2:5])
    else:
        sys.exit(__doc__)
