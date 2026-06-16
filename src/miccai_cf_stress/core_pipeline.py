from __future__ import annotations
import argparse
import csv
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, binary_erosion, distance_transform_edt, zoom
import matplotlib.pyplot as plt
try:
    import nibabel as nib
    _HAS_NIB = True
except Exception:
    nib = None
    _HAS_NIB = False
try:
    import pywt
    _HAS_PYWT = True
except Exception:
    pywt = None
    _HAS_PYWT = False

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def list_nifti_files(roots: List[Path]) -> List[Path]:
    files: List[Path] = []
    for r in roots:
        r = normalize_root(Path(r))
        if not r.exists():
            continue
        files += list(r.rglob('*.nii'))
        files += list(r.rglob('*.nii.gz'))
    return sorted(set(files))

def load_nifti(path: Path) -> Tuple[np.ndarray, np.ndarray, object]:
    if not _HAS_NIB:
        raise RuntimeError('nibabel not installed. pip install nibabel')
    nii = nib.load(str(path))
    data = nii.get_fdata(dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim != 3:
        raise RuntimeError(f'Expected 3D NIfTI: {path} shape={data.shape}')
    return (data.astype(np.float32), np.array(nii.affine, dtype=np.float64), nii.header)

def save_nifti_like(ref_path: Path, out_path: Path, data: np.ndarray, affine: np.ndarray, header_ref: object):
    if not _HAS_NIB:
        raise RuntimeError('nibabel not installed. pip install nibabel')
    out = nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine=affine)
    try:
        out.header.set_xyzt_units(*header_ref.get_xyzt_units())
    except Exception:
        pass
    nib.save(out, str(out_path))

def grid_key(shape: Tuple[int, int, int], aff: np.ndarray) -> Tuple:
    return (tuple(shape), tuple(np.round(np.asarray(aff).flatten(), 3).tolist()))

def build_pairs(scan_paths: List[Path], seg_paths: List[Path], *, max_pairs: int=0, verbose: bool=True) -> List[Tuple[Path, Path]]:
    if verbose:
        print(f'[pairing] scans={len(scan_paths)} segs={len(seg_paths)}')
    seg_by_sid: Dict[str, List[Path]] = {}
    for sp in seg_paths:
        sid = subject_id_from_path(sp)
        if sid:
            seg_by_sid.setdefault(sid, []).append(sp)
    seg_by_grid: Dict[Tuple, List[Path]] = {}
    for sp in seg_paths:
        try:
            seg, aff, _hdr = load_nifti(sp)
            seg_by_grid.setdefault(grid_key(seg.shape, aff), []).append(sp)
        except Exception:
            continue
    pairs: List[Tuple[Path, Path]] = []
    for ip in scan_paths:
        try:
            img, aff_i, _hdr = load_nifti(ip)
        except Exception:
            continue
        sid = subject_id_from_path(ip)
        cands = seg_by_sid.get(sid, []) if sid else []
        chosen = None
        if cands:
            k = grid_key(img.shape, aff_i)
            for sp in cands:
                try:
                    seg, aff_s, _ = load_nifti(sp)
                    if seg.shape == img.shape and np.allclose(aff_s, aff_i, atol=0.001, rtol=0):
                        chosen = sp
                        break
                except Exception:
                    continue
            if chosen is None:
                chosen = cands[0]
        if chosen is None:
            k = grid_key(img.shape, aff_i)
            grid_cands = seg_by_grid.get(k, [])
            if grid_cands:
                chosen = grid_cands[0]
        if chosen is None:
            continue
        pairs.append((ip, chosen))
        if max_pairs and len(pairs) >= max_pairs:
            break
    if verbose:
        print(f'[pairing] matched pairs={len(pairs)}')
        if len(pairs) == 0:
            print('[pairing] WARNING: no pairs matched.')
            print("          Check that RG subject folders contain both scan + seg nifti, and seg has 'Seg' in name.")
    return pairs

def normalize_root(p: Path) -> Path:
    p = Path(p)
    if p.exists():
        return p
    if p.name.lower() == 'seg' and p.parent.exists():
        return p.parent
    return p

def is_seg_path(p: Path) -> bool:
    parts = [x.lower() for x in p.parts]
    name = p.name.lower()
    if any((x in ('seg', 'segs', 'segmentation', 'segmentations', 'labels', 'masks') for x in parts)):
        return True
    if any((tok in name for tok in ('seg', 'mask', 'label'))):
        return True
    return False

def subject_id_from_path(p: Path) -> str:
    for part in p.parts:
        if re.match('^R\\d{2}-\\d{3,}$', part, flags=re.IGNORECASE):
            return part
    return ''

def clip_hu(vol: np.ndarray, hu_min: float, hu_max: float) -> np.ndarray:
    return np.clip(vol.astype(np.float32), float(hu_min), float(hu_max)).astype(np.float32)

def bbox_from_mask(mask: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    idx = np.argwhere(mask > 0)
    if idx.size == 0:
        return None
    lo = idx.min(axis=0)
    hi = idx.max(axis=0) + 1
    return (lo, hi)

def extract_crop(vol: np.ndarray, center: Tuple[int, int, int], size: int) -> Tuple[np.ndarray, Tuple[slice, slice, slice], Tuple[int, int, int, int, int, int]]:
    D, H, W = vol.shape
    cd, ch, cw = map(int, center)
    s = int(size)
    h0 = s // 2
    d0, d1 = (cd - h0, cd - h0 + s)
    y0, y1 = (ch - h0, ch - h0 + s)
    x0, x1 = (cw - h0, cw - h0 + s)
    pd0, pd1 = (max(0, -d0), max(0, d1 - D))
    py0, py1 = (max(0, -y0), max(0, y1 - H))
    px0, px1 = (max(0, -x0), max(0, x1 - W))
    if any((p > 0 for p in (pd0, pd1, py0, py1, px0, px1))):
        volp = np.pad(vol, ((pd0, pd1), (py0, py1), (px0, px1)), mode='edge')
        cd += pd0
        ch += py0
        cw += px0
        d0, d1 = (cd - h0, cd - h0 + s)
        y0, y1 = (ch - h0, ch - h0 + s)
        x0, x1 = (cw - h0, cw - h0 + s)
    else:
        volp = vol
    sl = (slice(d0, d1), slice(y0, y1), slice(x0, x1))
    crop = volp[sl].astype(np.float32)
    pads = (pd0, pd1, py0, py1, px0, px1)
    return (crop, sl, pads)

def paste_crop(vol: np.ndarray, sl: Tuple[slice, slice, slice], crop: np.ndarray) -> np.ndarray:
    out = vol.copy()
    out[sl] = crop.astype(np.float32)
    return out

def boundary_voxels(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(bool)
    if m.sum() == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    er = binary_erosion(m, iterations=1, border_value=0)
    return (m & ~er).astype(np.uint8)

def dice_coef(pred: np.ndarray, gt: np.ndarray) -> float:
    p = (pred > 0).astype(np.uint8)
    g = (gt > 0).astype(np.uint8)
    inter = float((p & g).sum())
    den = float(p.sum() + g.sum()) + 1e-08
    return float(2.0 * inter / den)

def boundary_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    return dice_coef(boundary_voxels(pred), boundary_voxels(gt))

def soft_alpha_from_mask(mask: np.ndarray, feather: int=8, sigma: float=1.5) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    if m.sum() == 0:
        return np.zeros_like(m, dtype=np.float32)
    din = distance_transform_edt(m)
    a = np.clip(din / float(max(1, feather)), 0.0, 1.0).astype(np.float32)
    if sigma and sigma > 0:
        a = gaussian_filter(a, sigma=float(sigma), mode='nearest').astype(np.float32)
    return np.clip(a, 0.0, 1.0)

def laplace_inpaint(vol: np.ndarray, mask: np.ndarray, iters: int=200) -> np.ndarray:
    v = vol.astype(np.float32).copy()
    m = (mask > 0).astype(bool)
    if m.sum() == 0:
        return v
    dist, inds = distance_transform_edt(m, return_indices=True)
    v[m] = v[tuple(inds[:, m])]
    for _ in range(int(iters)):
        nb = (np.roll(v, 1, 0) + np.roll(v, -1, 0) + np.roll(v, 1, 1) + np.roll(v, -1, 1) + np.roll(v, 1, 2) + np.roll(v, -1, 2)) / 6.0
        v[m] = nb[m]
    return v

def match_intensity_on_ring(patch: np.ndarray, context: np.ndarray, mask: np.ndarray, ring: int=3) -> np.ndarray:
    m = (mask > 0).astype(bool)
    if m.sum() == 0:
        return patch.astype(np.float32)
    dil = m.copy()
    for _ in range(int(ring)):
        dil = np.logical_or(dil, np.roll(dil, 1, 0))
        dil = np.logical_or(dil, np.roll(dil, -1, 0))
        dil = np.logical_or(dil, np.roll(dil, 1, 1))
        dil = np.logical_or(dil, np.roll(dil, -1, 1))
        dil = np.logical_or(dil, np.roll(dil, 1, 2))
        dil = np.logical_or(dil, np.roll(dil, -1, 2))
    ring_mask = np.logical_and(dil, ~m)
    if ring_mask.sum() < 50:
        ring_mask = ~m
    p = patch[ring_mask].astype(np.float32)
    c = context[ring_mask].astype(np.float32)
    mp, sp = (float(p.mean()), float(p.std() + 1e-06))
    mc, sc = (float(c.mean()), float(c.std() + 1e-06))
    return ((patch.astype(np.float32) - mp) * (sc / sp) + mc).astype(np.float32)

def blend_cf_crop_into_whole(whole_hu: np.ndarray, whole_gt: np.ndarray, center: Tuple[int, int, int], crop_size: int, cf_hu_crop: np.ndarray, cf_mask_crop: np.ndarray, *, feather: int=10, alpha_sigma: float=1.5, inpaint_iters: int=200, ring: int=3) -> Tuple[np.ndarray, np.ndarray]:
    ctx, _sl_ctx, _pads = extract_crop(whole_hu, center, crop_size)
    mctx, _sl_m, _pads_m = extract_crop((whole_gt > 0).astype(np.float32), center, crop_size)
    mctx = (mctx > 0.5).astype(np.uint8)
    bg = laplace_inpaint(ctx, mctx, iters=inpaint_iters)
    cf_adj = match_intensity_on_ring(cf_hu_crop.astype(np.float32), bg, cf_mask_crop.astype(np.uint8), ring=ring)
    alpha = soft_alpha_from_mask(cf_mask_crop.astype(np.uint8), feather=feather, sigma=alpha_sigma)
    blended_patch = (1.0 - alpha) * bg + alpha * cf_adj
    blended_patch = blended_patch.astype(np.float32)
    sl_out, sl_patch = overlap_slices_3d(center, crop_size, whole_hu.shape)
    cf_whole = whole_hu.astype(np.float32).copy()
    pseudo_whole = (whole_gt > 0).astype(np.uint8).copy()
    if sl_out[0].stop > sl_out[0].start and sl_out[1].stop > sl_out[1].start and (sl_out[2].stop > sl_out[2].start):
        cf_whole[sl_out] = blended_patch[sl_patch]
        pseudo_patch = pseudo_whole[sl_out].copy()
        pseudo_patch[mctx[sl_patch] > 0] = 0
        pseudo_patch = np.maximum(pseudo_patch, (cf_mask_crop[sl_patch] > 0).astype(np.uint8))
        pseudo_whole[sl_out] = pseudo_patch
    return (cf_whole, pseudo_whole)
FEATURE_NAMES = ['volume', 'surface_area', 'sphericity', 'fractal_dim', 'heterogeneity_std', 'wavelet_EA', 'wavelet_ED1', 'wavelet_ED2', 'wavelet_detail_ratio']
FEATURE_INDEX = {n: i for i, n in enumerate(FEATURE_NAMES)}

def volume_vox(mask: np.ndarray) -> float:
    return float((mask > 0).sum())

def surface_area_faces(mask: np.ndarray) -> float:
    m = (mask > 0).astype(np.uint8)
    if m.sum() == 0:
        return 0.0
    mp = np.pad(m, ((1, 1), (1, 1), (1, 1)), mode='constant', constant_values=0)
    fz1 = (mp[1:-1, 1:-1, 1:-1] == 1) & (mp[2:, 1:-1, 1:-1] == 0)
    fz0 = (mp[1:-1, 1:-1, 1:-1] == 1) & (mp[0:-2, 1:-1, 1:-1] == 0)
    fy1 = (mp[1:-1, 1:-1, 1:-1] == 1) & (mp[1:-1, 2:, 1:-1] == 0)
    fy0 = (mp[1:-1, 1:-1, 1:-1] == 1) & (mp[1:-1, 0:-2, 1:-1] == 0)
    fx1 = (mp[1:-1, 1:-1, 1:-1] == 1) & (mp[1:-1, 1:-1, 2:] == 0)
    fx0 = (mp[1:-1, 1:-1, 1:-1] == 1) & (mp[1:-1, 1:-1, 0:-2] == 0)
    return float(fz1.sum() + fz0.sum() + fy1.sum() + fy0.sum() + fx1.sum() + fx0.sum())

def sphericity(vol: float, area: float) -> float:
    if area <= 1e-08 or vol <= 1e-08:
        return 0.0
    return float(math.pi ** (1.0 / 3.0) * (6.0 * vol) ** (2.0 / 3.0) / area)

def fractal_dimension_boxcount(mask: np.ndarray, min_box: int=1, max_box: int=32) -> float:
    bd = boundary_voxels(mask)
    if bd.sum() == 0:
        return 0.0
    n = bd.shape[0]
    sizes = []
    s = min_box
    while s <= max_box:
        if s <= n:
            sizes.append(s)
        s *= 2
    if len(sizes) < 2:
        return 0.0
    counts = []
    for s in sizes:
        pad = (s - n % s) % s
        bd_pad = np.pad(bd, ((0, pad), (0, pad), (0, pad)), mode='constant', constant_values=0) if pad > 0 else bd
        nn = bd_pad.shape[0]
        blk = bd_pad.reshape(nn // s, s, nn // s, s, nn // s, s)
        occ = blk.max(axis=(1, 3, 5))
        counts.append(float((occ > 0).sum()))
    xs = np.log(1.0 / np.array(sizes, dtype=np.float64))
    ys = np.log(np.array(counts, dtype=np.float64) + 1e-12)
    return float(np.polyfit(xs, ys, 1)[0])

def heterogeneity_std(mask: np.ndarray, intensity_hu: np.ndarray) -> float:
    m = (mask > 0).astype(bool)
    if m.sum() == 0:
        return 0.0
    vals = intensity_hu[m].astype(np.float32)
    return float(vals.std() + 1e-08)

def wavelet_energy_features(vol: np.ndarray, wavelet: str='db2', level: int=2) -> Dict[str, float]:
    v = np.asarray(vol, dtype=np.float32)
    v = np.nan_to_num(v, copy=False)
    if _HAS_PYWT:
        coeffs = pywt.wavedecn(v, wavelet=wavelet, level=level, mode='periodization')
        EA = float(np.sum(coeffs[0] ** 2))
        ED = []
        for li in range(1, len(coeffs)):
            dct = coeffs[li]
            e = 0.0
            for arr in dct.values():
                e += float(np.sum(arr ** 2))
            ED.append(e)
        ED2 = float(ED[0]) if len(ED) > 0 else 0.0
        ED1 = float(ED[1]) if len(ED) > 1 else 0.0
        tot = EA + ED1 + ED2 + 1e-12
        return {'wavelet_EA': EA, 'wavelet_ED1': ED1, 'wavelet_ED2': ED2, 'wavelet_detail_ratio': float((ED1 + ED2) / tot)}
    Fv = np.fft.fftn(v)
    P = np.abs(Fv) ** 2
    n = v.shape[0]
    kz = np.fft.fftfreq(n).reshape(-1, 1, 1)
    ky = np.fft.fftfreq(n).reshape(1, -1, 1)
    kx = np.fft.fftfreq(n).reshape(1, 1, -1)
    kr = np.sqrt(kx * kx + ky * ky + kz * kz)
    low = P[kr < 0.12].sum()
    mid = P[(kr >= 0.12) & (kr < 0.25)].sum()
    high = P[kr >= 0.25].sum()
    tot = float(low + mid + high + 1e-12)
    return {'wavelet_EA': float(low), 'wavelet_ED2': float(mid), 'wavelet_ED1': float(high), 'wavelet_detail_ratio': float((mid + high) / tot)}

def compute_features(mask: np.ndarray, intensity_hu: np.ndarray) -> Dict[str, float]:
    v = volume_vox(mask)
    a = surface_area_faces(mask)
    sph = sphericity(v, a)
    fd = fractal_dimension_boxcount(mask, min_box=1, max_box=32)
    het = heterogeneity_std(mask, intensity_hu)
    masked = (intensity_hu * (mask > 0).astype(np.float32)).astype(np.float32)
    wav = wavelet_energy_features(masked, wavelet='db2', level=2)
    return {'volume': v, 'surface_area': a, 'sphericity': sph, 'fractal_dim': fd, 'heterogeneity_std': het, **wav}

def write_csv(path: Path, rows: List[dict], fieldnames: List[str]):
    ensure_dir(path.parent)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

def cmd_prepare(args):
    seed_all(args.seed)
    out_root = Path(args.out_root)
    ensure_dir(out_root)
    crop_dir = out_root / 'crops'
    ensure_dir(crop_dir)
    scan_paths_all = list_nifti_files([Path(p) for p in args.scan_roots])
    seg_paths_all = list_nifti_files([Path(p) for p in args.seg_roots])
    scan_paths = [p for p in scan_paths_all if not is_seg_path(p)]
    seg_paths = [p for p in seg_paths_all if is_seg_path(p)]
    pairs = build_pairs(scan_paths, seg_paths, max_pairs=args.max_pairs, verbose=True)
    cases_rows = []
    crops_rows = []
    written = 0
    for scan_p, seg_p in pairs:
        try:
            scan, aff, hdr = load_nifti(scan_p)
            seg, _affs, _hdrs = load_nifti(seg_p)
            if scan.shape != seg.shape:
                continue
            seg_bin = (seg > 0.5).astype(np.uint8)
            bb = bbox_from_mask(seg_bin)
            if bb is None:
                continue
            lo, hi = bb
            center = tuple(((lo + hi) // 2).tolist())
            hu_crop, _sl, _pads = extract_crop(scan, center, args.crop_size)
            m_crop, _, _ = extract_crop(seg_bin.astype(np.float32), center, args.crop_size)
            m_crop = (m_crop > 0.5).astype(np.uint8)
            hu_crop = clip_hu(hu_crop, args.hu_clip[0], args.hu_clip[1])
            feats = compute_features(m_crop, hu_crop)
            cid = f'case_{written:05d}'
            crop_npz = crop_dir / f'{cid}.npz'
            np.savez_compressed(str(crop_npz), hu=hu_crop.astype(np.float32), mask=m_crop.astype(np.uint8))
            cases_rows.append({'id': cid, 'scan_path': str(scan_p), 'seg_path': str(seg_p), 'center_d': int(center[0]), 'center_h': int(center[1]), 'center_w': int(center[2]), 'crop_size': int(args.crop_size), 'crop_npz': str(crop_npz)})
            row = {'id': cid, 'scan_path': str(scan_p), 'seg_path': str(seg_p), 'crop_npz': str(crop_npz.name), 'center_d': int(center[0]), 'center_h': int(center[1]), 'center_w': int(center[2]), 'crop_size': int(args.crop_size)}
            for k in FEATURE_NAMES:
                row[k] = float(feats[k])
            crops_rows.append(row)
            written += 1
            if written % args.log_every == 0:
                print(f'[prepare] wrote {written} cases/crops')
            if args.max_crops and written >= args.max_crops:
                break
        except Exception as e:
            if args.verbose_errors:
                print(f'[prepare] skip {scan_p} / {seg_p}: {e}')
            continue
    cases_csv = out_root / 'cases.csv'
    write_csv(cases_csv, cases_rows, ['id', 'scan_path', 'seg_path', 'center_d', 'center_h', 'center_w', 'crop_size', 'crop_npz'])
    crops_csv = out_root / 'crops.csv'
    write_csv(crops_csv, crops_rows, ['id', 'scan_path', 'seg_path', 'crop_npz', 'center_d', 'center_h', 'center_w', 'crop_size', *FEATURE_NAMES])
    rng = np.random.RandomState(args.seed + 123)
    idxs = np.arange(len(cases_rows))
    rng.shuffle(idxs)
    n_train = min(args.n_train, len(idxs))
    n_val = min(args.n_val, max(0, len(idxs) - n_train))
    n_stress = min(args.n_stress, max(0, len(idxs) - n_train - n_val))
    train_ids = set([cases_rows[i]['id'] for i in idxs[:n_train]])
    val_ids = set([cases_rows[i]['id'] for i in idxs[n_train:n_train + n_val]])
    stress_ids = set([cases_rows[i]['id'] for i in idxs[n_train + n_val:n_train + n_val + n_stress]])
    split_rows = []
    for r in cases_rows:
        cid = r['id']
        if cid in train_ids:
            sp = 'train'
        elif cid in val_ids:
            sp = 'val'
        elif cid in stress_ids:
            sp = 'stress'
        else:
            sp = 'unused'
        split_rows.append({'id': cid, 'split': sp})
    splits_csv = out_root / 'splits.csv'
    write_csv(splits_csv, split_rows, ['id', 'split'])
    print(f'[prepare] cases:  {cases_csv}')
    print(f'[prepare] crops:  {crops_csv}   (folder: {crop_dir})')
    print(f'[prepare] splits: {splits_csv}  (train={len(train_ids)} val={len(val_ids)} stress={len(stress_ids)} unused={len(cases_rows) - len(train_ids) - len(val_ids) - len(stress_ids)})')
    if not _HAS_PYWT:
        print('[prepare] NOTE: pywavelets not found; wavelet features use FFT fallback.')

@dataclass
class Stats:
    x_mean: np.ndarray
    x_std: np.ndarray
    pa_mean: np.ndarray
    pa_std: np.ndarray

    def to_npz(self, path: Path):
        np.savez_compressed(str(path), x_mean=self.x_mean, x_std=self.x_std, pa_mean=self.pa_mean, pa_std=self.pa_std)

    @staticmethod
    def from_npz(path: Path) -> 'Stats':
        z = np.load(str(path))
        return Stats(x_mean=z['x_mean'].astype(np.float32), x_std=z['x_std'].astype(np.float32), pa_mean=z['pa_mean'].astype(np.float32), pa_std=z['pa_std'].astype(np.float32))

def normalize_x_pa(x: torch.Tensor, pa: torch.Tensor, stats: Stats) -> Tuple[torch.Tensor, torch.Tensor]:
    xm = torch.tensor(stats.x_mean, device=x.device, dtype=x.dtype).view(1, -1, 1, 1, 1)
    xs = torch.tensor(stats.x_std, device=x.device, dtype=x.dtype).view(1, -1, 1, 1, 1)
    pm = torch.tensor(stats.pa_mean, device=pa.device, dtype=pa.dtype).view(1, -1)
    ps = torch.tensor(stats.pa_std, device=pa.device, dtype=pa.dtype).view(1, -1)
    return ((x - xm) / xs, (pa - pm) / ps)

def denormalize_x(xn: torch.Tensor, stats: Stats) -> torch.Tensor:
    xm = torch.tensor(stats.x_mean, device=xn.device, dtype=xn.dtype).view(1, -1, 1, 1, 1)
    xs = torch.tensor(stats.x_std, device=xn.device, dtype=xn.dtype).view(1, -1, 1, 1, 1)
    return xn * xs + xm

class RealCropDataset(torch.utils.data.Dataset):

    def __init__(self, crop_dir: Path, csv_path: Path):
        self.crop_dir = Path(crop_dir)
        self.rows: List[dict] = []
        with open(csv_path, 'r', newline='') as f:
            reader = csv.DictReader(f)
            for r in reader:
                self.rows.append(r)
        if len(self.rows) == 0:
            raise RuntimeError(f'Empty crops CSV: {csv_path}')

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        crop_npz = self.crop_dir / r['crop_npz']
        z = np.load(str(crop_npz))
        hu = z['hu'].astype(np.float32)
        m = z['mask'].astype(np.uint8)
        pa = np.array([float(r[k]) for k in FEATURE_NAMES], dtype=np.float32)
        x = np.stack([m.astype(np.float32), hu.astype(np.float32)], axis=0)
        return (torch.from_numpy(x), torch.from_numpy(pa))

def estimate_stats_from_csv(crop_dir: Path, csv_path: Path, max_samples: int=128) -> Stats:
    rows = []
    with open(csv_path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    rows = rows[:max_samples]
    xs, pas = ([], [])
    for r in rows:
        z = np.load(str(Path(crop_dir) / r['crop_npz']))
        hu = z['hu'].astype(np.float32)
        m = z['mask'].astype(np.float32)
        x = np.stack([m, hu], axis=0)
        pa = np.array([float(r[k]) for k in FEATURE_NAMES], dtype=np.float32)
        xs.append(x)
        pas.append(pa)
    xs = np.stack(xs, axis=0)
    pas = np.stack(pas, axis=0)
    x_mean = xs.mean(axis=(0, 2, 3, 4)).astype(np.float32)
    x_std = (xs.std(axis=(0, 2, 3, 4)) + 1e-06).astype(np.float32)
    pa_mean = pas.mean(axis=0).astype(np.float32)
    pa_std = (pas.std(axis=0) + 1e-06).astype(np.float32)
    return Stats(x_mean=x_mean, x_std=x_std, pa_mean=pa_mean, pa_std=pa_std)

def timestep_embedding(t: torch.Tensor, dim: int, max_period: int=10000) -> torch.Tensor:
    if t.dim() == 2:
        t = t[:, 0]
    t = t * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, device=t.device, dtype=torch.float32) / half)
    args = t[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb

class FiLM(nn.Module):

    def __init__(self, emb_dim: int, n_channels: int):
        super().__init__()
        self.proj = nn.Linear(emb_dim, 2 * n_channels)

    def forward(self, emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.proj(emb)
        scale, shift = torch.chunk(h, 2, dim=1)
        return (scale, shift)

class ResBlock3D(nn.Module):

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, down: bool=False, up: bool=False):
        super().__init__()
        self.down = down
        self.up = up
        self.norm1 = nn.GroupNorm(num_groups=min(8, in_ch), num_channels=in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)
        self.film1 = FiLM(emb_dim, in_ch)
        self.film2 = FiLM(emb_dim, out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.downsample = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=2, padding=1) if down else None
        self.upsample = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1) if up else None

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        s1, b1 = self.film1(emb)
        h = h * (1 + s1[:, :, None, None, None]) + b1[:, :, None, None, None]
        h = F.silu(h)
        h = self.conv1(h)
        h = self.norm2(h)
        s2, b2 = self.film2(emb)
        h = h * (1 + s2[:, :, None, None, None]) + b2[:, :, None, None, None]
        h = F.silu(h)
        h = self.conv2(h)
        h = h + self.skip(x)
        if self.down:
            h = self.downsample(h)
        if self.up:
            h = F.interpolate(h, scale_factor=2, mode='trilinear', align_corners=False)
            h = self.upsample(h)
        return h

class VelocityUNet3D(nn.Module):

    def __init__(self, in_ch: int=2, base_ch: int=32, t_emb_dim: int=256, pa_dim: int=9, pa_emb_dim: int=256, ch_mult: Tuple[int, int, int, int]=(1, 2, 4, 8)):
        super().__init__()
        self.in_ch = in_ch
        self.pa_dim = pa_dim
        self.in_conv = nn.Conv3d(in_ch, base_ch, kernel_size=3, padding=1)
        self.t_mlp = nn.Sequential(nn.Linear(t_emb_dim, t_emb_dim), nn.SiLU(), nn.Linear(t_emb_dim, t_emb_dim))
        self.pa_mlp = nn.Sequential(nn.Linear(pa_dim, pa_emb_dim), nn.SiLU(), nn.Linear(pa_emb_dim, pa_emb_dim))
        self.pa_to_t = nn.Linear(pa_emb_dim, t_emb_dim)
        c1 = base_ch * int(ch_mult[0])
        c2 = base_ch * int(ch_mult[1])
        c3 = base_ch * int(ch_mult[2])
        c4 = base_ch * int(ch_mult[3])
        cbot = c4 * 2
        self.down64 = ResBlock3D(base_ch, c1, t_emb_dim, down=True)
        self.down32 = ResBlock3D(c1, c2, t_emb_dim, down=True)
        self.down16 = ResBlock3D(c2, c3, t_emb_dim, down=True)
        self.down8 = ResBlock3D(c3, c4, t_emb_dim, down=True)
        self.bot1 = ResBlock3D(c4, cbot, t_emb_dim)
        self.bot2 = ResBlock3D(cbot, cbot, t_emb_dim)
        self.up4 = ResBlock3D(cbot + c4, c4, t_emb_dim, up=True)
        self.up8 = ResBlock3D(c4 + c3, c3, t_emb_dim, up=True)
        self.up16 = ResBlock3D(c3 + c2, c2, t_emb_dim, up=True)
        self.up32 = ResBlock3D(c2 + c1, c1, t_emb_dim, up=True)
        self.out_norm = nn.GroupNorm(num_groups=min(8, c1), num_channels=c1)
        self.out_conv = nn.Conv3d(c1, in_ch, kernel_size=3, padding=1)
        self.config = dict(in_ch=in_ch, base_ch=base_ch, t_emb_dim=t_emb_dim, pa_dim=pa_dim, pa_emb_dim=pa_emb_dim, ch_mult=tuple(ch_mult))

    def make_emb(self, t: torch.Tensor, pa: torch.Tensor) -> torch.Tensor:
        if t.dim() == 2:
            t = t[:, 0]
        t_emb = timestep_embedding(t, dim=self.t_mlp[0].in_features)
        t_emb = self.t_mlp(t_emb)
        pa_emb = self.pa_mlp(pa)
        pa_emb = self.pa_to_t(pa_emb)
        return t_emb + pa_emb

    def forward(self, x: torch.Tensor, pa: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = self.make_emb(t, pa)
        h0 = self.in_conv(x)
        d32 = self.down64(h0, emb)
        d16 = self.down32(d32, emb)
        d8 = self.down16(d16, emb)
        d4 = self.down8(d8, emb)
        b = self.bot1(d4, emb)
        b = self.bot2(b, emb)
        u8 = self.up4(torch.cat([b, d4], dim=1), emb)
        u16 = self.up8(torch.cat([u8, d8], dim=1), emb)
        u32 = self.up16(torch.cat([u16, d16], dim=1), emb)
        u64 = self.up32(torch.cat([u32, d32], dim=1), emb)
        out = self.out_norm(u64)
        out = F.silu(out)
        return self.out_conv(out)

def euler_solver(func, y0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    y = torch.zeros(len(t), *y0.shape, device=y0.device, dtype=y0.dtype)
    y[0] = y0
    for i in range(1, len(t)):
        h = t[i] - t[i - 1]
        y[i] = y[i - 1] + h * func(t[i - 1], y[i - 1])
    return y

@torch.no_grad()
def sample_euler(model: VelocityUNet3D, y0: torch.Tensor, pa: torch.Tensor, T: int=60, forward: bool=True) -> torch.Tensor:
    model.eval()
    bs = y0.shape[0]
    device = y0.device
    tspan = torch.linspace(0.0, 1.0, T + 1, device=device, dtype=y0.dtype) if forward else torch.linspace(1.0, 0.0, T + 1, device=device, dtype=y0.dtype)

    def ode_func(t_scalar, y):
        t_in = t_scalar.repeat(bs).view(bs, 1).to(device=device, dtype=y0.dtype)
        return model(y, pa, t_in)
    y = euler_solver(ode_func, y0, tspan)
    return y[-1]

def flow_matching_step(model: VelocityUNet3D, x1: torch.Tensor, pa: torch.Tensor) -> torch.Tensor:
    bs = x1.shape[0]
    x0 = torch.randn_like(x1)
    t = torch.rand(bs, 1, device=x1.device, dtype=x1.dtype)
    xt = (1.0 - t.view(bs, 1, 1, 1, 1)) * x0 + t.view(bs, 1, 1, 1, 1) * x1
    ut = x1 - x0
    vt = model(xt, pa, t)
    return torch.mean((ut - vt) ** 2)

def postprocess_gen_x(x_unnorm: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    x = x_unnorm.detach().cpu().numpy()[0]
    mask = (x[0] > 0.5).astype(np.uint8)
    hu = x[1].astype(np.float32)
    return (mask, hu)

def load_generator(out_root: Path, device: torch.device) -> Tuple[VelocityUNet3D, Stats]:
    ckpt_path = out_root / 'gen_finetuned.pt'
    if not ckpt_path.exists():
        raise SystemExit('Generator ckpt not found. Run finetune_gen first (or provide your own gen_finetuned.pt).')
    ck = torch.load(str(ckpt_path), map_location='cpu')
    cfg = ck['config']
    stats = Stats.from_npz(Path(ck['stats_npz']))
    model = VelocityUNet3D(in_ch=cfg['in_ch'], base_ch=cfg['base_ch'], t_emb_dim=cfg['t_emb_dim'], pa_dim=cfg['pa_dim'], pa_emb_dim=cfg['pa_emb_dim'], ch_mult=tuple(cfg['ch_mult'])).to(device)
    model.load_state_dict(ck['state_dict'], strict=True)
    model.eval()
    return (model, stats)

def cmd_finetune_gen(args):
    seed_all(args.seed)
    device = torch.device(args.device)
    out_root = Path(args.out_root)
    crop_dir = out_root / 'crops'
    crops_csv = out_root / 'crops.csv'
    if not crops_csv.exists():
        raise SystemExit('Run prepare first to create crops.csv')
    stats_path = out_root / 'gen_stats.npz'
    if stats_path.exists() and (not args.recompute_stats):
        stats = Stats.from_npz(stats_path)
        print(f'[gen] loaded stats: {stats_path}')
    else:
        stats = estimate_stats_from_csv(crop_dir, crops_csv, max_samples=args.stats_samples)
        stats.to_npz(stats_path)
        print(f'[gen] saved stats: {stats_path}')
    ds = RealCropDataset(crop_dir, crops_csv)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    model = VelocityUNet3D(in_ch=2, base_ch=args.base_ch, t_emb_dim=args.t_emb_dim, pa_dim=len(FEATURE_NAMES), pa_emb_dim=args.pa_emb_dim, ch_mult=tuple(args.ch_mult)).to(device)
    if args.gen_init_ckpt and Path(args.gen_init_ckpt).exists():
        ck = torch.load(str(args.gen_init_ckpt), map_location='cpu')
        if isinstance(ck, dict) and 'state_dict' in ck:
            model.load_state_dict(ck['state_dict'], strict=False)
        else:
            try:
                model.load_state_dict(ck, strict=False)
            except Exception:
                pass
        print(f'[gen] init from: {args.gen_init_ckpt}')
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == 'cuda')
    model.train()
    step = 0
    running = 0.0
    while step < args.steps:
        for x, pa in dl:
            if step >= args.steps:
                break
            x = x.to(device=device, dtype=torch.float32)
            pa = pa.to(device=device, dtype=torch.float32)
            x_n, pa_n = normalize_x_pa(x, pa, stats)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == 'cuda'):
                loss = flow_matching_step(model, x_n, pa_n)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            running += float(loss.item())
            step += 1
            if step % args.log_every == 0:
                print(f'[gen] step {step}/{args.steps} loss={running / args.log_every:.6f}')
                running = 0.0
            if step % args.ckpt_every == 0 or step == args.steps:
                ckpt = {'state_dict': model.state_dict(), 'config': model.config, 'stats_npz': str(stats_path), 'feature_names': FEATURE_NAMES, 'args': vars(args), 'step': step}
                out_path = out_root / 'gen_finetuned.pt'
                torch.save(ckpt, str(out_path))
                print(f'[gen] saved: {out_path}')
    print('[gen] done.')

class UNet3D(nn.Module):

    def __init__(self, in_ch: int=1, base: int=24):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv3d(in_ch, base, 3, padding=1), nn.ReLU(inplace=True), nn.Conv3d(base, base, 3, padding=1), nn.ReLU(inplace=True))
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = nn.Sequential(nn.Conv3d(base, base * 2, 3, padding=1), nn.ReLU(inplace=True), nn.Conv3d(base * 2, base * 2, 3, padding=1), nn.ReLU(inplace=True))
        self.pool2 = nn.MaxPool3d(2)
        self.enc3 = nn.Sequential(nn.Conv3d(base * 2, base * 4, 3, padding=1), nn.ReLU(inplace=True), nn.Conv3d(base * 4, base * 4, 3, padding=1), nn.ReLU(inplace=True))
        self.pool3 = nn.MaxPool3d(2)
        self.bot = nn.Sequential(nn.Conv3d(base * 4, base * 8, 3, padding=1), nn.ReLU(inplace=True), nn.Conv3d(base * 8, base * 8, 3, padding=1), nn.ReLU(inplace=True))
        self.up3 = nn.ConvTranspose3d(base * 8, base * 4, 2, stride=2)
        self.dec3 = nn.Sequential(nn.Conv3d(base * 8, base * 4, 3, padding=1), nn.ReLU(inplace=True), nn.Conv3d(base * 4, base * 4, 3, padding=1), nn.ReLU(inplace=True))
        self.up2 = nn.ConvTranspose3d(base * 4, base * 2, 2, stride=2)
        self.dec2 = nn.Sequential(nn.Conv3d(base * 4, base * 2, 3, padding=1), nn.ReLU(inplace=True), nn.Conv3d(base * 2, base * 2, 3, padding=1), nn.ReLU(inplace=True))
        self.up1 = nn.ConvTranspose3d(base * 2, base, 2, stride=2)
        self.dec1 = nn.Sequential(nn.Conv3d(base * 2, base, 3, padding=1), nn.ReLU(inplace=True), nn.Conv3d(base, base, 3, padding=1), nn.ReLU(inplace=True))
        self.out = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bot(self.pool3(e3))
        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.out(d1)

def norm_to_model(hu: np.ndarray, hu_clip: Tuple[float, float]) -> np.ndarray:
    hu = clip_hu(hu, hu_clip[0], hu_clip[1])
    hu01 = (hu - hu_clip[0]) / (hu_clip[1] - hu_clip[0] + 1e-06)
    return (hu01 * 2.0 - 1.0).astype(np.float32)

def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    num = 2.0 * torch.sum(probs * targets) + 1e-06
    den = torch.sum(probs) + torch.sum(targets) + 1e-06
    return 1.0 - num / den

def overlap_slices_3d(center, size, shape):
    D, H, W = shape
    cd, ch, cw = map(int, center)
    s = int(size)
    h0 = s // 2
    d0, d1 = (cd - h0, cd - h0 + s)
    y0, y1 = (ch - h0, ch - h0 + s)
    x0, x1 = (cw - h0, cw - h0 + s)
    od0, od1 = (max(0, d0), min(D, d1))
    oy0, oy1 = (max(0, y0), min(H, y1))
    ox0, ox1 = (max(0, x0), min(W, x1))
    pd0 = od0 - d0
    py0 = oy0 - y0
    px0 = ox0 - x0
    pd1 = pd0 + (od1 - od0)
    py1 = py0 + (oy1 - oy0)
    px1 = px0 + (ox1 - ox0)
    sl_out = (slice(od0, od1), slice(oy0, oy1), slice(ox0, ox1))
    sl_patch = (slice(pd0, pd1), slice(py0, py1), slice(px0, px1))
    return (sl_out, sl_patch)

@torch.no_grad()
def sliding_window_predict_proba(model, vol: np.ndarray, *, patch_size: int=96, overlap: float=0.5, device: torch.device, batch_size: int=1) -> np.ndarray:
    assert vol.ndim == 3, f'Expected 3D vol, got shape {vol.shape}'
    ps = int(patch_size)
    ov = float(overlap)
    stride = max(1, int(round(ps * (1.0 - ov))))
    D0, H0, W0 = vol.shape
    pad_d = max(0, ps - D0)
    pad_h = max(0, ps - H0)
    pad_w = max(0, ps - W0)
    if pad_d or pad_h or pad_w:
        volp = np.pad(vol.astype(np.float32), ((0, pad_d), (0, pad_h), (0, pad_w)), mode='edge')
    else:
        volp = vol.astype(np.float32)
    D, H, W = volp.shape

    def starts(n: int) -> List[int]:
        if n <= ps:
            return [0]
        s = list(range(0, n - ps + 1, stride))
        last = n - ps
        if s[-1] != last:
            s.append(last)
        return s
    zs = starts(D)
    ys = starts(H)
    xs = starts(W)
    acc = np.zeros((D, H, W), dtype=np.float32)
    wacc = np.zeros((D, H, W), dtype=np.float32)
    win1d = np.hanning(ps).astype(np.float32)
    if win1d.max() <= 0:
        win1d = np.ones(ps, dtype=np.float32)
    w = (win1d[:, None, None] * win1d[None, :, None] * win1d[None, None, :]).astype(np.float32)
    w = w / (w.max() + 1e-08)
    patches = []
    locs = []

    def flush():
        if not patches:
            return
        xb = np.stack(patches, axis=0)
        xt = torch.from_numpy(xb[:, None]).to(device=device, dtype=torch.float32)
        logits = model(xt)
        probs = torch.sigmoid(logits)[:, 0]
        pb = probs.detach().cpu().numpy().astype(np.float32)
        for i, (zz, yy, xx) in enumerate(locs):
            acc[zz:zz + ps, yy:yy + ps, xx:xx + ps] += pb[i] * w
            wacc[zz:zz + ps, yy:yy + ps, xx:xx + ps] += w
        patches.clear()
        locs.clear()
    for zz in zs:
        for yy in ys:
            for xx in xs:
                patch = volp[zz:zz + ps, yy:yy + ps, xx:xx + ps]
                if patch.shape != (ps, ps, ps):
                    continue
                patches.append(patch)
                locs.append((zz, yy, xx))
                if len(patches) >= batch_size:
                    flush()
    flush()
    proba = acc / (wacc + 1e-08)
    proba = proba[:D0, :H0, :W0]
    return proba

@torch.no_grad()
def predict_mask_whole(model: nn.Module, hu: np.ndarray, *, hu_clip: Tuple[float, float], patch_size: int, overlap: float, device: torch.device, sw_batch: int, thr: float=0.5) -> np.ndarray:
    vol = norm_to_model(hu, hu_clip)
    proba = sliding_window_predict_proba(model, vol, patch_size=patch_size, overlap=overlap, device=device, batch_size=sw_batch)
    return (proba > thr).astype(np.uint8)

class CaseIndex:

    def __init__(self, row: dict):
        self.id = row['id']
        self.scan_path = Path(row['scan_path'])
        self.seg_path = Path(row['seg_path'])
        self.center = (int(row['center_d']), int(row['center_h']), int(row['center_w']))
        self.crop_size = int(row['crop_size'])
        self.crop_npz = Path(row['crop_npz']) if row.get('crop_npz', '') else None

def read_cases(out_root: Path) -> List[CaseIndex]:
    cases_csv = out_root / 'cases.csv'
    if not cases_csv.exists():
        raise SystemExit('cases.csv not found. Run prepare first.')
    rows = []
    with open(cases_csv, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return [CaseIndex(r) for r in rows]

def read_splits(out_root: Path) -> Dict[str, str]:
    splits_csv = out_root / 'splits.csv'
    if not splits_csv.exists():
        raise SystemExit('splits.csv not found. Run prepare first.')
    m = {}
    with open(splits_csv, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            m[r['id']] = r['split']
    return m

class VolumeCache:

    def __init__(self, max_items: int=4):
        self.max_items = max_items
        self._keys: List[str] = []
        self._vals: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def get(self, key: str):
        if key in self._vals:
            self._keys.remove(key)
            self._keys.append(key)
            return self._vals[key]
        return None

    def put(self, key: str, val):
        if key in self._vals:
            self._keys.remove(key)
        self._vals[key] = val
        self._keys.append(key)
        while len(self._keys) > self.max_items:
            k = self._keys.pop(0)
            self._vals.pop(k, None)

def random_flip_3d(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if random.random() < 0.5:
        x = x[::-1, :, :]
        y = y[::-1, :, :]
    if random.random() < 0.5:
        x = x[:, ::-1, :]
        y = y[:, ::-1, :]
    if random.random() < 0.5:
        x = x[:, :, ::-1]
        y = y[:, :, ::-1]
    return (x, y)

def pad_to_shape_edge(patch: np.ndarray, target_shape: Tuple[int, int, int]) -> np.ndarray:
    dz = target_shape[0] - patch.shape[0]
    dy = target_shape[1] - patch.shape[1]
    dx = target_shape[2] - patch.shape[2]
    if dz <= 0 and dy <= 0 and (dx <= 0):
        return patch
    pad = ((0, max(0, dz)), (0, max(0, dy)), (0, max(0, dx)))
    return np.pad(patch, pad, mode='edge').astype(patch.dtype)

def intensity_jitter(x: np.ndarray, sigma_shift: float=15.0, sigma_scale: float=0.08, noise_std: float=8.0) -> np.ndarray:
    scale = float(np.random.normal(1.0, sigma_scale))
    shift = float(np.random.normal(0.0, sigma_shift))
    out = x * scale + shift
    if noise_std > 0:
        out = out + np.random.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    return out.astype(np.float32)

class PatchDataset(torch.utils.data.Dataset):

    def __init__(self, cases: List[CaseIndex], *, hu_clip: Tuple[float, float], patch_size: int, p_tumour: float, augment: bool, cache_items: int=4):
        self.cases = cases
        self.hu_clip = hu_clip
        self.patch_size = int(patch_size)
        self.p_tumour = float(p_tumour)
        self.augment = bool(augment)
        self.cache = VolumeCache(max_items=cache_items)

    def __len__(self):
        return len(self.cases) * 64

    def _load_case(self, c: CaseIndex) -> Tuple[np.ndarray, np.ndarray]:
        key = c.id
        got = self.cache.get(key)
        if got is not None:
            return got
        hu, _aff, _hdr = load_nifti(c.scan_path)
        gt, _aff2, _hdr2 = load_nifti(c.seg_path)
        gt = (gt > 0.5).astype(np.uint8)
        hu = clip_hu(hu, self.hu_clip[0], self.hu_clip[1])
        self.cache.put(key, (hu, gt))
        return (hu, gt)

    def __getitem__(self, idx: int):
        c = self.cases[idx % len(self.cases)]
        hu, gt = self._load_case(c)
        D, H, W = hu.shape
        ps = self.patch_size
        if random.random() < self.p_tumour:
            cd, ch, cw = c.center
            jitter = int(ps * 0.15)
            cd = int(np.clip(cd + np.random.randint(-jitter, jitter + 1), 0, D - 1))
            ch = int(np.clip(ch + np.random.randint(-jitter, jitter + 1), 0, H - 1))
            cw = int(np.clip(cw + np.random.randint(-jitter, jitter + 1), 0, W - 1))
            center = (cd, ch, cw)
        else:
            center = (np.random.randint(0, D), np.random.randint(0, H), np.random.randint(0, W))
        x_patch, sl, _pads = extract_crop(hu, center, ps)
        y_patch, _, _ = extract_crop(gt.astype(np.float32), center, ps)
        y_patch = (y_patch > 0.5).astype(np.uint8)
        if self.augment:
            x_patch = intensity_jitter(x_patch)
            x_patch, y_patch = random_flip_3d(x_patch, y_patch)
        x = norm_to_model(x_patch, self.hu_clip)
        y = (y_patch > 0).astype(np.float32)
        return (torch.from_numpy(x[None]), torch.from_numpy(y[None]))

def evaluate_on_cases(model: nn.Module, cases: List[CaseIndex], *, hu_clip: Tuple[float, float], patch_size: int, overlap: float, device: torch.device, sw_batch: int, max_cases: int=0) -> Tuple[float, float, List[dict]]:
    out_rows = []
    dices = []
    bdices = []
    n = len(cases) if max_cases <= 0 else min(len(cases), max_cases)
    for i in range(n):
        c = cases[i]
        hu, _aff, _hdr = load_nifti(c.scan_path)
        gt, _aff2, _hdr2 = load_nifti(c.seg_path)
        gt = (gt > 0.5).astype(np.uint8)
        hu = clip_hu(hu, hu_clip[0], hu_clip[1])
        pred = predict_mask_whole(model, hu, hu_clip=hu_clip, patch_size=patch_size, overlap=overlap, device=device, sw_batch=sw_batch)
        d = dice_coef(pred, gt)
        bd = boundary_dice(pred, gt)
        out_rows.append({'id': c.id, 'dice': float(d), 'bdice': float(bd)})
        dices.append(d)
        bdices.append(bd)
    return (float(np.mean(dices) if dices else 0.0), float(np.mean(bdices) if bdices else 0.0), out_rows)

def save_overlay_png(out_png: Path, hu: np.ndarray, gt: np.ndarray, pred: np.ndarray, title: str=''):
    ensure_dir(out_png.parent)
    if gt.sum() > 0:
        areas = gt.reshape(gt.shape[0], -1).sum(axis=1)
        z = int(np.argmax(areas))
    else:
        z = hu.shape[0] // 2
    img = hu[z]
    g = gt[z]
    p = pred[z]
    plt.figure(figsize=(7, 4))
    plt.imshow(img, cmap='gray')
    try:
        plt.contour((g > 0).astype(np.uint8), levels=[0.5], linewidths=2.0)
        plt.contour((p > 0).astype(np.uint8), levels=[0.5], linewidths=1.5, linestyles='--')
    except Exception:
        pass
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(str(out_png), dpi=160)
    plt.close()

def cmd_train_unet(args):
    seed_all(args.seed)
    device = torch.device(args.device)
    out_root = Path(args.out_root)
    cases = read_cases(out_root)
    splits = read_splits(out_root)
    train_cases = [c for c in cases if splits.get(c.id) == 'train']
    val_cases = [c for c in cases if splits.get(c.id) == 'val']
    if not train_cases or not val_cases:
        raise SystemExit('Need non-empty train and val splits. Re-run prepare with enough cases.')
    model = UNet3D(in_ch=1, base=args.base).to(device)
    if args.init_ckpt and Path(args.init_ckpt).exists():
        ck = torch.load(str(args.init_ckpt), map_location='cpu')
        if isinstance(ck, dict) and 'state_dict' in ck:
            model.load_state_dict(ck['state_dict'], strict=False)
        else:
            model.load_state_dict(ck, strict=False)
        print(f'[train_unet] init from: {args.init_ckpt}')
    ds = PatchDataset(train_cases, hu_clip=tuple(args.hu_clip), patch_size=args.patch_size, p_tumour=args.p_tumour, augment=args.augment, cache_items=args.cache_items)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    bce = nn.BCEWithLogitsLoss()
    out_dir = out_root / 'seg'
    ensure_dir(out_dir)
    best_val = -1.0
    running = 0.0
    for step, (xb, yb) in enumerate(dl, start=1):
        xb = xb.to(device=device, dtype=torch.float32)
        yb = yb.to(device=device, dtype=torch.float32)
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = bce(logits, yb) + args.dice_w * soft_dice_loss(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += float(loss.item())
        if step % args.log_every == 0:
            print(f'[train_unet] step {step}/{args.steps} loss={running / args.log_every:.6f}')
            running = 0.0
        if step % args.eval_every == 0 or step == args.steps:
            vd, vbd, rows = evaluate_on_cases(model, val_cases, hu_clip=tuple(args.hu_clip), patch_size=args.sw_patch, overlap=args.sw_overlap, device=device, sw_batch=args.sw_batch, max_cases=0)
            print(f'[train_unet] VAL dice={vd:.3f} bdice={vbd:.3f}')
            ckpt = {'state_dict': model.state_dict(), 'args': vars(args), 'val_dice': vd}
            last_path = out_dir / 'unet_last.pt'
            torch.save(ckpt, str(last_path))
            if vd > best_val:
                best_val = vd
                best_path = out_dir / 'unet_best.pt'
                torch.save(ckpt, str(best_path))
                print(f'[train_unet] saved BEST: {best_path}')
            vis_dir = out_dir / 'val_vis'
            ensure_dir(vis_dir)
            for r in rows[:min(3, len(rows))]:
                c = next((cc for cc in val_cases if cc.id == r['id']))
                hu, _a, _h = load_nifti(c.scan_path)
                gt, _a2, _h2 = load_nifti(c.seg_path)
                gt = (gt > 0.5).astype(np.uint8)
                hu = clip_hu(hu, args.hu_clip[0], args.hu_clip[1])
                pred = predict_mask_whole(model, hu, hu_clip=tuple(args.hu_clip), patch_size=args.sw_patch, overlap=args.sw_overlap, device=device, sw_batch=args.sw_batch)
                save_overlay_png(vis_dir / f'{c.id}_val.png', hu, gt, pred, title=f"{c.id}  dice={r['dice']:.3f}")
        if step >= args.steps:
            break
    print(f'[train_unet] done. best_val_dice={best_val:.3f}  (ckpts in {out_dir})')

def choose_slice_from_mask(mask: np.ndarray) -> int:
    if mask.sum() == 0:
        return mask.shape[0] // 2
    areas = mask.reshape(mask.shape[0], -1).sum(axis=1)
    return int(np.argmax(areas))

def save_stress_grid(out_png: Path, *, hu0: np.ndarray, gt0: np.ndarray, pred0: np.ndarray, cf_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]], title: str):
    ensure_dir(out_png.parent)
    ncf = len(cf_list)
    cols = 3
    rows = int(math.ceil((1 + ncf) / cols))
    plt.figure(figsize=(cols * 5.2, rows * 4.0))
    plt.suptitle(title, fontsize=12)
    z0 = choose_slice_from_mask(gt0 | pred0)
    ax = plt.subplot(rows, cols, 1)
    ax.imshow(hu0[z0], cmap='gray')
    try:
        ax.contour((gt0[z0] > 0).astype(np.uint8), levels=[0.5], linewidths=2.0)
        ax.contour((pred0[z0] > 0).astype(np.uint8), levels=[0.5], linewidths=1.5, linestyles='--')
    except Exception:
        pass
    ax.set_title('Original: GT(solid) / Pred(dash)')
    ax.axis('off')
    for i, (cf_hu, pseudo, pred, dloc) in enumerate(cf_list[:8], start=2):
        z = choose_slice_from_mask(pseudo | pred)
        ax = plt.subplot(rows, cols, i)
        ax.imshow(cf_hu[z], cmap='gray')
        try:
            ax.contour((pseudo[z] > 0).astype(np.uint8), levels=[0.5], linewidths=2.0)
            ax.contour((pred[z] > 0).astype(np.uint8), levels=[0.5], linewidths=1.5, linestyles='--')
        except Exception:
            pass
        ax.set_title(f'CF#{i - 1}: Pseudo(solid)/Pred(dash)\nDice_local={dloc:.3f}')
        ax.axis('off')
    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    plt.savefig(str(out_png), dpi=160)
    plt.close()

def cmd_stress_cf(args):
    seed_all(args.seed)
    device = torch.device(args.device)
    out_root = Path(args.out_root)
    cases = read_cases(out_root)
    splits = read_splits(out_root)
    stress_cases = [c for c in cases if splits.get(c.id) == 'stress']
    if not stress_cases:
        raise SystemExit('No stress split found. Run prepare with --n_stress 23 (or enough cases).')
    seg_ckpt = Path(args.seg_ckpt) if args.seg_ckpt else out_root / 'seg' / 'unet_best.pt'
    if not seg_ckpt.exists():
        raise SystemExit(f'Seg checkpoint not found: {seg_ckpt}. Run train_unet first (or pass --seg_ckpt).')
    ck = torch.load(str(seg_ckpt), map_location='cpu')
    model = UNet3D(in_ch=1, base=int(ck.get('args', {}).get('base', args.base))).to(device)
    model.load_state_dict(ck['state_dict'], strict=False)
    model.eval()
    gen, gen_stats = load_generator(out_root, device)
    cf_npz_dir = Path(args.cf_npz_dir) if args.cf_npz_dir else out_root / 'cf_whole_npz'
    ensure_dir(cf_npz_dir)
    vis_dir = out_root / 'stress_vis'
    ensure_dir(vis_dir)
    base_rows = []
    for c in stress_cases:
        hu, _a, _h = load_nifti(c.scan_path)
        gt, _a2, _h2 = load_nifti(c.seg_path)
        hu = clip_hu(hu, args.hu_clip[0], args.hu_clip[1])
        gt = (gt > 0.5).astype(np.uint8)
        pred = predict_mask_whole(model, hu, hu_clip=tuple(args.hu_clip), patch_size=args.sw_patch, overlap=args.sw_overlap, device=device, sw_batch=args.sw_batch)
        d = dice_coef(pred, gt)
        base_rows.append({'id': c.id, 'dice': float(d)})
    base_rows = sorted(base_rows, key=lambda r: r['dice'])
    base_csv = out_root / 'stress_baseline_dice.csv'
    write_csv(base_csv, base_rows, ['id', 'dice'])
    print(f'[stress_cf] baseline stress dice: {base_csv}')
    low_ids = [r['id'] for r in base_rows[:min(args.n_low, len(base_rows))]]
    high_ids = [r['id'] for r in base_rows[-min(args.n_high, len(base_rows)):]]
    chosen_ids = list(dict.fromkeys(low_ids + high_ids))
    chosen_cases = [c for c in stress_cases if c.id in set(chosen_ids)]
    chosen_cases = sorted(chosen_cases, key=lambda c: chosen_ids.index(c.id))
    print(f'[stress_cf] chosen stress cases: low={len(low_ids)} high={len(high_ids)} total={len(chosen_cases)}')
    if not chosen_cases:
        raise SystemExit('No chosen cases. Increase --n_low/--n_high or check stress split.')
    cf_meta_rows = []
    for c in chosen_cases:
        hu0, aff0, hdr0 = load_nifti(c.scan_path)
        gt0, _a2, _h2 = load_nifti(c.seg_path)
        hu0 = clip_hu(hu0, args.hu_clip[0], args.hu_clip[1])
        gt0 = (gt0 > 0.5).astype(np.uint8)
        pred0 = predict_mask_whole(model, hu0, hu_clip=tuple(args.hu_clip), patch_size=args.sw_patch, overlap=args.sw_overlap, device=device, sw_batch=args.sw_batch)
        base_dice = dice_coef(pred0, gt0)
        crop_hu, sl, _pads = extract_crop(hu0, c.center, c.crop_size)
        crop_gt, _, _ = extract_crop(gt0.astype(np.float32), c.center, c.crop_size)
        crop_gt = (crop_gt > 0.5).astype(np.uint8)
        crop_hu = clip_hu(crop_hu, args.hu_clip[0], args.hu_clip[1])
        pa = compute_features(crop_gt, crop_hu)
        pa_vec = np.array([float(pa[k]) for k in FEATURE_NAMES], dtype=np.float32)
        x = np.stack([crop_gt.astype(np.float32), crop_hu.astype(np.float32)], axis=0)[None]
        x_t = torch.from_numpy(x).to(device=device, dtype=torch.float32)
        pa_t = torch.from_numpy(pa_vec[None]).to(device=device, dtype=torch.float32)
        x_n, pa_n = normalize_x_pa(x_t, pa_t, gen_stats)
        z0 = sample_euler(gen, y0=x_n, pa=pa_n, T=args.gen_T, forward=False)
        base_pa = pa_vec.copy()
        sweep = []
        if args.cf_mode == 'sweep':
            f1 = 'heterogeneity_std'
            f2 = 'fractal_dim'
            i1 = FEATURE_INDEX[f1]
            i2 = FEATURE_INDEX[f2]
            s1 = np.linspace(base_pa[i1] * (1 - args.local_span), base_pa[i1] * (1 + args.local_span), 4).astype(np.float32)
            s2 = np.linspace(base_pa[i2] * (1 - args.local_span), base_pa[i2] * (1 + args.local_span), 4).astype(np.float32)
            for v in s1:
                p = base_pa.copy()
                p[i1] = float(v)
                sweep.append((f1, float(v), p))
            for v in s2:
                p = base_pa.copy()
                p[i2] = float(v)
                sweep.append((f2, float(v), p))
        else:
            for k in range(args.cf_per_case):
                p = base_pa.copy()
                noise = np.random.normal(0.0, args.rand_pa_sigma, size=p.shape).astype(np.float32)
                p = (p * (1.0 + noise)).astype(np.float32)
                sweep.append(('random', float(k), p))
        sweep = sweep[:args.cf_per_case]
        cf_panels = []
        for j, (feat, sval, pa_tgt) in enumerate(sweep):
            pa_tgt_t = torch.from_numpy(pa_tgt[None]).to(device=device, dtype=torch.float32)
            _, pa_tgt_n = normalize_x_pa(x_t, pa_tgt_t, gen_stats)
            x_cf_n = sample_euler(gen, y0=z0, pa=pa_tgt_n, T=args.gen_T, forward=True)
            x_cf = denormalize_x(x_cf_n, gen_stats)
            cf_mask_crop, cf_hu_crop = postprocess_gen_x(x_cf)
            cf_whole, pseudo_whole = blend_cf_crop_into_whole(whole_hu=hu0, whole_gt=gt0, center=c.center, crop_size=c.crop_size, cf_hu_crop=cf_hu_crop.astype(np.float32), cf_mask_crop=cf_mask_crop.astype(np.uint8), feather=args.blend_feather, alpha_sigma=args.blend_sigma, inpaint_iters=args.inpaint_iters, ring=args.match_ring)
            pred_cf = predict_mask_whole(model, cf_whole, hu_clip=tuple(args.hu_clip), patch_size=args.sw_patch, overlap=args.sw_overlap, device=device, sw_batch=args.sw_batch)
            pseudo_crop = pseudo_whole[sl]
            pred_crop = pred_cf[sl]
            d_local = dice_coef(pred_crop, pseudo_crop)
            d_global = dice_coef(pred_cf, pseudo_whole)
            cf_id = f"{c.id}_cf{j:02d}_{feat}_{str(sval).replace('.', 'p')}"
            out_npz = cf_npz_dir / f'{cf_id}.npz'
            np.savez_compressed(str(out_npz), hu=cf_whole.astype(np.float32), mask_pseudo=pseudo_whole.astype(np.uint8), src_id=c.id, feature=str(feat), sweep_value=float(sval), dice_local=float(d_local), dice_global=float(d_global))
            cf_meta_rows.append({'cf_id': cf_id, 'src_id': c.id, 'feature': str(feat), 'sweep_value': float(sval), 'dice_local_pred_vs_pseudo': float(d_local), 'dice_global_pred_vs_pseudo': float(d_global), 'npz_path': str(out_npz)})
            cf_panels.append((cf_whole, pseudo_whole, pred_cf, float(d_local)))
        out_png = vis_dir / f'{c.id}_stress_grid.png'
        save_stress_grid(out_png, hu0=hu0, gt0=gt0, pred0=pred0, cf_list=cf_panels, title=f'{c.id}  baseline_dice_vs_GT={base_dice:.3f}   (showing {len(cf_panels)} CFs)')
        print(f'[stress_cf] saved: {out_png}')
    cf_meta_csv = out_root / 'cf_whole_manifest.csv'
    write_csv(cf_meta_csv, cf_meta_rows, ['cf_id', 'src_id', 'feature', 'sweep_value', 'dice_local_pred_vs_pseudo', 'dice_global_pred_vs_pseudo', 'npz_path'])
    print(f'[stress_cf] CF whole manifest: {cf_meta_csv}')
    print(f'[stress_cf] CF whole npzs in:   {cf_npz_dir}')
    print(f'[stress_cf] visuals in:         {vis_dir}')
    save_crc_outputs(out_root, cf_meta_rows)

def _safe_float(v, default=float('nan')):
    try:
        return float(v)
    except Exception:
        return default

def _cf_index(cf_id: str) -> int:
    m = re.search(r'_cf(\d+)_', str(cf_id))
    return int(m.group(1)) if m else 0

def save_crc_outputs(out_root: Path, rows: List[dict]):
    out_dir = Path(out_root) / 'crc_curves'
    ensure_dir(out_dir)
    clean = []
    for r in rows:
        lg = _safe_float(r.get('dice_global_pred_vs_pseudo'))
        ll = _safe_float(r.get('dice_local_pred_vs_pseudo'))
        if not np.isfinite(lg) and not np.isfinite(ll):
            continue
        rr = dict(r)
        rr['cf_index'] = _cf_index(str(r.get('cf_id', '')))
        rr['dice_global_pred_vs_pseudo'] = lg
        rr['dice_local_pred_vs_pseudo'] = ll
        clean.append(rr)
    if not clean:
        return
    thresholds = np.linspace(0.0, 1.0, 101)
    g = np.array([r['dice_global_pred_vs_pseudo'] for r in clean if np.isfinite(r['dice_global_pred_vs_pseudo'])], dtype=np.float32)
    l = np.array([r['dice_local_pred_vs_pseudo'] for r in clean if np.isfinite(r['dice_local_pred_vs_pseudo'])], dtype=np.float32)
    curve_rows = []
    for t in thresholds:
        curve_rows.append({
            'dice_threshold': float(t),
            'global_failure_rate': float(np.mean(g < t)) if g.size else float('nan'),
            'local_failure_rate': float(np.mean(l < t)) if l.size else float('nan'),
            'n_global': int(g.size),
            'n_local': int(l.size),
        })
    write_csv(out_dir / 'crc_failure_curve.csv', curve_rows, ['dice_threshold', 'global_failure_rate', 'local_failure_rate', 'n_global', 'n_local'])
    by_feature = []
    feats = sorted(set(str(r.get('feature', 'unknown')) for r in clean))
    for f in feats:
        rs = [r for r in clean if str(r.get('feature', 'unknown')) == f]
        gv = np.array([r['dice_global_pred_vs_pseudo'] for r in rs if np.isfinite(r['dice_global_pred_vs_pseudo'])], dtype=np.float32)
        lv = np.array([r['dice_local_pred_vs_pseudo'] for r in rs if np.isfinite(r['dice_local_pred_vs_pseudo'])], dtype=np.float32)
        by_feature.append({
            'feature': f,
            'n': len(rs),
            'mean_global_dice': float(np.mean(gv)) if gv.size else float('nan'),
            'min_global_dice': float(np.min(gv)) if gv.size else float('nan'),
            'mean_local_dice': float(np.mean(lv)) if lv.size else float('nan'),
            'min_local_dice': float(np.min(lv)) if lv.size else float('nan'),
        })
    write_csv(out_dir / 'crc_summary_by_feature.csv', by_feature, ['feature', 'n', 'mean_global_dice', 'min_global_dice', 'mean_local_dice', 'min_local_dice'])
    by_rank = []
    ranks = sorted(set(int(r['cf_index']) for r in clean))
    for k in ranks:
        rs = [r for r in clean if int(r['cf_index']) == k]
        gv = np.array([r['dice_global_pred_vs_pseudo'] for r in rs if np.isfinite(r['dice_global_pred_vs_pseudo'])], dtype=np.float32)
        lv = np.array([r['dice_local_pred_vs_pseudo'] for r in rs if np.isfinite(r['dice_local_pred_vs_pseudo'])], dtype=np.float32)
        by_rank.append({
            'cf_index': int(k),
            'n': len(rs),
            'mean_global_dice': float(np.mean(gv)) if gv.size else float('nan'),
            'mean_local_dice': float(np.mean(lv)) if lv.size else float('nan'),
        })
    write_csv(out_dir / 'crc_mean_dice_by_cf_index.csv', by_rank, ['cf_index', 'n', 'mean_global_dice', 'mean_local_dice'])
    x = [r['dice_threshold'] for r in curve_rows]
    yg = [r['global_failure_rate'] for r in curve_rows]
    yl = [r['local_failure_rate'] for r in curve_rows]
    plt.figure(figsize=(6.5, 4.5))
    plt.plot(x, yg, label='whole scan')
    plt.plot(x, yl, label='tumour crop')
    plt.xlabel('Dice threshold')
    plt.ylabel('Fraction below threshold')
    plt.title('Counterfactual robustness curve')
    plt.ylim(0.0, 1.0)
    plt.xlim(0.0, 1.0)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(out_dir / 'crc_failure_curve.png'), dpi=180)
    plt.close()
    xs = [r['cf_index'] for r in by_rank]
    yg = [r['mean_global_dice'] for r in by_rank]
    yl = [r['mean_local_dice'] for r in by_rank]
    plt.figure(figsize=(6.5, 4.5))
    plt.plot(xs, yg, marker='o', label='whole scan')
    plt.plot(xs, yl, marker='o', label='tumour crop')
    plt.xlabel('Counterfactual index')
    plt.ylabel('Mean Dice')
    plt.title('Mean Dice across generated counterfactuals')
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(out_dir / 'crc_mean_dice_by_cf_index.png'), dpi=180)
    plt.close()
    labels = [r['feature'] for r in by_feature]
    vals = [r['mean_global_dice'] for r in by_feature]
    plt.figure(figsize=(max(6.5, len(labels) * 1.2), 4.5))
    plt.bar(np.arange(len(labels)), vals)
    plt.xticks(np.arange(len(labels)), labels, rotation=25, ha='right')
    plt.ylabel('Mean whole-scan Dice')
    plt.title('Counterfactual robustness by intervention')
    plt.ylim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(str(out_dir / 'crc_summary_by_feature.png'), dpi=180)
    plt.close()
    print(f'[crc] saved curves in: {out_dir}')

def cmd_plot_crc(args):
    out_root = Path(args.out_root)
    manifest = Path(args.manifest) if args.manifest else out_root / 'cf_whole_manifest.csv'
    if not manifest.exists():
        raise SystemExit(f'Manifest not found: {manifest}. Run stress_cf first.')
    rows = []
    with open(manifest, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    save_crc_outputs(out_root, rows)

class MixedPatchDataset(torch.utils.data.Dataset):

    def __init__(self, train_cases: List[CaseIndex], cf_npzs: List[Path], *, hu_clip: Tuple[float, float], patch_size: int, p_tumour: float, augment: bool, cf_prob: float, cache_items: int=4):
        self.train_cases = train_cases
        self.cf_npzs = [Path(p) for p in cf_npzs]
        self.hu_clip = hu_clip
        self.patch_size = int(patch_size)
        self.p_tumour = float(p_tumour)
        self.augment = bool(augment)
        self.cf_prob = float(cf_prob)
        self.cache = VolumeCache(max_items=cache_items)

    def __len__(self):
        return (len(self.train_cases) + max(1, len(self.cf_npzs))) * 64

    def _load_orig(self, c: CaseIndex) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]:
        key = 'orig:' + c.id
        got = self.cache.get(key)
        if got is not None:
            hu, gt = got
            return (hu, gt, c.center)
        hu, _a, _h = load_nifti(c.scan_path)
        gt, _a2, _h2 = load_nifti(c.seg_path)
        gt = (gt > 0.5).astype(np.uint8)
        hu = clip_hu(hu, self.hu_clip[0], self.hu_clip[1])
        self.cache.put(key, (hu, gt))
        return (hu, gt, c.center)

    def _load_cf(self, p: Path) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]:
        key = 'cf:' + p.name
        got = self.cache.get(key)
        if got is not None:
            hu, m = got
            bb = bbox_from_mask(m)
            if bb is None:
                center = (m.shape[0] // 2, m.shape[1] // 2, m.shape[2] // 2)
            else:
                lo, hi = bb
                center = tuple(((lo + hi) // 2).tolist())
            return (hu, m, center)
        z = np.load(str(p))
        hu = z['hu'].astype(np.float32)
        m = z['mask_pseudo'].astype(np.uint8)
        hu = clip_hu(hu, self.hu_clip[0], self.hu_clip[1])
        self.cache.put(key, (hu, m))
        bb = bbox_from_mask(m)
        if bb is None:
            center = (m.shape[0] // 2, m.shape[1] // 2, m.shape[2] // 2)
        else:
            lo, hi = bb
            center = tuple(((lo + hi) // 2).tolist())
        return (hu, m, center)

    def __getitem__(self, idx: int):
        use_cf = len(self.cf_npzs) > 0 and random.random() < self.cf_prob
        if use_cf:
            p = self.cf_npzs[random.randint(0, len(self.cf_npzs) - 1)]
            hu, mask, center_hint = self._load_cf(p)
        else:
            c = self.train_cases[random.randint(0, len(self.train_cases) - 1)]
            hu, mask, center_hint = self._load_orig(c)
        D, H, W = hu.shape
        ps = self.patch_size
        if random.random() < self.p_tumour:
            cd, ch, cw = center_hint
            jitter = int(ps * 0.15)
            cd = int(np.clip(cd + np.random.randint(-jitter, jitter + 1), 0, D - 1))
            ch = int(np.clip(ch + np.random.randint(-jitter, jitter + 1), 0, H - 1))
            cw = int(np.clip(cw + np.random.randint(-jitter, jitter + 1), 0, W - 1))
            center = (cd, ch, cw)
        else:
            center = (np.random.randint(0, D), np.random.randint(0, H), np.random.randint(0, W))
        x_patch, sl, _pads = extract_crop(hu, center, ps)
        y_patch, _, _ = extract_crop(mask.astype(np.float32), center, ps)
        y_patch = (y_patch > 0.5).astype(np.uint8)
        if self.augment:
            x_patch = intensity_jitter(x_patch)
            x_patch, y_patch = random_flip_3d(x_patch, y_patch)
        x = norm_to_model(x_patch, self.hu_clip)
        y = (y_patch > 0).astype(np.float32)
        return (torch.from_numpy(x[None]), torch.from_numpy(y[None]))

def cmd_retrain_with_cf(args):
    seed_all(args.seed)
    device = torch.device(args.device)
    out_root = Path(args.out_root)
    cases = read_cases(out_root)
    splits = read_splits(out_root)
    train_cases = [c for c in cases if splits.get(c.id) == 'train']
    val_cases = [c for c in cases if splits.get(c.id) == 'val']
    if not train_cases or not val_cases:
        raise SystemExit('Need non-empty train and val splits. Re-run prepare with enough cases.')
    seg_ckpt = Path(args.seg_ckpt) if args.seg_ckpt else out_root / 'seg' / 'unet_best.pt'
    if not seg_ckpt.exists():
        raise SystemExit(f'Seg checkpoint not found: {seg_ckpt}. Run train_unet first (or pass --seg_ckpt).')
    ck = torch.load(str(seg_ckpt), map_location='cpu')
    base_model = UNet3D(in_ch=1, base=int(ck.get('args', {}).get('base', args.base))).to(device)
    base_model.load_state_dict(ck['state_dict'], strict=False)
    before_d, before_bd, before_rows = evaluate_on_cases(base_model, val_cases, hu_clip=tuple(args.hu_clip), patch_size=args.sw_patch, overlap=args.sw_overlap, device=device, sw_batch=args.sw_batch)
    print(f'[retrain_cf] BEFORE val dice={before_d:.3f} bdice={before_bd:.3f}')
    cf_npz_dir = Path(args.cf_npz_dir)
    if not cf_npz_dir.exists():
        raise SystemExit(f'cf_npz_dir does not exist: {cf_npz_dir}. Run stress_cf first.')
    cf_npzs = sorted(cf_npz_dir.glob('*.npz'))
    if args.max_cf > 0 and len(cf_npzs) > args.max_cf:
        rng = np.random.RandomState(args.seed + 999)
        sel = rng.choice(len(cf_npzs), size=args.max_cf, replace=False)
        cf_npzs = [cf_npzs[i] for i in sel]
    print(f'[retrain_cf] using CF npzs: {len(cf_npzs)}')
    ds = MixedPatchDataset(train_cases, cf_npzs, hu_clip=tuple(args.hu_clip), patch_size=args.patch_size, p_tumour=args.p_tumour, augment=args.augment, cf_prob=args.cf_prob, cache_items=args.cache_items)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    model = base_model
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    bce = nn.BCEWithLogitsLoss()
    out_dir = out_root / 'retrain_cf'
    ensure_dir(out_dir)
    best_val = -1.0
    running = 0.0
    val_curve = []
    for step, (xb, yb) in enumerate(dl, start=1):
        xb = xb.to(device=device, dtype=torch.float32)
        yb = yb.to(device=device, dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = bce(logits, yb) + args.dice_w * soft_dice_loss(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += float(loss.item())
        if step % args.log_every == 0:
            print(f'[retrain_cf] step {step}/{args.steps} loss={running / args.log_every:.6f}')
            running = 0.0
        if step % args.eval_every == 0 or step == args.steps:
            vd, vbd, _rows = evaluate_on_cases(model, val_cases, hu_clip=tuple(args.hu_clip), patch_size=args.sw_patch, overlap=args.sw_overlap, device=device, sw_batch=args.sw_batch)
            val_curve.append((step, vd))
            print(f'[retrain_cf] VAL dice={vd:.3f} bdice={vbd:.3f}')
            ckpt2 = {'state_dict': model.state_dict(), 'args': vars(args), 'val_dice': vd, 'before_val_dice': before_d}
            last_path = out_dir / 'unet_cf_last.pt'
            torch.save(ckpt2, str(last_path))
            if vd > best_val:
                best_val = vd
                best_path = out_dir / 'unet_cf_best.pt'
                torch.save(ckpt2, str(best_path))
                print(f'[retrain_cf] saved BEST: {best_path}')
        if step >= args.steps:
            break
    after_d, after_bd, after_rows = evaluate_on_cases(model, val_cases, hu_clip=tuple(args.hu_clip), patch_size=args.sw_patch, overlap=args.sw_overlap, device=device, sw_batch=args.sw_batch)
    print(f'[retrain_cf] AFTER  val dice={after_d:.3f} bdice={after_bd:.3f}')
    summ_csv = out_dir / 'val_before_after.csv'
    write_csv(summ_csv, [{'phase': 'before', 'dice': before_d, 'bdice': before_bd}, {'phase': 'after', 'dice': after_d, 'bdice': after_bd}], ['phase', 'dice', 'bdice'])
    plt.figure(figsize=(6, 4))
    plt.bar([0, 1], [before_d, after_d])
    plt.xticks([0, 1], ['before', 'after'])
    plt.ylim(0.0, 1.0)
    plt.ylabel('Mean Dice (val)')
    plt.title('Validation Dice: before vs after CF retrain')
    plt.tight_layout()
    plt.savefig(str(out_dir / 'val_before_after.png'), dpi=160)
    plt.close()
    if val_curve:
        xs = [a for a, _ in val_curve]
        ys = [b for _, b in val_curve]
        plt.figure(figsize=(6, 4))
        plt.plot(xs, ys, marker='o')
        plt.ylim(0.0, 1.0)
        plt.xlabel('step')
        plt.ylabel('val dice')
        plt.title('Val Dice during CF retraining')
        plt.tight_layout()
        plt.savefig(str(out_dir / 'val_curve.png'), dpi=160)
        plt.close()
    print(f'[retrain_cf] summary: {summ_csv}')
    print(f'[retrain_cf] outputs in: {out_dir}')

def compute_crop_dice_per_case(model: nn.Module, cases: List[CaseIndex], *, hu_clip: Tuple[float, float], device: torch.device) -> List[Tuple[str, float]]:
    out = []
    for c in cases:
        if c.crop_npz is None or not c.crop_npz.exists():
            continue
        z = np.load(str(c.crop_npz))
        hu = z['hu'].astype(np.float32)
        gt = (z['mask'].astype(np.uint8) > 0).astype(np.uint8)
        x = norm_to_model(hu, hu_clip)
        xt = torch.from_numpy(x[None, None]).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            pred = (torch.sigmoid(model(xt))[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
        out.append((c.id, dice_coef(pred, gt)))
    return out

class HardCaseSampler:

    def __init__(self, case_ids: List[str], weights: List[float]):
        self.case_ids = case_ids
        self.weights = np.array(weights, dtype=np.float64)
        self.weights = np.maximum(self.weights, 1e-08)
        self.weights = self.weights / self.weights.sum()

    def sample(self) -> str:
        return str(np.random.choice(self.case_ids, p=self.weights))

class CopyPastePatchDataset(torch.utils.data.Dataset):

    def __init__(self, cases: List[CaseIndex], *, hu_clip: Tuple[float, float], patch_size: int, p_copy: float, augment: bool, cache_items: int=4):
        self.cases = cases
        self.hu_clip = hu_clip
        self.patch_size = int(patch_size)
        self.p_copy = float(p_copy)
        self.augment = bool(augment)
        self.cache = VolumeCache(max_items=cache_items)

    def __len__(self):
        return len(self.cases) * 64

    def _load(self, c: CaseIndex) -> Tuple[np.ndarray, np.ndarray]:
        key = c.id
        got = self.cache.get(key)
        if got is not None:
            return got
        hu, _a, _h = load_nifti(c.scan_path)
        gt, _a2, _h2 = load_nifti(c.seg_path)
        hu = clip_hu(hu, self.hu_clip[0], self.hu_clip[1])
        gt = (gt > 0.5).astype(np.uint8)
        self.cache.put(key, (hu, gt))
        return (hu, gt)

    def __getitem__(self, idx: int):
        target = self.cases[idx % len(self.cases)]
        hu_t, gt_t = self._load(target)
        D, H, W = hu_t.shape
        ps = self.patch_size
        center_t = target.center if random.random() < 0.8 else (np.random.randint(0, D), np.random.randint(0, H), np.random.randint(0, W))
        x_patch, sl, _pads = extract_crop(hu_t, center_t, ps)
        y_patch, _, _ = extract_crop(gt_t.astype(np.float32), center_t, ps)
        y_patch = (y_patch > 0.5).astype(np.uint8)
        if random.random() < self.p_copy:
            donor = self.cases[random.randint(0, len(self.cases) - 1)]
            hu_d, gt_d = self._load(donor)
            crop_d_hu, _, _ = extract_crop(hu_d, donor.center, ps)
            crop_d_gt, _, _ = extract_crop(gt_d.astype(np.float32), donor.center, ps)
            crop_d_gt = (crop_d_gt > 0.5).astype(np.uint8)
            bg = laplace_inpaint(x_patch, y_patch, iters=120)
            donor_adj = match_intensity_on_ring(crop_d_hu, bg, crop_d_gt, ring=2)
            alpha = soft_alpha_from_mask(crop_d_gt, feather=8, sigma=1.0)
            x_patch = (1.0 - alpha) * bg + alpha * donor_adj
            y_patch = crop_d_gt
        if self.augment:
            x_patch = intensity_jitter(x_patch)
            x_patch, y_patch = random_flip_3d(x_patch, y_patch)
        x = norm_to_model(x_patch, self.hu_clip)
        y = (y_patch > 0).astype(np.float32)
        return (torch.from_numpy(x[None]), torch.from_numpy(y[None]))

def train_with_dataset(model: nn.Module, dl, val_cases: List[CaseIndex], *, hu_clip: Tuple[float, float], device: torch.device, steps: int, lr: float, wd: float, dice_w: float, eval_every: int, sw_patch: int, sw_overlap: float, sw_batch: int) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    bce = nn.BCEWithLogitsLoss()
    best = -1.0
    it = iter(dl)
    for step in range(1, steps + 1):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(dl)
            xb, yb = next(it)
        xb = xb.to(device=device, dtype=torch.float32)
        yb = yb.to(device=device, dtype=torch.float32)
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = bce(logits, yb) + dice_w * soft_dice_loss(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % eval_every == 0 or step == steps:
            vd, _vbd, _ = evaluate_on_cases(model, val_cases, hu_clip=hu_clip, patch_size=sw_patch, overlap=sw_overlap, device=device, sw_batch=sw_batch)
            best = max(best, vd)
    return best

def cmd_compare_methods(args):
    seed_all(args.seed)
    device = torch.device(args.device)
    out_root = Path(args.out_root)
    cases = read_cases(out_root)
    splits = read_splits(out_root)
    train_cases = [c for c in cases if splits.get(c.id) == 'train']
    val_cases = [c for c in cases if splits.get(c.id) == 'val']
    if not train_cases or not val_cases:
        raise SystemExit('Need non-empty train and val splits.')
    results = []
    m0 = UNet3D(in_ch=1, base=args.base).to(device)
    ds0 = PatchDataset(train_cases, hu_clip=tuple(args.hu_clip), patch_size=args.patch_size, p_tumour=args.p_tumour, augment=False, cache_items=args.cache_items)
    dl0 = torch.utils.data.DataLoader(ds0, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    best0 = train_with_dataset(m0, dl0, val_cases, hu_clip=tuple(args.hu_clip), device=device, steps=args.steps, lr=args.lr, wd=args.wd, dice_w=args.dice_w, eval_every=args.eval_every, sw_patch=args.sw_patch, sw_overlap=args.sw_overlap, sw_batch=args.sw_batch)
    results.append({'method': 'baseline', 'best_val_dice': float(best0)})
    m1 = UNet3D(in_ch=1, base=args.base).to(device)
    ds1 = PatchDataset(train_cases, hu_clip=tuple(args.hu_clip), patch_size=args.patch_size, p_tumour=args.p_tumour, augment=True, cache_items=args.cache_items)
    dl1 = torch.utils.data.DataLoader(ds1, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    best1 = train_with_dataset(m1, dl1, val_cases, hu_clip=tuple(args.hu_clip), device=device, steps=args.steps, lr=args.lr, wd=args.wd, dice_w=args.dice_w, eval_every=args.eval_every, sw_patch=args.sw_patch, sw_overlap=args.sw_overlap, sw_batch=args.sw_batch)
    results.append({'method': 'random_aug', 'best_val_dice': float(best1)})
    m2 = UNet3D(in_ch=1, base=args.base).to(device)
    ds2 = PatchDataset(train_cases, hu_clip=tuple(args.hu_clip), patch_size=args.patch_size, p_tumour=args.p_tumour, augment=True, cache_items=args.cache_items)
    dl2 = torch.utils.data.DataLoader(ds2, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    _ = train_with_dataset(m2, dl2, val_cases, hu_clip=tuple(args.hu_clip), device=device, steps=max(1, args.steps // 4), lr=args.lr, wd=args.wd, dice_w=args.dice_w, eval_every=args.eval_every, sw_patch=args.sw_patch, sw_overlap=args.sw_overlap, sw_batch=args.sw_batch)
    hard_scores = compute_crop_dice_per_case(m2, train_cases, hu_clip=tuple(args.hu_clip), device=device)
    if hard_scores:
        ids = [i for i, _d in hard_scores]
        dcs = np.array([d for _i, d in hard_scores], dtype=np.float32)
        w = (1.0 - dcs) ** 2.0
        sampler = HardCaseSampler(ids, w.tolist())

        class HardPatchDataset(PatchDataset):

            def __init__(self, *a, sampler: HardCaseSampler, id_to_case: Dict[str, CaseIndex], **kw):
                super().__init__(*a, **kw)
                self.sampler = sampler
                self.id_to_case = id_to_case

            def __getitem__(self, idx: int):
                cid = self.sampler.sample()
                c = self.id_to_case[cid]
                hu, gt = self._load_case(c)
                D, H, W = hu.shape
                ps = self.patch_size
                center = c.center if random.random() < self.p_tumour else (np.random.randint(0, D), np.random.randint(0, H), np.random.randint(0, W))
                x_patch, _, _ = extract_crop(hu, center, ps)
                y_patch, _, _ = extract_crop(gt.astype(np.float32), center, ps)
                y_patch = (y_patch > 0.5).astype(np.uint8)
                if self.augment:
                    x_patch = intensity_jitter(x_patch)
                    x_patch, y_patch = random_flip_3d(x_patch, y_patch)
                x = norm_to_model(x_patch, self.hu_clip)
                y = (y_patch > 0).astype(np.float32)
                return (torch.from_numpy(x[None]), torch.from_numpy(y[None]))
        id_to_case = {c.id: c for c in train_cases}
        hard_ds = HardPatchDataset(train_cases, hu_clip=tuple(args.hu_clip), patch_size=args.patch_size, p_tumour=args.p_tumour, augment=True, cache_items=args.cache_items, sampler=sampler, id_to_case=id_to_case)
        hard_dl = torch.utils.data.DataLoader(hard_ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
        best2 = train_with_dataset(m2, hard_dl, val_cases, hu_clip=tuple(args.hu_clip), device=device, steps=args.steps, lr=args.lr, wd=args.wd, dice_w=args.dice_w, eval_every=args.eval_every, sw_patch=args.sw_patch, sw_overlap=args.sw_overlap, sw_batch=args.sw_batch)
    else:
        best2 = 0.0
    results.append({'method': 'hard_sampling', 'best_val_dice': float(best2)})
    m3 = UNet3D(in_ch=1, base=args.base).to(device)
    cp_ds = CopyPastePatchDataset(train_cases, hu_clip=tuple(args.hu_clip), patch_size=args.patch_size, p_copy=0.6, augment=True, cache_items=args.cache_items)
    cp_dl = torch.utils.data.DataLoader(cp_ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    best3 = train_with_dataset(m3, cp_dl, val_cases, hu_clip=tuple(args.hu_clip), device=device, steps=args.steps, lr=args.lr, wd=args.wd, dice_w=args.dice_w, eval_every=args.eval_every, sw_patch=args.sw_patch, sw_overlap=args.sw_overlap, sw_batch=args.sw_batch)
    results.append({'method': 'copy_paste', 'best_val_dice': float(best3)})
    cf_dir = Path(args.cf_npz_dir) if args.cf_npz_dir else None
    if cf_dir and cf_dir.exists():
        cf_npzs = sorted(cf_dir.glob('*.npz'))
        if args.max_cf > 0 and len(cf_npzs) > args.max_cf:
            rng = np.random.RandomState(args.seed + 999)
            sel = rng.choice(len(cf_npzs), size=args.max_cf, replace=False)
            cf_npzs = [cf_npzs[i] for i in sel]
        m4 = UNet3D(in_ch=1, base=args.base).to(device)
        mixed = MixedPatchDataset(train_cases, cf_npzs, hu_clip=tuple(args.hu_clip), patch_size=args.patch_size, p_tumour=args.p_tumour, augment=True, cf_prob=0.5, cache_items=args.cache_items)
        mixed_dl = torch.utils.data.DataLoader(mixed, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
        best4 = train_with_dataset(m4, mixed_dl, val_cases, hu_clip=tuple(args.hu_clip), device=device, steps=args.steps, lr=args.lr, wd=args.wd, dice_w=args.dice_w, eval_every=args.eval_every, sw_patch=args.sw_patch, sw_overlap=args.sw_overlap, sw_batch=args.sw_batch)
        results.append({'method': 'cf_pseudolabel', 'best_val_dice': float(best4)})
    else:
        results.append({'method': 'cf_pseudolabel', 'best_val_dice': float('nan')})
    out_dir = out_root / 'compare'
    ensure_dir(out_dir)
    out_csv = out_dir / 'methods_val_dice.csv'
    write_csv(out_csv, results, ['method', 'best_val_dice'])
    methods = [r['method'] for r in results]
    vals = [r['best_val_dice'] for r in results]
    plt.figure(figsize=(8, 4))
    plt.bar(np.arange(len(vals)), vals)
    plt.xticks(np.arange(len(vals)), methods, rotation=20, ha='right')
    plt.ylim(0.0, 1.0)
    plt.ylabel('Best val Dice')
    plt.title('Method comparison')
    plt.tight_layout()
    plt.savefig(str(out_dir / 'methods_val_dice.png'), dpi=160)
    plt.close()
    print(f'[compare] saved: {out_csv}')
    print(f"[compare] plot:  {out_dir / 'methods_val_dice.png'}")

def build_parser():
    p = argparse.ArgumentParser(description='Whole-scan 3D UNet + crop-based counterfactuals + whole-scan stress + CF retrain')
    sub = p.add_subparsers(dest='cmd', required=True)
    default_scan_roots = []
    default_seg_roots = []
    pr = sub.add_parser('prepare', help='Pair scans/segs, save crops+features, and create user-defined train/val/test splits')
    pr.add_argument('--scan_roots', type=str, nargs='+', default=default_scan_roots)
    pr.add_argument('--seg_roots', type=str, nargs='+', default=default_seg_roots)
    pr.add_argument('--out_root', type=str, default='out_cf')
    pr.add_argument('--crop_size', type=int, default=96)
    pr.add_argument('--hu_clip', type=float, nargs=2, default=[-1000.0, 400.0])
    pr.add_argument('--max_pairs', type=int, default=0)
    pr.add_argument('--max_crops', type=int, default=0)
    pr.add_argument('--n_train', type=int, default=100)
    pr.add_argument('--n_val', type=int, default=20)
    pr.add_argument('--n_stress', type=int, default=23)
    pr.add_argument('--seed', type=int, default=0)
    pr.add_argument('--log_every', type=int, default=10)
    pr.add_argument('--verbose_errors', action='store_true')
    fg = sub.add_parser('finetune_gen', help='Fine-tune counterfactual generator on crops (optional)')
    fg.add_argument('--out_root', type=str, default='out_cf')
    fg.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    fg.add_argument('--seed', type=int, default=0)
    fg.add_argument('--gen_init_ckpt', type=str, default='')
    fg.add_argument('--recompute_stats', action='store_true')
    fg.add_argument('--stats_samples', type=int, default=128)
    fg.add_argument('--steps', type=int, default=10000)
    fg.add_argument('--batch', type=int, default=2)
    fg.add_argument('--lr', type=float, default=0.0002)
    fg.add_argument('--wd', type=float, default=0.0001)
    fg.add_argument('--grad_clip', type=float, default=1.0)
    fg.add_argument('--amp', action='store_true')
    fg.add_argument('--log_every', type=int, default=50)
    fg.add_argument('--ckpt_every', type=int, default=1000)
    fg.add_argument('--base_ch', type=int, default=32)
    fg.add_argument('--t_emb_dim', type=int, default=256)
    fg.add_argument('--pa_emb_dim', type=int, default=256)
    fg.add_argument('--ch_mult', type=int, nargs=4, default=[1, 2, 4, 8])
    tu = sub.add_parser('train_unet', help='Train 3D UNet on train split; eval on val split (whole scan via sliding window)')
    tu.add_argument('--out_root', type=str, default='out_cf')
    tu.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    tu.add_argument('--seed', type=int, default=0)
    tu.add_argument('--init_ckpt', type=str, default='')
    tu.add_argument('--hu_clip', type=float, nargs=2, default=[-1000.0, 400.0])
    tu.add_argument('--base', type=int, default=24)
    tu.add_argument('--steps', type=int, default=6000)
    tu.add_argument('--batch', type=int, default=1)
    tu.add_argument('--patch_size', type=int, default=96)
    tu.add_argument('--p_tumour', type=float, default=0.6)
    tu.add_argument('--augment', action='store_true')
    tu.add_argument('--cache_items', type=int, default=3)
    tu.add_argument('--lr', type=float, default=0.0002)
    tu.add_argument('--wd', type=float, default=0.0001)
    tu.add_argument('--dice_w', type=float, default=0.5)
    tu.add_argument('--eval_every', type=int, default=400)
    tu.add_argument('--log_every', type=int, default=100)
    tu.add_argument('--sw_patch', type=int, default=96)
    tu.add_argument('--sw_overlap', type=float, default=0.5)
    tu.add_argument('--sw_batch', type=int, default=1)
    sc = sub.add_parser('stress_cf', help='Stress analysis on the held-out test/stress cases; generate CFs/case; whole-scan inference; save visuals + CF npzs')
    sc.add_argument('--out_root', type=str, default='out_cf')
    sc.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    sc.add_argument('--seed', type=int, default=0)
    sc.add_argument('--seg_ckpt', type=str, default='')
    sc.add_argument('--hu_clip', type=float, nargs=2, default=[-1000.0, 400.0])
    sc.add_argument('--base', type=int, default=24)
    sc.add_argument('--sw_patch', type=int, default=96)
    sc.add_argument('--sw_overlap', type=float, default=0.5)
    sc.add_argument('--sw_batch', type=int, default=1)
    sc.add_argument('--gen_T', type=int, default=60)
    sc.add_argument('--n_low', type=int, default=4)
    sc.add_argument('--n_high', type=int, default=4)
    sc.add_argument('--cf_per_case', type=int, default=8)
    sc.add_argument('--cf_mode', type=str, choices=['sweep', 'random'], default='sweep')
    sc.add_argument('--local_span', type=float, default=0.3)
    sc.add_argument('--rand_pa_sigma', type=float, default=0.15)
    sc.add_argument('--blend_feather', type=int, default=10)
    sc.add_argument('--blend_sigma', type=float, default=1.5)
    sc.add_argument('--inpaint_iters', type=int, default=200)
    sc.add_argument('--match_ring', type=int, default=3)
    sc.add_argument('--cf_npz_dir', type=str, default='')
    rc = sub.add_parser('retrain_with_cf', help='Retrain UNet using CF whole npzs + pseudo labels; re-eval on val; save before/after')
    rc.add_argument('--out_root', type=str, default='out_cf')
    rc.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    rc.add_argument('--seed', type=int, default=0)
    rc.add_argument('--seg_ckpt', type=str, default='')
    rc.add_argument('--cf_npz_dir', type=str, required=True)
    rc.add_argument('--hu_clip', type=float, nargs=2, default=[-1000.0, 400.0])
    rc.add_argument('--base', type=int, default=24)
    rc.add_argument('--steps', type=int, default=3000)
    rc.add_argument('--batch', type=int, default=1)
    rc.add_argument('--patch_size', type=int, default=96)
    rc.add_argument('--p_tumour', type=float, default=0.7)
    rc.add_argument('--augment', action='store_true')
    rc.add_argument('--cache_items', type=int, default=3)
    rc.add_argument('--cf_prob', type=float, default=0.5)
    rc.add_argument('--max_cf', type=int, default=0)
    rc.add_argument('--lr', type=float, default=0.0002)
    rc.add_argument('--wd', type=float, default=0.0001)
    rc.add_argument('--dice_w', type=float, default=0.5)
    rc.add_argument('--eval_every', type=int, default=300)
    rc.add_argument('--log_every', type=int, default=100)
    rc.add_argument('--sw_patch', type=int, default=96)
    rc.add_argument('--sw_overlap', type=float, default=0.5)
    rc.add_argument('--sw_batch', type=int, default=1)
    cm = sub.add_parser('compare_methods', help='Compare baseline vs random_aug vs hard_sampling vs copy_paste vs cf_pseudolabel (if cf_npz_dir exists)')
    cm.add_argument('--out_root', type=str, default='out_cf')
    cm.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    cm.add_argument('--seed', type=int, default=0)
    cm.add_argument('--cf_npz_dir', type=str, default='')
    cm.add_argument('--max_cf', type=int, default=0)
    cm.add_argument('--hu_clip', type=float, nargs=2, default=[-1000.0, 400.0])
    cm.add_argument('--base', type=int, default=24)
    cm.add_argument('--steps', type=int, default=4000)
    cm.add_argument('--batch', type=int, default=1)
    cm.add_argument('--patch_size', type=int, default=96)
    cm.add_argument('--p_tumour', type=float, default=0.6)
    cm.add_argument('--cache_items', type=int, default=3)
    cm.add_argument('--lr', type=float, default=0.0002)
    cm.add_argument('--wd', type=float, default=0.0001)
    cm.add_argument('--dice_w', type=float, default=0.5)
    cm.add_argument('--eval_every', type=int, default=400)
    cm.add_argument('--sw_patch', type=int, default=96)
    cm.add_argument('--sw_overlap', type=float, default=0.5)
    cm.add_argument('--sw_batch', type=int, default=1)
    return p

def main():
    args = build_parser().parse_args()
    if args.cmd == 'prepare':
        cmd_prepare(args)
    elif args.cmd == 'finetune_gen':
        cmd_finetune_gen(args)
    elif args.cmd == 'train_unet':
        cmd_train_unet(args)
    elif args.cmd == 'stress_cf':
        cmd_stress_cf(args)
    elif args.cmd == 'retrain_with_cf':
        cmd_retrain_with_cf(args)
    elif args.cmd == 'compare_methods':
        cmd_compare_methods(args)
    elif args.cmd == 'plot_crc':
        cmd_plot_crc(args)
    else:
        raise SystemExit('Unknown cmd')
if __name__ == '__main__':
    main()
