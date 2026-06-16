#!/usr/bin/env python
from __future__ import annotations
import argparse, csv
from pathlib import Path
from _stage_common import run_core_command

def main():
    p = argparse.ArgumentParser(description='Prepare NIfTI CT/segmentation data for counterfactual stress testing.')
    p.add_argument('--scan_roots', nargs='+', required=True, help='One or more folders containing CT .nii/.nii.gz files')
    p.add_argument('--seg_roots', nargs='+', required=True, help='One or more folders containing segmentation .nii/.nii.gz files')
    p.add_argument('--out_root', required=True, help='Output experiment directory')
    p.add_argument('--n_train', type=int, required=True, help='Number of training cases')
    p.add_argument('--n_val', type=int, required=True, help='Number of validation cases')
    p.add_argument('--n_test', type=int, required=True, help='Number of held-out test/stress cases')
    p.add_argument('--crop_size', type=int, default=96)
    p.add_argument('--hu_clip', type=float, nargs=2, default=[-1000.0, 400.0])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max_pairs', type=int, default=0)
    p.add_argument('--max_crops', type=int, default=0)
    p.add_argument('--verbose_errors', action='store_true')
    args, extra = p.parse_known_args()
    core_args = ['--scan_roots', *args.scan_roots, '--seg_roots', *args.seg_roots, '--out_root', args.out_root, '--n_train', str(args.n_train), '--n_val', str(args.n_val), '--n_stress', str(args.n_test), '--crop_size', str(args.crop_size), '--hu_clip', str(args.hu_clip[0]), str(args.hu_clip[1]), '--seed', str(args.seed), '--max_pairs', str(args.max_pairs), '--max_crops', str(args.max_crops)]
    if args.verbose_errors:
        core_args.append('--verbose_errors')
    run_core_command('prepare', core_args + extra)
    out_root = Path(args.out_root)
    src = out_root / 'splits.csv'
    dst = out_root / 'splits_train_val_test.csv'
    if src.exists():
        with src.open('r', newline='') as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            if r.get('split') == 'stress':
                r['split'] = 'test'
        with dst.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['id', 'split'])
            w.writeheader()
            w.writerows(rows)
        print(f'[prepare] user-facing train/val/test split file: {dst}')
        print("[prepare] note: backend uses split name 'stress' for the held-out test set.")
if __name__ == '__main__':
    main()
