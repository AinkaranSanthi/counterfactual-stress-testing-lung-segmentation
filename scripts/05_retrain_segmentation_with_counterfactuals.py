#!/usr/bin/env python
from __future__ import annotations
import argparse
from _stage_common import run_core_command

def main():
    p = argparse.ArgumentParser(description='Retrain segmentation model with counterfactual pseudo-labelled cases.')
    p.add_argument('--out_root', required=True)
    p.add_argument('--cf_npz_dir', required=True, help='Directory produced by 04_run_counterfactual_stress_test.py')
    p.add_argument('--seg_ckpt', default='', help='Optional starting segmentation checkpoint')
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--cf_prob', type=float, default=0.5)
    p.add_argument('--device', default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--augment', action='store_true')
    args, extra = p.parse_known_args()
    core_args = ['--out_root', args.out_root, '--cf_npz_dir', args.cf_npz_dir, '--seg_ckpt', args.seg_ckpt, '--steps', str(args.steps), '--batch', str(args.batch), '--cf_prob', str(args.cf_prob), '--seed', str(args.seed)]
    if args.device:
        core_args += ['--device', args.device]
    if args.augment:
        core_args.append('--augment')
    run_core_command('retrain_with_cf', core_args + extra)
if __name__ == '__main__':
    main()
