#!/usr/bin/env python
from __future__ import annotations
import argparse
from _stage_common import run_core_command

def main():
    p = argparse.ArgumentParser(description='Generate counterfactual stress tests and whole-scan predictions.')
    p.add_argument('--out_root', required=True)
    p.add_argument('--seg_ckpt', default='', help='Optional segmentation checkpoint. Defaults to out_root/unet_baseline.pt')
    p.add_argument('--n_low', type=int, default=4, help='Number of lowest-Dice test cases to stress')
    p.add_argument('--n_high', type=int, default=4, help='Number of highest-Dice test cases to stress')
    p.add_argument('--cf_per_case', type=int, default=8)
    p.add_argument('--cf_mode', choices=['sweep', 'random'], default='sweep')
    p.add_argument('--gen_T', type=int, default=60)
    p.add_argument('--device', default=None)
    p.add_argument('--seed', type=int, default=0)
    args, extra = p.parse_known_args()
    core_args = ['--out_root', args.out_root, '--seg_ckpt', args.seg_ckpt, '--n_low', str(args.n_low), '--n_high', str(args.n_high), '--cf_per_case', str(args.cf_per_case), '--cf_mode', args.cf_mode, '--gen_T', str(args.gen_T), '--seed', str(args.seed)]
    if args.device:
        core_args += ['--device', args.device]
    run_core_command('stress_cf', core_args + extra)
if __name__ == '__main__':
    main()
