#!/usr/bin/env python
from __future__ import annotations
import argparse
from _stage_common import run_core_command

def main():
    p = argparse.ArgumentParser(description='Run method comparisons for the MICCAI stress-testing pipeline.')
    p.add_argument('--out_root', required=True)
    p.add_argument('--cf_npz_dir', default='', help='Optional CF npz folder from stress testing')
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--device', default=None)
    p.add_argument('--seed', type=int, default=0)
    args, extra = p.parse_known_args()
    core_args = ['--out_root', args.out_root, '--cf_npz_dir', args.cf_npz_dir, '--steps', str(args.steps), '--batch', str(args.batch), '--seed', str(args.seed)]
    if args.device:
        core_args += ['--device', args.device]
    run_core_command('compare_methods', core_args + extra)
if __name__ == '__main__':
    main()
