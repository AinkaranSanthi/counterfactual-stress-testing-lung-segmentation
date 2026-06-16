#!/usr/bin/env python
from __future__ import annotations
import argparse
from _stage_common import run_core_command

def main():
    p = argparse.ArgumentParser(description='Train baseline whole-volume 3D U-Net segmentation model.')
    p.add_argument('--out_root', required=True)
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--patch_size', type=int, default=96)
    p.add_argument('--base', type=int, default=24)
    p.add_argument('--lr', type=float, default=0.0002)
    p.add_argument('--device', default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--augment', action='store_true')
    p.add_argument('--init_ckpt', default='')
    args, extra = p.parse_known_args()
    core_args = ['--out_root', args.out_root, '--steps', str(args.steps), '--batch', str(args.batch), '--patch_size', str(args.patch_size), '--base', str(args.base), '--lr', str(args.lr), '--seed', str(args.seed), '--init_ckpt', args.init_ckpt]
    if args.device:
        core_args += ['--device', args.device]
    if args.augment:
        core_args.append('--augment')
    run_core_command('train_unet', core_args + extra)
if __name__ == '__main__':
    main()
