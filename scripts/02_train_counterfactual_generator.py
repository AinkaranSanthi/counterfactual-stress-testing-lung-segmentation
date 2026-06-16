#!/usr/bin/env python
from __future__ import annotations
import argparse
from _stage_common import run_core_command

def main():
    p = argparse.ArgumentParser(description='Fine-tune the crop-level rectified-flow counterfactual generator.')
    p.add_argument('--out_root', required=True)
    p.add_argument('--gen_init_ckpt', default='', help='Optional pretrained generator checkpoint')
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--lr', type=float, default=0.0002)
    p.add_argument('--device', default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--amp', action='store_true')
    p.add_argument('--recompute_stats', action='store_true')
    args, extra = p.parse_known_args()
    core_args = ['--out_root', args.out_root, '--gen_init_ckpt', args.gen_init_ckpt, '--steps', str(args.steps), '--batch', str(args.batch), '--lr', str(args.lr), '--seed', str(args.seed)]
    if args.device:
        core_args += ['--device', args.device]
    if args.amp:
        core_args.append('--amp')
    if args.recompute_stats:
        core_args.append('--recompute_stats')
    run_core_command('finetune_gen', core_args + extra)
if __name__ == '__main__':
    main()
