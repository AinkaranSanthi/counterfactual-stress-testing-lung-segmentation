#!/usr/bin/env python
from __future__ import annotations
import argparse
from _stage_common import run_generator_command

def main():
    p = argparse.ArgumentParser(description='Train/fine-tune the advanced crop-level BigGAN RF generator.')
    p.add_argument('--out_root', required=True, help='Folder with crops/ and crops.csv')
    p.add_argument('--init_ckpt', default='')
    p.add_argument('--steps', type=int, default=30000)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--device', default=None)
    p.add_argument('--amp', action='store_true')
    p.add_argument('--use_ot', action='store_true')
    args, extra = p.parse_known_args()
    gen_args = ['--out_root', args.out_root, '--init_ckpt', args.init_ckpt, '--steps', str(args.steps), '--batch', str(args.batch)]
    if args.device:
        gen_args += ['--device', args.device]
    if args.amp:
        gen_args.append('--amp')
    if args.use_ot:
        gen_args.append('--use_ot')
    run_generator_command('train', gen_args + extra)
if __name__ == '__main__':
    main()
