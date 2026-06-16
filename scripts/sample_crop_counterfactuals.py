#!/usr/bin/env python
from __future__ import annotations
import argparse
from _stage_common import run_generator_command

def main():
    p = argparse.ArgumentParser(description='Sample/counterfactually edit crop-level lung tumour examples.')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--outdir', required=True)
    p.add_argument('--factual_npz', default='')
    p.add_argument('--crops_csv', default='')
    p.add_argument('--cf', action='append', default=[], help='Intervention, e.g. volume=3500,sphericity=0.9')
    p.add_argument('--n_samples', type=int, default=8)
    p.add_argument('--gen_T', type=int, default=60)
    p.add_argument('--cfg_scale', type=float, default=2.5)
    p.add_argument('--device', default=None)
    p.add_argument('--save_png', action='store_true')
    p.add_argument('--save_tile', action='store_true')
    args, extra = p.parse_known_args()
    gen_args = ['--ckpt', args.ckpt, '--outdir', args.outdir, '--n_samples', str(args.n_samples), '--gen_T', str(args.gen_T), '--cfg_scale', str(args.cfg_scale)]
    if args.device:
        gen_args += ['--device', args.device]
    if args.factual_npz:
        gen_args += ['--factual_npz', args.factual_npz]
    if args.crops_csv:
        gen_args += ['--crops_csv', args.crops_csv]
    for cf in args.cf:
        gen_args += ['--cf', cf]
    if args.save_png:
        gen_args.append('--save_png')
    if args.save_tile:
        gen_args.append('--save_tile')
    run_generator_command('sample', gen_args + extra)
if __name__ == '__main__':
    main()
