#!/usr/bin/env python
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

def run(cmd: list[str]) -> None:
    print('\n$ ' + ' '.join(cmd), flush=True)
    subprocess.check_call(cmd)

def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    py = sys.executable
    p = argparse.ArgumentParser(description='Run prepare -> generator -> baseline U-Net -> CF stress -> CF retrain -> comparisons.')
    p.add_argument('--scan_roots', nargs='+', required=True)
    p.add_argument('--seg_roots', nargs='+', required=True)
    p.add_argument('--out_root', required=True)
    p.add_argument('--n_train', type=int, required=True)
    p.add_argument('--n_val', type=int, required=True)
    p.add_argument('--n_test', type=int, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--fast_debug', action='store_true', help='Use very small training steps to check installation only.')
    args = p.parse_args()
    gen_steps = '10' if args.fast_debug else '10000'
    seg_steps = '10' if args.fast_debug else '6000'
    retrain_steps = '10' if args.fast_debug else '3000'
    cmp_steps = '10' if args.fast_debug else '4000'
    run([py, str(repo / 'scripts/01_prepare_data.py'), '--scan_roots', *args.scan_roots, '--seg_roots', *args.seg_roots, '--out_root', args.out_root, '--n_train', str(args.n_train), '--n_val', str(args.n_val), '--n_test', str(args.n_test)])
    run([py, str(repo / 'scripts/02_train_counterfactual_generator.py'), '--out_root', args.out_root, '--steps', gen_steps, '--device', args.device])
    run([py, str(repo / 'scripts/03_train_segmentation_unet.py'), '--out_root', args.out_root, '--steps', seg_steps, '--device', args.device, '--augment'])
    run([py, str(repo / 'scripts/04_run_counterfactual_stress_test.py'), '--out_root', args.out_root, '--device', args.device, '--cf_per_case', '8'])
    run([py, str(repo / 'scripts/05_retrain_segmentation_with_counterfactuals.py'), '--out_root', args.out_root, '--cf_npz_dir', str(Path(args.out_root) / 'cf_whole_npz'), '--steps', retrain_steps, '--device', args.device, '--augment'])
    run([py, str(repo / 'scripts/06_compare_baselines.py'), '--out_root', args.out_root, '--cf_npz_dir', str(Path(args.out_root) / 'cf_whole_npz'), '--steps', cmp_steps, '--device', args.device])
if __name__ == '__main__':
    main()
