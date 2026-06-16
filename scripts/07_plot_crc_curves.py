from __future__ import annotations

import argparse
from _stage_common import run_core_command


def main():
    p = argparse.ArgumentParser(description='Plot counterfactual robustness curves from stress-test outputs.')
    p.add_argument('--out_root', required=True)
    p.add_argument('--manifest', default='')
    args = p.parse_args()
    core_args = ['--out_root', args.out_root]
    if args.manifest:
        core_args += ['--manifest', args.manifest]
    run_core_command('plot_crc', core_args)


if __name__ == '__main__':
    main()
