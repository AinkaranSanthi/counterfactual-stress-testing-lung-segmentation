from __future__ import annotations
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

def run_core_command(subcommand: str, args: list[str]) -> None:
    from miccai_cf_stress import core_pipeline
    sys.argv = ['core_pipeline', subcommand, *args]
    core_pipeline.main()

def run_generator_command(subcommand: str, args: list[str]) -> None:
    from miccai_cf_stress import generator_biggan_rf
    sys.argv = ['generator_biggan_rf', subcommand, *args]
    generator_biggan_rf.main()

def add_common_train_args(parser):
    parser.add_argument('--out_root', required=True, help='Output folder created by 01_prepare_data.py')
    parser.add_argument('--device', default=None, help='cuda, cuda:0, or cpu. Default: pipeline auto-detects.')
    parser.add_argument('--seed', type=int, default=0)
