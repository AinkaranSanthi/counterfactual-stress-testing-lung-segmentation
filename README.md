# Counterfactual Stress Testing for Lung Cancer Segmentation

Code release for the MICCAI submission **Counterfactual Stress Testing for Fixing Lung Cancer Segmentation Models**.

The repository provides a staged command-line pipeline for lung CT segmentation stress testing with tumour-level counterfactual generation.

## Installation

```bash
git clone <repo-url>
cd miccai_cf_stress_test_github
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install the PyTorch build that matches the local CUDA version before running GPU training.

## Data

The preparation stage accepts one or more folders for CT scans and one or more folders for segmentation masks. Files should be NIfTI volumes.

```text
/data/lung_ct/scans/case001.nii.gz
/data/lung_ct/scans/case002.nii.gz
/data/lung_ct/segs/case001_seg.nii.gz
/data/lung_ct/segs/case002_seg.nii.gz
```

Segmentation files are detected from filenames or parent folders containing `seg`, `mask`, or `label`.

## Run pipeline

```bash
python scripts/01_prepare_data.py --scan_roots /data/lung_ct/scans --seg_roots /data/lung_ct/segs --out_root outputs/miccai_cf --n_train 100 --n_val 20 --n_test 23 --crop_size 96
python scripts/02_train_counterfactual_generator.py --out_root outputs/miccai_cf --steps 10000 --batch 2 --amp
python scripts/03_train_segmentation_unet.py --out_root outputs/miccai_cf --steps 6000 --batch 1 --augment
python scripts/04_run_counterfactual_stress_test.py --out_root outputs/miccai_cf --n_low 4 --n_high 4 --cf_per_case 8
python scripts/05_retrain_segmentation_with_counterfactuals.py --out_root outputs/miccai_cf --cf_npz_dir outputs/miccai_cf/cf_whole_npz --steps 3000 --augment
python scripts/06_compare_baselines.py --out_root outputs/miccai_cf --cf_npz_dir outputs/miccai_cf/cf_whole_npz
python scripts/07_plot_crc_curves.py --out_root outputs/miccai_cf
```

The held-out test split is stored internally as `stress` because those cases are used for counterfactual stress testing. The preparation stage also writes `splits_train_val_test.csv` with `train`, `val`, and `test` labels.

## Outputs

```text
outputs/miccai_cf/cases.csv
outputs/miccai_cf/crops.csv
outputs/miccai_cf/splits.csv
outputs/miccai_cf/splits_train_val_test.csv
outputs/miccai_cf/crops/
outputs/miccai_cf/gen_finetuned.pt
outputs/miccai_cf/unet_baseline.pt
outputs/miccai_cf/stress_cf/
outputs/miccai_cf/cf_whole_npz/
outputs/miccai_cf/retrain_cf/
outputs/miccai_cf/compare/
outputs/miccai_cf/crc_curves/
outputs/miccai_cf/crc_curves/crc_failure_curve.csv
outputs/miccai_cf/crc_curves/crc_failure_curve.png
outputs/miccai_cf/crc_curves/crc_mean_dice_by_cf_index.csv
outputs/miccai_cf/crc_curves/crc_mean_dice_by_cf_index.png
outputs/miccai_cf/crc_curves/crc_summary_by_feature.csv
outputs/miccai_cf/crc_summary_by_feature.png
```

## Advanced crop generator

```bash
python scripts/train_crop_rf_biggan_generator.py --out_root outputs/miccai_cf --steps 30000 --batch 2 --amp --use_ot
python scripts/sample_crop_counterfactuals.py --ckpt outputs/miccai_cf/cf_rf_biggan.pt --outdir outputs/miccai_cf/crop_cf_samples --factual_npz outputs/miccai_cf/crops/case_00012.npz --crops_csv outputs/miccai_cf/crops.csv --cf "volume=3500" --cf "sphericity=0.92,heterogeneity_std=0.10" --save_tile
```

## Structure

```text
src/miccai_cf_stress/core_pipeline.py
src/miccai_cf_stress/generator_biggan_rf.py
scripts/01_prepare_data.py
scripts/02_train_counterfactual_generator.py
scripts/03_train_segmentation_unet.py
scripts/04_run_counterfactual_stress_test.py
scripts/05_retrain_segmentation_with_counterfactuals.py
scripts/06_compare_baselines.py
scripts/07_plot_crc_curves.py
scripts/run_full_pipeline.py
docs/index.md
```

## Citation

```bibtex
@inproceedings{santhirasekaram2026counterfactualstress,
  title={Counterfactual Stress Testing for Fixing Lung Cancer Segmentation Models},
  author={Santhirasekaram, Ainkaran and collaborators},
  booktitle={Medical Image Computing and Computer Assisted Intervention -- MICCAI},
  year={2026}
}
```
