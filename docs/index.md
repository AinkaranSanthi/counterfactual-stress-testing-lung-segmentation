# Counterfactual Stress Testing for Lung Cancer Segmentation Models

MICCAI code release for lung CT segmentation stress testing with tumour-level counterfactual generation.

## Pipeline

1. Pair CT scans and segmentation masks.
2. Create user-defined train, validation, and test splits.
3. Extract tumour-centred crops and parent descriptors.
4. Train a conditional counterfactual generator.
5. Train a whole-volume 3D U-Net.
6. Generate held-out counterfactual stress tests.
7. Retrain with counterfactual pseudo-labelled scans.
8. Compare against baseline augmentation strategies.

## Commands

```bash
python scripts/01_prepare_data.py --scan_roots /path/to/scans --seg_roots /path/to/segs --out_root outputs/miccai_cf --n_train 100 --n_val 20 --n_test 23
python scripts/02_train_counterfactual_generator.py --out_root outputs/miccai_cf --steps 10000 --batch 2 --amp
python scripts/03_train_segmentation_unet.py --out_root outputs/miccai_cf --steps 6000 --batch 1 --augment
python scripts/04_run_counterfactual_stress_test.py --out_root outputs/miccai_cf --cf_per_case 8
python scripts/07_plot_crc_curves.py --out_root outputs/miccai_cf
python scripts/05_retrain_segmentation_with_counterfactuals.py --out_root outputs/miccai_cf --cf_npz_dir outputs/miccai_cf/cf_whole_npz
python scripts/06_compare_baselines.py --out_root outputs/miccai_cf --cf_npz_dir outputs/miccai_cf/cf_whole_npz
```

## Splits

```bash
--n_train 100 --n_val 20 --n_test 23
```

The backend uses `stress` for the held-out test split. A `splits_train_val_test.csv` file is also written.

## Citation

```bibtex
@inproceedings{santhirasekaram2026counterfactualstress,
  title={Counterfactual Stress Testing for Fixing Lung Cancer Segmentation Models},
  author={Santhirasekaram, Ainkaran and collaborators},
  booktitle={Medical Image Computing and Computer Assisted Intervention -- MICCAI},
  year={2026}
}
```
