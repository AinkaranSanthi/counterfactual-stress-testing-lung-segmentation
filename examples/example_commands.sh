set -euo pipefail
OUT=outputs/miccai_cf
python scripts/01_prepare_data.py       --scan_roots /data/lung_ct/scans       --seg_roots /data/lung_ct/segs       --out_root ${OUT}       --n_train 100 --n_val 20 --n_test 23
python scripts/02_train_counterfactual_generator.py --out_root ${OUT} --steps 10000 --batch 2 --amp
python scripts/03_train_segmentation_unet.py --out_root ${OUT} --steps 6000 --batch 1 --augment
python scripts/04_run_counterfactual_stress_test.py --out_root ${OUT} --cf_per_case 8 --n_low 4 --n_high 4
python scripts/05_retrain_segmentation_with_counterfactuals.py --out_root ${OUT} --cf_npz_dir ${OUT}/cf_whole_npz --steps 3000 --augment
python scripts/06_compare_baselines.py --out_root ${OUT} --cf_npz_dir ${OUT}/cf_whole_npz

python scripts/07_plot_crc_curves.py --out_root ${OUT}
