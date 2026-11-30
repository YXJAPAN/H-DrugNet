# Source package provenance

Prepared from the local H-DrugNet-Revision working tree on 2026-12-01 (Asia/Shanghai).
The backbone under src/ and scientific trainers train.py, train_table5.py and table5_models.py are byte-for-byte copies. No model behavior was changed for packaging.

Only orchestration defaults were adapted: HDRUGNET_DATA_ROOT replaces the private sibling dataset directory; external figure QA is optional via HDRUGNET_FIGURE_QA. Local editorial/audit utilities were omitted. Original working files and experiment outputs were preserved.

reference_results/table5 contains completed ten-fold statistics (70 new runs and 20 reused runs). These are reference exports, not runnable checkpoints. Paths in the fold CSV are relative to the original experiment layout. Source SHA256SUMS records this upload snapshot; experiments record their own scientific code hashes.

The full C=32 model is not the best ablation configuration on these ten-fold means. The no-HSLM variant leads seven metrics and C=64 leads RMSE. Do not replace these exports with the historical manuscript's unsupported ablation values. PU ranking treats zero as unobserved, not clinically confirmed negative.

No redistribution license is asserted: the model derives from supplied historical A3Net/DiffPool code and the supplied molecular feature converter. Retain upstream attribution and confirm upstream/data licensing before public publication. No credentials, manuscript/reviewer correspondence, virtual environment, dataset, or checkpoints are included.

Adapted files:
- scripts/run_table5.py
- scripts/tune_validation.py
- scripts/confirm_learning_rates.py
- scripts/plot_results.py
- scripts/check_environment.py
- scripts/run_suite.py
