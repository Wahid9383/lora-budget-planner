# Recorded measurements

`raw/` has the measurements as CSV, `archives/` the original run records,
`metadata/` the study index, and `manifest.json` the hash of every file.

| File | Contents |
| --- | --- |
| `raw/final_processes.csv` | One row per final timing process: 10 warm-up and 50 timed updates |
| `raw/selected_cells.csv` | Policy chosen by each family and budget, with the processes that timed it |
| `raw/update_metrics.csv` | Loss, token count and gradient norm of every update |
| `raw/isolated_transfers_*.csv` | Single host-GPU copies |
| `raw/single_block_observations.csv`, `raw/selected_policy_diagnostics.csv` | Single-block costs; unused memory of the selected plans |
| `raw/extended_processes.csv` | Follow-up study: every sweep, tuning and final process, including failures |
| `raw/rerun_seq512.csv` | The 512-token study repeated with `scripts/run_primary.py` in a separate job |
| `raw/quality.csv` | GSM8K accuracy and WikiText-2 perplexity |
| `archives/final-process-records.tar.gz` | Records of the final processes: metrics, memory samples, hardware and software |
| `archives/study-records.tar.gz` | Protocols, tuning runs including failures, fitted models, and the source code each study ran |
| `archives/profiling-traces.tar.gz` | Profiler trace, allocator histories and copy calibration |
| `archives/extended-records.tar.gz` | Protocols and process records of the follow-up study |
| `archives/training-records.tar.gz` | Loss curves and equality checks of the three-seed training runs |

Families that selected the same policy share its five processes, so rows in
`selected_cells.csv` can point to the same records. Runs from different studies
or budgets are not comparable as repetitions.

The source snapshots in `study-records.tar.gz` are the exact code of each primary
study, including the batch-layout, ranking-rule and setup-cost experiments, whose
runners are not part of the main code.
The study named `retained_controls` is an earlier run of `controls` that stopped
after its timing phase. Checkpoints, weights and dataset text are not included.

The follow-up study was designed after the primary results were known. A first
attempt of its 2048-token `copies` job is not included: another user's process
occupied the same GPU during its last two repetitions. The whole job was repeated
unchanged on another node. In the clean repetitions of that attempt, every
median was within 3% of the published value.

Before publishing, we removed personal details from the records. Entries of other
users in `nvidia-smi` output read `[redacted: other process]`, and our own account
name and paths read `user` and `/home/user`. Recorded hashes of the files this
changed were updated to match, so they differ from the hashes at run time. No
measurement was changed.
