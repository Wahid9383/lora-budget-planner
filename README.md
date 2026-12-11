# LoRA-Budget

Code and data for **Keep, Recompute, or Offload? Budget-Faithful Activation
Placement for Single-GPU LoRA Fine-Tuning**.

In LoRA fine-tuning on one GPU, most of the peak memory is activations saved for
the backward pass. We ask how to spend a fixed memory budget on them. For each
decoder block, we can **keep** the activations, **checkpoint** the block
(recompute it later), or **offload** them to host memory.

We built a planner that measures these costs on the real workload, predicts the
time and peak memory of a plan, and runs each shortlisted plan under the budget
before accepting it. We fine-tuned TinyLlama-1.1B on GSM8K with one V100 GPU, at
three sequence lengths and three budgets, and tuned every baseline under the same
budget.

## Main results

### Joint planning does not beat a tuned baseline

<img src="figures/primary_ratios.png" width="520" alt="Time of the best tuned baseline divided by the time of our joint planner, for nine conditions. All nine ratios are below 1.">

We compare our joint planner (J) with the best tuned baseline in each of the nine
conditions. Values below 1 mean that the baseline is faster; bars are 95%
intervals. The ratios are 0.905 to 0.990, so our planner is never faster. In eight
of the nine conditions the best baseline (B3) simply checkpoints a tuned number of
evenly spaced blocks. In the other one it is a checkpoint-only planner (B5).

### Offloading is never chosen

<img src="figures/policy_map.png" width="480" alt="Action chosen for each of the 22 decoder blocks by the joint planner and by the best baseline. No block is offloaded.">

Each row shows the action chosen for the 22 decoder blocks. Our planner may offload
any block, but its final plans never do. The host link reaches 12 to 13 GB/s, and we
estimate that offloading would need about 52 GB/s to match recomputation at 512
tokens.

### Recomputing only the attention scores helps

<img src="figures/actions.png" width="800" alt="Speedup of four action families over block checkpointing at three sequence lengths and three budgets.">

After seeing these results, we designed a follow-up study of finer actions under the
same budgets. Recomputing only the attention scores is up to 1.23 times faster than
checkpointing whole blocks. Combining it with a lighter block replay reaches 1.28
times. Asynchronous offloading is slower wherever it fits.

All placement policies we trained give bit-identical LoRA adapters, so the choice
changes speed and memory but not the trained model.

## Reproduce the figures and tables

No GPU, model or dataset is needed, only Python 3.10 to 3.13 and
`make`.

```bash
git clone https://github.com/Wahid9383/lora-budget-planner.git
cd lora-budget-planner
python3 -m venv .venv-figures && . .venv-figures/bin/activate
pip install -r requirements-figures.txt
make figure
```

`make figure` checks our recorded measurements and rebuilds the first figure above.

| Command | What it does |
| --- | --- |
| `make figure` | Rebuilds the main figure |
| `make paper-results` | Rebuilds all data figures and result tables |
| `make verify-results` | Checks the hash of every recorded file |

The output is written to `results/regenerated/`.

## Repeat the experiments

This needs Linux and one NVIDIA GPU. We used a Tesla V100-PCIE-32GB with 8 CPU cores
and 64 GiB of host memory, and the budgets in `configs/` belong to that setup.

**1. Install the environment and download the inputs.**

```bash
python3 scripts/bootstrap_environment.py      # needs conda; creates .venv
.venv/bin/python scripts/prepare_inputs.py    # pinned model and datasets
make test PYTHON=.venv/bin/python             # correctness tests on the CPU
```

Without conda, create `.venv` with Python 3.10.20, then run
`.venv/bin/pip install -r requirements-locked.txt` and
`.venv/bin/pip install --no-deps -e .`.

**2. Run the studies.** `--length` is 512, 1024 or 2048. Expect several hours per
command.

```bash
# Main comparison: correctness checks, profiling, planning, timing
.venv/bin/python scripts/run_primary.py --length 512 --output artifacts/primary512

# Training and accuracy, using the policies selected above (512 tokens only)
.venv/bin/python scripts/run_quality.py --primary artifacts/primary512 --output artifacts/quality

# Follow-up study: finer actions, and the cost of offloading
.venv/bin/python scripts/run_extended.py actions --length 512 --output artifacts/actions512
.venv/bin/python scripts/run_extended.py copies --length 512 --output artifacts/copies512
```

The results are in `benchmark/benchmark_gate.json`, `quality.json` and
`summary.json` inside the output folders. On a Slurm cluster, submit any of these
commands with [jobs/gpu.sbatch](jobs/gpu.sbatch).

Timings will differ on other machines, but the equality checks should still pass.

## Repository contents

| Path | Contents |
| --- | --- |
| `src/lora_budget/` | Planner, training runtime and benchmark |
| `scripts/`, `jobs/` | The commands above and a Slurm script |
| `configs/` | Model and dataset revisions, workloads and budgets |
| `tests/` | Correctness tests |
| `results/` | Recorded measurements, described in [results/README.md](results/README.md) |
| `figures/` | The figures on this page |
| `environment.lock.json`, `requirements-*.txt` | Pinned software versions |
| [DATASETS.md](DATASETS.md) | Model, datasets and preprocessing |

To cite this work, see [CITATION.cff](CITATION.cff).
