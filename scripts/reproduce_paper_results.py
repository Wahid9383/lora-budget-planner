#!/usr/bin/env python3
"""Rebuild the paper's figures and result tables from the recorded measurements.

Needs no GPU, network, model or dataset. Medians, paired ratios and bootstrap
intervals are recomputed from single process timings and compared with the
values stored when the experiments ran. `--main-only` rebuilds the main figure.
"""

import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
import math
import statistics
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LENGTHS, BUDGETS = (512, 1024, 2048), ("tight", "middle", "loose")
FAMILIES = ("B1", "B2", "B3", "B4", "B5", "B6", "J")
BOOTSTRAP_SEED = 20261110
GIB = 2**30
INK, BLUE, ORANGE, GREEN = "#333333", "#257de0", "#f47230", "#00b894"


# ---------------------------------------------------------------- evidence

def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def stream_hash(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(2**20), b""):
        digest.update(block)
    return digest.hexdigest()


def verify_bundle(bundle, members=False):
    """Check every distributed file and, if asked, every file inside the archives."""
    manifest = read_json(bundle / "manifest.json")
    for name, record in manifest["files"].items():
        path = bundle / name
        if not path.is_file():
            raise ValueError(f"Missing file: {name}")
        with path.open("rb") as stream:
            if stream_hash(stream) != record["sha256"]:
                raise ValueError(f"Evidence checksum mismatch: {name}")
    if members:
        expected = {(Path(r["archive"]).name, r["member"]): r for r in read_json(bundle / "metadata/archive_members.json")}
        found = set()
        for path in sorted((bundle / "archives").glob("*.tar.gz")):
            with tarfile.open(path, "r|gz") as archive:
                for member in archive:
                    key = (path.name, member.name)
                    if key not in expected or key in found or not member.isfile():
                        raise ValueError(f"Unexpected archive member: {key}")
                    if stream_hash(archive.extractfile(member)) != expected[key]["sha256"]:
                        raise ValueError(f"Archive member checksum mismatch: {key}")
                    found.add(key)
        if found != set(expected):
            raise ValueError("Archive members are missing")
    return manifest


def load_members(bundle, wanted):
    wanted, payloads = set(wanted), {}
    index = read_json(bundle / "metadata/archive_members.json")
    for name in sorted({Path(r["archive"]).name for r in index if r["member"] in wanted}):
        with tarfile.open(bundle / "archives" / name, "r|gz") as archive:
            for member in archive:
                if member.name in wanted:
                    payloads[member.name] = archive.extractfile(member).read()
    if set(payloads) != wanted:
        raise ValueError(f"Missing evidence files: {sorted(wanted - set(payloads))}")
    return payloads


# -------------------------------------------------------------- statistics

def cell_measurements(cell, processes):
    """The five final processes of one selected policy; families may share them."""
    ids = cell["record_ids"].split(";") if cell["record_ids"] else []
    if cell["status"] != "passed":
        if ids:
            raise ValueError("An infeasible cell cannot have final repetitions")
        return []
    rows = sorted((processes[i] for i in ids), key=lambda r: int(r["repetition"]))
    if [int(r["repetition"]) for r in rows] != list(range(5)):
        raise ValueError("Five distinct paired process repetitions are required")
    if any(r["study"] != cell["study"] or r["budget"] != cell["budget"] for r in rows):
        raise ValueError("A selection crosses a study or budget boundary")
    return rows


def seconds(rows):
    return [float(r["seconds_per_update"]) for r in rows]


def paired_ratio(baseline, method):
    """Median of five paired time ratios with a 95% percentile bootstrap interval."""
    import numpy as np
    ratios = np.asarray(seconds(baseline)) / np.asarray(seconds(method))
    if len(ratios) != 5 or not np.all(ratios > 0):
        raise ValueError("Five positive process timings are required")
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, 5, size=(10000, 5))
    medians = np.median(ratios[draws], axis=1)
    return float(np.median(ratios)), float(np.quantile(medians, .025)), float(np.quantile(medians, .975))


class Results:
    def __init__(self, bundle):
        self.bundle = bundle
        rows = read_csv(bundle / "raw/final_processes.csv")
        self.processes = {r["record_id"]: r for r in rows}
        if len(self.processes) != len(rows):
            raise ValueError("Duplicate process record")
        self.cells = {(r["study"], r["budget"], r["family"]): r for r in read_csv(bundle / "raw/selected_cells.csv")}
        self.studies = {s["study"]: s for s in read_json(bundle / "metadata/studies.json")["studies"]}
        self.caps = {int(k): v for k, v in read_json(ROOT / "configs/primary_budgets.json").items()}
        self.extended = read_csv(bundle / "raw/extended_processes.csv") if (bundle / "raw/extended_processes.csv").exists() else []

    def runs(self, study, budget, family):
        return cell_measurements(self.cells[study, budget, family], self.processes)

    def median(self, study, budget, family):
        rows = self.runs(study, budget, family)
        return statistics.median(seconds(rows)) if rows else None

    def primary(self):
        result = []
        for length in LENGTHS:
            for budget in BUDGETS:
                study = f"primary_seq{length}"
                medians = {f: self.median(study, budget, f) for f in FAMILIES}
                best = min((f for f in FAMILIES if f != "J" and medians[f]), key=medians.get)
                ratio = paired_ratio(self.runs(study, budget, best), self.runs(study, budget, "J"))
                result.append({"length": length, "budget": budget, "cap": self.caps[length][budget], **medians,
                               "best": best, "ratio": ratio[0], "low": ratio[1], "high": ratio[2]})
        return result

    def replication(self):
        """The 512-token study repeated in a separate job with run_primary.py."""
        cells = {}
        for r in read_csv(self.bundle / "raw/rerun_seq512.csv"):
            for family in r["families"].split(";"):
                cells.setdefault(r["budget"], {}).setdefault(family, []).append(r)
        recorded = {r["adapters_sha256"] for b in BUDGETS for r in self.runs("primary_seq512", b, "J")}
        result = []
        for budget in BUDGETS:
            cell = {f: sorted(runs, key=lambda r: int(r["repetition"])) for f, runs in cells[budget].items()}
            for runs in cell.values():
                if len(runs) != 5 or any(r["status"] != "passed" or r["adapters_sha256"] not in recorded for r in runs):
                    raise ValueError("A repeated run is missing or its adapters differ from the recorded ones")
            medians = {f: statistics.median(seconds(runs)) for f, runs in cell.items()}
            best = min((f for f in medians if f != "J"), key=medians.get)
            result.append({"budget": budget, **medians, "best": best, "ratio": paired_ratio(cell[best], cell["J"])})
        return result

    def layouts(self):
        result, reference = [], "seq512_mb1_acc8"
        for budget in BUDGETS:
            for name in (reference, "seq512_mb2_acc4", "seq512_mb4_acc2"):
                rows = self.runs("layouts", budget, name)
                ratio = paired_ratio(self.runs("layouts", budget, reference), rows) if rows and name != reference else None
                result.append({"budget": budget, "name": name, "seconds": self.median("layouts", budget, name), "ratio": ratio})
        return result

    def check(self, primary, layouts):
        """Recomputed numbers must equal those stored by the experiments."""
        def same(a, b):
            if not math.isclose(a, b, rel_tol=1e-12):
                raise ValueError("A recomputed value differs from the recorded result")
        payloads = load_members(self.bundle, [r["result_source"] for r in self.studies.values()])
        stored = {name: json.loads(payloads[r["result_source"]]) for name, r in self.studies.items()}
        for (study, budget, family), cell in self.cells.items():
            if cell["status"] == "passed":
                same(self.median(study, budget, family), stored[study]["cells"][budget][family]["median_seconds_per_update"])
        for row in primary:
            old = stored[f"primary_seq{row['length']}"]["comparisons"][row["budget"]]
            if old["best_feasible_baseline"] != row["best"]:
                raise ValueError("The best baseline differs from the recorded result")
            for a, b in zip((row["ratio"], row["low"], row["high"]), (old["paired_speed_ratio"], *old["paired_95_percent_percentile_interval"])):
                same(a, b)
        for row in layouts:
            if row["ratio"]:
                old = stored["layouts"]["comparisons"][row["budget"]][row["name"]]
                for a, b in zip(row["ratio"], (old["paired_speed_ratio"], *old["paired_95_percent_percentile_interval"])):
                    same(a, b)

    # follow-up study
    def extended_actions(self):
        """Final medians by length, budget and family, with ratios to block checkpointing."""
        rows = [r for r in self.extended if r["study"] == "actions" and r["stage"] == "final"]
        result = {}
        for r in rows:
            result.setdefault((int(r["sequence_length"]), r["budget"]), {}).setdefault(r["name"], []).append(r)
        for cell in result.values():
            for name, runs in cell.items():
                runs.sort(key=lambda r: int(r["repetition"]))
                if len(runs) != 5:
                    raise ValueError(f"Missing follow-up runs: {name}")
        return result

    def extended_copies(self):
        result = {}
        for r in self.extended:
            if r["study"] == "copies" and r["stage"] == "final":
                if r["status"] != "passed":
                    continue
                result.setdefault(int(r["sequence_length"]), {}).setdefault(r["name"], []).append(r)
        return result


def complete(runs):
    """A frozen plan counts only if all five final processes passed; a failure is reported, not dropped."""
    return runs is not None and all(r["status"] == "passed" for r in runs)


# ------------------------------------------------------------------ tables

def write_table(path, caption, label, columns, header, rows, wide=False, group=None):
    """One LaTeX table in the paper's layout and the same cells as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    star = "*" if wide else ""
    text = [rf"\begin{{table{star}}}[t]", r"\centering\footnotesize", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
            r"\setlength{\tabcolsep}{4pt}", rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule",
            *([group] if group else []), " & ".join(header) + r" \\", r"\midrule"]
    text += [r"\midrule" if row is None else " & ".join(row) + r" \\" for row in rows]
    path.with_suffix(".tex").write_text("\n".join([*text, r"\bottomrule", r"\end{tabular}", rf"\end{{table{star}}}", ""]))
    with path.with_suffix(".csv").open("w", newline="") as stream:
        csv.writer(stream).writerows([header, *(r for r in rows if r)])


def bold_min(values, digits=3):
    smallest = min(v for v in values if v)
    return ["--" if not v else rf"\textbf{{{v:.{digits}f}}}" if v == smallest else f"{v:.{digits}f}" for v in values]


def tables(results, primary, layouts, setup, output):
    rows = []
    for row in primary:
        if rows and row["budget"] == "tight":
            rows.append(None)
        rows.append([str(row["length"]) if row["budget"] == "tight" else "", row["budget"], f"{row['cap'] / GIB:.2f}",
                     *bold_min([row[f] for f in FAMILIES]), f"{row['ratio']:.3f}", f"[{row['low']:.3f}, {row['high']:.3f}]"])
    write_table(output / "primary", "Median update time in seconds for each policy family under the same budget. The "
        "fastest family is bold; -- means that no candidate fitted. \\KEEP{} for all blocks (B0) never fits. The last "
        "columns give the time of the best baseline divided by that of J, with a 95\\% interval.", "tab:primary",
        "llrrrrrrrrrl", ["Tokens", "Budget", "GiB", "B1 all ckpt", "B2 all offl.", "B3 spaced", "B4 altern.",
        "B5 ckpt plan", "B6 offl. plan", "J joint", "Best/J", "95\\% interval"], rows, wide=True)
    names = (("measured_lifetime", "Full model, with margin"), ("additive_memory", "Additive memory model"),
             ("fixed_action_cost", "Fixed action costs"), ("zero_margin", "Full model, no margin"), None,
             ("anchor_B3", "B3, for reference"), ("anchor_J", "J, for reference"))
    write_table(output / "controls", "Ranking rules applied to one shared pool of plans at 512 tokens (seconds per update).",
        "tab:controls", "lrrr", ["Rule", "Tight", "Middle", "Loose"],
        [n and [n[1], *(f"{results.median('controls', b, n[0]):.3f}" for b in BUDGETS)] for n in names])
    rows = []
    for row in layouts:
        micro, accumulation = row["name"].replace("seq512_mb", "").split("_acc")
        rows.append([row["budget"] if micro == "1" else "", f"({micro},{accumulation})",
                     f"{row['seconds']:.3f}" if row["seconds"] else "does not fit",
                     f"{row['ratio'][0]:.2f} [{row['ratio'][1]:.2f}, {row['ratio'][2]:.2f}]" if row["ratio"]
                     else "1" if row["seconds"] else "--"])
    write_table(output / "layouts", "Update time for an effective batch of eight 512-token sequences with every block "
        "checkpointed. Layouts are (microbatch, accumulation).", "tab:layouts", "llrl",
        ["Budget", "Layout", "s/update", "Speedup over (1,8)"], rows)
    quality = [r for r in read_csv(results.bundle / "raw/quality.csv") if r["split"] == "test"]
    write_table(output / "quality", "Test results after one epoch. All memory policies give the same adapters for a given "
        "seed.", "tab:quality", "lrrr", ["Adapters", "GSM8K correct", "Accuracy", "WikiText-2 ppl."],
        [["before training" if r["artifact"] == "initial" else "seed " + r["artifact"][4:],
          f"{int(r['correct'])}/{int(r['examples'])}", f"{100 * int(r['correct']) / int(r['examples']):.1f}\\%",
          f"{float(r['WikiText_perplexity']):.2f}"] for r in quality])
    names = {"best_checkpoint": "B3, tuned", "J_original": "J", "measured_lifetime": "Full model on shared pool"}
    write_table(output / "setup", "Time to prepare a policy and train one epoch at 512 tokens and the middle budget, in "
        "minutes, excluding queueing.", "tab:setup", "lrrr", ["Policy", "Setup", "Epoch", "Total"],
        [[label, *(f"{setup[k][f] / 60:.1f}" for f in ("absolute_setup_seconds", "epoch_whole_process_seconds",
          "observed_setup_plus_epoch_seconds"))] for k, label in names.items()])


def replication_table(primary, repeated, output):
    rows = []
    for first, second in zip([r for r in primary if r["length"] == 512], repeated):
        for label, row, ratio in (("original", first, (first["ratio"], first["low"], first["high"])), ("repeat", second, second["ratio"])):
            rows.append([row["budget"] if label == "original" else "", label, *bold_min([row[f] for f in ("B1", "B3", "B5", "B6", "J")]),
                         f"{ratio[0]:.3f}", f"[{ratio[1]:.3f}, {ratio[2]:.3f}]"])
    write_table(output / "replication", "The 512-token study and its repetition from the public code in a separate job "
        "(median seconds per update). The fastest family is bold.", "tab:replication", "llrrrrrrl",
        ["Budget", "Run", "B1", "B3", "B5", "B6", "J", "Best/J", "95\\% interval"], rows, wide=True)


ACTION_FAMILIES = {"BLOCK": "Block", "SEGMENT": "Segment", "REPLAY": "Replay", "ATTN": "Attn.", "CORE": "Score",
                   "ASYNC": "Async offl.", "JOINT": "Mixed offl.", "BOUNDARY": "Input offl."}
COPY_CASES = (("keep", "Keep everything"), None,
              ("one_checkpoint", "One block: checkpoint"), ("one_hooks_only", "One block: hooks, no copies"),
              ("one_original", "One block: offload, primary runtime"), ("one_blocking", "One block: offload, scoped hooks"),
              ("one_async1", "One block: offload, asynchronous"), None,
              ("all_checkpoint", "All blocks: checkpoint"), ("all_replay", "All blocks: light replay"),
              ("all_attention", "All blocks: checkpoint attention"), ("all_mlp", "All blocks: checkpoint MLP"),
              ("all_core", "All blocks: checkpoint scores"), ("all_original", "All blocks: offload, primary runtime"),
              ("all_blocking", "All blocks: offload, scoped hooks"), ("all_async1", "All blocks: offload, asynchronous"),
              ("all_boundary", "All blocks: light replay, input offload"))


def extended_tables(actions, copies, output):
    rows = []
    for length in LENGTHS:
        for budget in BUDGETS:
            cell = actions.get((length, budget))
            if not cell:
                continue
            if rows and budget == "tight":
                rows.append(None)
            medians = {f: statistics.median(seconds(cell[f])) if complete(cell.get(f)) else None for f in ACTION_FAMILIES}
            best = min((f for f in medians if medians[f]), key=medians.get)
            ratio = paired_ratio(cell["BLOCK"], cell[best])
            shown = ["OOM" if f in cell and not medians[f] else v
                     for f, v in zip(ACTION_FAMILIES, bold_min(list(medians.values())))]
            rows.append([str(length) if budget == "tight" else "", budget, *shown,
                         f"{ratio[0]:.3f}", f"[{ratio[1]:.3f}, {ratio[2]:.3f}]"])
    write_table(output / "actions", "Follow-up study: median update time in seconds for each action family under the "
        "budgets of Table~\\ref{tab:primary}. The fastest family is bold; -- means that no candidate fitted. The last "
        "columns give the time of block checkpointing divided by that of the fastest family, with a 95\\% interval. OOM: "
        "the frozen plan ran out of memory in at least one of its five final processes.",
        "tab:actions", "ll" + "r" * len(ACTION_FAMILIES) + "rl",
        ["Tokens", "Budget", *ACTION_FAMILIES.values(), "Block/best", "95\\% interval"], rows, wide=True)
    short = {"BLOCK": "B", "REPLAY": "R", "CORE": "S", "ATTN": "A", "MLP": "M", "OFFLOAD": "O", "CORE_OFFLOAD": "SO",
             "BLOCK_OFFLOAD": "RI"}
    def plan(runs):
        first = runs[0]
        counts = collections.Counter(a for a in first["actions"].split(";") if a != "KEEP")
        text = "+".join(f"{counts[a]}{short[a]}" for a in short if counts[a])
        segments = json.loads(first["segments"])
        if segments:
            sizes = collections.Counter(size for _, size in segments)
            text = "+".join(f"{sizes[k]}$\\times${k}" for k in sorted(sizes))
        if first["name"] == "ASYNC":
            text += f" (p{first['lookahead']})"
        return (text or "none") + ("$^\\dagger$" if not complete(runs) else "")
    shown = ("BLOCK", "SEGMENT", "REPLAY", "CORE", "ATTN", "JOINT", "ASYNC", "BOUNDARY")
    rows = []
    for length in LENGTHS:
        for budget in BUDGETS:
            cell = actions.get((length, budget))
            if cell:
                if rows and budget == "tight":
                    rows.append(None)
                rows.append([str(length) if budget == "tight" else "", budget,
                             *(plan(cell[f]) if f in cell else "--" for f in shown)])
    write_table(output / "plans", "Frozen follow-up plans: blocks per action, out of 22. B block checkpoint, R light "
        "replay, S score checkpoint, A attention checkpoint, O offload, SO score checkpoint with offload of the rest, RI "
        "light replay with the block input on the host; $2\\times$2 means two segments of two blocks; (p$k$) prefetch "
        "depth; $^\\dagger$ ran out of memory in a final process.", "tab:plans", "ll" + "l" * len(shown),
        ["Tokens", "Budget", *(ACTION_FAMILIES[f] for f in shown)], rows, wide=True)
    lengths = sorted(copies)
    def values(length, name):
        runs = copies[length].get(name, [])
        if len(runs) != 5:
            return ["--"] * 3
        return [f"{statistics.median(seconds(runs)):.3f}", f"{max(float(r['process_envelope_bytes']) for r in runs) / GIB:.2f}",
                f"{statistics.median(float(r['D2H_bytes_per_update']) for r in runs) / 1e9:.2f}"]
    write_table(output / "copies", "Cost of single mechanisms without a budget: median seconds per update, largest "
        "process envelope in GiB, and GB copied to the host per update. -- means that the case did not complete five "
        "clean processes.", "tab:copies", "l" + "rrr" * len(lengths),
        ["Policy", *(h for n in lengths for h in ("s", "GiB", "GB"))],
        [c and [c[1], *(v for n in lengths for v in values(n, c[0]))] for c in COPY_CASES], wide=True,
        group=" & ".join(["", *(rf"\multicolumn{{3}}{{c}}{{{n} tokens}}" for n in lengths)]) + r" \\")


# ----------------------------------------------------------------- figures

def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#888888", "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "grid.color": "#e4e4e4", "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 1.4, "pdf.fonttype": 42, "svg.hashsalt": "lora-budget"})
    return plt


def save(figure, directory, name):
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(directory / f"{name}.{extension}", dpi=220, bbox_inches="tight", pad_inches=.02)
    plt.close(figure)


def main_figure(primary, output):
    plt = style()
    figure, axis = plt.subplots(figsize=(3.45, 2.35))
    labels = []
    for i, row in enumerate(primary):
        y = i + i // 3 * .6
        axis.plot([row["low"], row["high"]], [y, y], color=BLUE, linewidth=1.6, solid_capstyle="round")
        axis.plot(row["ratio"], y, "o", color=BLUE, markersize=5, markeredgecolor="white", markeredgewidth=.8)
        axis.text(1.052, y, f"{row['ratio']:.3f}", va="center", fontsize=7)
        labels.append((y, f"{row['length']} {row['budget']}"))
    axis.axvline(1, color=INK, linewidth=.8)
    axis.set_yticks(*zip(*labels))
    axis.invert_yaxis()
    axis.set_xlim(.8, 1.05)
    axis.grid(axis="x")
    axis.tick_params(axis="y", length=0)
    axis.set_xlabel("Best tuned baseline time / J time  (<1: baseline faster)")
    save(figure, output, "primary_ratios")


def policy_map(results, primary, output):
    plt = style()
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    actions = {"KEEP": 0, "CHECKPOINT": 1, "OFFLOAD": 2}
    colors = ["#dcdcdc", BLUE, ORANGE]
    figure, axes = plt.subplots(3, 1, figsize=(3.45, 3.5), sharex=True)
    for axis, length in zip(axes, LENGTHS):
        grid, labels = [], []
        for row in (r for r in primary if r["length"] == length):
            for family in ("J", row["best"]):
                cell = results.cells[f"primary_seq{length}", row["budget"], family]
                grid.append([actions[a] for a in cell["actions"].split(";")])
                labels.append(f"{row['budget']}  {family}")
        axis.pcolormesh(grid, cmap=ListedColormap(colors), vmin=0, vmax=2, edgecolor="white", linewidth=.8)
        axis.set_yticks([i + .5 for i in range(6)], labels)
        axis.invert_yaxis()
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        axis.set_title(f"{length} tokens", loc="left", pad=3)
    axes[-1].set_xticks([.5, 5.5, 10.5, 15.5, 21.5], ["1", "6", "11", "16", "22"])
    axes[-1].set_xlabel("Decoder block")
    figure.legend(handles=[Patch(color=c, label=a) for a, c in zip(("keep", "checkpoint", "offload"), colors)],
                  loc="upper right", ncol=3, bbox_to_anchor=(.92, .965), handlelength=1, columnspacing=1)
    figure.subplots_adjust(hspace=.35)
    save(figure, output, "policy_map")


def prediction(gates, output):
    plt = style()
    figure, axes = plt.subplots(1, 2, figsize=(3.45, 1.85))
    for length, color, marker in zip(LENGTHS, (BLUE, ORANGE, GREEN), "os^"):
        rows = [r for b in gates[length]["budgets"] for r in b["rows"] if r["status"] == "passed" and r["unseen_policy_prediction"]]
        for axis, predicted, measured, scale in ((axes[0], "predicted_update_seconds", "measured_update_seconds", 1),
                                                 (axes[1], "predicted_process_peak_bytes", "measured_process_envelope_bytes", GIB)):
            axis.plot([r[measured] / scale for r in rows], [r["prediction"][predicted] / scale for r in rows], marker,
                      color=color, markersize=4, markeredgecolor="white", markeredgewidth=.5, label=f"{length}")
    for axis, name in zip(axes, ("s/update", "GiB")):
        low, high = axis.get_xlim()
        axis.plot([low, high], [low, high], color=INK, linewidth=.7, zorder=0)
        axis.set(xlabel=f"Measured {name}", ylabel=f"Predicted {name}")
        axis.grid(True)
    axes[0].legend(title="Tokens", title_fontsize=7, handletextpad=.1, borderpad=0, loc="upper left")
    figure.subplots_adjust(wspace=.42)
    save(figure, output, "prediction")


def extended_figure(actions, output):
    """Paired speedup of four action families over block checkpointing at each budget."""
    plt = style()
    lengths = sorted({n for n, _ in actions})
    figure, axes = plt.subplots(1, len(lengths), figsize=(7.1, 2.1), sharey=True, squeeze=False)
    families = (("CORE", "score checkpoint", GREEN, "^"), ("REPLAY", "light replay", BLUE, "o"),
                ("JOINT", "mixed with offload", "#6a4ce2", "D"), ("ASYNC", "async offload", ORANGE, "s"))
    for axis, length in zip(axes[0], lengths):
        axis.axhline(1, color=INK, linewidth=.8, linestyle="--")
        for k, (family, label, color, marker) in enumerate(families):
            points = [(i + (k - 1.5) * .08, paired_ratio(actions[length, b]["BLOCK"], actions[length, b][family]))
                      for i, b in enumerate(BUDGETS) if complete(actions[length, b].get(family))]
            if points:
                x, r = [p[0] for p in points], [p[1] for p in points]
                axis.errorbar(x, [v[0] for v in r], yerr=[[v[0] - v[1] for v in r], [v[2] - v[0] for v in r]], color=color,
                              marker=marker, markersize=4.5, markeredgecolor="white", markeredgewidth=.6, elinewidth=1,
                              capsize=0, label=label)
        axis.set_xticks(range(len(BUDGETS)), BUDGETS)
        axis.set_xlim(-.4, len(BUDGETS) - .6)
        axis.set_title(f"{length} tokens", loc="left")
        axis.grid(axis="y")
    axes[0][0].set_ylabel("Speedup over\nblock checkpointing")
    axes[0][0].set_ylim(0, 1.4)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(.5, 1.1))
    figure.subplots_adjust(wspace=.12)
    save(figure, output, "actions")


def memory_timeline(payloads, directory, output):
    plt = style()
    windows = json.loads(payloads[f"{directory}/inventory.json"])["diagnostics"]["windows"]
    figure, axes = plt.subplots(1, 2, figsize=(3.45, 1.75), sharey=True)
    for axis, window in zip(axes, windows):
        with gzip.open(io.BytesIO(payloads[f"{directory}/{window['name']}_requested_timeline.jsonl.gz"]), "rt") as stream:
            rows = [json.loads(line) for line in stream]
        rows = rows[::max(1, len(rows) // 4000)]
        x = [r["event_index"] / 1000 for r in rows]
        axis.plot(x, [r["reserved_bytes"] / GIB for r in rows], color=ORANGE, linewidth=1.2, label="reserved")
        axis.plot(x, [r["live_requested_bytes"] / GIB for r in rows], color=BLUE, linewidth=.8, label="live")
        axis.set_title({"startup": "Startup, first update", "steady_state": "Steady state"}[window["name"]], loc="left")
        axis.set_xlabel("Event (thousands)")
        axis.set_ylim(0)
        axis.grid(axis="y")
    axes[0].set_ylabel("GPU memory (GiB)")
    axes[1].legend(loc="lower right")
    figure.subplots_adjust(wspace=.1)
    save(figure, output, "memory_timeline")


def transfers(payloads, directory, output):
    plt = style()
    import numpy as np
    costs, samples = (json.loads(payloads[f"{directory}/{n}.json"]) for n in ("cost_table", "isolated_samples"))
    events = [r for r in json.loads(payloads[f"{directory}/training_offload/activation_transfer_events.json"]) if r["update"] > 5]
    figure, axes = plt.subplots(1, 2, figsize=(3.45, 1.85), sharey=True)
    for axis, direction, title in zip(axes, ("D2H", "H2D"), ("GPU to host", "Host to GPU")):
        sizes = costs["sizes_bytes"]
        groups = [1000 * np.asarray([r["blocking_seconds"] for r in samples if (r["direction"], r["bytes"]) == (direction, s)]) for s in sizes]
        x, middle = np.asarray(sizes) / 2**20, np.asarray([np.median(g) for g in groups])
        spread = [middle - [np.quantile(g, .1) for g in groups], [np.quantile(g, .9) for g in groups] - middle]
        fit = costs["isolated_fits"][direction]["model"]
        axis.plot(x, [1000 * (fit["latency_seconds"] + fit["seconds_per_byte"] * s) for s in sizes], "--", color=INK, linewidth=.8, label="fit")
        axis.errorbar(x, middle, yerr=spread, fmt="o", color=BLUE, markersize=3.5, elinewidth=1, label="isolated")
        seen = [(s, [1000 * r["blocking_seconds"] for r in events if (r["direction"], r["bytes"]) == (direction, s)]) for s in sizes]
        seen = [(s / 2**20, statistics.median(g)) for s, g in seen if g]
        axis.plot(*zip(*seen), "x", color=ORANGE, markersize=5, markeredgewidth=1.3, label="in training")
        axis.set(xscale="log", yscale="log", xlabel="Copy size (MiB)")
        axis.set_title(title, loc="left")
        axis.grid(True)
    axes[0].set_ylabel("Time (ms)")
    axes[0].legend(loc="upper left", borderpad=0, handletextpad=.4)
    figure.subplots_adjust(wspace=.1)
    save(figure, output, "blocking_transfers")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results/regenerated")
    parser.add_argument("--main-only", action="store_true", help="Only the main comparison figure")
    parser.add_argument("--verify-only", action="store_true", help="Check hashes and recorded values, draw nothing")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    verify_bundle(bundle, members=args.verify_only)
    results = Results(bundle)
    primary, layouts = results.primary(), results.layouts()
    results.check(primary, layouts)
    repeated = results.replication()
    print(f"{len(results.processes)} recorded processes verified; all stored medians and ratios reproduced")
    if args.verify_only:
        return
    figures = args.output / "Figures"
    main_figure(primary, figures)
    if not args.main_only:
        memory = "artifacts/profiles/wp02_10708540/matrix/rep0_diagnostic"
        copies = "artifacts/profiles/wp04_transfer_10709456"
        setup = "artifacts/final_studies/ablations_11393953/setup_accounting.json"
        gates = {n: str(Path(results.studies[f"primary_seq{n}"]["final_runs_source"]).parent.parent / "matched/wp05_gpu/G05.json") for n in LENGTHS}
        payloads = load_members(bundle, [setup, *gates.values(), f"{memory}/inventory.json",
            *(f"{memory}/{w}_requested_timeline.jsonl.gz" for w in ("startup", "steady_state")),
            *(f"{copies}/{n}.json" for n in ("cost_table", "isolated_samples", "training_offload/activation_transfer_events"))])
        tables(results, primary, layouts, json.loads(payloads[setup])["roles"], args.output / "tables")
        policy_map(results, primary, figures)
        prediction({n: json.loads(payloads[p]) for n, p in gates.items()}, figures)
        memory_timeline(payloads, memory, figures)
        transfers(payloads, copies, figures)
        replication_table(primary, repeated, args.output / "tables")
        if results.extended:
            actions, copies_ = results.extended_actions(), results.extended_copies()
            extended_tables(actions, copies_, args.output / "tables")
            extended_figure(actions, figures)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
