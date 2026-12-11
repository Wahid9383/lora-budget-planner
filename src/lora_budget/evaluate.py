"""GSM8K generation accuracy and WikiText-2 perplexity of a trained adapter."""

import argparse
import contextlib
import json
import math
from pathlib import Path

from .config import ROOT, configure_cache, load_config, run_description
from .io import file_sha256, fingerprint, read_json, utc_now, write_json
from .quality_metrics import accuracy_summary, extract_answer, nll_summary, score_answer, window_plan


def autocast(cfg):
    import torch
    precision = cfg["model"]["precision"]
    return (torch.autocast("cuda", dtype={"fp16": torch.float16, "bf16": torch.bfloat16}[precision])
            if precision != "fp32" else contextlib.nullcontext())


def generation(model, tokenizer, cfg, records, settings, output):
    import torch
    all_rows = []
    settings = settings["generation"]
    batch_size = settings["batch_size"]
    tokenizer.padding_side = "left"
    with torch.inference_mode():
        for offset in range(0, len(records), batch_size):
            batch = records[offset:offset+batch_size]
            eligible = [r for r in batch if len(r["input_ids"])+settings["max_new_tokens"] <= settings["context_length"]]
            answers = {}
            if eligible:
                encoded = tokenizer.pad({"input_ids": [r["input_ids"] for r in eligible]}, padding=True,
                                        return_attention_mask=True, return_tensors="pt").to("cuda")
                with autocast(cfg):
                    generated = model.generate(**encoded, do_sample=False, num_beams=1,
                        max_new_tokens=settings["max_new_tokens"], use_cache=True,
                        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
                sequences = generated[:, encoded["input_ids"].shape[1]:].cpu().tolist()
                del generated, encoded
                for row, tokens in zip(eligible, sequences):
                    has_eos = tokenizer.eos_token_id in tokens
                    if has_eos:
                        tokens = tokens[:tokens.index(tokenizer.eos_token_id)+1]
                    answers[row["row_id"]] = {"text": tokenizer.decode(tokens, skip_special_tokens=True),
                        "generated_token_ids": tokens,
                        "truncated": not has_eos and len(tokens) >= settings["max_new_tokens"]}
            rows = []
            for record in batch:
                answer = answers.get(record["row_id"], {"text": "", "generated_token_ids": [], "truncated": False})
                limited = record["row_id"] not in answers
                scored = score_answer(answer["text"], record["reference"], answer["truncated"], limited)
                rows.append({**record, **answer, **scored, "prompt_tokens": len(record["input_ids"])})
            write_json(output / "generations" / f"batch_{offset//batch_size:04d}.json", rows)
            all_rows.extend(rows)
            write_json(output / "progress.json", {"phase": "GSM8K", "completed_examples": len(all_rows),
                "total_examples": len(records), "at": utc_now()})
            print(f"GSM8K {len(all_rows)}/{len(records)}", flush=True)
    if [row["row_id"] for row in all_rows] != [row["row_id"] for row in records]:
        raise RuntimeError("Generation IDs or order differ from frozen inputs")
    return {**accuracy_summary(all_rows), "ordered_example_ids_sha256": fingerprint([r["row_id"] for r in all_rows]),
            "generated_tokens_including_eos": sum(len(r["generated_token_ids"]) for r in all_rows)}


def perplexity(model, cfg, tokens, settings, output):
    import torch
    from .train import token_nll

    context, stride = (settings["perplexity"][k] for k in ("context_length", "stride"))
    windows = []
    with torch.inference_mode(), (output / "nll_windows.jsonl").open("x") as stream:
        for begin, end, score_begin in window_plan(len(tokens), context, stride):
            inputs = torch.tensor(tokens[begin:end].copy(), device="cuda", dtype=torch.long).unsqueeze(0)
            labels = inputs.clone()
            labels[:, :score_begin-begin] = -100
            count = int((labels[:, 1:] != -100).sum().item())
            with autocast(cfg):
                logits = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False).logits
                nll = float(token_nll(logits, labels).cpu())
            del logits, labels, inputs
            row = {"begin": begin, "end": end, "score_begin": score_begin, "scored_tokens": count, "nll_sum": nll}
            if not math.isfinite(nll) or count != end-score_begin:
                raise RuntimeError("Nonfinite NLL or incorrectly masked shifted window")
            windows.append(row)
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            stream.flush()
            if len(windows) % 50 == 0:
                write_json(output / "progress.json", {"phase": "WikiText-2", "windows": len(windows),
                    "scored_tokens": end-1, "total_tokens": len(tokens)-1, "at": utc_now()})
    return nll_summary(windows, len(tokens))


def prepare_inputs(cfg, settings, files, output):
    """Render the prompts of the held-out and test questions and tokenize both corpora."""
    import numpy as np
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from .data import local_inputs, split_ids

    local, _ = local_inputs(cfg)
    tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True, use_fast=True)

    def rows(dataset, split):
        return [row for name, path in files[dataset].items() if f"/{split}-" in name
                for row in pq.read_table(path).to_pylist()]

    output = Path(output)
    output.mkdir(parents=True)
    for split, source in (("validation", "train"), ("test", "test")):
        questions = rows("openai/gsm8k", source)
        ids = (split_ids(len(questions), cfg["data"]["validation_examples"], cfg["seed"])[1]
               if split == "validation" else range(len(questions)))
        records = []
        for index in ids:
            row = questions[index]
            if extract_answer(row["answer"]) is None:
                raise ValueError("The answer rule rejects a dataset reference")
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["question"] + settings["generation"]["prompt_suffix"]}],
                tokenize=False, add_generation_prompt=True)
            records.append({"row_id": index, "question": row["question"], "reference": row["answer"],
                            "rendered_prompt": prompt,
                            "input_ids": tokenizer(prompt, add_special_tokens=False)["input_ids"]})
        if len(records) != settings["expected_examples"][split]:
            raise RuntimeError("Unexpected GSM8K example count")
        write_json(output / f"gsm8k_{split}.json", records)
        corpus = "\n\n".join(row["text"] for row in rows("Salesforce/wikitext", split))
        tokens = [tokenizer.bos_token_id] + tokenizer(corpus, add_special_tokens=False, truncation=False)["input_ids"]
        np.save(output / f"wikitext_{split}.npy", np.asarray(tokens, dtype=np.int64), allow_pickle=False)


def run(cfg, settings, inputs, checkpoint, split, output, smoke=False):
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from .data import local_inputs
    from .environment import hardware_snapshot, probe_torch
    from .memory import ProcessSampler, allocator_metrics, enforce_budget, validate_envelope
    from .model import load_model, parameter_digest, seed_everything

    inputs, output = Path(inputs), Path(output)
    output.mkdir(parents=True)
    write_json(output / "run_manifest.json", run_description(cfg, "evaluate", created_at=utc_now(), settings=settings,
        checkpoint=str(checkpoint), checkpoint_sha256=file_sha256(checkpoint), split=split, smoke=smoke))
    sampler = None
    try:
        budget = enforce_budget(cfg)
        write_json(output / "environment.json", {"hardware": hardware_snapshot(), "runtime": probe_torch()})
        sampler = ProcessSampler(budget["device_uuid"]).start()
        seed_everything(cfg["seed"])
        model, _ = load_model(cfg)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if parameters.keys() != payload["adapters"].keys() or parameter_digest(model) != payload["frozen_digest"]:
            raise ValueError("The checkpoint belongs to another model or adapter configuration")
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(payload["adapters"][name])
        del payload, parameters
        model.to("cuda").eval()
        adapters = parameter_digest(model, True)
        local, _ = local_inputs(cfg)
        tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True, use_fast=True)
        expected = settings["tokenizer_special_ids"]
        if {name: getattr(tokenizer, name) for name in expected} != expected:
            raise ValueError("Tokenizer special tokens changed")
        records = read_json(inputs / f"gsm8k_{split}.json")
        tokens = np.load(inputs / f"wikitext_{split}.npy", allow_pickle=False)
        if smoke:
            records, tokens = records[:16], tokens[:8193]
        gsm = generation(model, tokenizer, cfg, records, settings, output)
        ppl = perplexity(model, cfg, tokens, settings, output)
        memory = allocator_metrics()
        sampler.close()
        sampling = sampler.summary()
        checks = {"all_examples_scored": gsm["examples"] == len(records),
                  "all_corpus_tokens_scored_once": ppl["scored_tokens"] == len(tokens) - 1,
                  "adapter_unchanged": parameter_digest(model, True) == adapters,
                  "memory_envelope": validate_envelope(cfg, memory, sampling)["passed"]}
        result = {"status": "passed" if all(checks.values()) else "failed", "checks": checks, "split": split,
                  "adapters_sha256": adapters, "GSM8K": gsm, "WikiText_2": ppl, "memory": memory,
                  "completed_at": utc_now(), "smoke": smoke}
        write_json(output / "summary.json", result)
        if result["status"] != "passed":
            raise RuntimeError(f"Evaluation checks failed: {checks}")
        return result
    finally:
        if sampler and not sampler.stop_event.is_set():
            sampler.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/seq512.yaml"))
    parser.add_argument("--settings", default=str(ROOT / "configs/evaluation.json"))
    parser.add_argument("--inputs", default=str(ROOT / "artifacts/data/evaluation"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--smoke", action="store_true", help="Only 16 questions and 8193 WikiText tokens")
    args = parser.parse_args()
    cfg = load_config(args.config, resolved=True)
    configure_cache(cfg)
    run(cfg, read_json(args.settings), args.inputs, args.checkpoint, args.split, args.output, args.smoke)


if __name__ == "__main__":
    main()
