"""Deterministic, assistant-only GSM8K packing using full-render token offsets."""

import random
from pathlib import Path

import numpy as np

from .config import ROOT
from .io import file_sha256, fingerprint, read_json, write_json


def split_ids(size, validation_examples, seed):
    if not 0 < validation_examples < size:
        raise ValueError("Validation size must leave nonempty training data")
    ids = list(range(size))
    random.Random(seed).shuffle(ids)
    return ids[validation_examples:], ids[:validation_examples]


def encode_example(tokenizer, question, answer):
    """Derive character spans from the template, then tokenize the full string once.

    The sentinel checks the template's insertion contract; it is never tokenized.
    A token crossing a supervision boundary is rejected, not guessed from the
    length of a separately tokenized prompt. Terminal answer EOS is supervised.
    """
    marker = "BFAP_ASSISTANT_SPAN_9d157c360bdd"
    if marker in question or marker in answer:
        raise ValueError("Reserved span marker appears in example")
    messages = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    marked = tokenizer.apply_chat_template(
        [messages[0], {"role": "assistant", "content": marker}], tokenize=False,
        add_generation_prompt=False)
    if marked.count(marker) != 1:
        raise ValueError("Template does not preserve a single assistant insertion")
    prefix, suffix = marked.split(marker)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if rendered != prefix + answer + suffix:
        raise ValueError("Template transforms assistant content; explicit span implementation required")
    eos = tokenizer.eos_token
    if not eos or not suffix.startswith(eos):
        raise ValueError("Expected an immediate assistant EOS in pinned template")
    start, end = len(prefix), len(prefix) + len(answer) + len(eos)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids, labels, offsets = [], [], []
    for token, (a, b) in zip(encoded["input_ids"], encoded["offset_mapping"]):
        if a >= end:
            break  # Trim template whitespace after the answer EOS.
        if a == b:
            raise ValueError("Unexpected zero-width token in full-render offset mapping")
        if a < start < b or a < end < b:
            raise ValueError("Token straddles an answer boundary; cannot supervise a partial token")
        supervised = start <= a < b <= end
        ids.append(token)
        labels.append(token if supervised else -100)
        offsets.append([a, b])
    if not ids or ids[-1] != tokenizer.eos_token_id or labels[-1] != tokenizer.eos_token_id:
        raise ValueError("Answer EOS is missing or not supervised")
    if not any(value != -100 for value in labels[:-1]):
        raise ValueError("Example contains no answer tokens")
    return {"input_ids": ids, "labels": labels, "rendered": rendered[:end],
            "offset_mapping": offsets, "answer_char_span": [start, end]}


def pack_examples(examples, sequence_length):
    all_ids, all_labels, spans = [], [], []
    for row_id, example in examples:
        start = len(all_ids)
        all_ids.extend(example["input_ids"])
        all_labels.extend(example["labels"])
        spans.append({"row_id": row_id, "token_start": start, "token_stop": len(all_ids)})
    full = len(all_ids) // sequence_length
    if not full:
        raise ValueError("Not enough tokens to create a complete block")
    stop = full * sequence_length
    inputs = np.asarray(all_ids[:stop], dtype=np.int64).reshape(full, sequence_length)
    labels = np.asarray(all_labels[:stop], dtype=np.int64).reshape(full, sequence_length)
    boundary_targets = int(np.count_nonzero(labels[:, 0] != -100))
    labels[:, 0] = -100  # A block cannot predict its first token from preceding context.
    stats = {"source_tokens": len(all_ids), "forward_tokens": stop,
             "supervised_target_tokens": int(np.count_nonzero(labels != -100)),
             "targets_lost_at_block_starts": boundary_targets,
             "dropped_tail_tokens": len(all_ids) - stop,
             "dropped_tail_targets": sum(t != -100 for t in all_labels[stop:]),
             "blocks_without_targets": int(np.count_nonzero(np.all(labels == -100, axis=1))),
             "example_token_spans": spans}
    return inputs, labels, stats


def local_inputs(cfg):
    from huggingface_hub import snapshot_download

    model_path = snapshot_download(cfg["model"]["id"], revision=cfg["model"]["revision"],
                                   local_files_only=True, token=False)
    data_path = snapshot_download(cfg["data"]["id"], repo_type="dataset",
                                  revision=cfg["data"]["revision"], local_files_only=True, token=False)
    return Path(model_path), Path(data_path)


def prepare_data(cfg, output):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    for section in ("model", "data"):
        if cfg[section]["revision"] is None:
            raise ValueError(f"Resolve {section}.revision before preparing data")
    output = Path(output)
    if (output / "manifest.json").exists():
        raise FileExistsError(f"Data artifacts already exist: {output}")
    output.mkdir(parents=True, exist_ok=True)
    model_path, data_path = local_inputs(cfg)
    files = sorted(data_path.glob("main/train-*.parquet"))
    if not files:
        raise FileNotFoundError("Download GSM8K main training parquet first")
    dataset = load_dataset("parquet", data_files={"train": [str(p) for p in files]}, split="train")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Verified span masking requires a fast tokenizer")
    train_ids, validation_ids = split_ids(len(dataset), cfg["data"]["validation_examples"], cfg["seed"])
    write_json(output / "split_ids.json", {"seed": cfg["seed"], "train": train_ids,
                                          "validation": validation_ids, "official_test_accessed": False})
    audits = []

    def encoded_rows():
        for row_id in train_ids:
            row = dataset[row_id]
            encoded = encode_example(tokenizer, row["question"], row["answer"])
            if len(audits) < 8:
                audits.append({"row_id": row_id, **encoded,
                               "decoded_supervised": tokenizer.decode(
                                   [i for i in encoded["labels"] if i != -100], skip_special_tokens=False)})
            yield row_id, encoded

    inputs, labels, stats = pack_examples(encoded_rows(), cfg["data"]["sequence_length"])
    np.savez_compressed(output / "blocks.npz", input_ids=inputs, labels=labels)
    block_ids = [fingerprint({"index": i, "input_ids": x.tolist(), "labels": y.tolist()})
                 for i, (x, y) in enumerate(zip(inputs, labels))]
    manifest = {"schema_version": 1, "model": cfg["model"], "dataset": cfg["data"],
                "seed": cfg["seed"], "dataset_rows": len(dataset), "train_examples": len(train_ids),
                "validation_examples": len(validation_ids), "dataset_fingerprint": dataset._fingerprint,
                "source_files": [{"name": p.name, "sha256": file_sha256(p)} for p in files],
                "tokenizer_fingerprint": fingerprint({"vocab": tokenizer.get_vocab(),
                                                       "chat_template": tokenizer.chat_template}),
                "chat_template": tokenizer.chat_template, "num_blocks": len(inputs),
                "block_ids": block_ids, "block_order": list(range(len(inputs))),
                "blocks_sha256": file_sha256(output / "blocks.npz"),
                "ordinary_causal_attention_across_packed_examples": True,
                "official_test_accessed": False, "tail_policy": "drop_incomplete_block", **stats}
    write_json(output / "mask_audit.json", audits)
    write_json(output / "manifest.json", manifest)
    print(f"Prepared {len(inputs)} blocks; {stats['supervised_target_tokens']} supervised targets", flush=True)
    return manifest


def load_blocks(path, cfg):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    if manifest["dataset"] != cfg["data"] or manifest["model"] != cfg["model"] or manifest["seed"] != cfg["seed"]:
        raise ValueError("Packed data fingerprint does not match workload configuration")
    if file_sha256(path / "blocks.npz") != manifest["blocks_sha256"]:
        raise ValueError("Packed block file has changed")
    arrays = np.load(path / "blocks.npz", allow_pickle=False)
    return arrays["input_ids"], arrays["labels"], manifest
