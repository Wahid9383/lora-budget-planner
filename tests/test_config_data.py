import copy

import numpy as np
import pytest

from lora_budget.config import ROOT, load_config, write_config
from lora_budget.data import encode_example, pack_examples, split_ids
from lora_budget.memory import canonical_gpu_uuid


def test_unresolved_training_configuration_is_rejected():
    with pytest.raises(ValueError, match="Resolve"):
        load_config(ROOT / "configs/project.yaml", resolved=True)


def test_zero_and_unknown_limits_are_rejected(tmp_path):
    cfg = load_config(ROOT / "configs/project.yaml")
    cfg["train"]["budget_total_bytes"] = 0
    write_config(tmp_path / "bad.yaml", cfg)
    with pytest.raises(ValueError, match="positive"):
        load_config(tmp_path / "bad.yaml")
    cfg["train"].pop("budget_total_bytes")
    write_config(tmp_path / "bad.yaml", cfg)
    with pytest.raises(ValueError, match="Missing or unknown"):
        load_config(tmp_path / "bad.yaml")


def test_split_is_deterministic_disjoint_and_complete():
    train, val = split_ids(7473, 500, 42)
    assert len(train) == 6973 and len(val) == 500
    assert not set(train).intersection(val)
    assert set(train + val) == set(range(7473))
    assert (train, val) == split_ids(7473, 500, 42)


def test_pack_preserves_mask_and_records_boundary_and_tail_losses():
    examples = [(4, {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, 3, 4, 5]}),
                (9, {"input_ids": [6, 7, 8, 9], "labels": [-100, 7, 8, 9]})]
    ids, labels, stats = pack_examples(examples, 4)
    np.testing.assert_array_equal(ids, [[1, 2, 3, 4], [5, 6, 7, 8]])
    np.testing.assert_array_equal(labels, [[-100, -100, 3, 4], [-100, -100, 7, 8]])
    assert stats["targets_lost_at_block_starts"] == 1
    assert stats["dropped_tail_tokens"] == 1 and stats["dropped_tail_targets"] == 1
    assert stats["supervised_target_tokens"] == 4


class CharacterTokenizer:
    eos_token = "~"
    eos_token_id = ord("~")

    def apply_chat_template(self, messages, **kwargs):
        return "USER:" + messages[0]["content"] + "~ASSISTANT:" + messages[1]["content"] + "~\n"

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(x) for x in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_answer_mask_uses_full_render_spans_including_eos():
    result = encode_example(CharacterTokenizer(), "Answer is 42?", "work #### 42")
    supervised = "".join(chr(i) for i in result["labels"] if i != -100)
    assert supervised == "work #### 42~"
    assert result["input_ids"][-1] == ord("~")
    assert all(i == -100 for i in result["labels"][:result["answer_char_span"][0]])


def test_boundary_crossing_token_is_rejected():
    class Crossing(CharacterTokenizer):
        def __call__(self, text, **kwargs):
            result = super().__call__(text, **kwargs)
            boundary = text.index("ASSISTANT:") + len("ASSISTANT:")
            result["offset_mapping"][boundary - 1] = (boundary - 1, boundary + 1)
            return result
    with pytest.raises(ValueError, match="straddles"):
        encode_example(Crossing(), "question", "answer")


def test_cuda_uuid_normalization_preserves_exact_device_identity():
    value = "63e5361c-eaf5-8796-4deb-4aad0ad9416d"
    assert canonical_gpu_uuid(value) == "GPU-" + value
    assert canonical_gpu_uuid("GPU-" + value) == "GPU-" + value
    with pytest.raises(ValueError):
        canonical_gpu_uuid("0")
