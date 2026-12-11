# Model and datasets

Weights and examples are downloaded from their providers and are not included
here. Their own terms apply.

| Input | Source | Revision |
| --- | --- | --- |
| Model, tokenizer | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | `fe8a4ea1ffedaf415f4da2f062534de366a451e6` |
| Training, accuracy | `openai/gsm8k`, `main` | `740312add88f781978c0658806c59bc2815b9866` |
| Perplexity | `Salesforce/wikitext`, `wikitext-2-raw-v1` | `b08601e04326c79dfdd32d625aee71d232d685c3` |

`scripts/prepare_inputs.py` downloads these revisions, checks the dataset file
hashes, and writes the prepared inputs to `artifacts/data/`.

**Training data.** A shuffle with seed 42 splits the 7,473 GSM8K training examples
into 6,973 for training and 500 for validation. Each example is rendered with the
model's chat template. Only the answer and its end token are supervised. Examples
are concatenated and cut into blocks of 512, 1024 or 2048 tokens; the first label
of a block is masked and the incomplete last block is dropped.

| Block length | Blocks | Supervised tokens | SHA-256 of `blocks.npz` |
| ---: | ---: | ---: | --- |
| 512 | 2,903 | 911,379 | `764743403133428f7cf0ca826ebc0e895ec601caaa06965a556069399bfde068` |
| 1024 | 1,451 | 912,060 | `8a6e22d86c62ee3ddbceccc108f9a2ef2b13843328480f055cdb080bfbd73218` |
| 2048 | 725 | 911,751 | `0abb0ed535834ae989a3fcb6f30b901ded52aa380c0660a294a143111554e879` |

**Evaluation.** Accuracy uses the 1,319 GSM8K test questions with greedy decoding
and at most 512 new tokens. An answer counts only if its last `####` line holds
the correct number; malformed and truncated answers count as wrong. Perplexity
uses windows of 2,048 tokens with stride 512 and scores every token once.
