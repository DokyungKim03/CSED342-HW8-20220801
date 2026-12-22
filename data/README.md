# Course dataset

The supplied TinyStories subset uses the fixed HW8 byte-level BPE tokenizer (512 tokens).
The tokenizer was trained on the training split only. The original text and train/validation/test split membership are unchanged.

| Split | Original bytes | BPE tokens |
| --- | ---: | ---: |
| Train | 8,054,011 | 3,457,246 |
| Validation | 262,104 | 112,494 |
| Test | 262,016 | 112,084 |

The prepared `tinystories_bpe/` directory contains `train.pt`, `val.pt`, `test.pt`, `metadata.json`, and `tokenizer.json`. Token IDs are in `[0, 511]`. Use the supplied files unchanged; no tokenizer training or preprocessing is required.

Source: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). The official HW8 subset was selected before BPE encoding. Its byte-level BPE tokenizer has 256 base byte IDs and 256 learned merge IDs.
