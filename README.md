# CSED342 HW8 — Implementing a GPT Language Model

**POSTECH | CSED342 Artificial Intelligence | Fall 2026**  
**Instructor:** Prof. Hwanjo Yu  
**Contact:** Seokho Youn ([kai0920@postech.ac.kr](mailto:kai0920@postech.ac.kr))  
**Assignment:** [assign8.pdf](assign8.pdf)  
**Important:** Please note that the assignment deadline is December 26, 2026.  
**Deadline:** December 26, 2026, 23:59 KST  
**Submission:** Your public GitHub repository URL **and** final report PDF on PLMS.

Implement a small GPT language model based on a decoder-only Transformer. Problems 1 and 2 are worth 100 points in total. Problem 3 is optional and offers up to 20 additional points.

## Results

The table below reports full-run evaluation results on the official TinyStories BPE-512 splits (context length 128, batch size 16, 5,000 training steps). The same table is included in the final report.

| Model | Validation PPL ↓ | Test PPL ↓ | Parameters |
| :--- | ---: | ---: | ---: |
| Baseline (Problem 2) | 8.1770 | 8.0394 | 4,902,400 |
| Refined — 8L GQA + Modern Stack, LR 1e-3 (Problem 3) | **4.9454** | **4.9162** | 4,985,600 |

**Report:** [Final report PDF](report/final_report.pdf)

**Checkpoints:**
- **Baseline (Problem 2):** [runs/baseline/best.pt](runs/baseline/best.pt)
- **Best Refined (Problem 3):** [runs/exp5a_8l_lr1e3/best.pt](runs/exp5a_8l_lr1e3/best.pt)

### PPL (Perplexity)

Perplexity (PPL) is a common evaluation metric for language models, including LLMs. At each position, the model predicts a probability distribution over the next token. We use the probability of the actual next token to evaluate the prediction. A token may represent a byte or a sequence of bytes under the provided BPE tokenizer.

Let $N$ be the number of evaluated tokens and $p_i$ the probability assigned to the correct next token at position $i$, given the preceding tokens in the evaluation text.

$$
\mathcal{L}_{\mathrm{CE}}=-\frac{1}{N}\sum_{i=1}^{N}\log p_i,\qquad
\mathrm{PPL}=e^{\mathcal{L}_{\mathrm{CE}}}
$$

If every correct token receives probability 0.5, PPL is 2; if each receives 0.25, PPL is 4. **Lower PPL is better** on the same dataset and tokenizer. The evaluation script calculates PPL automatically.

## Grading

| Component | Points |
| :--- | ---: |
| Problem 1: Understanding Transformer | 30 |
| Problem 2 Part A: Model implementation | 50 |
| Problem 2 Part B: Training and evaluation | 20 |
| **Total (required)** | **100** |
| Problem 3: Further improvements (optional) | +20 |
| **Maximum including optional work** | **120** |

Problem 3 is optional and assessed qualitatively for up to 20 additional points, as described in Section 4.

## 1. Setup

Clone this repository and move into the project root:

```bash
git clone https://github.com/DokyungKim03/CSED342-HW8-20220801.git
cd CSED342-HW8-20220801
```

Run the remaining commands from the repository root. The prepared TinyStories files and tokenizer are supplied in `data/tinystories_bpe/`. No separate download or preprocessing is needed.

```bash
conda create -n hw8 python=3.12 -y
conda activate hw8
python -m pip install -r requirements.txt
```

For the CSE cluster, use `python -m pip install -r requirements-cluster.txt` instead. All experiments in this repository were run locally on an NVIDIA GeForce RTX 4060 Ti (8GB VRAM) with Python 3.12 and PyTorch (CUDA 12.6).

### Provided model and data

The course uses a byte-level BPE tokenizer with a fixed vocabulary of **512** tokens. It was trained on the TinyStories training split only; the same tokenizer is used on the validation and test splits. A token can contain one or more bytes. The prepared data and tokenizer require no additional packages or preprocessing.

| Setting | Value |
| :--- | :--- |
| Transformer blocks | 6 |
| Embedding size | 256 |
| Attention heads | 8 |
| Context length | 128 tokens |
| Vocabulary size | 512 |
| Baseline parameters | 4,902,400 |
| Batch size / training steps | 16 / 5,000 |

## 2. Implement the model (Problem 2 Part A)

The five TODO regions (`2a`–`2e`) are implemented in `model.py` without using prebuilt attention or Transformer modules:

| TODO | Task | Points |
| :--- | :--- | ---: |
| 2a | Masked multi-head attention | 20 |
| 2b | Transformer block (Add & Norm) | 10 |
| 2c | GPT forward (embedding, blocks, final linear layer) | 10 |
| 2d | Next-token cross-entropy loss | 5 |
| 2e | Text generation | 5 |

Run the unit test suite (8/8 tests pass):

```bash
python -m unittest discover -s tests -v
```

## 3. Train, evaluate, and generate (Problem 2 Part B)

Reproduction commands for the baseline model (batch size 16, 5,000 steps, default `configs/small.json`):

```bash
python train.py --out runs/baseline --device auto
python evaluate.py --checkpoint runs/baseline/best.pt --split val
python evaluate.py --checkpoint runs/baseline/best.pt --split test
python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time"
```

## 4. Further improvements (Problem 3 — optional, up to 20 points)

All Problem 3 experiments are implemented in `model_refined.py` and configured via `model_refined_config.py` (keeping `model.py` unchanged), strictly respecting the 5M parameter limit, `vocab_size=512`, `block_size=128`, and the exact same training budget (**5,000 steps, batch size 16, seed 2026**) for a fair comparison against the baseline.

### Reproduction commands (Best Refined Model — Exp 5a-1)

Ensure `model_refined_config.py` is set to the final Exp 5a-1 configuration (`n_layer=8`, `n_head=8`, `n_kv_head=2`, `n_embd=256`, `ffn_hidden=576`, `dropout=0.0`, `pre_norm=True`, `norm_type="rmsnorm"`, `use_rope=True`, `use_bias=False`, `mlp_type="swiglu"`, `qk_norm=True`), then run:

```bash
python train.py --module model_refined --config configs/refined_5k.json --out runs/exp5a_8l_lr1e3 --device auto
python evaluate.py --checkpoint runs/exp5a_8l_lr1e3/best.pt --split val
python evaluate.py --checkpoint runs/exp5a_8l_lr1e3/best.pt --split test
python sample.py --checkpoint runs/exp5a_8l_lr1e3/best.pt --prompt "Once upon a time"
```

### Ablation study results

| Method / change (optional) | Validation PPL ↓ | Parameters |
| :--- | ---: | ---: |
| Baseline (Problem 2: 6L Post-LN, WPE, GELU, Dropout 0.1, LR 3e-4) | 8.1770 | 4,902,400 |
| Exp 1: Pre-LN + final LayerNorm (`ln_f`) | 6.8586 | 4,902,912 |
| Exp 2: + RMSNorm, RoPE (no WPE), bias-free Linear layers | 6.1294 | 4,852,992 |
| Exp 3: + SwiGLU FFN (`hidden=704`) + QK-Norm | 5.4621 | 4,951,680 |
| Exp 4a: + Dropout `0.0` (6L MHA, LR 3e-4) | 5.2269 | 4,951,680 |
| Exp 4b: 8L GQA (`8q/2kv`, `hidden=576`), Dropout `0.0`, LR 3e-4 | 5.2177 | 4,985,600 |
| **Exp 5a-1 (Best): 8L GQA + `configs/refined_5k.json` (LR 1.0e-3, warmup 150)** | **4.9454** | **4,985,600** |
| Exp 5a-2: 8L GQA + LR 1.5e-3 (overshooting / depth sensitivity) | 5.0112 | 4,985,600 |
| Exp 5a-3: 6L MHA + `configs/refined_5k.json` (LR 1.0e-3, warmup 150) | 4.9973 | 4,951,680 |
| Exp 5a-4: 6L MHA + LR 1.5e-3 | 5.0016 | 4,951,680 |

### Summary of methods and findings

- **Pre-LN + final LayerNorm (Exp 1, −1.3184 PPL):** Moving normalization to the input of each sublayer keeps the residual stream clean, improving gradient flow and accelerating convergence within 5,000 steps.
- **RMSNorm + RoPE + bias-free projections (Exp 2, −0.7292 PPL):** Replacing learned absolute positional embeddings (`wpe`) with Rotary Position Embeddings (RoPE) and switching to RMSNorm improved generalization while freeing ~50k parameters.
- **SwiGLU + QK-Norm (Exp 3, −0.6673 PPL):** Reinvesting the freed budget into a gated SwiGLU FFN (`hidden=704`) increased representational capacity, while QK-Norm stabilized attention logits.
- **Removing Dropout (Exp 4a, −0.2352 PPL):** Because 5,000 steps at batch size 16 covers only ~2.96 epochs (underfitting regime, with validation loss remaining below training loss), removing dropout accelerated learning without overfitting.
- **Depth vs. Width via GQA and LR scaling (Exp 4b & 5a):** Reallocating KV-projection parameters via Grouped-Query Attention (8 query / 2 KV heads) allowed deepening the model from 6 to 8 layers under 5M parameters. Under the conservative baseline LR (`3e-4`), 8L GQA barely outperformed 6L MHA (`5.2177` vs. `5.2269`). Raising peak LR to `1.0e-3` unlocked the deeper model's advantage, reaching **4.9454 Val PPL** and **4.9162 Test PPL** (−39.5% Val PPL vs. baseline, `0.9828` Test BPB). Pushing LR further to `1.5e-3` degraded both models, with the deeper 8L model proving more sensitive (`+0.0658` vs. `+0.0043` for 6L).

### References

- Vaswani et al. (2017), *Attention Is All You Need* (Transformer)
- Xiong et al. (2020), *On Layer Normalization in the Transformer Architecture* (Pre-LN)
- Zhang & Sennrich (2019), *Root Mean Square Layer Normalization* (RMSNorm)
- Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding* (RoPE)
- Shazeer (2020), *GLU Variants Improve Transformer* (SwiGLU)
- Dehghani et al. (2023), *Scaling Vision Transformers to 22 Billion Parameters* (QK-Norm)
- Ainslie et al. (2023), *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (GQA)

## 5. Submit

Prepare one report covering Problems 1 and 2; a paper template is not required. The main text must not exceed 8 pages, excluding references. Add Problem 3 only if attempted.

Suggested sections: Problem 1 answers, Problem 2 implementation and test results, training/evaluation results and generated text, optional methods and results (if attempted), references if used.

Your public GitHub repository should contain your completed code, the result table and reproduction commands in this README, `report/final_report.pdf`, and your best checkpoint (`best.pt`). If you attempt Problem 3, include the corresponding code and settings. Keep the repository public throughout grading.

Keep all provided files and directories. You do not need to manually remove training outputs or cache files before committing. The provided `.gitignore` excludes unnecessary files while retaining `best.pt` in each run directory under `runs/`.

Submit **both your GitHub URL and final report PDF to PLMS** by December 26, 2026, 23:59 KST. The PDF must match the report in GitHub. Submissions up to 24 hours late receive a 50% penalty; submissions after December 27, 2026, 23:59 KST are not accepted.

Do not commit credentials or duplicate datasets.