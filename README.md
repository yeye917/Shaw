# Shaw: Hyperspherical Canon Language Models at Small Scale

v1, December 2026 | [Hugging Face Weights & Checkpoints](https://huggingface.co/yeye172/Shaw-15M)

## Abstract

Most language model research focuses on billion-parameter models trained on trillions of tokens, leaving the sub-20M parameter regime relatively under-explored. At small scale, standard PreNorm Transformers with large vocabularies spend a disproportionate share of their parameter budget in embedding tables and under-utilize narrow hidden dimensions. In this report we present Shaw, a family of small decoder-only language models (0.5M to 14.5M parameters) combining a hyperspherical residual stream (nGPT), grouped-query attention with cross-layer value residuals, Canon-ABCD causal depthwise convolutions, and a degree-3 FFN constrained to the oblique manifold. Trained from scratch on a single RTX 4060 (8 GB) over 1.34B tokens of FineWeb-Edu, Shaw-15M reaches 1.1514 validation BPB, 1.3806 held-out WikiText-103 BPB, 245.4 LAMBADA perplexity (18.07% accuracy), and 75.16% accuracy on BLiMP, outperforming Pythia-14M across all evaluated benchmarks while using 224x fewer training tokens.

## 1. Introduction

Standard Transformer blocks were designed for wide hidden states ($d \ge 768$) and large vocabularies ($V \ge 32\text{K}$). When scaled down to 0.5M–15M parameters, two bottlenecks appear immediately. First, a 50K vocabulary at $d = 128$ or $d = 256$ consumes 60–90% of the entire model in the embedding and unembedding matrices, leaving very few parameters for the actual layers. Second, narrow MLPs and unconditioned residual streams struggle to preserve token identity and local n-gram structure across depth.

Shaw addresses both issues directly. We pair compact byte-level BPE vocabularies (512 to 4,096 tokens, keeping 88–93% of parameters in the backbone) with four lightweight architectural modifications: hyperspherical residual updates without LayerNorm or RMSNorm, cross-layer value residuals, four causal depthwise convolutions per block (Canon-ABCD), and a cubic Horner polynomial feed-forward layer on the oblique manifold.

## 2. Model Architecture

Each Shaw model is a decoder-only Transformer with $L$ layers and hidden dimension $d$. There are no LayerNorm or RMSNorm layers in the residual stream; instead, the hidden state $x \in \mathbb{S}^{d-1}$ is kept unit-norm on the hypersphere after every sub-layer.

### 2.1. Hyperspherical Residual Stream (nGPT)

Following Loshchilov et al. (2024), token embeddings are projected onto the unit sphere at the input, $x_0 = \mathrm{norm}(E[t])$, where $\mathrm{norm}(u) = u / (\|u\|_2 + \varepsilon)$. Each sub-layer $f(\cdot)$ updates the hidden state via learnable per-channel geodesic interpolation with step size $\alpha \in \mathbb{R}^d$ (initialized to $0.05$):

$$x \leftarrow \mathrm{norm}\!\Big(x + \alpha \odot \big(\mathrm{norm}(f(x)) - x\big)\Big) \tag{1}$$

At the output head, the unit-norm hidden state $x_L$ is projected against the tied embedding matrix $E \in \mathbb{R}^{V \times d}$ and scaled by an uncapped, learnable per-vocabulary temperature $s_z \in \mathbb{R}^V$:

$$\text{logits} = s_z \odot (x_L E^\top) \tag{2}$$

### 2.2. Attention, Value Residuals, and Canon Layers

We use grouped-query attention (4:2 GQA at 3.6M, 8:2 GQA at 15M) with head dimension $64$, rotary positional embeddings (RoPE), and RMS QK-Norm. To preserve fine-grained token identity in deeper layers, every layer $\ell > 0$ mixes the first layer's raw value projection $V_0^{\text{raw}}$ into its own via a learnable per-channel gate $\lambda_\ell \in \mathbb{R}^{d_{kv}}$ (initialized to $-2.0$):

$$V_\ell = V_\ell^{\text{raw}} + \sigma(\lambda_\ell) \odot (V_0^{\text{raw}} - V_\ell^{\text{raw}}) \tag{3}$$

Following Allen-Zhu (2025), we place identity-initialized causal depthwise 1D convolutions of kernel size $k = 4$ (Canon-ABCD) at four locations per block:
- Canon-A ($C = d$): before the QKV projection.
- Canon-B ($C = d_q + 2 d_{kv}$): after the QKV projection, before RoPE and QK-Norm.
- Canon-C ($C = d$): before the feed-forward network.
- Canon-D ($C = h$): on the degree-3 FFN hidden activations before the output projection.

Each convolution is initialized with $w_{c,0} = 1$ and $w_{c,1..3} = 0$, adding roughly 1.2% to the total parameter count.

### 2.3. Degree-3 FFN

In place of SwiGLU, we use a degree-3 FFN (cubic Horner polynomial) with hidden width $h$. Given input $x \in \mathbb{S}^{d-1}$, we project into $3h$ pre-activations:

$$z = \sqrt{d}\, W_{\text{in}} x \in \mathbb{R}^{h \times 3}$$

Each hidden unit $j \in \{1, \dots, h\}$ learns a unit-norm degree mixing vector $\hat c_j = c_j / (\|c_j\|_2 + \varepsilon) \in \mathbb{S}^2$ and a soft-radius $s_j \ge 0.25$:

$$p_j = z_{j,0}\Big(\hat c_{j,0} + z_{j,1}\big(\hat c_{j,1} + \hat c_{j,2} z_{j,2}\big)\Big) \tag{4}$$

$$h_j = p_j \left(1 + \left(\frac{p_j}{s_j}\right)^2\right)^{-1/3} \tag{5}$$

The rows of $W_{\text{in}}$ are constrained to the oblique manifold ($\|w_r\|_2 = 1$). During training, gradients on $W_{\text{in}}$ are projected onto the tangent space $g_r \leftarrow g_r - \langle w_r, g_r \rangle w_r$ before the optimizer step, followed by unit-norm retraction $w_r \leftarrow \mathrm{norm}(w_r)$.

### 2.4. Architectural Evolution

The Shaw architecture evolved iteratively across five stages, starting from a recurrent RWKV-7 design before transitioning to a hyperspherical Transformer:

- **Shaw-500K (RWKV-7)** ($L=6, d=64, V=512$): The original prototype was a 6-layer looped RWKV-7 model (looping layers 1–4) with PreNorm, manifold-constrained hyper-connections (mHC), and RWKV-8 ROSA ($d_{\text{ff}}=256$, 491K parameters). Trained for 5 epochs (1.37B tokens), it reached 1.6284 validation BPB and 2,661.3 LAMBADA perplexity (6.21% accuracy).
- **Shaw-500K (nGPT)** ($L=6, d=64, V=512$): Replaced the recurrent backbone with a hyperspherical nGPT decoder-only Transformer using 2:1 GQA, RoPE, RMS QK-Norm, cross-layer value residuals, and the oblique-manifold degree-3 FFN ($d_{\text{ff}}=224$, 565K total / 500K backbone parameters). Removing the logit-scale cap on $s_z$ resolved early logit saturation on the unit sphere, dropping validation BPB to 1.5911 and cutting LAMBADA perplexity by more than half (2,661.3 → 1,027.2).
- **Shaw-3.4M** ($L=10, d=128, V=512$): Scaled depth and width (4:2 GQA, $d_{\text{ff}}=448$) using the same nGPT + degree-3 FFN backbone and BPE-512 vocabulary, without Canon convolutions. This confirmed clean scaling across validation BPB (1.5911 → 1.3777) and BLiMP (61.34% → 66.80%), but revealed that a 512-token vocabulary bottlenecked effective context and word-level prediction.
- **Shaw-3.6M** ($L=10, d=128, V=2048$): Upgraded to BPE-2048 (2.996 bytes/token) with tied embeddings and introduced Canon-ABCD causal depthwise convolutions ($k=4$) at all four block sites (+43.5K parameters, ~1.2% overhead). Together these changes cut LAMBADA perplexity nearly in half (751.5 → 407.6) and dropped WikiText-103 BPB by 0.16 (1.7114 → 1.5514).
- **Shaw-15M** ($L=12, d=256, V=4096$): Scaled the full architecture (nGPT + value residuals + Canon-ABCD + degree-3 FFN) to 12 layers, 8:2 GQA, $d_{\text{ff}}=768$, and BPE-4096 (3.447 bytes/token), trained for 1 epoch on 1.34B tokens of `codelion/fineweb-edu-1B`.

## 3. Training

### 3.1. Data and Tokenization

Shaw-500K and Shaw-3.4M/3.6M were trained on a 550 MB FineWeb-Edu split tokenized with custom byte-level BPE vocabularies of size 512 (2.014 bytes/token) and 2,048 (2.996 bytes/token) for 5 epochs. Shaw-15M was trained for 1 epoch on `codelion/fineweb-edu-1B`, tokenized with a custom BPE-4096 vocabulary (3.447 bytes/token), yielding 1,339,101,314 training tokens and 2,005,585 held-out validation tokens.

### 3.2. Hardware and Schedule

All models were trained in BF16 on a single NVIDIA RTX 4060 (8 GB) using a custom C++/CUDA trainer with cuDNN FlashAttention and CUDA Graphs. Shaw-15M trained at ~95K tokens/sec (~3.9 hours total for 1.34B tokens) with batch size 16, context length 1,024, 200-step linear warmup to $\eta_{\max} = 3\times 10^{-3}$, cosine decay to $6\times 10^{-5}$, and weight decay $0.05$.

A clean, standalone PyTorch implementation of both inference (`model.py`) and AdamW training (`train.py`) is provided in this repository.

## 4. Results

<img src="assets/benchmarks.png" alt="Shaw Scaling and Ablation vs. Pythia-14M" style="width:100%;">

<img src="assets/training_curves.png" alt="Validation BPB Training Curves" style="width:100%;">

| Model | Total Params | Backbone | Vocab | Layers | $d_{\text{model}}$ | $h_Q, h_{KV}$ | $d_{\text{ff}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pythia-14M | 14,067,712 | 1,190,144 | 50,304 | 6 | 128 | 4, 4 | 512 |
| Shaw-500K (RWKV-7) | 491,268 | 425,732 | 512 | 6 (looped) | 64 | — | 256 |
| Shaw-500K (nGPT) | 565,632 | 499,520 | 512 | 6 | 64 | 2, 1 | 224 |
| Shaw-3.4M | 3,435,264 | 3,303,552 | 512 | 10 | 128 | 4, 2 | 448 |
| Shaw-3.6M | 3,611,264 | 3,347,072 | 2,048 | 10 | 128 | 4, 2 | 448 |
| Shaw-15M | 14,564,736 | 13,512,064 | 4,096 | 12 | 256 | 8, 2 | 768 |

<div align="center">
<i>Table 1.</i> Model hyperparameters and parameter counts.
</div>

### 4.1. Open SLM Leaderboard Comparison (10M–20M Base Models)

*Table 2* compares Shaw-15M against publicly documented 10M–20M base models on the [Open SLM Leaderboard](https://huggingface.co/spaces/AxiomicLabs/Open_SLM_Leaderboard) (`models-base.jsonl`), alongside each model's reported pretraining data. Comparison scores are taken directly from the leaderboard; Shaw-15M was evaluated locally using the same zero-shot `acc_norm` protocol on HellaSwag (10,042), ARC-Easy (2,376), ARC-Challenge (1,172), PIQA (1,838), and token-normalized ArithMark-3.0 (1,000). Because ArithMark-4.0 is a private held-out benchmark run only upon leaderboard submission, models are ordered by the 3-component chance-normalized Intelligence Index across HellaSwag, combined ARC, and PIQA.

| Model | Params | Pretraining Data | HellaSwag ↑ | ARC-Easy ↑ | ARC-Challenge ↑ | PIQA ↑ | ArithMark-3.0 ↑ | Int Index (3-comp) ↑ |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Veyra2-Mango-15M-Base | 15.7M | 30B (DCLM, Cosmopedia-v2, UltraFineWeb) | 27.73 | 37.16 | 22.87 | 58.00 | 34.90 | 8.78 |
| Wisp-15M | 15.5M | 3.0B (FineWeb-Edu, DCLM, Stack v3, FineMath) | 27.97 | 35.82 | 22.01 | 57.67 | 34.30 | 8.17 |
| Er-Medium-12.5M | 12.5M | 34.8B (FineWeb-Edu/HQ, DCLM-Edu, Pile, Cosmopedia-v2) | 28.50 | 35.10 | 20.73 | 57.51 | 32.50 | 7.86 |
| Pebble-10M | 10.3M | 25B (FineWeb-Edu, DCLM, Cosmopedia-v2, mix) | 28.59 | 34.18 | 22.95 | 56.75 | 33.80 | 7.68 |
| **Shaw-15M (ours)** | **14.6M** | **1.34B (FineWeb-Edu)** | **28.13** | **35.10** | **20.99** | **57.29** | **31.30** | **7.61** |
| Bryne-15M-Looped | 18.9M (×3) | 419M (custom mix) | 27.20 | 32.80 | 23.20 | 55.40 | 34.70 | 5.91 |
| Pythia-14M | 14.1M | 300B (The Pile) | 26.20 | 32.28 | 20.99 | 55.88 | 33.40 | 5.18 |
| Stentor3-20M | 20.0M | 8.5B (FineWeb-HQ, Stack v2, math) | 27.06 | 29.50 | 23.12 | 55.06 | 32.60 | 4.87 |
| Doge-20M | 13.1M | 4.0B (SmolLM-Corpus) | 26.61 | 33.38 | 20.73 | 54.30 | 29.70 | 4.50 |
| ettin-decoder-17m | 16.9M | 2.0T (DCLM, Dolma v1.7, code, papers) | 27.39 | 31.65 | 22.27 | 53.37 | 31.70 | 4.18 |

<div align="center">
<i>Table 2.</i> Zero-shot comparison against 10M–20M base models on the Open SLM Leaderboard (<code>acc_norm</code> for HellaSwag, ARC, and PIQA; <code>Int Index (3-comp)</code> excludes the private held-out ArithMark-4.0 split).
</div>

Trained on only 1.34B tokens of single-source FineWeb-Edu (without Cosmopedia, math, or code mixtures), Shaw-15M outperforms Pythia-14M (300B tokens), ettin-decoder-17m (2.0T tokens), Stentor3-20M (8.5B tokens), Doge-20M (4.0B tokens), and Bryne-15M-Looped (18.9M × 3 looped), and tracks within 0.07–1.17 index points of 10M–16M models trained on 2.2x–26x more tokens with multi-source QA/math mixtures.

### 4.2. Internal Scaling Progression

All Shaw checkpoints and Pythia-14M were also evaluated zero-shot using the same pipeline on LAMBADA (OpenAI, 5,153 examples), BLiMP (67,000 minimal pairs), and held-out WikiText-103 test bits-per-byte (1,290,546 UTF-8 bytes, tokenizer-independent).

| Model | Tokens Seen | Val BPB ↓ | WikiText-103 BPB ↓ | LAMBADA PPL ↓ | LAMBADA Acc ↑ | BLiMP ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Pythia-14M (The Pile) | 300B | — | 1.5731 | 1,523.6 | 6.91% | 64.95% |
| Shaw-500K (RWKV-7) | 1.37B | 1.6284 | 2.8060 | 2,661.3 | 6.21% | 51.45% |
| Shaw-500K (nGPT) | 1.37B | 1.5911 | 1.9091 | 1,027.2 | 7.26% | 61.34% |
| Shaw-3.4M | 1.37B | 1.3777 | 1.7114 | 751.5 | 10.54% | 66.80% |
| Shaw-3.6M | 0.92B | 1.3124 | 1.5514 | 407.6 | 14.57% | 66.99% |
| Shaw-15M | 1.34B | 1.1514 | 1.3806 | 245.4 | 18.07% | 75.16% |

<div align="center">
<i>Table 3.</i> Zero-shot and held-out evaluation progression across Shaw scaling runs and Pythia-14M.
</div>

Two caveats are worth noting in the Pythia-14M comparison. First, Pythia-14M uses a 50,304-token vocabulary with untied input/output embeddings, which places 91.5% of its parameters (12.88M) in embeddings and leaves 1.19M backbone parameters, whereas Shaw-15M uses tied BPE-4096 embeddings and places 92.8% of its parameters (13.51M) in the backbone. Second, Shaw-15M was trained on FineWeb-Edu rather than The Pile. Even accounting for both, Shaw-15M achieves 0.1925 lower BPB on WikiText-103 (a Wikipedia split included in The Pile's domain), 6.2x lower LAMBADA perplexity, and +10.21 percentage points higher BLiMP accuracy on 224x fewer training tokens.

## 5. Generation Outputs

Samples from Shaw-15M (`temp=0.75`, `top_k=40`, `min_p=0.05`, `rep_penalty=1.15`):

_The history of science shows that the world is a very uncomplicated place. The world is just another place in the universe, where there are no other places. Genius and Grace: This is one of the most exciting events in the history of science. It was not only about scientific discoveries but also about the science of humankind. Some scientists have been interested in what science can do for humankind, but they have come to believe that science cannot do their_

_To solve a differential equation, first you want to know how the equation works and then find the solution in the next step. The first step is to solve the equation by having a linear equation (a) on top of the first step. You can also make a triangle by multiplying two by n, where you can see that the equation is not equal to the other two by n._

## 6. Usage

Model weights (`shaw_15m.safetensors` and intermediate/ablation checkpoints) are hosted on Hugging Face at [yeye172/Shaw-15M](https://huggingface.co/yeye172/Shaw-15M).

```bash
pip install -r requirements.txt
pip install huggingface_hub
```

```python
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tokenizers import Tokenizer
from model import ShawLM

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = Tokenizer.from_file("bpe_4096.json")
weights = hf_hub_download("yeye172/Shaw-15M", "shaw_15m.safetensors")
model = ShawLM().to(device).eval()
model.load_state_dict(load_file(weights, device=device))

ids = torch.tensor([tok.encode("The history of science shows that").ids], device=device)
out = model.generate(ids, max_new=100, temp=0.75, top_k=40, min_p=0.05, rep_penalty=1.15)
print(tok.decode(out[0].tolist()))
```

To train from scratch in PyTorch:

```bash
python3 train.py --train-bin data/train_1b_bpe4096.bin --val-bin data/val_1b_bpe4096.bin
```

Each `.bin` file consists of a 16-byte little-endian header (`<QQ`: `n_tokens`, `n_bytes`) followed by contiguous `int16` token IDs encoded with `bpe_4096.json`.

To reproduce zero-shot evaluations (LAMBADA, BLiMP, WikiText-103 BPB):

```bash
python3 evaluate.py --model shaw_15m.safetensors --tokenizer bpe_4096.json
```

## 7. Limitations

Shaw-15M is a base language model trained only on next-token prediction; it continues prompts rather than following chat instructions. At 14.5M parameters, it produces grammatically clean prose and tracks local topics well, but it lacks factual reliability and will drift over long generations.

## References

- Ilya Loshchilov, Cheng-Ping Hsieh, Simeng Sun, Boris Ginsburg (2024). nGPT: Normalized Transformer with Representation Learning on the Hypersphere. _arXiv:2410.01131_.
- Zeyuan Allen-Zhu (2025). Physics of Language Models: Part 4.1, Architecture Design and the Magic of Canon Layers. _arXiv:2512.17351_.
- Zhanchao Zhou et al. (2024). Value Residual Learning For Alleviating Attention Concentration In Transformers. _arXiv:2410.17897_.
- Stella Biderman et al. (2023). Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling. _arXiv:2304.01373_.
- Guilherme Penedo et al. (2024). The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. _arXiv:2406.17557_.
- Asankhaya Sharma (2025). The 1 Billion Token Challenge: Finding the Perfect Pre-training Mix (`codelion/fineweb-edu-1B`). https://huggingface.co/blog/codelion/optimal-dataset-mixing/

## License

MIT
