# Concepts Whisper: Spectral Anti-Concentration and the Dual Geometry of Transformer Representations

Code and data for our **EMNLP 2026** (main conference) paper.

> **TL;DR** — Concept directions in LLM residual streams preferentially encode in the *low-variance eigenspectral tail* of language-filtered covariance matrices.  
> This is validated across 17 models, 27 word-level concepts (plus an expanded set of 22 semantic categories), and 4 language pairs. We confirm via three independent extraction methods (SAE features, linear probes, difference-of-means) that the finding is not a methodological artifact, and identify a *dual geometry*: activation-space concept directions anti-concentrate while static unembedding-row contrasts concentrate. The previously hypothesized benefit of Whitened Causal Alignment (WCA) is debunked: it operates as pure spectral regularization, with no geometric advantage.

---

## Motivation

The **Linear Representation Hypothesis** (Park et al.) proposes that language models encode semantic concepts as linear directions in their residual stream. When transporting these concept vectors across languages using Procrustes alignment, whitening the activation space with the unembedding covariance Σ was hypothesized to correct for *language-specific geometric distortions*.

We set out to test whether Whitened Causal Alignment (WCA) provides a genuine geometric advantage over naive Procrustes — and discovered something more interesting: **concepts systematically avoid the principal directions** of the token embedding space.

---

## Key Findings

### 1. Spectral Anti-Concentration is Universal

Across all 17 models tested, concept vectors concentrate their energy in the *tail* of the eigenspectrum — the low-variance directions that contribute least to the overall covariance structure.

| Metric | Value |
|--------|-------|
| **Mean Gini deviation** | −0.282 (model-level one-sample t = −11.5, p = 3.8 × 10⁻⁹, n = 17) |
| **Mean Spectral Center of Mass** | 0.926 (vs. 0.758 random baseline; gap +0.169) |
| **Models tested** | 17 (Qwen2.5, Qwen3, Llama, Gemma, Mistral, JetMoE, OLMoE, SmolLM2) |
| **Concept types** | Verb morphology, semantic, grammatical, language-pair |

Anti-concentration is significant in every individual model (all p < 10⁻⁶), but those
within-model tests treat the 27 concepts as independent replicates when they share an
eigenbasis. The headline figure above therefore uses the **model** as the unit of analysis
(n = 17) — the level at which the observations are independent. Concept-level pooling gives
much smaller p-values and is reported in the paper as descriptive only.

Measured against the *uniform diagonal*, all 17 models are negative. Against a
**norm-matched random-direction null**, which subtracts the anisotropic component, 13 of 17
remain more tail-aligned (mean gap −0.082); Llama 3.2, Mistral-7B and OLMoE are the
exceptions. Both figures are in `results/_spectral/v2_experiments/analysis/tables/norm_null_by_model_summary.csv`.

### 2. Artifact Check: Three Independent Methods Converge

We validated the finding using three extraction methods that involve *no subtraction*:

| Method | Model | Gini Dev | p-value | Verdict |
|--------|-------|----------|---------|---------|
| **Difference-of-means** (residual stream) | 17-model suite | −0.282 | 3.8 × 10⁻⁹ (model-level) | ✅ Anti-concentrated |
| **SAE features** (Gemma Scope 16k, top-1) | gemma-2-2b | −0.230 | 4.5 × 10⁻¹⁹ | ✅ Anti-concentrated |
| **SAE features** (Llama Scope 32k, top-5) | Llama-3.1-8B | −0.193 | 3.6 × 10⁻²⁷ | ✅ Anti-concentrated |
| **Linear probes** (L2, un-centered) | Llama-3.2-3B | −0.167 | < 10⁻¹³ | ✅ Anti-concentrated |
| **Linear probes** (L2, un-centered) | Qwen2.5-3B | −0.185 | < 10⁻¹⁵ | ✅ Anti-concentrated |
| **Unembedding rows** (static, token-level) | 4 models | ≈ +0.07 | < 10⁻⁴ | ⚠️ Concentrated (dual geometry) |

<sub>Backing artifacts, row by row: difference-of-means → `results/_spectral/experiment1_summary.json`; SAE → `results/_spectral/artifact_check/artifact_check_sae_*.json`; probes → `results/_spectral/artifact_check/artifact_check_probe.json`; unembedding rows → per-concept and concept-mean Gini for all four models in `results/_spectral/artifact_check/artifact_check_unembed.json`, with the random token-pair null means documented in `scripts/regenerate_fig5_unembed_null.py` (see its docstring for provenance — `results/_spectral/hole_fixes/hole5_unembed_null.json` holds only two models, as a later re-run overwrote it).</sub>

> **Note on the probe numbers.** Probes fail to train on gemma-2-9b (21 of 26 concepts at
> exactly chance accuracy and all 26 below 0.53, an RMSNorm/uncentered-input interaction),
> which yields a degenerate constant Gini. That model is excluded from all probe-based claims, as in the paper; earlier
> revisions of this README quoted a pooled figure that included it.

The SAE result is the most independent of the three: learned sparse features, with no difference-of-means anywhere in the pipeline, still land in the spectral tail. The unembedding result shows the *opposite* direction — static unembedding-row contrasts concentrate in high-variance directions. This contrast is what makes anti-concentration hard to explain as a subtraction artifact: it is a property of how *contextualized representations form*.

### 3. WCA is Pure Spectral Regularization

The matched-spectrum randomization experiment replaces real eigenvectors with random orthogonal matrices while keeping eigenvalues identical. Result:

| Condition | Win Rate vs Naive | Mean Δ |
|-----------|------------------|--------|
| **Real WCA** | 50.3% | +0.0009 |
| **Fake WCA** (random eigenvectors) | 51.0% | +0.0010 |
| **Naive Procrustes** | 50.0% | 0.0000 |

**Paired t-test: t = −0.063, p = 0.95.** No significant difference between real and fake WCA. The benefit is entirely from regularization of the eigenvalues, not from the specific geometric directions.

### 4. Spectral Position Does Not Predict WCA Benefit

Concept-level correlation between tail-heaviness index (THI) and WCA improvement:

| Level | Pearson r | p-value |
|-------|-----------|---------|
| **Concept-level** (N=27) | +0.22 | 0.27 (ns) |
| **Instance-level** (N=1818) | −0.09 | 1.3 × 10⁻⁴ |

No evidence that tail-heavy concepts benefit more from whitening.

### 5. Scaling and Architecture Effects

**Qwen scaling** (0.5B → 14B): SCM remains above 0.93 at all scales, with a slight non-monotonic pattern — anti-concentration is *not* a small-model artifact.

**Gemma vs Llama**: Gemma's more concentrated eigenspectrum (top 10% captures 40–52% of variance vs 30–32% for Llama) correlates with stronger anti-concentration (Gini = −0.39 vs −0.14), but concept groups do not stratify differently across architectures.

---

## Project Structure

```
.
├── data/
│   ├── heldout_ppl_passages.txt   # 10 held-out Wikipedia passages (split-injection PPL)
│   ├── paired_contexts/           # Parallel corpora (en-fr.jsonl, es-de.jsonl, ...)
│   └── word_pairs/                # 42 counterfactual pair files:
│                                  #   27 core + 15 expanded BATS semantic categories
├── scripts/
│   │  # Core experiments
│   ├── spectral_analysis.py             # Stratification CDFs, scaling, architecture
│   ├── matched_spectrum_randomization.py# Fake-covariance WCA control (Section 4)
│   ├── perform_raid.py                  # RAID: Extract → Align → Transport → Visualize
│   ├── utility_correlation.py           # THI vs WCA benefit correlation
│   ├── ablate_whitening.py              # Ridge/truncation ablation grid
│   │  # Artifact checks (Section 6)
│   ├── artifact_check_sae.py            # SAE feature directions (Gemma/Llama Scope)
│   ├── artifact_check_probe.py          # Linear-probe concept directions
│   ├── artifact_check_unembed.py        # Unembedding-row directions
│   │  # Expanded semantic set (Appendix D)
│   ├── extract_new_concepts.py          # Build the 15 added BATS categories
│   ├── run_cloud_expanded.py            # Expanded-set sweep across the 17 models
│   ├── analyze_expanded_semantic.py     # Aggregate expanded-set statistics
│   ├── run_expanded_semantic.sh
│   │  # Robustness / layer-wise controls (Appendix E)
│   ├── v2_experiments.py                # Covariance variants, layer-wise, strong nulls
│   ├── analyze_v2_experiments.py        # Summary tables for the sensitivity analysis
│   ├── run_v2_experiments.sh, run_v2_analysis.sh
│   │  # Functional experiments (Section 8)
│   ├── fix_hole4_v2_split_injection.py  # Split-injection steering
│   ├── pos_probe_experiment.py          # POS-tag probing (English + Chinese)
│   ├── run_pos_probe.sh, run_pos_cuml.sh
│   │  # Supporting analyses and plotting
│   ├── fix_hole1_scm_ceiling.py         # Baseline-corrected scaling
│   ├── fix_hole3_sae_collapse.py        # SAE feature-collapse analysis
│   ├── fix_hole5_unembed_null.py        # Random unembedding null (dual geometry)
│   ├── fix_hole6_overlay_figure.py      # Cross-method overlay
│   ├── regenerate_plots.py, regenerate_randomization_plot.py
│   └── run_remote.sh, setup_remote.sh, deploy_cloud.sh  # GPU orchestration
├── src/
│   └── linear_rep_geometry/    # Importable package (this is what the scripts import)
│       ├── core.py             # Core API: covariance, whitening, Procrustes, transport
│       ├── models.py           # Model registry and loading
│       ├── handlers/           # Per-family activation/unembedding handlers
│       └── __init__.py
├── results/
│   └── _spectral/              # Summary artifacts backing the paper's tables
│       ├── experiment1_summary.json                 # Exp 1 stratification
│       ├── expanded_semantic_summary.json           # Appendix D (raw covariance)
│       ├── expanded_semantic_centered_summary.json  # Appendix D (centered control)
│       ├── artifact_check/     # SAE / probe / unembed checks (Section 6)
│       ├── randomization/      # Matched-spectrum control (Section 4)
│       ├── pos_probe/          # POS probing, English + Chinese (Section 8)
│       ├── hole_fixes/         # Random-unembedding null (dual geometry)
│       └── v2_experiments/analysis/tables/          # Appendix E tables (CSV)
├── figures/                    # Figures reproduced in the paper
├── LICENSE                     # MIT
├── NOTICE                      # Third-party model / dataset licenses
└── pyproject.toml
```

> **Note on the package name.** The importable package is `linear_rep_geometry`
> (see `pyproject.toml`), and that is what every script under `scripts/` imports.
> The name predates the paper's title and is kept deliberately: it is the name the
> code carried when the reported experiments were run, so the released scripts run
> exactly as they did for the paper. An earlier partial rename left a
> `src/spectral_anti_concentration/` mirror in this repo; it was a strict subset of
> `linear_rep_geometry` (identical but for DeepSeek support), nothing imported it,
> and it has been removed to avoid ambiguity. It remains in this repository's git
> history if needed.

> **Scope of this release.** This repository ships the full pipeline, all
> concept-pair data, and the **summary result artifacts** under `results/_spectral/`
> (JSON/CSV) that back the paper's tables, so the reported numbers can be checked
> without a GPU. What is *not* redistributed: the bulky per-model intermediates
> (`v_raw_*.pt`, covariance and eigendecomposition caches), and the model weights,
> which the scripts pull from the original public sources. Phase 1 below
> regenerates the intermediates from scratch.

---

## Installation

```bash
# Clone and install with uv (recommended)
uv sync

# Or with pip
pip install -e .
```

### Environment

Create `.env` for model configuration:
```bash
MODEL_LIST="Qwen/Qwen2.5-0.5B,meta-llama/Llama-3.2-1B"
HF_TOKEN="hf_..."  # Required for gated models (Llama, Gemma)
```

For remote GPU deployment, copy `.env.deploy.example` to `.env.deploy` and configure SSH settings.

---

## Reproducing the Experiments

### Phase 1: RAID Pipeline (requires GPU)

Extract concept vectors and compute covariance matrices across 17 models:

```bash
uv run python scripts/perform_raid.py
```

### Phase 2: Spectral Analysis (CPU-only, uses saved .pt files)

```bash
# Exp 1 + 4 + 5: Stratification CDFs, Qwen scaling, Gemma vs Llama
uv run python scripts/spectral_analysis.py --experiment all

# Exp 2: Matched-spectrum randomization
uv run python scripts/matched_spectrum_randomization.py

# Exp 3: Utility correlation (requires Exp 1 output)
uv run python scripts/utility_correlation.py
```

### Phase 3: Artifact Checks (requires GPU)

```bash
# SAE-based (strongest test — Gemma Scope)
uv run python scripts/artifact_check_sae.py --model gemma-2-2b

# Linear probes (opposing L2 bias)
uv run python scripts/artifact_check_probe.py --models gemma-2-9b Llama-3.2-3B Qwen2.5-3B

# Unembedding-derived (control comparison)
uv run python scripts/artifact_check_unembed.py
```

### Phase 4: Expanded semantic concept set

Tests whether anti-concentration depends on the original narrow semantic subset by adding 15 further BATS semantic categories (7 → 22 semantic concepts):

```bash
# 1. Extract the new concepts (+ a centered-covariance control) across models (GPU)
MODEL_LIST="google/gemma-2-2b,meta-llama/Llama-3.2-3B,..." \
  uv run python scripts/run_cloud_expanded.py --centered

# 2. Analyze anti-concentration for the expanded set (CPU-only; reads saved .pt)
uv run python scripts/analyze_expanded_semantic.py
```

The concept-pair files are in `data/word_pairs/` (42 total: the original 27 plus 15 BATS additions).

### Hyperparameters and seeds

Every experiment's hyperparameters and random seeds are fixed in the corresponding
script — either as an `argparse` default or as a hardcoded in-script constant — so the
commands above reproduce the paper's configuration with no extra flags. The
load-bearing ones:

| Setting | Value | Where |
|---------|-------|-------|
| Global RNG seed | `42` | `--seed` in `v2_experiments.py`; `np.random.default_rng(42)` in `spectral_analysis.py`, `pos_probe_experiment.py`, `fix_hole1_scm_ceiling.py`, `fix_hole5_unembed_null.py` |
| Fake-covariance seeds | `seed*1000 + 42` / `+ 137` (5 seeds) | `matched_spectrum_randomization.py` (`--seeds 5`) |
| Fake-covariance seeds (v2) | `1000*seed + 17` / `+ 29` (3 seeds) | `v2_experiments.py` (`--seeds 3`) |
| Random-null samples | `1000` (unembed null), `5000` (SCM ceiling), `200` (v2) | hardcoded in `fix_hole5_unembed_null.py` / `fix_hole1_scm_ceiling.py`; `--random-samples` in `v2_experiments.py` |
| Bootstrap | `n_boot=5000`, `ci=0.95`, `seed=42` | hardcoded in `fix_hole4_v2_split_injection.py` |
| Whitening ridge λ grid | `0.001, 0.01, 0.1, 1.0` | `v2_experiments.py --lambdas` |
| Top-k eigen fraction | `0.1` | `--top-k-frac` / `--k-frac` |
| Probe CV | `StratifiedKFold(shuffle=True, random_state=42)` | hardcoded in `pos_probe_experiment.py` |
| SAE top-k | `1` (Gemma Scope), `5` (feature-collapse analysis) | `artifact_check_sae.py`, `fix_hole3_sae_collapse.py` |

---

## Models Tested

| Model | Params | Hidden Dim | Mean Gini | Cond(Σ) |
|-------|--------|-----------|-----------|---------|
| Qwen2.5-0.5B | 0.5B | 896 | −0.356 | 4.2×10³ |
| Qwen2.5-1.5B | 1.5B | 1536 | −0.282 | 5.8×10³ |
| Qwen2.5-3B | 3B | 2048 | −0.272 | 5.7×10³ |
| Qwen2.5-7B | 7B | 3584 | −0.396 | 2.9×10⁴ |
| Qwen2.5-14B | 14B | 5120 | −0.346 | 1.6×10⁴ |
| Qwen3-0.6B | 0.6B | 1024 | −0.216 | 2.6×10³ |
| Qwen3-1.7B | 1.7B | 2048 | −0.248 | 4.3×10³ |
| Qwen3-4B | 4B | 2560 | −0.312 | 1.0×10⁴ |
| Qwen3-8B | 8B | 4096 | −0.359 | 1.6×10⁴ |
| Llama-3.2-1B | 1B | 2048 | −0.140 | 1.4×10⁴ |
| Llama-3.2-3B | 3B | 3072 | −0.159 | 2.5×10⁴ |
| Gemma-2-2B | 2B | 2304 | −0.389 | 1.6×10⁵ |
| Gemma-2-9B | 9B | 3584 | −0.364 | 1.6×10⁵ |
| Mistral-7B-v0.3 | 7B | 4096 | −0.199 | 2.8×10⁵ |
| JetMoE-8B | 8B | 2048 | −0.242 | 3.7×10³ |
| OLMoE-1B-7B | 7B | 2048 | −0.076 | 7.7×10³ |
| SmolLM2-1.7B | 1.7B | 2048 | −0.436 | 2.7×10⁴ |

All 17 models show statistically significant anti-concentration (p < 10⁻⁶ individually).

---

## Concepts Tested (27)

**Verb Morphology** (10): verb-Ved, verb-Ving, verb-3pSg, V+er, V+able, V+ment, V+tion, Ving-Ved, Ving-3pSg, 3pSg-Ved  
**Semantic** (7): male-female, country-capital, thing-color, thing-part, small-big, lower-upper, frequent-infrequent  
**Grammatical** (6): comparative, superlative, un+adj, adj+ly, noun-plural, pronoun-possessive  
**Language Pairs** (4): English-French, French-German, French-Spanish, German-Spanish  

---

## Key Definitions

| Term | Definition |
|------|-----------|
| **Spectral Center of Mass (SCM)** | The cumulative variance V(k) at which 50% of concept energy is captured. SCM → 1.0 means the concept lives deep in the tail. |
| **Gini Deviation** | Signed area between the concept energy CDF and the uniform diagonal. Negative = anti-concentrated (tail-heavy). |
| **Tail-Heaviness Index (THI)** | 1 − C(k*), where C(k*) is energy captured when V(k) = 0.5. High THI = concept uses low-variance directions. |
| **WCA** | Whitened Causal Alignment — Procrustes solved in whitened space (Σ⁻¹/² transform). |

---

## References

- **Park et al.** — *The Linear Representation Hypothesis and the Geometry of Large Language Models*
- **Zada et al.** — *Sparse Autoencoders Reveal Universal Feature Spaces*
- **Lim et al.** — *Language-Specific Latent Process Hinders Cross-Lingual Performance*
- **Lieberum et al.** — *Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2*

---

## Citation

If you use this code or data, please cite:

```bibtex
@inproceedings{concepts-whisper-2026,
  title     = {Concepts Whisper: Spectral Anti-Concentration and the Dual Geometry of Transformer Representations},
  author    = {Acharya, Pratyush and Rimal, Nuraj and Dhakal, Habish},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2026}
}
```

(See `CITATION.cff`. The ACL Anthology ID and DOI will be added once the proceedings are published.)

## License

Code in this repository is released under the **MIT License** (see `LICENSE`). Pre-trained models and third-party datasets retain their own licenses (Llama Community License, Gemma Terms of Use, Apache-2.0, Qwen Research License, and CC BY-SA 4.0 for the Universal Dependencies treebanks).
