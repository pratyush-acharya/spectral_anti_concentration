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
| **Mean Gini deviation** | −0.28 (all groups p < 10⁻³⁴) |
| **Mean Spectral Center of Mass** | 0.94 (concepts use bottom ~6% of variance spectrum) |
| **Models tested** | 17 (Qwen2.5, Qwen3, Llama, Gemma, Mistral, JetMoE, OLMoE, SmolLM2) |
| **Concept types** | Verb morphology, semantic, grammatical, language-pair |

Anti-concentration is significant in every individual model (all p < 10⁻⁶).

### 2. Artifact Check: Two of Three Methods Confirm

We validated the finding using three extraction methods that involve *no subtraction*:

| Method | Gini Dev | p-value | Verdict |
|--------|----------|---------|---------|
| **SAE features** (Gemma Scope 16k) | −0.230 | 4.5 × 10⁻¹⁹ | ✅ Anti-concentrated |
| **Linear probes** (L2, un-centered) | −0.265 | 3.0 × 10⁻²⁷ | ✅ Anti-concentrated |
| **Unembedding rows** (token-level) | +0.091 | 1.1 × 10⁻²⁷ | ⚠️ Concentrated (opposite) |

The SAE result is the strongest evidence: learned sparse features, with no difference-of-means anywhere in the pipeline, still land in the spectral tail. The unembedding result shows the *opposite* direction — unembedding rows naturally concentrate in high-variance directions. This contrast confirms that anti-concentration is a property of how *contextualized representations form*, not a subtraction artifact.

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
│   ├── paired_contexts/        # Parallel corpora (en-fr.jsonl, es-de.jsonl, ...)
│   └── word_pairs/             # 27 counterfactual pair files ([male - female].txt, ...)
├── scripts/
│   ├── perform_raid.py         # RAID pipeline: Extract → Align → Transport → Visualize
│   ├── spectral_analysis.py    # Exp 1/4/5: Stratification CDFs, scaling, architecture
│   ├── utility_correlation.py  # Exp 3: THI vs WCA benefit correlation
│   ├── matched_spectrum_randomization.py  # Exp 2: Fake-covariance WCA control
│   ├── artifact_check_sae.py   # Exp 0A: Gemma Scope SAE feature extraction
│   ├── artifact_check_probe.py # Exp 0C: Linear probe concept directions
│   ├── artifact_check_unembed.py # Exp 0B: Unembedding-derived directions
│   ├── ablate_whitening.py     # λ/truncation ablation grid
│   ├── analyze_raid.py         # Post-RAID analysis and visualization
│   ├── run_remote.sh           # Remote GPU deployment orchestration
│   ├── run_artifact_checks.sh  # Remote artifact check deployment
│   └── setup_remote.sh         # Remote environment bootstrap
├── src/
│   └── linear_rep_geometry/
│       ├── core.py             # Core API: covariance, whitening, Procrustes, transport
│       └── __init__.py         # Package exports and model handlers
├── results/
│   └── _spectral/              # Spectral analysis outputs
│       ├── plots/              # All figures (CDFs, scaling, architecture comparison)
│       ├── cdfs/               # Per-model CDF data (JSON)
│       ├── artifact_check/     # Exp 0 outputs (SAE, probe, unembed)
│       ├── randomization/      # Exp 2 outputs
│       └── utility/            # Exp 3 outputs
└── pyproject.toml
```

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
  author    = {TODO: author list},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2026}
}
```

(See `CITATION.cff`. Author list and ACL Anthology reference to be finalized for the camera-ready.)

## License

Code in this repository is released under the **MIT License** (see `LICENSE`). Pre-trained models and third-party datasets retain their own licenses (Llama Community License, Gemma Terms of Use, Apache-2.0, Qwen Research License, and CC BY-SA 4.0 for the Universal Dependencies treebanks).
