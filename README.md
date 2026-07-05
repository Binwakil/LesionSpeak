# LesionSpeak

**Grounded brain-MRI lesion report generation by fine-tuning a vision–language model (LLaVA-1.5-7B) with LoRA.**

LesionSpeak adapts a general-purpose multimodal model into a radiology report generator for brain-tumor MRI. Given an MRI slice (optionally accompanied by a lightweight lesion "hint" such as a contour or coarse location cue), the model produces a free-text report describing the lesion's laterality, imaging modality/appearance, tumor class, and size. This repository contains the training, inference, evaluation, and ablation code, together with the aggregate metric results and final figures used in the manuscript.

> This is the **centralised LesionSpeak** codebase. Model weights, checkpoints, and the underlying BraTS-derived imaging data / report text are **not** included (see *Data & models* below).

---

## Method at a glance

- **Backbone:** LLaVA-1.5-7B (CLIP ViT-L/14-336 vision tower + Vicuna/Mistral LLM + MLP projector).
- **Adaptation:** LoRA (rank 32, α 64) on the attention and MLP projections across all layers (~80M trainable parameters); the vision tower and multimodal projector are handled per the LLaVA recipe.
- **Task variants (ablations):**
  - **LesionSpeak-FT** — image-only fine-tuned baseline (no hint at test time).
  - **LesionSpeak-LA (hint-available setting)** — the model is given a lesion-location/attribute hint alongside the image.
  - **LesionSpeak-LA+V-Mod / -Lat / -Class / -Full** — visual-hint (contour-rendered) variants that ground different report attributes (modality, laterality, class, or all).
  - Attribute-isolation probes: **LS-Lat, LS-Mod, LS-Class**.
- **Baselines:** zero-shot LLaVA-1.5-7B, and LLaVA-Med (medical VLM).

### Headline results (test set)

Report-quality metrics (per-sample averaged, ×100):

| Condition | BLEU-1 | BLEU-4 | ROUGE-L | BERTScore-F1 |
|---|---|---|---|---|
| Zero-shot LLaVA-1.5-7B | 17.56 | 1.48 | 12.24 | 23.14 |
| LLaVA-Med | 10.30 | 0.12 | 15.06 | 34.21 |
| **LesionSpeak-FT** (image-only) | **30.88** | **9.12** | **33.47** | 57.07 |
| LesionSpeak-LA (hint-available) | 34.61 | 10.82 | 34.59 | 57.58 |

Grounding metrics (laterality accuracy, modality accuracy, lesion F1) for all ablation variants are in [`results/metrics/grounding_ablation_results.json`](results/metrics/grounding_ablation_results.json). Full per-condition report metrics are the `*_eval.json` / `ablation_summary.json` files in [`results/metrics/`](results/metrics/).

> **Note on metric implementation:** BLEU/ROUGE-L are computed with NLTK sentence-level scoring (BLEU smoothing method 1) averaged per sample, and BERTScore uses a rescaled DistilBERT backbone via `eval/eval_lesionspeak.py`. These numbers are **not** directly comparable to the FedLesionSpeak follow-up study, which uses corpus-BLEU and a different BERTScore configuration.

---

## Repository structure

```
LesionSpeak/
├── scripts/                         # Data preparation
│   ├── convert_autorg_to_lesionspeak.py    # AutoRG-Brain reports -> LesionSpeak samples
│   ├── render_lesionspeak_pngs.py          # render MRI slices (+ optional lesion contour) to PNG
│   ├── build_lesionspeak_llava_png_json.py # build LLaVA-format train/val/test JSON (image-only)
│   └── build_lesionspeak_llava_hint_json.py# build hint-available variant JSON
│
├── external_llava_train/            # LLaVA-1.5 training harness (fork, Apache-2.0), code only
│   ├── llava/                       # LLaVA model / training package
│   ├── run_lesionspeak_full_train.sh       # main LoRA fine-tune (LesionSpeak-FT)
│   ├── run_lesionspeak_hint_3epoch.sh      # hint-available training
│   ├── run_lesionspeak_5epoch.sh, run_lesionspeak_bf16_lora.sh
│   ├── run_lesionspeak_inference.py        # generate reports from a trained adapter
│   ├── run_zeroshot_baseline.py            # zero-shot LLaVA baseline
│   └── run_inference_*.py, predict.py, ...
│
├── step1_generate_ablation_jsons.py # Ablation pipeline (attribute / visual-hint variants)
├── step2_train_ablations.sh         #   train all ablation conditions
├── step3_ablation_inference.py      #   run inference for each condition
├── step4_plot_ablation.py / _final.py
├── run_ablation_direct.py
├── run_grounding_ablation.py        # laterality / modality / lesion-F1 grounding evaluation
├── analyze_modality_phrases.py      # text analysis of generated modality descriptions
│
├── eval/
│   ├── eval_lesionspeak.py          # BLEU / ROUGE-L / BERTScore report metrics
│   ├── eval_grounding.py            # attribute-grounding metrics
│   └── generate_qualitative.py
│
├── generate_all_figures.py          # Figure generation
├── generate_fig2_main_metrics.py
├── generate_fig6_qualitative.py
├── generate_qualitative_figure.py
│
└── results/
    ├── metrics/                     # aggregate metric JSONs (numbers only)
    └── figures/                     # final manuscript figures (PDF + PNG)
```

## Reproducing the pipeline

The scripts were written for a single-GPU workstation and contain **absolute paths** (`/data/Projects/.../LesionSpeak_SERA`) and a conda environment name (`lesionspeak_clean`); adjust the `ROOT` path at the top of each script to your checkout before running.

1. **Environment** — set up the LLaVA-1.5 training environment from `external_llava_train/` (see its `pyproject.toml` / `README.md`; PyTorch + `transformers` + `peft` + `deepspeed`, plus `nltk`, `rouge_score`, `bert_score` for evaluation).
2. **Data prep** — obtain the source imaging/reports (below), then run `scripts/convert_autorg_to_lesionspeak.py` → `scripts/render_lesionspeak_pngs.py` → `scripts/build_lesionspeak_llava_png_json.py` (and `..._hint_json.py` for the hint-available variant).
3. **Train** — `external_llava_train/run_lesionspeak_full_train.sh` for the main model; `step2_train_ablations.sh` for the ablation grid.
4. **Infer** — `external_llava_train/run_lesionspeak_inference.py` / `step3_ablation_inference.py`.
5. **Evaluate** — `eval/eval_lesionspeak.py` and `run_grounding_ablation.py`.
6. **Figures** — `generate_all_figures.py`, `generate_fig2_main_metrics.py`, etc.

## Data & models

- **Base weights:** LLaVA-1.5-7B (`liuhaotian/llava-v1.5-7b`) and the CLIP ViT-L/14-336 vision tower are downloaded from their original sources; they are not redistributed here.
- **Imaging data & reports:** LesionSpeak is built on brain-tumor MRI (BraTS-style) with structured reports derived via AutoRG-Brain. The MRI volumes, rendered slices, and derived report text are subject to their original data-use agreements and are **not** included in this repository. Only aggregate metric summaries are published here; raw per-sample prediction/ground-truth dumps are intentionally excluded.

## License & acknowledgements

Code in `external_llava_train/` derives from **LLaVA** (Apache-2.0); the Apache-2.0 `LICENSE` is included at the repository root and applies to this project. LesionSpeak builds on LLaVA, LLaVA-Med, CLIP, and the BraTS / AutoRG-Brain data ecosystems — please cite those works alongside this repository.

## Citation

```bibtex
@misc{lesionspeak,
  title  = {LesionSpeak: Grounded Brain-MRI Lesion Report Generation with a Fine-Tuned Vision-Language Model},
  author = {Wakili, Almustapha and collaborators},
  year   = {2026},
  note   = {Code: https://github.com/<your-org>/LesionSpeak}
}
```
