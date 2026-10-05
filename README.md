# LesionSpeak

Segmentation-derived training supervision for brain MRI finding generation with
LLaVA-v1.5-7B and low-rank adaptation (LoRA).

The public repository contains source code, configuration, and tests. MRI volumes,
segmentation masks, reference findings, patient identifiers, generated findings,
checkpoints, internal analyses, and manuscripts are excluded. Researchers supply
locally authorized data and pretrained model files. Automated text agreement and
image-dependence measurements do not establish clinical accuracy; no clinical
reader evaluation was performed.

## Repository map

```text
README.md                         Setup, data contract, and workflow
requirements.txt                  CPU preprocessing/scoring dependencies
requirements-training.txt         Training and optional BERTScore dependencies
scripts/
  prepare_data.py                 Validate local records and patient partitions
  lock_inputs.py                  Record hashes after input verification
  score_reports.py                Score ID-aligned generated findings
experiments/
  hints/                         3x3 montage, neutral primary reporting prompt
    configs/                     Training and generation settings
    src/                         Preprocessing, decoder LoRA, inference, metrics
    tests/                       Synthetic geometry, shuffling, and metric tests
  auxiliary/                     2x2 montage, sequence metadata, auxiliary targets
    configs/                     Training and generation settings
    src/                         Direct/staged inference and vision-LoRA controls
tests/                           Public data-contract and packaging tests
external_llava_train/
  llava/                         Vendored model and training implementation
  pyproject.toml                 Package metadata
  LICENSE                        Upstream Apache-2.0 license
LICENSE                          Project Apache-2.0 license
```

Source in each experiment uses its own directory as a workspace. Generated
`private/`, `manifests/`, `rendered_images/`, `audits/`, and `runs/` directories
remain ignored. The two protocols have different input and training settings;
compare models within the same protocol.

## Installation

Use Python 3.10. For CPU preprocessing, scoring, and tests:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For training and inference, use a CUDA-capable environment and install:

```bash
python -m pip install -r requirements-training.txt
python -m pip install --no-deps -e external_llava_train
export LESIONSPEAK_MODEL_PATH=/absolute/path/to/llava-v1.5-7b
```

Obtain LLaVA-v1.5-7B and its CLIP ViT-L/14-336 vision tower under their source
terms. The runners load the base model locally and enable Hugging Face offline
mode: cache the vision-tower files in advance, or configure a local vision-tower
path in your local base-model configuration. Training uses bfloat16, batch size 1,
eight accumulation steps, and a 2,048-token context. The study used one RTX 3090
(24 GB) per run. GPU training is separate from the CPU checks below.

## Prepare local data

Obtain the MRI, segmentation, and sequence-specific findings through the
[AutoRG-Brain project](https://github.com/ljy19970415/AutoRG-Brain) and its source
datasets, following their access and reuse terms. This repository does not
redistribute those data or the original patient split identifiers.

Create an ignored file such as `data/registry.json`: a JSON array with one record
per MRI sequence. Required fields are:

| Field | Meaning |
|---|---|
| `id` | Unique, deidentified record identifier |
| `patient_root` | Stable patient identifier shared by all of that patient's sequences |
| `split` | `train`, `val`, or `test`; a patient must occur in exactly one partition |
| `cohort` | `GLI`, `MEN`, `MET`, or `WMH` (selects the segmentation label dictionary) |
| `sequence` | `t1n`, `t1c`, `t2w`, or `t2f` |
| `source_mri` | NIfTI path, absolute or relative to the registry file |
| `reference` | Sequence-specific finding text |
| `evaluation_segmentation` | Aligned segmentation path for training/validation only |

All three partitions must be nonempty. Test segmentation paths are discarded by
the preparation command and never read by the montage builder. Validation masks
support offline diagnostics; they are not inputs to primary inference. Use the
same patient partitions when comparing protocols. Missing source reports should
be resolved or excluded before creating this registry; do not fabricate targets.

Initialize and verify the auxiliary inputs:

```bash
python scripts/prepare_data.py --pipeline auxiliary --registry data/registry.json
python experiments/auxiliary/src/build_inputs.py --workers 4
python experiments/auxiliary/src/verify_inputs.py
python experiments/auxiliary/src/audit_tokenization.py
python scripts/lock_inputs.py --pipeline auxiliary
python experiments/auxiliary/src/build_aux.py
python experiments/auxiliary/src/build_validation_controls.py
```

For the hint protocol, substitute `hints` for `auxiliary` and omit `build_aux.py`.
The commands refuse to overwrite completed registries, input locks, or run
outputs. Use a fresh working copy for a new data/protocol version. Input hashes
are generated from your local data; none of the original private manifests or
study-machine paths is required.

The image-replacement control requires a cross-patient permutation within each
validation cohort/sequence group. It fails explicitly when such a permutation is
impossible (for example, a group containing only one patient).

## Train and generate

The entry-point name `run_pilot` is retained from the implementation; without
`--smoke` it executes the configured training budget, selects the checkpoint with
minimum plain-validation loss, and writes an adapter under `runs/pilot/`.

Auxiliary protocol, seed 42:

```bash
# Report-only baseline: frozen encoder, trainable projector, decoder LoRA.
python experiments/auxiliary/src/run_pilot.py --condition FT --seed 42
python experiments/auxiliary/src/generate_validation.py --conditions FT --seed 42

# Attribute supervision, trainable projector, decoder and vision LoRA.
python experiments/auxiliary/src/run_pilot_vt.py --condition Aux-LA-VT --seed 42
python experiments/auxiliary/src/generate_vt.py --condition Aux-LA-VT --seed 42 --modes staged staged_shuffled
```

`FT-VT` uses `run_pilot_vt.py` and `generate_vt.py --modes direct direct_shuffled`.
`Aux-LA` uses `run_pilot_aux.py` and `generate_aux.py`. These provide the vision
adaptation and auxiliary-supervision controls. Staged inference generates its own
side and compartment answers before the finding; no ground-truth answers enter
the generation prompt. Direct and staged inference use different turn budgets.

Hint protocol:

```bash
python experiments/hints/src/run_pilot.py --condition FT --seed 42
python experiments/hints/src/generate_validation.py --conditions FT --seed 42
```

Other hint conditions are `Lat`, `Mod`, `LA`, `Contour-NoHint`, and `Contour-Mod`.
Repeat with seeds 43 and 44 for training-seed variation. A training `--smoke` run
uses two optimizer steps and writes to `runs/smoke/`; it is not a full checkpoint
for the validation-generation commands.

The provided generation runners operate on validation data. This public package
does not launch the study-specific test queues or regenerate published scores
from unavailable patient splits.

## Score predictions

Predictions are JSON Lines records containing `id` and `prediction`. The reference
manifest uses LLaVA records with `id`, `image`, and `conversations`. For example:

```bash
python scripts/score_reports.py \
  --references experiments/auxiliary/manifests/val_FT.json \
  --predictions experiments/auxiliary/runs/pilot/Aux-LA-VT_seed42/aux_staged/predictions.jsonl \
  --output outputs/auxiliary_seed42_metrics.json
```

Scoring rejects missing, extra, or duplicate identifiers and retains empty
outputs. It reports corpus BLEU-1/4 (lowercase whitespace tokens, NLTK method-1
smoothing), stemmed mean ROUGE-L, output diversity, and whole-word reference-text
laterality agreement. Add `--bertscore` to compute baseline-rescaled DistilBERT
BERTScore-F1; this requires its model files and the training/scoring dependencies.
Scores use a 0--100 scale where applicable. Laterality eligibility requires exactly
one of “left” or “right” in the reference; this rule does not resolve negation or
regional localization.

`clustered_uncertainty.py` in either experiment implements paired patient-cluster
bootstrap intervals for additive per-record endpoints. These intervals condition
on supplied checkpoints; they do not include training-seed uncertainty. Do not
apply the additive bootstrap directly to corpus BLEU.

## CPU checks

```bash
python -m unittest discover -s experiments/hints/tests -v
python -m unittest discover -s tests -v
```

Tests use synthetic arrays and text, with no patient data or model downloads.
GPU training, model loading, and clinical assessment are outside these checks.

## License and attribution

Project code is distributed under [Apache-2.0](LICENSE). The vendored LLaVA code
retains its [upstream license](external_llava_train/LICENSE) and copyright notices.
Dataset and pretrained-weight licenses are separate; this source-code license
does not grant rights to redistribute either. See the
[upstream LLaVA repository](https://github.com/haotian-liu/LLaVA) for model access
and attribution.
