# LesionSpeak

Segmentation-derived training supervision for brain MRI finding generation with
LLaVA-v1.5-7B and low-rank adaptation (LoRA).

Published in **Smart Health 42 (2026), 100734**:
[paper](https://doi.org/10.1016/j.smhl.2026.100734) ·
[preprint](https://arxiv.org/abs/2611.36529).

This repository contains a local inference frontend, preprocessing and training
code, configuration, and tests. MRI volumes, masks, reference findings, patient
identifiers, generated findings, internal analyses, and manuscripts stay outside
Git. Selected model adapters are available on Hugging Face, linked below.
Automated text agreement and image-dependence measurements do not establish
clinical accuracy; no clinical reader evaluation was performed.

## Try the model in your browser

The React app runs locally with a FastAPI backend. It includes a 3D volume
viewer, the four-plane montage the model reads, staged answers for hemisphere,
compartments and finding, and TXT, PDF and print export.

Use Linux, Python 3.10 and Node.js 22 or later. For the study's bfloat16 GPU
protocol, use a CUDA GPU with bfloat16 support (24 GB VRAM recommended). Allow
at least 32 GB of system RAM and about 20 GB of free disk for the weights and
dependencies.

```bash
git clone https://github.com/Binwakil/LesionSpeak.git
cd LesionSpeak
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r frontend/requirements.txt
python -m pip install --no-deps -e external_llava_train
npm --prefix frontend/web ci
npm --prefix frontend/web run build
python frontend/server.py --seed 42
```

Open [http://127.0.0.1:7861](http://127.0.0.1:7861). Upload one authorized,
deidentified 3D NIfTI MRI (`.nii` or `.nii.gz`), confirm its acquisition sequence,
and click **Generate finding**. Choose seed 42, 43 or 44 in the app. The first
generation downloads the pinned LLaVA base, CLIP vision tower and selected adapter
from Hugging Face. The downloads are public. The loader verifies the adapter's
checksum and keeps one checkpoint in memory at a time.

- Use `--device cpu` for a slower float32 run with about 32 GB of free RAM.
  Output wording can differ from the study's GPU results.
- Use `--base /path/to/llava-v1.5-7b` or `LESIONSPEAK_MODEL_PATH` for a local
  base. `--adapter /path/to/best_adapter` loads a local adapter for the seed
  passed to `--seed`.
- For a remote GPU host, forward the app's localhost port from your computer:
  `ssh -N -L 7861:127.0.0.1:7861 user@gpu-host`.

The server binds to localhost. It stores uploads temporarily on the same
machine. Removing a study or stopping the server deletes its files. Each new
upload also clears studies older than one hour.

![LesionSpeak research frontend with a volume viewer, model-input montage, staged answers and report export](assets/frontend-react.png)

*Seed-42 CPU output on a synthetic test volume made from the public MNI152
brain template. The model answers “right” for an artificial left frontal
lesion. The montage shades the model's predicted side, making the error visible.*

The volume viewer offers axial, coronal, sagittal and multiplanar views. Select
an axial plane listed beside the montage to jump to it in the viewer. The
structured display extracts attributes using keyword rules and checks whether
the finding agrees with the predicted hemisphere. These rules are for display.

![Example of the exported PDF for the synthetic test volume](assets/frontend-react-report.png)

### Develop the frontend

Run `python frontend/server.py --seed 42` in one terminal and
`npm --prefix frontend/web run dev` in another. Open
[http://127.0.0.1:5173](http://127.0.0.1:5173) for live reload. Vite forwards API
requests to the backend on port 7861.

## Command-line inference

After installing the Python requirements and LLaVA package, run the same
inference pipeline without opening a browser:

```bash
python -m lesionspeak.inference --mri /path/to/volume.nii.gz --sequence t2f --seed 42
```

Sequence codes are `t1n`, `t1c`, `t2w`, and `t2f`. The command prints JSON and
accepts `--adapter`, `--base` and `--device`. Cache models before using
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` in an offline environment.

## Checkpoints

<!-- CHECKPOINT_RELEASES_START -->
| Model | Training seed | Download |
|---|---|---|
| Aux-LA-VT | 42 | [Hugging Face](https://huggingface.co/awakili/LesionSpeak-Aux-LA-VT-seed42) |
| Aux-LA-VT | 43 | [Hugging Face](https://huggingface.co/awakili/LesionSpeak-Aux-LA-VT-seed43) |
| Aux-LA-VT | 44 | [Hugging Face](https://huggingface.co/awakili/LesionSpeak-Aux-LA-VT-seed44) |
<!-- CHECKPOINT_RELEASES_END -->

Each adapter includes decoder LoRA, vision LoRA, and the trained multimodal
projector, approximately 400 MB per seed. Base weights and patient data are not
bundled. Checkpoints were selected by minimum validation loss at optimizer step
484. The loader initializes CLIP before loading PEFT so the vision adapters are
restored. It uses the study's 2×2 MRI renderer, Vicuna-v1 conversation, greedy
decoding, and three turns of up to 256 new tokens each.

[lesionspeak/checkpoints.json](lesionspeak/checkpoints.json) records weight
SHA-256 checksums and immutable Hugging Face revisions.
The base is [LLaVA-v1.5-7B](https://huggingface.co/liuhaotian/llava-v1.5-7b), with
[CLIP ViT-L/14-336](https://huggingface.co/openai/clip-vit-large-patch14-336).
Model terms are separate from the code license: the Llama 2 Community License
and its acceptable-use requirements apply to the base-derived adapters.

## Citation

```bibtex
@article{wakili2026lesionspeak,
  title = {LesionSpeak: Segmentation-guided LoRA adaptation of a vision-language model for grounded brain MRI report generation},
  author = {Wakili, Almustapha A. and Adam, Muhammad and Akan, Julius and Jo, Stephanie Y. and Zhang, Lei and Jung, Woosub},
  journal = {Smart Health},
  volume = {42},
  pages = {100734},
  year = {2026},
  doi = {10.1016/j.smhl.2026.100734}
}
```

## Repository map

```text
README.md                         Setup, data contract, and workflow
frontend/                         Research frontend (React + FastAPI)
  server.py                       Local API around lesionspeak.inference
  requirements.txt               Python dependencies for the frontend
  findings.py                     Keyword reading of a finding for display
  web/                            React/TypeScript UI with the NiiVue viewer
lesionspeak/                      Inference and checkpoint registry
requirements.txt                  CPU preprocessing/scoring dependencies
requirements-training.txt         Training and optional BERTScore dependencies
scripts/
  prepare_data.py                 Validate local records and patient partitions
  lock_inputs.py                  Record hashes after input verification
  score_reports.py                Score ID-aligned generated findings
  release_checkpoints.py          Export/publish selected adapters without data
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

## Maintainer checkpoint release

The release helper exports only adapter weights, sanitized configuration, model
card, license, notice, and selection provenance. It verifies the selected weight
hashes and leaves the source checkpoints unchanged. Run with private source paths
on the training machine; do not commit the export directory:

```bash
python scripts/release_checkpoints.py \
  --source-runs /path/to/runs/pilot \
  --protocol /path/to/test_protocol.json \
  --output releases/huggingface
hf auth login
python scripts/release_checkpoints.py \
  --source-runs /path/to/runs/pilot \
  --protocol /path/to/test_protocol.json \
  --output releases/huggingface --reuse-export \
  --namespace YOUR_HF_NAMESPACE --upload
```

The upload command requires model-repository write access. It verifies anonymous
access and the hosted weight checksum before recording the model URL and commit
in the checkpoint registry and updating the release table above. Never commit
tokens, model caches, uploads, or patient data.

## License and attribution

Project code is distributed under [Apache-2.0](LICENSE). The vendored LLaVA code
retains its [upstream license](external_llava_train/LICENSE) and copyright notices.
Dataset and pretrained-weight licenses are separate; this source-code license
does not grant rights to redistribute either. See the
[upstream LLaVA repository](https://github.com/haotian-liu/LLaVA) for model access
and attribution.
