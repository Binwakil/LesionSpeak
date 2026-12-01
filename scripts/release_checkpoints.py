"""Export selected adapters without data/private paths; optionally publish to HF.

Export is the default. --upload requires a local `hf auth login` with write access.
Never put a token on the command line or in the repository.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lesionspeak.inference import REGISTRY_PATH, registry, sha256_file, validate_adapter

FILES = ['README.md', 'adapter_config.json', 'adapter_model.safetensors',
         'provenance.json', 'LICENSE', 'NOTICE']
LICENSE_URL = 'https://raw.githubusercontent.com/meta-llama/llama/llama_v2/LICENSE'


def model_card(seed, checkpoint):
    return f'''---
language: en
license: llama2
base_model: liuhaotian/llava-v1.5-7b
base_model_relation: adapter
library_name: peft
pipeline_tag: image-text-to-text
inference: false
tags:
  - llava
  - lora
  - brain-mri
  - medical-imaging
  - arxiv:2611.36529
---

# LesionSpeak Aux-LA-VT — seed {seed}

Selected checkpoint from **LesionSpeak**, published in *Smart Health* 42 (2026),
100734. [Paper](https://doi.org/10.1016/j.smhl.2026.100734) ·
[Code and local frontend](https://github.com/Binwakil/LesionSpeak).

This is a PEFT adapter, not a standalone Transformers model. It includes decoder
LoRA, vision-encoder LoRA, and the trained multimodal projector. It requires the
original LLaVA-v1.5-7B architecture from the linked code repository and its CLIP
ViT-L/14-336 tower. Initialize the vision tower before loading this adapter.
The base model weights, training images, masks, findings, and patient identifiers
are not included.

## Run locally

Follow the [React frontend setup](https://github.com/Binwakil/LesionSpeak#try-the-model-in-your-browser)
to install dependencies and build the app. Then, from the repository root:

```bash
python frontend/server.py --seed {seed}
```

Open http://127.0.0.1:7861, upload an authorized, deidentified 3D `.nii` or `.nii.gz`
MRI, choose its acquisition sequence, and generate a finding. A CUDA GPU with
24 GB VRAM is recommended. The first run downloads the base and adapter weights.
There is no hosted inference endpoint for this release.

## Protocol and selection

The MRI-only renderer samples four axial planes at fractions 0.2, 0.4, 0.6, and
0.8 of the nonzero MRI extent and builds a 336-pixel 2×2 montage. Sequence identity
is supplied as metadata. Staged inference predicts hemisphere, then represented
compartments, then the finding using its own preceding answers. No mask or
ground-truth lesion answer is supplied at inference. Decoding is greedy, with
256 new tokens per turn and a 2,048-token context limit.

Training used 1,938 sequence-level image–report records. The selected checkpoint
is step {checkpoint['step']}, using minimum plain-validation teacher-forced loss
with the earliest tie. LoRA rank is 32, alpha 64, dropout 0.05. Trainable counts:
79,953,920 decoder adapters; 14,155,776 vision adapters; 20,979,712 projector.
The training seed is {seed}; inference uses deterministic greedy decoding.

Across the three released training seeds (42/43/44), test BLEU-1 is 30.89 ± 1.16,
BLEU-4 10.46 ± 0.74, ROUGE-L 34.00 ± 0.95, and BERTScore-F1 57.27 ± 0.59 on 580
records. Reference-text laterality agreement is 70.48 ± 2.59% on 402 eligible
records. These are means and sample standard deviations across seeds, not this
single checkpoint's score or a confidence interval. See the paper for controls
and metric definitions.

## Scope and limitations

Research use only: no clinical reader evaluation was performed. Text similarity
and reference laterality agreement are not clinical accuracy. Sparse montages
can omit findings, and generated findings can contain unsupported statements.
Data are lesion-enriched AutoRG-Brain-derived cohorts; normal-case and external
institutional performance are not established. The test partition had already
been examined and does not provide an untouched confirmatory evaluation.

## Terms

This adapter is derived from LLaVA-v1.5-7B (Vicuna/Llama 2). The included Llama 2
Community License and its acceptable-use requirements apply; consult the
[base model card](https://huggingface.co/liuhaotian/llava-v1.5-7b) as well.
The code repository's Apache-2.0 license does not replace model or dataset terms.
Dataset access remains subject to AutoRG-Brain and its source datasets' terms.
`provenance.json` records the weight checksum and selection details.
'''


def export_one(source_runs, protocol, destination, seed, license_text):
    name = f'Aux-LA-VT_seed{seed}'
    selected = protocol['adapters'][name]
    source = validate_adapter(source_runs / name / 'best_adapter', seed)
    if selected['adapter_sha256'] != registry()['models'][str(seed)]['sha256']:
        raise ValueError('Selection protocol and release registry disagree')
    destination.mkdir(parents=True, exist_ok=False)
    config = json.loads((source / 'adapter_config.json').read_text())
    config['base_model_name_or_path'] = registry()['base_model']
    # Refuse unknown path fields rather than publishing them silently.
    for value in config.values():
        if isinstance(value, str) and (value.startswith('/') or ':\\' in value):
            raise ValueError('Unexpected local path in adapter configuration')
    (destination / 'adapter_config.json').write_text(json.dumps(config, indent=2) + '\n')
    shutil.copyfile(source / 'adapter_model.safetensors', destination / 'adapter_model.safetensors')
    selection = {key: selected['selection'][key] for key in ['criterion', 'step', 'epoch', 'eval_loss']}
    provenance = dict(model='Aux-LA-VT', training_seed=seed, selection=selection,
                      adapter_sha256=sha256_file(destination / 'adapter_model.safetensors'),
                      base_model=registry()['base_model'], base_revision=registry()['base_revision'],
                      vision_model=registry()['vision_model'], vision_revision=registry()['vision_revision'],
                      paper_doi='10.1016/j.smhl.2026.100734')
    (destination / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    (destination / 'README.md').write_text(model_card(seed, selection))
    (destination / 'LICENSE').write_text(license_text)
    (destination / 'NOTICE').write_text('Llama 2 is licensed under the LLAMA 2 Community License, '
                                      'Copyright (c) Meta Platforms, Inc. All Rights Reserved.\n')
    validate_adapter(destination, seed)


def publish(destination, namespace, seed):
    from huggingface_hub import HfApi
    api = HfApi()
    api.whoami()  # Fail before creating anything if authentication is unavailable.
    repo_id = f'{namespace}/LesionSpeak-Aux-LA-VT-seed{seed}'
    if sorted(p.name for p in destination.iterdir()) != sorted(FILES):
        raise ValueError('Release folder contains unexpected files')
    api.create_repo(repo_id, repo_type='model', private=False, exist_ok=True)
    commit = api.upload_folder(repo_id=repo_id, folder_path=str(destination), allow_patterns=FILES,
                               commit_message=f'Release selected LesionSpeak Aux-LA-VT seed {seed}')
    # Check public access and the hosted weight hash without using the user's token.
    info = HfApi(token=False).model_info(repo_id, revision=commit.oid, files_metadata=True)
    weight = next(item for item in info.siblings if item.rfilename == 'adapter_model.safetensors')
    if info.private or weight.lfs.sha256 != registry()['models'][str(seed)]['sha256']:
        raise RuntimeError('Public checkpoint verification failed')
    spec = registry()
    spec['models'][str(seed)].update(repo_id=repo_id, revision=commit.oid)
    REGISTRY_PATH.write_text(json.dumps(spec, indent=2) + '\n')
    readme = ROOT / 'README.md'
    start, end = '<!-- CHECKPOINT_RELEASES_START -->', '<!-- CHECKPOINT_RELEASES_END -->'
    before, rest = readme.read_text().split(start, 1)
    _, after = rest.split(end, 1)
    rows = ['| Model | Training seed | Download |', '|---|---|---|']
    for key, item in spec['models'].items():
        link = f"[Hugging Face](https://huggingface.co/{item['repo_id']})" if item['revision'] else 'Publication pending'
        rows.append(f'| Aux-LA-VT | {key} | {link} |')
    readme.write_text(before + start + '\n' + '\n'.join(rows) + '\n' + end + after)
    print(f'Public and verified: https://huggingface.co/{repo_id}/tree/{commit.oid}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-runs', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New ignored release directory')
    parser.add_argument('--namespace', help='Required with --upload')
    parser.add_argument('--upload', action='store_true')
    parser.add_argument('--reuse-export', action='store_true', help='Upload an already prepared export')
    args = parser.parse_args()
    if args.upload and not args.namespace:
        parser.error('--upload requires --namespace')
    protocol = json.loads(args.protocol.read_text())
    if not args.reuse_export:
        with urllib.request.urlopen(LICENSE_URL, timeout=30) as response:
            license_text = response.read().decode()
        if 'LLAMA 2 COMMUNITY LICENSE AGREEMENT' not in license_text.upper():
            raise ValueError('Unexpected upstream license document')
        for seed in [42, 43, 44]:
            export_one(args.source_runs, protocol, args.output / f'Aux-LA-VT_seed{seed}', seed, license_text)
    for seed in [42, 43, 44]:
        destination = args.output / f'Aux-LA-VT_seed{seed}'
        validate_adapter(destination, seed)
        print(f'Validated export: {destination}', flush=True)
        if args.upload:
            publish(destination, args.namespace, seed)


if __name__ == '__main__':
    main()
