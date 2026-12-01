"""Checkpoint-verified, three-turn inference using the study's MRI renderer.

Run from the repository root: python -m lesionspeak.inference --help
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/auxiliary/src'))
sys.path.insert(0, str(ROOT / 'external_llava_train'))
from render_mri import render_mri, sha256_file
from build_aux import INTRO, Q1, Q2, Q3
from lesion_guidance import SEQUENCES

REGISTRY_PATH = Path(__file__).with_name('checkpoints.json')


def registry():
    return json.loads(REGISTRY_PATH.read_text())


def validate_adapter(path, seed):
    """Reject a different checkpoint, incomplete export, or incompatible adapter."""
    path = Path(path)
    expected = registry()['models'][str(seed)]
    if sha256_file(path / 'adapter_model.safetensors') != expected['sha256']:
        raise ValueError(f'Adapter checksum does not match the selected seed {seed} checkpoint')
    config = json.loads((path / 'adapter_config.json').read_text())
    if config.get('peft_type') != 'LORA' or config.get('modules_to_save') != ['mm_projector']:
        raise ValueError('Expected LoRA with the trained multimodal projector')
    if config.get('r') != 32 or config.get('lora_alpha') != 64:
        raise ValueError('Unexpected LoRA rank or scaling')
    if not any('vision_tower' in name for name in config.get('target_modules', [])):
        raise ValueError('The proposed checkpoint must contain vision adapters')
    return path


def prepare_mri(path):
    import nibabel as nib
    import numpy as np
    path = Path(path)
    if not path.name.lower().endswith(('.nii', '.nii.gz')):
        raise ValueError('Choose one 3D NIfTI MRI (.nii or .nii.gz)')
    header = nib.load(str(path))
    if len(header.shape) != 3 or np.prod(header.shape, dtype=np.int64) > 64_000_000:
        raise ValueError('Expected a 3D volume of at most 64 million voxels')
    return render_mri(path)


class Predictor:
    """One model per process; serialize requests to avoid shared dialogue/GPU state."""

    def __init__(self, seed=42, adapter=None, base=None, device='cuda:0'):
        if str(seed) not in registry()['models']:
            raise ValueError('Choose seed 42, 43, or 44')
        self.seed = int(seed)
        self.adapter = adapter
        self.base = base or os.environ.get('LESIONSPEAK_MODEL_PATH')
        self.device = device
        self.model = None
        self.lock = threading.Lock()

    def _load(self):
        if self.model is not None:
            return
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, set_seed
        from peft import PeftModel
        from llava.model import LlavaLlamaForCausalLM
        from llava.model.language_model.llava_llama import LlavaConfig

        if self.device == 'cpu':
            # Opt-in CPU fallback: float32 (CPU bfloat16 is slow or unsupported). Much slower
            # than the GPU protocol and not bit-identical to its bfloat16 outputs.
            self.dtype = torch.float32
        else:
            if not torch.cuda.is_available() or not self.device.startswith('cuda'):
                raise RuntimeError('This reference implementation requires a CUDA GPU (24 GB recommended); use --device cpu for a slow CPU fallback')
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError('A GPU supporting bfloat16 is required by the study protocol')
            self.dtype = torch.bfloat16
        spec = registry()
        entry = spec['models'][str(self.seed)]
        adapter = self.adapter
        if adapter is None:
            if not entry['repo_id'] or not entry['revision']:
                raise RuntimeError('This checkpoint has not been published yet. Supply --adapter with a selected local checkpoint.')
            adapter = snapshot_download(entry['repo_id'], revision=entry['revision'],
                                        allow_patterns=['adapter_config.json', 'adapter_model.safetensors'])
        adapter = validate_adapter(adapter, self.seed)
        base = self.base or snapshot_download(
            spec['base_model'], revision=spec['base_revision'],
            allow_patterns=['*.json', '*.model', '*.bin', '*.safetensors'])
        # Pin CLIP as well as the base model; cached files also work in HF offline mode.
        vision = snapshot_download(spec['vision_model'], revision=spec['vision_revision'],
                                   allow_patterns=['config.json', 'preprocessor_config.json', 'pytorch_model.bin'])
        config = LlavaConfig.from_pretrained(base)
        config.mm_vision_tower = vision
        # Transformers 4.37 can auto-select SDPA when an explicit config merely
        # defaults to eager. Set the internal choice before from_pretrained.
        config._attn_implementation = 'eager'
        set_seed(42)  # Generation seed, independent of the adapter's training seed.
        model = LlavaLlamaForCausalLM.from_pretrained(
            base, config=config, torch_dtype=self.dtype,
            low_cpu_mem_usage=True, attn_implementation='eager')
        if model.config._attn_implementation != 'eager':
            raise RuntimeError('Expected the study\'s eager attention implementation')
        tower = model.get_vision_tower()
        if not tower.is_loaded:
            tower.load_model()
        self.processor = tower.image_processor
        # Initialize CLIP BEFORE loading PEFT, otherwise vision adapter keys are lost.
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        model = model.to(device=self.device, dtype=self.dtype).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(base, use_fast=False)
        self.tokenizer.pad_token = self.tokenizer.unk_token
        self.model = model.get_base_model()
        self.model.config.use_cache = True
        self.model.config.tokenizer_model_max_length = 2048
        self.model.config.tokenizer_padding_side = 'right'

    def predict_montage(self, montage, sequence, on_answer=None):
        """on_answer(turn_index, text) is called after each of the three turns, if given."""
        if sequence not in SEQUENCES:
            raise ValueError(f'Unknown MRI sequence: {sequence}')
        if montage.size != (336, 336):
            raise ValueError('Expected the study renderer\'s 336x336 montage')
        import torch
        from llava import conversation
        from llava.mm_utils import tokenizer_image_token
        with self.lock:
            self._load()
            pixels = self.processor.preprocess(montage.convert('RGB'), return_tensors='pt')['pixel_values']
            pixels = pixels.to(device=self.device, dtype=self.dtype)
            chat = conversation.conv_templates['vicuna_v1'].copy()
            answers = []
            capped = []
            for question in [INTRO.format(sequence=SEQUENCES[sequence]) + Q1, Q2, Q3]:
                chat.append_message(chat.roles[0], question)
                chat.append_message(chat.roles[1], None)
                ids = tokenizer_image_token(chat.get_prompt(), self.tokenizer, return_tensors='pt')
                ids = ids.unsqueeze(0).to(self.device)
                if ids.shape[1] + 575 + 256 > 2048:
                    raise ValueError('Generated dialogue exceeds the study context limit; no silent truncation applied')
                with torch.inference_mode():
                    output = self.model.generate(
                        ids, images=pixels, do_sample=False, num_beams=1, max_new_tokens=256,
                        use_cache=True, eos_token_id=self.tokenizer.eos_token_id,
                        pad_token_id=self.tokenizer.pad_token_id, return_dict_in_generate=True)
                tokens = output.sequences[0].tolist()
                if tokens and tokens[0] == self.tokenizer.bos_token_id:
                    tokens = tokens[1:]
                text = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
                chat.messages[-1][1] = text
                answers.append(text)
                if on_answer is not None:
                    on_answer(len(answers) - 1, text)
                capped.append(len(tokens) >= 256 and tokens[-1] != self.tokenizer.eos_token_id)
        return dict(hemisphere=answers[0], compartments=answers[1], finding=answers[2],
                    seed=self.seed, token_cap_reached=any(capped))

    def predict(self, path, sequence, on_answer=None):
        montage, metadata = prepare_mri(path)
        result = self.predict_montage(montage, sequence, on_answer)
        result['preprocessing'] = metadata
        return montage, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mri', required=True)
    parser.add_argument('--sequence', choices=SEQUENCES, required=True)
    parser.add_argument('--seed', type=int, choices=[42, 43, 44], default=42)
    parser.add_argument('--adapter', help='Optional selected local adapter directory')
    parser.add_argument('--base', help='Optional local LLaVA-v1.5-7B directory')
    parser.add_argument('--device', default='cuda:0', help='cuda:N (study protocol, bfloat16) or cpu (slow float32 fallback)')
    args = parser.parse_args()
    predictor = Predictor(args.seed, args.adapter, args.base, args.device)
    _, result = predictor.predict(args.mri, args.sequence)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
