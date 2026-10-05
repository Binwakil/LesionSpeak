"""Generate direct or staged validation findings with vision LoRA; optional patient-image shuffling."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[3]; REV = ROOT / 'experiments/auxiliary'
if REV != Path(__file__).resolve().parents[1]: raise RuntimeError('Run this script from its experiments/auxiliary/src location')
sys.path.insert(0, str(ROOT / 'external_llava_train')); sys.path.insert(0, str(Path(__file__).parent))
import torch
from PIL import Image
from transformers import AutoTokenizer, set_seed
from peft import PeftModel
from llava.model import LlavaLlamaForCausalLM
from llava import conversation as conv
from llava.mm_utils import tokenizer_image_token
from build_aux import INTRO, Q1, Q2, Q3
from lesion_guidance import SEQUENCES


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--condition', required=True, choices=['Aux-LA-VT', 'FT-VT', 'Contour-Aux-LA-VT'])
    ap.add_argument('--modes', nargs='+', default=['staged', 'direct', 'staged_shuffled', 'direct_shuffled'])
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    spec = json.loads((REV / 'configs/validation_generation.json').read_text())
    rows = json.loads((REV / 'manifests/val_FT.json').read_text())
    shuffled = json.loads((REV / 'manifests/validation_controls/shuffled.json').read_text())
    controls = json.loads((REV / 'audits/validation_controls.json').read_text())
    if digest(REV / 'manifests/validation_controls/shuffled.json') != controls['manifest_hashes']['shuffled']:
        raise RuntimeError('Shuffled manifest changed')
    lock = json.loads((REV / 'configs/input_lock.json').read_text())
    if digest(REV / 'manifests/val_FT.json') != lock['files']['manifests/val_FT.json']:
        raise RuntimeError('Validation manifest changed')
    assert [r['id'] for r in rows] == [r['id'] for r in shuffled]
    registry = {r['id']: r for r in json.loads((REV / 'private/source_registry.json').read_text())}
    run = REV / 'runs/pilot' / f'{args.condition}_seed{args.seed}'
    if json.loads((run / 'complete.json').read_text())['status'] != 'PASS': raise RuntimeError('Training incomplete')
    base = Path(os.environ['LESIONSPEAK_MODEL_PATH']).expanduser(); adapter = run / 'best_adapter'
    set_seed(42)
    model = LlavaLlamaForCausalLM.from_pretrained(str(base), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True, attn_implementation='eager')
    vision = model.get_vision_tower()
    if not vision.is_loaded: vision.load_model()
    processor = vision.image_processor
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).to(device='cuda', dtype=torch.bfloat16).eval()
    llava = model.get_base_model(); llava.config.use_cache = True; llava.config.tokenizer_model_max_length = 2048; llava.config.tokenizer_padding_side = 'right'
    tokenizer = AutoTokenizer.from_pretrained(str(base), use_fast=False, local_files_only=True); tokenizer.pad_token = tokenizer.unk_token

    def ask(c, pixels):
        ids = tokenizer_image_token(c.get_prompt(), tokenizer, return_tensors='pt').unsqueeze(0).cuda()
        if ids.shape[1] + 575 + spec['max_new_tokens'] > 2048: raise RuntimeError('Context would truncate')
        with torch.inference_mode():
            out = llava.generate(ids, images=pixels, do_sample=False, num_beams=1, max_new_tokens=spec['max_new_tokens'], use_cache=True,
                                 eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id, return_dict_in_generate=True)
        seq = out.sequences[0].tolist()
        if seq and seq[0] == tokenizer.bos_token_id: seq = seq[1:]
        ended = bool(seq and seq[-1] == tokenizer.eos_token_id)
        return tokenizer.decode(seq, skip_special_tokens=True).strip(), len(seq), ended

    for mode in args.modes:
        out = run / f'aux_{mode}'; out.mkdir(exist_ok=False)
        (out / 'provenance.json').write_text(json.dumps({'mode': mode, 'protocol': spec, 'adapter_sha256': digest(adapter / 'adapter_model.safetensors'),
                                                         'selection': json.loads((run / 'selection.json').read_text()), 'script_sha256': digest(__file__)}, indent=2) + '\n')
        started = time.monotonic(); empty = capped = 0
        with (out / 'predictions.jsonl').open('x') as stream:
            for i, (row, srow) in enumerate(zip(rows, shuffled)):
                image = srow['image'] if mode.endswith('shuffled') else row['image']
                with Image.open(image) as im:
                    pixels = processor.preprocess(im.convert('RGB'), return_tensors='pt')['pixel_values'].to('cuda', torch.bfloat16)
                c = conv.conv_templates['vicuna_v1'].copy(); record = {'id': row['id'], 'image': image}
                if mode.startswith('staged'):
                    c.append_message(c.roles[0], INTRO.format(sequence=SEQUENCES[registry[row['id']]['sequence']]) + Q1); c.append_message(c.roles[1], None)
                    record['side_answer'], _, _ = ask(c, pixels); c.messages[-1][1] = record['side_answer']
                    c.append_message(c.roles[0], Q2); c.append_message(c.roles[1], None)
                    record['class_answer'], _, _ = ask(c, pixels); c.messages[-1][1] = record['class_answer']
                    c.append_message(c.roles[0], Q3); c.append_message(c.roles[1], None)
                else:
                    c.append_message(c.roles[0], row['conversations'][0]['value']); c.append_message(c.roles[1], None)
                text, n, ended = ask(c, pixels)
                record.update(prediction=text, generated_tokens=n, ended_with_eos=ended, hit_token_cap=n >= spec['max_new_tokens'] and not ended, status='ok' if text else 'empty')
                stream.write(json.dumps(record) + '\n'); stream.flush()
                empty += not text; capped += record['hit_token_cap']
                if (i + 1) % 50 == 0: print(json.dumps({'condition': args.condition, 'mode': mode, 'completed': i + 1}), flush=True)
        (out / 'complete.json').write_text(json.dumps({'status': 'PASS', 'records': len(rows), 'empty': empty, 'token_cap_hits': capped,
                                                       'seconds': time.monotonic() - started, 'predictions_sha256': digest(out / 'predictions.jsonl')}, indent=2) + '\n')


if __name__ == '__main__':
    main()
