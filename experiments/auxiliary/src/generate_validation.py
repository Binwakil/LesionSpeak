"""Greedy validation generation from selected adapters; no test input accepted."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
ROOT=Path(__file__).resolve().parents[3];REV=ROOT / 'experiments/auxiliary'
if REV!=Path(__file__).resolve().parents[1]:raise RuntimeError('Run this script from its experiments/auxiliary/src location')
sys.path.insert(0,str(ROOT/'external_llava_train'))
import torch
from PIL import Image
from transformers import AutoTokenizer,set_seed
from peft import PeftModel
from llava.model import LlavaLlamaForCausalLM
from llava import conversation as conv
from llava.mm_utils import tokenizer_image_token


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--conditions',nargs='+',required=True,choices=['FT','FT-neutral','Lat','Class','LA','Contour-NoHint','Contour-Lat','Contour-LA']);ap.add_argument('--seed',type=int,default=42);args=ap.parse_args()
    protocol=REV/'configs/validation_generation.json';spec=json.loads(protocol.read_text())
    lock=json.loads((REV/'configs/input_lock.json').read_text());base=Path(os.environ['LESIONSPEAK_MODEL_PATH']).expanduser()
    for condition in args.conditions:
        name='manifests/val_FT-neutral.json' if condition=='FT-neutral' else 'manifests/val_FT.json'
        manifest=REV/name
        if digest(manifest)!=lock['files'][name]:raise RuntimeError('Validation manifest changed')
        rows=json.loads(manifest.read_text())
        set_seed(42)
        run=REV/'runs/pilot'/f'{condition}_seed{args.seed}'
        if json.loads((run/'complete.json').read_text())['status']!='PASS':raise RuntimeError('Training incomplete')
        out=run/'validation_generation';out.mkdir(exist_ok=False)
        adapter=run/'best_adapter'
        provenance={'protocol':spec,'protocol_sha256':digest(protocol),'manifest_sha256':digest(manifest),'adapter_sha256':digest(adapter/'adapter_model.safetensors'),'adapter_config_sha256':digest(adapter/'adapter_config.json'),'selection':json.loads((run/'selection.json').read_text()),'script_sha256':digest(__file__)}
        (out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
        model=LlavaLlamaForCausalLM.from_pretrained(str(base),torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,local_files_only=True,attn_implementation='eager')
        vision=model.get_vision_tower()
        if not vision.is_loaded:vision.load_model()
        processor=vision.image_processor
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False).to(device='cuda',dtype=torch.bfloat16).eval()
        llava=model.get_base_model();llava.config.use_cache=True;llava.config.tokenizer_model_max_length=2048;llava.config.tokenizer_padding_side='right'
        tokenizer=AutoTokenizer.from_pretrained(str(base),use_fast=False,local_files_only=True);tokenizer.pad_token=tokenizer.unk_token
        started=time.monotonic();empty=0;capped=0
        with (out/'predictions.jsonl').open('x') as stream:
            for i,row in enumerate(rows):
                conversation=conv.conv_templates['vicuna_v1'].copy()
                conversation.append_message(conversation.roles[0],row['conversations'][0]['value'])
                conversation.append_message(conversation.roles[1],None)
                ids=tokenizer_image_token(conversation.get_prompt(),tokenizer,return_tensors='pt').unsqueeze(0).cuda()
                if ids.shape[1]+575+spec['max_new_tokens']>2048:raise RuntimeError('Generation context would truncate')
                with Image.open(row['image']) as image:
                    pixels=processor.preprocess(image.convert('RGB'),return_tensors='pt')['pixel_values'].to('cuda',torch.bfloat16)
                with torch.inference_mode():
                    result=llava.generate(ids,images=pixels,do_sample=False,num_beams=1,max_new_tokens=spec['max_new_tokens'],use_cache=True,eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id,return_dict_in_generate=True)
                # This LLaVA implementation generates from inputs_embeds: returned
                # sequences contain a synthetic BOS, not the textual input prefix.
                seq=result.sequences[0].tolist()
                if seq and seq[0]==tokenizer.bos_token_id:seq=seq[1:]
                ended=bool(seq and seq[-1]==tokenizer.eos_token_id)
                text=tokenizer.decode(seq,skip_special_tokens=True).strip()
                record={'id':row['id'],'prediction':text,'generated_tokens':len(seq),'ended_with_eos':ended,'hit_token_cap':len(seq)>=spec['max_new_tokens'] and not ended,'status':'ok' if text else 'empty'}
                stream.write(json.dumps(record)+'\n');stream.flush()
                empty+=not bool(text);capped+=record['hit_token_cap']
                if (i+1)%25==0:print(json.dumps({'condition':condition,'completed':i+1,'expected':len(rows)}),flush=True)
        (out/'complete.json').write_text(json.dumps({'status':'PASS','records':len(rows),'empty':empty,'token_cap_hits':capped,'seconds':time.monotonic()-started,'predictions_sha256':digest(out/'predictions.jsonl')},indent=2)+'\n')
        del model,llava,vision;torch.cuda.empty_cache()

if __name__=='__main__':main()
