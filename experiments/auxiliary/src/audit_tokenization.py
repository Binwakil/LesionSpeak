"""Check training/validation token supervision and context limits without loading model weights."""
import copy
import hashlib
import json
import sys
from pathlib import Path
import os

REV=Path(__file__).resolve().parents[1]
ROOT=REV.parents[1]
sys.path.insert(0,str(ROOT/'external_llava_train'))
from transformers import AutoTokenizer
from llava import conversation as conversation_lib
from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
from llava.train.train import preprocess


def main():
    tokenizer=AutoTokenizer.from_pretrained(str(Path(os.environ['LESIONSPEAK_MODEL_PATH']).expanduser()),
                                            use_fast=False,local_files_only=True)
    tokenizer.pad_token=tokenizer.unk_token
    tokenizer.model_max_length=2048
    conversation_lib.default_conversation=conversation_lib.conv_templates['vicuna_v1']
    summary={'context_limit':2048,'image_patch_tokens':576,'template':'vicuna_v1',
             'status':'PASS','manifests':{},'limits':'No model forward/backward or clinical correctness check.'}
    paths=sorted((REV/'manifests').glob('train_*.json'))+[REV/'manifests/val_FT.json']
    paths.append(REV/'manifests/val_FT-neutral.json')
    if len(paths)!=10 or not all(p.exists() for p in paths):
        raise RuntimeError('Expected eight training manifests and two validation manifests')
    for path in paths:
        stats={'records':0,'zero_supervision':0,'invalid_image_tokens':0,
               'truncated_records':0,'max_expanded_tokens':0,'max_supervised_tokens':0,
               'target_token_mismatch':0,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        for record in json.loads(path.read_text()):
            item=preprocess([copy.deepcopy(record['conversations'])],tokenizer,has_image=True)
            ids=item['input_ids'][0];labels=item['labels'][0]
            active=labels[labels!=IGNORE_INDEX]
            expanded=len(ids)+575
            stats['records']+=1
            stats['zero_supervision']+=int(len(active)==0)
            stats['invalid_image_tokens']+=int(int((ids==IMAGE_TOKEN_INDEX).sum())!=1)
            stats['truncated_records']+=int(expanded>2048)
            stats['max_expanded_tokens']=max(stats['max_expanded_tokens'],expanded)
            stats['max_supervised_tokens']=max(stats['max_supervised_tokens'],len(active))
            # Compare tokens to the reference plus EOS, without exposing its text.
            expected=tokenizer(record['conversations'][1]['value']+tokenizer.eos_token,
                               add_special_tokens=False).input_ids
            stats['target_token_mismatch']+=int(active.tolist()!=expected)
        summary['manifests'][path.name]=stats
        if any(stats[k] for k in ['zero_supervision','invalid_image_tokens','truncated_records','target_token_mismatch']):
            summary['status']='FAIL'
    (REV/'audits/tokenization.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    if summary['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':main()
