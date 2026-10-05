"""Train decoder and vision LoRA with a trainable projector; select checkpoints on validation loss."""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
ROOT=Path(__file__).resolve().parents[3];REV=ROOT / 'experiments/auxiliary'
if REV!=Path(__file__).resolve().parents[1]:raise RuntimeError('Run this script from its experiments/auxiliary/src location')
sys.path.insert(0,str(ROOT/'external_llava_train'))
import torch
from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from llava.model import LlavaLlamaForCausalLM
from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
CLIPVisionTower.forward = CLIPVisionTower.forward.__wrapped__  # enable gradients through the encoder
from llava import conversation as conv
from llava.train.train import LazySupervisedDataset, DataArguments, DataCollatorForSupervisedDataset


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=str)+'\n')


class PilotTrainer(Trainer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.best_loss=float('inf');self.gradient_audit=None
    def training_step(self,model,inputs):
        loss=super().training_step(model,inputs)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
        if self.gradient_audit is None:
            grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            finite=all(bool(torch.isfinite(g).all()) for g in grads)
            norm=sum(float(g.float().square().sum()) for g in grads)**0.5
            self.gradient_audit={'finite':finite,'l2_norm':norm,'tensors_with_gradient':len(grads)}
            if not finite or norm<=0:raise RuntimeError('Invalid gradients')
            vision=[n for n,p in model.named_parameters() if p.requires_grad and 'vision_tower' in n and p.grad is not None]
            self.gradient_audit['vision_tensors_with_gradient']=len(vision)
            if len(vision)<200:raise RuntimeError('Vision LoRA received no gradient: %d tensors'%len(vision))
        return loss
    def evaluate(self,*args,**kwargs):
        metrics=super().evaluate(*args,**kwargs)
        loss=metrics['eval_loss']
        if not math.isfinite(loss):raise RuntimeError('Nonfinite validation loss')
        if loss<self.best_loss:
            self.best_loss=loss
            self.model.save_pretrained(Path(self.args.output_dir)/'best_adapter',safe_serialization=True)
            dump(Path(self.args.output_dir)/'selection.json',{'criterion':'minimum plain-validation teacher-forced loss; earliest tie','step':self.state.global_step,'epoch':self.state.epoch,'eval_loss':loss})
        return metrics


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--condition',required=True,choices=['Aux-LA-VT','FT-VT','Contour-Aux-LA-VT']);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    spec=json.loads((REV/'configs/pilot_protocol.json').read_text())
    lock=json.loads((REV/'configs/input_lock.json').read_text())
    for name,digest in lock['files'].items():
        if hashlib.sha256((REV/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Locked input/source changed: '+name)
    aux=json.loads((REV/'configs/input_lock_aux.json').read_text())
    if aux['base_lock_sha256']!=hashlib.sha256((REV/'configs/input_lock.json').read_bytes()).hexdigest():raise RuntimeError('Aux lock base mismatch')
    for name,digest in aux['files'].items():
        if hashlib.sha256((REV/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Locked aux file changed: '+name)
    out=REV/'runs'/('smoke' if args.smoke else 'pilot')/f'{args.condition}_seed{args.seed}'
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'run_spec.json',{'args':vars(args),'protocol':spec,'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_lock_sha256':hashlib.sha256((REV/'configs/input_lock.json').read_bytes()).hexdigest()})
    set_seed(args.seed);torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    base=Path(os.environ['LESIONSPEAK_MODEL_PATH']).expanduser()
    model=LlavaLlamaForCausalLM.from_pretrained(str(base),torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,local_files_only=True,attn_implementation='eager')
    vt=model.get_vision_tower()
    if not vt.is_loaded:vt.load_model()
    model.requires_grad_(False)
    targets=[n for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and n.split('.')[-1] in spec['lora_targets'] and 'vision_tower' not in n and 'mm_projector' not in n]
    vision_targets=[n for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and 'vision_tower' in n and 'encoder.layers' in n and n.split('.')[-1] in ('q_proj','k_proj','v_proj','out_proj','fc1','fc2')]
    if len(vision_targets)!=24*6:raise RuntimeError('Unexpected vision LoRA targets: %d'%len(vision_targets))
    targets=targets+vision_targets
    model=get_peft_model(model,LoraConfig(r=32,lora_alpha=64,lora_dropout=.05,bias='none',task_type='CAUSAL_LM',target_modules=targets,modules_to_save=['mm_projector']))
    model.config.use_cache=False;model.config.tokenizer_model_max_length=2048;model.config.tokenizer_padding_side='right'
    model.enable_input_require_grads()
    # Reentrant checkpointing of CLIP layers drops the graph unless the (frozen) patch
    # embedding output requires grad; mirror enable_input_require_grads for the encoder.
    model.get_vision_tower().vision_tower.vision_model.embeddings.register_forward_hook(lambda m,i,o:o.requires_grad_(True))
    tokenizer=AutoTokenizer.from_pretrained(str(base),use_fast=False,local_files_only=True,model_max_length=2048,padding_side='right');tokenizer.pad_token=tokenizer.unk_token
    conv.default_conversation=conv.conv_templates['vicuna_v1']
    params=[{'name':n,'shape':list(p.shape),'count':p.numel()} for n,p in model.named_parameters() if p.requires_grad]
    if not params or any(('lora_' not in p['name'] and 'mm_projector.modules_to_save' not in p['name']) or ('vision_tower' in p['name'] and 'lora_' not in p['name']) for p in params):raise RuntimeError('Trainability mismatch')
    if not any('vision_tower' in p['name'] for p in params):raise RuntimeError('Vision LoRA not trainable')
    if not any('mm_projector.modules_to_save' in p['name'] for p in params):raise RuntimeError('Projector not trainable')
    dump(out/'trainability.json',{'total_trainable':sum(p['count'] for p in params),'lora_trainable':sum(p['count'] for p in params if 'lora_' in p['name'] and 'vision_tower' not in p['name']),'projector_trainable':sum(p['count'] for p in params if 'mm_projector' in p['name']),'vision_lora_trainable':sum(p['count'] for p in params if 'vision_tower' in p['name']),'lora_scaling':2,'tensors':params})
    dargs=DataArguments(is_multimodal=True,image_folder='/',image_aspect_ratio='pad');dargs.image_processor=vt.image_processor;dargs.mm_use_im_start_end=False
    train=LazySupervisedDataset(str(REV/{'Aux-LA-VT':'manifests/aux/train_Aux-LA.json','FT-VT':'manifests/train_FT.json','Contour-Aux-LA-VT':'manifests/aux/train_Contour-Aux-LA.json'}[args.condition]),tokenizer,dargs)
    val=LazySupervisedDataset(str(REV/'manifests'/('val_FT-neutral.json' if args.condition=='FT-neutral' else 'val_FT.json')),tokenizer,dargs)
    if args.smoke:
        train=torch.utils.data.Subset(train,list(range(2)));val=torch.utils.data.Subset(val,list(range(2)))
    targs=TrainingArguments(output_dir=str(out),num_train_epochs=spec['epochs'],max_steps=2 if args.smoke else -1,per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=1 if args.smoke else 8,learning_rate=1e-4,weight_decay=0.,warmup_ratio=.03,lr_scheduler_type='cosine',optim='adamw_torch',bf16=True,tf32=False,gradient_checkpointing=True,evaluation_strategy='steps' if args.smoke else 'epoch',eval_steps=2 if args.smoke else None,save_strategy='no',logging_steps=1 if args.smoke else 10,report_to=[],remove_unused_columns=False,dataloader_num_workers=2,seed=args.seed,data_seed=args.seed,label_names=['labels'],prediction_loss_only=True)
    trainer=PilotTrainer(model=model,args=targs,train_dataset=train,eval_dataset=val,data_collator=DataCollatorForSupervisedDataset(tokenizer),tokenizer=tokenizer)
    name,probe=next((n,p) for n,p in model.named_parameters() if 'lora_B' in n)
    before=probe.detach().cpu().clone()
    result=trainer.train()
    changed=not torch.equal(before,probe.detach().cpu())
    if not changed:raise RuntimeError('Adapter probe did not update')
    final=trainer.evaluate()
    if args.smoke:
        # Verify all serialized adapter tensors round-trip exactly, then restore them.
        from safetensors.torch import load_file
        model.save_pretrained(out/'roundtrip_adapter',safe_serialization=True)
        saved=load_file(str(out/'roundtrip_adapter/adapter_model.safetensors'))
        state=get_peft_model_state_dict(model)
        if set(saved)!=set(state) or any(not torch.equal(saved[k],v.detach().cpu()) for k,v in state.items()):raise RuntimeError('Adapter serialization mismatch')
        with torch.no_grad():probe.zero_()
        set_peft_model_state_dict(model,saved)
        restored=get_peft_model_state_dict(model)
        if any(not torch.equal(saved[k],v.detach().cpu()) for k,v in restored.items()):raise RuntimeError('Adapter reload mismatch')
    trainer.save_state()
    dump(out/'complete.json',{'status':'PASS','training':result.metrics,'final_validation':final,'best_validation_loss':trainer.best_loss,'gradient_audit':trainer.gradient_audit,'probe_updated':changed,'probe_name':name,'serialization_roundtrip':True if args.smoke else None,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'elapsed_seconds':time.monotonic()-started,'checkpoint_kind':'inference adapter only; optimizer resumption unavailable'})

if __name__=='__main__':main()
