# PROVIDED / DO NOT MODIFY: evaluate.py
import argparse
import json
from pathlib import Path
from data import BPE_DIR,choose_device,load_checkpoint,load_manifest,load_split,evaluate_language_model,write_json,seed_everything,require_official_bpe


def main(argv=None, require_official=True):
    p=argparse.ArgumentParser(description='Evaluate a completed test model.')
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',type=Path)
    p.add_argument('--module', help='Optional: must match the checkpoint module.')
    p.add_argument('--split',choices=['val','test'],default='test')
    p.add_argument('--device',default='auto')
    p.add_argument('--batch-size',type=int)
    p.add_argument('--threads',type=int,default=2)
    a=p.parse_args(argv)
    device=choose_device(a.device)
    seed_everything(2026,a.threads)
    ckpt,model=load_checkpoint(a.checkpoint,device,a.module,require_official=False)
    tokenizer=ckpt['tokenizer']
    directory=a.data or BPE_DIR
    manifest=load_manifest(directory,require_official=require_official)
    require_official_bpe(manifest, require_official=require_official)
    if ckpt['dataset_fingerprint']!=manifest['dataset_fingerprint'] or tokenizer!=manifest['tokenizer']:
        raise ValueError('Checkpoint and evaluation data/tokenizer differ.')
    tokens=load_split(directory,a.split,manifest)
    batch_size=a.batch_size or ckpt['train_config']['eval_batch_size']
    metrics=evaluate_language_model(model,tokens,model.config.block_size,batch_size,device,tokenizer,manifest['splits'][a.split]['n_bytes'])
    metrics.update(tokenizer=tokenizer['name'],vocab_size=model.config.vocab_size,split=a.split,checkpoint_step=ckpt['step'],parameters=sum(p.numel() for p in model.parameters()))
    write_json(a.checkpoint.parent/f'{a.split}_metrics.json',metrics)
    print(json.dumps(metrics,indent=2),flush=True)
    return metrics

if __name__=='__main__':
    main()
