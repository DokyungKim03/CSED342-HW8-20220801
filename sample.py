# PROVIDED / DO NOT MODIFY: sample.py
import argparse
from pathlib import Path
import torch
from data import choose_device,load_checkpoint,encode_text,decode_tokens,seed_everything,import_model_module


def main(argv=None, require_official=True):
    p=argparse.ArgumentParser(description='Generate text from a saved checkpoint.')
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--module', help='Optional: must match the checkpoint module.')
    p.add_argument('--prompt',default='Once upon a time')
    p.add_argument('--device',default='auto')
    p.add_argument('--max-new-tokens',type=int,default=128)
    p.add_argument('--temperature',type=float,default=.8)
    p.add_argument('--top-k',type=int,default=40)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--threads',type=int,default=2)
    a=p.parse_args(argv)
    device=choose_device(a.device)
    seed_everything(a.seed,a.threads)
    checkpoint,model=load_checkpoint(a.checkpoint,device,a.module,require_official=require_official)
    tokenizer=checkpoint['tokenizer']
    ids=encode_text(a.prompt,tokenizer)
    if not ids:
        p.error('Prompt cannot be empty.')
    x=torch.tensor([ids],dtype=torch.long,device=device)
    # MPS does not need a separate device generator; global seed still applies.
    rng=torch.Generator(device=device).manual_seed(a.seed) if device.type in ('cpu','cuda') else None
    result=import_model_module(checkpoint['module']).generate(model,x,a.max_new_tokens,a.temperature,a.top_k,rng)
    text=decode_tokens(result[0].tolist(),tokenizer)
    print(text,flush=True)
    return text

if __name__=='__main__':
    main()
