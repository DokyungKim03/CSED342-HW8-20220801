# PROVIDED / DO NOT MODIFY: train.py
"""Train an HW8 model and select its best checkpoint by validation NLL."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import torch
from data import ROOT, BPE_DIR, choose_device, load_manifest, load_split, seed_everything, synchronize, evaluate_language_model, write_json, require_official_bpe, import_model_module
from model import get_batch
from model_config import GPTConfig, check_model_rules


def step_learning_rate(step, settings):
    warmup = min(settings['warmup_steps'], settings['max_steps'])
    peak = settings['learning_rate']
    if warmup and step <= warmup:
        return peak * step / warmup
    progress = min(1., max(0., (step-warmup)/max(1, settings['max_steps']-warmup)))
    floor = peak * settings['min_lr_ratio']
    return floor + (peak-floor)*0.5*(1+math.cos(math.pi*progress))


def main(argv=None, require_official=True):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--module', default='model')
    p.add_argument('--data', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--config', type=Path, default=ROOT/'configs/small.json')
    p.add_argument('--device', default='auto')
    p.add_argument('--steps', type=int)
    p.add_argument('--seed', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--eval-interval', type=int)
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args(argv)
    directory = a.data or BPE_DIR
    out = a.out or ROOT/'runs'/'required'
    if out.exists() and any(out.iterdir()):
        p.error(f'{out} is not empty; choose a fresh run directory.')
    settings = json.loads(a.config.read_text())['train']
    for key, value in {'max_steps':a.steps,'seed':a.seed,'learning_rate':a.lr,'batch_size':a.batch_size,'eval_interval':a.eval_interval}.items():
        if value is not None:
            settings[key] = value
    for key in ('max_steps','batch_size','eval_interval','eval_batch_size'):
        if not isinstance(settings[key], int) or settings[key]<1:
            p.error(f'{key} must be a positive integer.')
    if a.threads<1 or not math.isfinite(settings['learning_rate']) or settings['learning_rate']<=0:
        p.error('Invalid threads or learning rate.')
    if not math.isfinite(settings['weight_decay']) or settings['weight_decay']<0 or settings['warmup_steps']<0 or not 0<=settings['min_lr_ratio']<=1:
        p.error('Invalid optimizer/scheduler settings.')
    if settings['grad_clip'] is not None and (not math.isfinite(settings['grad_clip']) or settings['grad_clip']<=0):
        p.error('Invalid gradient clipping.')
    device = choose_device(a.device)
    seed_everything(settings['seed'], a.threads)
    manifest = load_manifest(directory, require_official=require_official)
    tokenizer = manifest['tokenizer']
    require_official_bpe(manifest, require_official=require_official)
    train_tokens = load_split(directory,'train',manifest)
    val_tokens = load_split(directory,'val',manifest)
    module = import_model_module(a.module)
    config_type = GPTConfig if a.module == 'model' else getattr(module, 'GPTConfig', GPTConfig)
    config = config_type()
    model = module.GPT(config).to(device)
    _, count = check_model_rules(model, config, a.module)
    params = list(model.parameters())
    opt = torch.optim.AdamW([{'params':[v for v in params if v.ndim>=2],'weight_decay':settings['weight_decay']}, {'params':[v for v in params if v.ndim<2],'weight_decay':0.0}], lr=settings['learning_rate'], betas=(0.9,0.95))
    optimizer_hook = getattr(module, 'configure_optimizer', None) if a.module != 'model' else None
    schedule_hook = getattr(module, 'learning_rate', None) if a.module != 'model' else None
    if optimizer_hook:
        opt = optimizer_hook(model, dict(settings))
    scales = [group['lr'] / settings['learning_rate'] for group in opt.param_groups]
    rng = torch.Generator().manual_seed(settings['seed']+1)
    out.mkdir(parents=True, exist_ok=True)
    environment = {'torch':str(torch.__version__),'device':str(device),'device_name':torch.cuda.get_device_name(device) if device.type=='cuda' else str(device),'cuda_version':torch.version.cuda}
    settings_record = {'model':asdict(config),'module':a.module,'train':settings,'tokenizer':tokenizer,'dataset_fingerprint':manifest['dataset_fingerprint'],'environment':environment}
    write_json(out/'run_config.json',settings_record)
    print(f'{a.module} (BPE-512): {count:,} params, {train_tokens.numel():,} train tokens, device={device}',flush=True)
    best_nll, best_step = math.inf, 0
    history=[]
    train_seconds, eval_seconds, checkpoint_seconds = 0.,0.,0.
    tokens_seen, raw_bytes_seen = 0,0
    # Each sampled target's decoded byte length, not a corpus-average estimate.
    from data import token_length
    lengths = torch.tensor([token_length(i,tokenizer) for i in range(config.vocab_size)], device=device,dtype=torch.long)
    bytes_seen = torch.zeros((),device=device,dtype=torch.long)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    started = time.perf_counter()
    def save(name, step, metrics):
        nonlocal checkpoint_seconds
        t = time.perf_counter()
        checkpoint={'schema_version':1,'model_state':{k:v.detach().cpu() for k,v in model.state_dict().items()},'model_config':asdict(config),'train_config':settings,'tokenizer':tokenizer,'dataset_fingerprint':manifest['dataset_fingerprint'],'source_sha256':manifest['source_sha256'],'module':a.module,'step':step,'val_metrics':metrics,'best_val_nll':best_nll,'environment':environment}
        tmp=out/(name+'.tmp')
        torch.save(checkpoint,tmp)
        tmp.replace(out/name)
        checkpoint_seconds+=time.perf_counter()-t
    def evaluate_at(step):
        nonlocal best_nll,best_step,eval_seconds
        synchronize(device)
        t=time.perf_counter()
        metrics=evaluate_language_model(model,val_tokens,config.block_size,settings['eval_batch_size'],device,tokenizer,manifest['splits']['val']['n_bytes'])
        synchronize(device)
        eval_seconds+=time.perf_counter()-t
        history.append({'step':step,**metrics})
        if metrics['nll']<best_nll:
            best_nll,best_step=metrics['nll'],step
            save('best.pt',step,metrics)
        print(f"step={step} val_ppl={metrics['perplexity']:.4f} val_bpb={metrics['bits_per_byte']:.4f}",flush=True)
        return metrics
    last=evaluate_at(0)
    for step in range(1,settings['max_steps']+1):
        t=time.perf_counter()
        lr=float(schedule_hook(step, dict(settings)) if schedule_hook else step_learning_rate(step,settings))
        if not math.isfinite(lr) or lr < 0:
            raise ValueError('Invalid learning rate.')
        for group, scale in zip(opt.param_groups, scales):
            group['lr']=lr*scale
        x,y=get_batch(train_tokens,settings['batch_size'],config.block_size,device,rng)
        loss=float(module.train_step(model,opt,x,y,grad_clip=settings['grad_clip']))
        if not math.isfinite(loss):
            raise RuntimeError(f'Nonfinite training loss at step {step}')
        bytes_seen+=lengths[y].sum()
        tokens_seen+=y.numel()
        synchronize(device)
        train_seconds+=time.perf_counter()-t
        if step%settings['eval_interval']==0 or step==settings['max_steps']:
            last=evaluate_at(step)
            print(f'train_loss={loss:.4f} cumulative_train_seconds={train_seconds:.2f}',flush=True)
    save('last.pt',settings['max_steps'],last)
    raw_bytes_seen=int(bytes_seen.item())
    summary={'tokenizer':'bpe','module':a.module,'vocab_size':config.vocab_size,'parameters':count,'seed':settings['seed'],'steps':settings['max_steps'],'batch_size':settings['batch_size'],'context':config.block_size,'train_split_tokens':train_tokens.numel(),'train_split_bytes':manifest['splits']['train']['n_bytes'],'tokens_seen':tokens_seen,'target_bytes_seen':raw_bytes_seen,'train_seconds':train_seconds,'eval_seconds':eval_seconds,'checkpoint_seconds':checkpoint_seconds,'wall_seconds':time.perf_counter()-started,'seconds_per_step':train_seconds/settings['max_steps'],'tokens_per_second':tokens_seen/train_seconds,'target_bytes_per_second':raw_bytes_seen/train_seconds,'peak_cuda_allocated_mib':torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,'peak_cuda_reserved_mib':torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else None,'best_step':best_step,'best_validation':next(r for r in history if r['step']==best_step),'last_validation':last,'dataset_fingerprint':manifest['dataset_fingerprint'],'environment':environment}
    summary.update(best_val_nll=best_nll, best_val_perplexity=math.exp(best_nll),
                   last_step=settings['max_steps'], parameter_count=count,
                   training_tokens_seen=tokens_seen, wall_time_seconds=summary['wall_seconds'],
                   peak_cuda_memory_mb=summary['peak_cuda_allocated_mib'])
    write_json(out/'history.json',history)
    write_json(out/'summary.json',summary)
    print(f"Best validation PPL: {summary['best_validation']['perplexity']:.4f}; parameters: {count:,}.", flush=True)
    print(f'Saved best.pt, last.pt and summary.json in {out}.', flush=True)
    return summary

if __name__=='__main__':
    main()
