# PROVIDED / DO NOT MODIFY: data.py
"""Verified original data and BPE data, full next-token evaluation, checkpoints."""
import array
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
import torch
import torch.nn.functional as F
from bpe_tokenizer import encode_bytes, decode_bytes, token_bytes

ROOT = Path(__file__).resolve().parent
BYTE_DIR = ROOT / 'data/tinystories'
BPE_DIR = ROOT / 'data/tinystories_bpe'
OFFICIAL_FINGERPRINT = '9a9a85a4f75bfa47c70447c3ef8e38b04969d4414482e7ec7fa6d2802f04622c'
OFFICIAL_BPE_FINGERPRINT = 'c137e4a40311743d9f4813a08385b058e69c74db0b19ac0375d91c94aefca534'
OFFICIAL_BPE_TOKENS = {'train': 3457246, 'val': 112494, 'test': 112084}
OFFICIAL_SOURCE_SHA256 = 'aff8c174c2ac60812c95bcc313cec0997e31f1107022782b9e0d0327eeeb0b51'
OFFICIAL_RAW = {
    'train': (8054011, '0861d5657d3309d6531f9de6d24241146fea303bb3e6e873c3e1ab6017a48960'),
    'val': (262104, 'fb45ca18b3a50c7747f7f7e7d895e4087eab5e1f61ad4df7504f4cf907873222'),
    'test': (262016, 'de14f2610ab1086296107fb83f268f633825c7cf891311039ea2bb173eb28db5'),
}
EVALUATION_SCHEME = 'disjoint_predictions_block_reset_v1'


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def token_digest(ids):
    packed = array.array('I', ids)
    if packed.itemsize != 4:
        raise RuntimeError('Expected uint32 representation.')
    if sys.byteorder != 'little':
        packed.byteswap()
    return sha256_bytes(packed.tobytes())


def dataset_fingerprint(manifest):
    tok = manifest['tokenizer']
    identity = {
        'schema_version': manifest['schema_version'],
        'source_sha256': manifest['source_sha256'],
        'split_policy': manifest['split_policy'],
        'tokenizer': ({k: tok[k] for k in ('name', 'encoding', 'vocab_size')} if tok['name'] == 'byte' else tok),
        'splits': {s: {k: info[k] for k in ('raw_sha256', 'n_bytes', 'n_tokens', 'token_sha256')} for s, info in manifest['splits'].items()},
    }
    return sha256_bytes(json.dumps(identity, sort_keys=True).encode('utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def load_manifest(directory, require_official=True):
    path = Path(directory) / 'metadata.json'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found. Copy the course-provided BPE dataset into data/tinystories_bpe/.')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest['schema_version'] != 1 or set(manifest['splits']) != {'train', 'val', 'test'}:
        raise ValueError('Invalid data manifest.')
    if dataset_fingerprint(manifest) != manifest['dataset_fingerprint']:
        raise ValueError('Data fingerprint mismatch.')
    tok = manifest['tokenizer']
    if (tok['name'], tok['vocab_size']) not in (('byte', 256), ('bpe', 512)):
        raise ValueError('Unsupported tokenizer.')
    if tok['name'] == 'bpe':
        decode_bytes([], tok)  # validate all merges
    if require_official:
        if manifest['source_sha256'] != OFFICIAL_SOURCE_SHA256:
            raise ValueError('Source does not match official HW8 data.')
        for s, (n, h) in OFFICIAL_RAW.items():
            if (manifest['splits'][s]['n_bytes'], manifest['splits'][s]['raw_sha256']) != (n, h):
                raise ValueError(f'Original {s} bytes differ from official HW8.')
        if tok['name'] == 'byte' and manifest['dataset_fingerprint'] != OFFICIAL_FINGERPRINT:
            raise ValueError('Official byte fingerprint mismatch.')
        if tok['name'] == 'bpe' and manifest.get('parent_dataset_fingerprint') != OFFICIAL_FINGERPRINT:
            raise ValueError('BPE is not derived from the official byte splits.')
    return manifest


def require_official_bpe(manifest, require_official=True):
    if (manifest['tokenizer']['name'], manifest['tokenizer']['vocab_size']) != ('bpe', 512):
        raise ValueError('HW8 requires the provided BPE-512 tokenizer.')
    if require_official and (manifest['dataset_fingerprint'] != OFFICIAL_BPE_FINGERPRINT or any(manifest['splits'][s]['n_tokens'] != n for s, n in OFFICIAL_BPE_TOKENS.items())):
        raise ValueError('BPE dataset does not match the official course release.')


def import_model_module(name):
    return importlib.import_module(name)


def encode_text(text, tokenizer):
    raw = text.encode('utf-8')
    return list(raw) if tokenizer['name'] == 'byte' else encode_bytes(raw, tokenizer)


def raw_bytes(ids, tokenizer):
    return bytes(ids) if tokenizer['name'] == 'byte' else decode_bytes(ids, tokenizer)


def decode_tokens(ids, tokenizer):
    return raw_bytes(ids, tokenizer).decode('utf-8', errors='replace')


def token_length(i, tokenizer):
    return 1 if tokenizer['name'] == 'byte' else len(token_bytes(i, tokenizer))


def load_split(directory, split, manifest=None):
    manifest = manifest if manifest is not None else load_manifest(directory)
    info = manifest['splits'][split]
    path = Path(directory) / f'{split}.pt'
    if sha256_bytes(path.read_bytes()) != info['file_sha256']:
        raise ValueError(f'{path}: file hash mismatch.')
    tokens = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 1 or tokens.dtype != torch.long or tokens.numel() != info['n_tokens'] or tokens.numel() < 2:
        raise ValueError(f'{path}: invalid tensor.')
    if int(tokens.min()) < 0 or int(tokens.max()) >= manifest['tokenizer']['vocab_size']:
        raise ValueError(f'{path}: token ID out of range.')
    ids = tokens.tolist()
    if token_digest(ids) != info['token_sha256']:
        raise ValueError(f'{path}: token hash mismatch.')
    raw = raw_bytes(ids, manifest['tokenizer'])
    if len(raw) != info['n_bytes'] or sha256_bytes(raw) != info['raw_sha256']:
        raise ValueError(f'{path}: raw bytes do not match manifest.')
    return tokens


def choose_device(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Check GPU allocation and PyTorch installation.')
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable.')
    return device


def seed_everything(seed, threads):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


@torch.inference_mode()
def evaluate_language_model(model, tokens, block_size, batch_size, device, tokenizer, n_bytes=None):
    """Original HW8 evaluation: each target after the first exactly once."""
    if tokens.ndim != 1 or tokens.numel() < 2 or block_size < 1 or batch_size < 1:
        raise ValueError('Invalid evaluation input.')
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_count = 0
    n_full, rem = divmod(tokens.numel() - 1, block_size)
    try:
        for first in range(0, n_full, batch_size):
            starts = [i * block_size for i in range(first, min(n_full, first + batch_size))]
            x = torch.stack([tokens[s:s+block_size] for s in starts]).to(device)
            y = torch.stack([tokens[s+1:s+block_size+1] for s in starts]).to(device)
            logits = model(x)
            total_loss += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='sum').item()
            total_count += y.numel()
        if rem:
            x = tokens[n_full*block_size:-1][None].to(device)
            y = tokens[n_full*block_size+1:][None].to(device)
            logits = model(x)
            total_loss += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='sum').item()
            total_count += y.numel()
    finally:
        model.train(was_training)
    if total_count != tokens.numel() - 1:
        raise AssertionError('Evaluation target count mismatch.')
    nll = total_loss / total_count
    if not math.isfinite(nll):
        raise ValueError('Nonfinite evaluation loss.')
    if n_bytes is None:
        n_bytes = len(raw_bytes(tokens.tolist(), tokenizer))
    scored_bytes = n_bytes - token_length(int(tokens[0]), tokenizer)
    return {'nll': nll, 'perplexity': math.exp(nll), 'nll_sum': total_loss,
            'bits_per_byte': total_loss / (math.log(2) * scored_bytes),
            'n_tokens': total_count, 'n_scored_bytes': scored_bytes,
            'block_size': block_size, 'evaluation_scheme': EVALUATION_SCHEME}


def load_checkpoint(path, device, module_name=None, require_official=True):
    from model_config import GPTConfig, check_model_rules
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    saved_module = checkpoint['module']
    if module_name is not None and module_name != saved_module:
        raise ValueError('Requested module and checkpoint module do not match.')
    module = import_model_module(saved_module)
    config_type = GPTConfig if saved_module == 'model' else getattr(module, 'GPTConfig', GPTConfig)
    config = config_type(**checkpoint['model_config'])
    model = module.GPT(config)
    check_model_rules(model, config, saved_module)
    model.load_state_dict(checkpoint['model_state'], strict=True)
    tok = checkpoint['tokenizer']
    if (tok['name'], tok['vocab_size'], model.config.vocab_size) != ('bpe', 512, 512):
        raise ValueError('Checkpoint must use BPE-512.')
    if require_official:
        manifest = load_manifest(BPE_DIR)
        require_official_bpe(manifest)
        if (checkpoint['dataset_fingerprint'] != manifest['dataset_fingerprint']
                or tok != manifest['tokenizer']):
            raise ValueError('Checkpoint does not use the official course tokenizer and data.')
    return checkpoint, model.to(device)
