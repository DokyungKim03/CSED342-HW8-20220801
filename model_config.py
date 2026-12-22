# PROVIDED / DO NOT MODIFY: model_config.py
from dataclasses import dataclass

@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.1

    def __post_init__(self):
        if min(self.block_size, self.n_layer, self.n_head, self.n_embd) < 1 or self.n_embd % self.n_head:
            raise ValueError('Invalid model dimensions.')
        if not 0 <= self.dropout < 1:
            raise ValueError('dropout must be in [0, 1).')

MAX_PARAMETERS = 5_000_000
BASELINE_SMALL_PARAMETERS = 4_902_400
SMALL = (6, 256, 8, 128, 512)
FIELDS = ('n_layer', 'n_embd', 'n_head', 'block_size', 'vocab_size')

def check_model_rules(model, config, module_name):
    if module_name == 'model':
        if config != GPTConfig() or model.config != config:
            raise ValueError('Baseline must use the original Small model configuration.')
    elif any((cfg.block_size, cfg.vocab_size) != (128, 512) for cfg in (config, model.config)):
        raise ValueError('Refinements must keep context 128 and vocabulary 512.')
    count = sum(p.numel() for p in model.parameters())
    if count > MAX_PARAMETERS:
        raise ValueError(f'Model has {count:,} parameters; maximum is {MAX_PARAMETERS:,}.')
    if module_name == 'model' and count != BASELINE_SMALL_PARAMETERS:
        raise ValueError(f'Baseline must have {BASELINE_SMALL_PARAMETERS:,} parameters; found {count:,}.')
    return ('small' if module_name == 'model' else 'refined'), count
