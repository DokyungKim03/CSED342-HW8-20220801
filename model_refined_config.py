# Problem 3 (OPTIONAL): edit or extend this configuration.
# Keep block_size=128, vocab_size=512 and at most 5M parameters.
from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 8
    n_kv_head: int = 8
    n_embd: int = 256
    dropout: float = 0.1
    pre_norm: bool = True
    norm_type: str = "layernorm"
    use_rope: bool = False
    rope_theta: float = 10000.0
    use_bias: bool = True
    mlp_type: str = "gelu"
    ffn_hidden: int = 1024
    qk_norm: bool = False
