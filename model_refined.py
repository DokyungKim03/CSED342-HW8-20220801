# Problem 3 (OPTIONAL): edit this file to try a refinement.
# Use model_refined_config.py to change model settings.
# Reuse your completed Problem 2 implementations or implement alternatives.
# You may modify the architecture and training methods in this file.
# Optional hooks: configure_optimizer(model, settings), learning_rate(step, settings).
"""Independent model implementation for Problem 3."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model_refined_config import GPTConfig


def get_batch(data, batch_size, block_size, device="cpu", generator=None):
    """Prepare input token IDs and their correct next-token IDs.
    Example: input = [12, 300, 87], target = [300, 87, 42].
    The targets are prepared here; students do not need to move them.
    """
    if data.numel() <= block_size:
        raise ValueError("A split needs at least block_size + 1 tokens.")
    starts = torch.randint(0, data.numel() - block_size, (batch_size,), generator=generator)
    offsets = torch.arange(block_size).unsqueeze(0)
    positions = starts[:, None] + offsets
    x = data[positions].to(device)
    y = data[positions + 1].to(device)
    return x, y

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def make_norm(config, dim=None):
    size = config.n_embd if dim is None else dim
    if config.norm_type == "rmsnorm":
        return RMSNorm(size, eps=1e-5)
    return nn.LayerNorm(size, eps=1e-5)


def build_rope_cache(seq_len, head_dim, theta=10000.0):
    if head_dim % 2 != 0:
        raise ValueError("RoPE requires an even head_dim.")
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().view(1, 1, seq_len, head_dim // 2)
    sin = freqs.sin().view(1, 1, seq_len, head_dim // 2)
    return cos, sin


def apply_rope(x, cos, sin):
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.n_embd % config.n_head != 0 or config.n_head % config.n_kv_head != 0:
            raise ValueError("Invalid n_head / n_kv_head configuration.")
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_rep = self.n_head // self.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.block_size = config.block_size
        self.use_rope = config.use_rope
        self.qk_norm = config.qk_norm

        kv_dim = self.n_kv_head * self.head_dim
        self.c_attn = nn.Linear(config.n_embd, self.n_embd + 2 * kv_dim, bias=config.use_bias)

        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.use_bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        if self.qk_norm:
            self.q_norm = make_norm(config, self.head_dim)
            self.k_norm = make_norm(config, self.head_dim)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
            .view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )
        if self.use_rope:
            cos, sin = build_rope_cache(config.block_size, self.head_dim, config.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
            
    def forward(self, x):
        """Masked multi-head attention."""
        batch_size, length, embedding_size = x.shape
        kv_dim = self.n_kv_head * self.head_dim
        q, k, v = torch.split(self.c_attn(x), [self.n_embd, kv_dim, kv_dim], dim=-1)
        # Each of q, k, v has shape (B, number of heads, T, head size).
        q = q.reshape(batch_size, length, self.n_head, self.head_dim).transpose(1, 2)
        k = k.reshape(batch_size, length, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.reshape(batch_size, length, self.n_kv_head, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.use_rope:
            cos = self.rope_cos[:, :, :length, :].to(dtype=q.dtype)
            sin = self.rope_sin[:, :, :length, :].to(dtype=q.dtype)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        # True means the query may attend to the key position.
        mask = self.causal_mask[:, :, :length, :length]
        # Copy your implementation of 2a from model.py or implement an alternative.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        out = weights @ v
        out = out.transpose(1, 2).reshape(batch_size, length, embedding_size)
        return self.resid_dropout(self.c_proj(out))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mlp_type = config.mlp_type
        if self.mlp_type == "swiglu":
            self.c_gate_up = nn.Linear(config.n_embd, 2 * config.ffn_hidden, bias=config.use_bias)
            self.c_proj = nn.Linear(config.ffn_hidden, config.n_embd, bias=config.use_bias)
        else:
            self.c_fc = nn.Linear(config.n_embd, config.ffn_hidden, bias=config.use_bias)
            self.gelu = nn.GELU(approximate="tanh")
            self.c_proj = nn.Linear(config.ffn_hidden, config.n_embd, bias=config.use_bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        if self.mlp_type == "swiglu":
            gate, up = self.c_gate_up(x).chunk(2, dim=-1)
            return self.dropout(self.c_proj(F.silu(gate) * up))
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pre_norm = config.pre_norm
        self.ln_1 = make_norm(config)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = make_norm(config)
        self.mlp = MLP(config)

    def forward(self, x):
        """Transformer block."""
        # Copy your implementation of 2b from model.py or implement an alternative.
        if self.pre_norm:
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
            return x
        x = self.ln_1(x + self.attn(x))
        x = self.ln_2(x + self.mlp(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = None if config.use_rope else nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = make_norm(config) if config.pre_norm else None
        # Unembedding: map each embedding to scores for the vocabulary.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.wte.weight
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(parameter, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(self, idx):
        """Predict next-token logits of shape (B, T, V), where V=512."""
        x = self.wte(idx)
        if self.wpe is not None:
            positions = torch.arange(idx.shape[1], device=idx.device)
            x = x + self.wpe(positions)
        # Copy your implementation of 2c from model.py or implement an alternative.
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        if self.ln_f is not None:
            x = self.ln_f(x)
        return self.lm_head(x)

    def num_parameters(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def generate(self, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
        return generate(self, idx, max_new_tokens, temperature, top_k, generator)


def causal_lm_loss(logits, targets):
    """Cross-entropy loss for predicting the next token."""
    scores = logits.reshape(-1, logits.shape[-1])
    correct_tokens = targets.reshape(-1)
    # Copy your implementation of 2d from model.py or implement an alternative.
    return F.cross_entropy(scores, correct_tokens)


def train_step(model, optimizer, x, y, grad_clip=1.0):
    """Perform one optimizer update and return the loss as a float."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = causal_lm_loss(logits, y)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().item())


def select_next_token(scores, temperature=0.0, top_k=None, generator=None):
    """Provided helper: choose the most likely token, or sample if requested."""
    if temperature == 0:
        return scores.argmax(dim=-1, keepdim=True)
    scores = scores / temperature
    if top_k is not None:
        values, indices = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1)
        scores = torch.full_like(scores, float("-inf")).scatter(-1, indices, values)
    return torch.multinomial(F.softmax(scores, dim=-1), 1, generator=generator)


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
    """Generate one token at a time starting from the given prompt."""
    if max_new_tokens < 0 or temperature < 0 or (top_k is not None and top_k < 1):
        raise ValueError("Use nonnegative length/temperature and positive top_k.")
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            context = idx[:, -model.config.block_size:]
            # Copy your implementation of 2e from model.py or implement an alternative.
            logits = model(context)
            next_token = select_next_token(
                logits[:,-1,:],
                temperature=temperature,
                top_k=top_k,
                generator=generator,
            )
            idx = torch.cat((idx, next_token), dim=1)
        return idx
    finally:
        model.train(was_training)
