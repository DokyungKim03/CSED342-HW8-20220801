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


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.block_size = config.block_size
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
            .view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )

    def forward(self, x):
        """Masked multi-head attention."""
        batch_size, length, embedding_size = x.shape
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        # Each of q, k, v has shape (B, number of heads, T, head size).
        q, k, v = [a.reshape(batch_size, length, self.n_head, self.head_dim)
                   .transpose(1, 2) for a in (q, k, v)]
        # True means the query may attend to the key position.
        mask = self.causal_mask[:, :, :length, :length]
        # Copy your implementation of 2a from model.py or implement an alternative.
        raise NotImplementedError("Implement attention for Problem 3")
        out = out.transpose(1, 2).reshape(batch_size, length, embedding_size)
        return self.resid_dropout(self.c_proj(out))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.mlp = MLP(config)

    def forward(self, x):
        """Transformer block."""
        # Copy your implementation of 2b from model.py or implement an alternative.
        raise NotImplementedError("Implement Transformer block for Problem 3")


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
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

    def forward(self, idx):
        """Predict next-token logits of shape (B, T, V), where V=512."""
        positions = torch.arange(idx.shape[1], device=idx.device)
        token_embeddings = self.wte(idx)
        position_embeddings = self.wpe(positions)
        # Copy your implementation of 2c from model.py or implement an alternative.
        raise NotImplementedError("Implement GPT forward for Problem 3")

    def num_parameters(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def generate(self, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
        return generate(self, idx, max_new_tokens, temperature, top_k, generator)


def causal_lm_loss(logits, targets):
    """Cross-entropy loss for predicting the next token."""
    scores = logits.reshape(-1, logits.shape[-1])
    correct_tokens = targets.reshape(-1)
    # Copy your implementation of 2d from model.py or implement an alternative.
    raise NotImplementedError("Implement next-token loss for Problem 3")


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
            raise NotImplementedError("Implement text generation for Problem 3")
        return idx
    finally:
        model.train(was_training)
