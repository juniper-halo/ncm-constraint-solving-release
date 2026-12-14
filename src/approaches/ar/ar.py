"""GPT-2-style causal Transformer for autoregressive constraint solving."""

from transformers import GPT2Config, GPT2LMHeadModel


def build_ar_model(
    *,
    vocab_size: int,
    max_seq_len: int,
    bos_token_id: int,
    eos_token_id: int,
    pad_token_id: int,
    n_layers: int = 8,
    d_model: int = 256,
    n_heads: int = 8,
    mlp_ratio: int = 4,
    dropout: float = 0.1,
) -> GPT2LMHeadModel:
    """Create a randomly initialized causal language model."""
    if d_model % n_heads != 0:
        raise ValueError(
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        )

    config = GPT2Config(
        vocab_size=vocab_size,
        n_positions=max_seq_len,
        n_ctx=max_seq_len,
        n_embd=d_model,
        n_layer=n_layers,
        n_head=n_heads,
        n_inner=d_model * mlp_ratio,
        resid_pdrop=dropout,
        embd_pdrop=dropout,
        attn_pdrop=dropout,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        tie_word_embeddings=True,
        use_cache=True,
    )
    return GPT2LMHeadModel(config)
