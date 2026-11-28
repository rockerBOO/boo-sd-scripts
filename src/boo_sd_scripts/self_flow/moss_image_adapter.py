"""Per-token timesteps and feature capture for MOSS-Image (the Self-Flow `ModelAdapter` for this model).

MOSS-Image applies one shared modulation [B, 6, D] to every token. It is hardcoded in two places of sd-scripts'
`library.moss_image_models`: `MossImageBlock._forward` (`scale[:, None]`) and, inline, the output head of
`MossImage.forward`. Self-Flow needs a modulation per token, so:

- `install_per_token_blocks` replaces `_forward` on each block *instance* with the same math accepting [B, 6, D] or
  [B, 6, S, D]. The block's own `forward` still wraps it, so every gradient checkpointing mode and per-block
  torch.compile keep working. Install it before the blocks are compiled.
- `per_token_forward` mirrors `MossImage.forward` (including block swap) with a timestep per image token, and returns
  the features of one block.

sd-scripts is not modified. `tests/self_flow/test_moss_image_adapter.py` checks that both pieces equal the upstream
forward for a uniform timestep; if a submodule update breaks that, re-sync this file with `moss_image_models.py`.
"""

import contextlib
import types

import torch

import boo_sd_scripts._sd_scripts  # noqa: F401  (must come before the sd-scripts imports)
from library import moss_image_models, moss_image_train_utils
from library.attention import AttentionParams
from library.moss_image_models import moss_attention, situ_glu


def _block_forward(self, x, rope, modulation, attn_params):
    """`MossImageBlock._forward` with modulation [B, 6, D] (shared) or [B, 6, S, D] (per token)."""
    if modulation.ndim == 3:
        modulation = modulation[:, :, None]  # [B, 6, 1, D]: broadcasts over tokens like the original `[:, None]`
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
    y = self.norm1(x) * (1 + scale_a) + shift_a
    dtype = self.norm1.weight.dtype
    y = y.to(dtype)
    q = self.q_norm(self.proj.q(y).unflatten(-1, (self.heads, -1)))
    k = self.k_norm(self.proj.k(y).unflatten(-1, (self.heads, -1)))
    v = self.proj.v(y).unflatten(-1, (self.heads, -1))
    del y
    x = x + self.proj.o(moss_attention(q, k, v, rope, attn_params)) * gate_a
    y = self.norm2(x) * (1 + scale_f) + shift_f
    hidden, gate = self.proj.ffn_up_gate(y.to(dtype)).chunk(2, -1)
    del y
    return x + self.proj.ffn_down(situ_glu(hidden, gate)) * gate_f


def _raw_block(block):
    return getattr(block, "_orig_mod", block)  # a torch.compile'd block wraps the original module


def _is_patched(block) -> bool:
    return "_forward" in vars(_raw_block(block))


def install_per_token_blocks(dit: moss_image_models.MossImage) -> None:
    """Make every main block accept per-token modulation. Idempotent. Call before torch.compile of the blocks."""
    for block in dit.layers:
        block = _raw_block(block)
        if not isinstance(block, moss_image_models.MossImageBlock):
            raise TypeError(f"expected MossImageBlock, got {type(block).__name__}: sd-scripts changed the MOSS-Image blocks")
        if not _is_patched(block):
            block._forward = types.MethodType(_block_forward, block)


def remove_per_token_blocks(dit: moss_image_models.MossImage) -> None:
    for block in dit.layers:
        block = _raw_block(block)
        if _is_patched(block):
            del block._forward


def per_token_modulation(
    dit: moss_image_models.MossImage, timesteps_tokens: torch.Tensor, text_len: int, collapse_uniform: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block and head modulation for a timestep per image token.

    Args:
        timesteps_tokens: [B, N] sigma * 1000
        text_len: padded text length L
        collapse_uniform: when every token of each sample has the same timestep, return the shared [B, 6, D] modulation
            (exactly what `MossImage.forward` computes, and N times smaller)
    Returns:
        mod: [B, 6, D] or [B, 6, N + L, D] (text tokens get the mean of the image-token modulation)
        head: [B, 1, 2, D] or [B, N, 2, D]
    """
    batch, n_tokens = timesteps_tokens.shape
    if collapse_uniform and bool((timesteps_tokens == timesteps_tokens[:, :1]).all()):
        mod, head = dit.get_time_modulation(timesteps_tokens[:, 0], batch)
        return mod, head[:, None]

    mod, head = dit.get_time_modulation(timesteps_tokens.reshape(-1), batch * n_tokens)
    mod = mod.view(batch, n_tokens, 6, -1).transpose(1, 2)  # [B, 6, N, D]
    text = mod.mean(2, keepdim=True).expand(-1, -1, text_len, -1)
    return torch.cat((mod, text), 2), head.view(batch, n_tokens, 2, -1)


def per_token_forward(
    dit: moss_image_models.MossImage,
    x: torch.Tensor,
    timesteps_tokens: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor | None = None,
    capture_layer: int | None = None,
    collapse_uniform: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """`MossImage.forward` with a timestep per image token.

    Args:
        x: [B, latent_channels, H, W]
        timesteps_tokens: [B, H * W] sigma * 1000, row-major
        context, context_mask: as in `MossImage.forward`
        capture_layer: index of the main block whose output image-token features are returned
    Returns:
        (prediction [B, latent_channels, H, W], features [B, H * W, D] or None)
    """
    batch, _, height, width = x.shape
    img_len = height * width
    if x.shape[1] != dit.latent_channels:
        raise ValueError(f"x must be [B, {dit.latent_channels}, H, W], got {tuple(x.shape)}")
    if context.ndim != 3 or context.shape[0] != batch:
        raise ValueError("context must be [B, L, text_dim] with the same batch size as x")
    if timesteps_tokens.shape != (batch, img_len):
        raise ValueError(f"timesteps_tokens must be [{batch}, {img_len}], got {tuple(timesteps_tokens.shape)}")
    if capture_layer is not None and not 0 <= capture_layer < dit.num_layers:
        raise ValueError(f"capture_layer {capture_layer} out of range (model has {dit.num_layers} blocks)")
    if context_mask is None:
        context_mask = torch.ones(context.shape[:2], dtype=torch.int32, device=x.device)
    context_mask = context_mask.to(torch.int32)
    text_lens = context_mask.sum(1)
    if torch.any(text_lens < 1):
        raise ValueError("Each sample needs at least one valid text token.")
    text_len = context.shape[1]

    mod, head = per_token_modulation(dit, timesteps_tokens, text_len, collapse_uniform)
    if mod.ndim == 4 and not all(_is_patched(block) for block in dit.layers):
        raise RuntimeError("per-token timesteps need install_per_token_blocks(dit) (before the blocks are compiled)")

    video = x.flatten(2).transpose(1, 2).to(dit.video_embedder.weight.dtype).contiguous()  # [B, N, C]
    video = dit.video_embedder(video)
    rope = dit.rope(height, width, text_len, text_lens).to(video.dtype)  # [B, N + L, head_dim]

    txt_attn_params = AttentionParams.create_attention_params_from_mask(dit.attn_mode, dit.split_attn, 0, context_mask)
    text = dit.text_embedder(context, rope[:, img_len:], txt_attn_params)
    hidden = torch.cat((video, text), 1)
    del video, text

    attn_params = AttentionParams.create_attention_params_from_mask(dit.attn_mode, dit.split_attn, img_len, context_mask)

    features = None
    for layer_index, layer in enumerate(dit.layers):
        if dit.blocks_to_swap:
            dit.offloader.wait_for_block(layer_index)

        hidden = layer(hidden, rope, mod, attn_params)
        if layer_index == capture_layer:
            features = hidden[:, :img_len].to(x.device)

        if dit.blocks_to_swap:
            dit.offloader.submit_move_blocks_forward(dit.layers, layer_index)

    hidden = dit.final_norm_video(hidden[:, :img_len].to(dit.final_norm_video.weight.dtype))
    hidden = hidden * (1 + head[:, :, 1]) + head[:, :, 0]
    hidden = dit.final_linear_video(hidden.to(dit.final_linear_video.weight.dtype))
    return hidden.transpose(1, 2).reshape(batch, -1, height, width), features


class MossImageAdapter:
    """Self-Flow `ModelAdapter` for MOSS-Image. `cond` is `(prompt_embeds, attn_mask)`."""

    def __init__(self, dit: moss_image_models.MossImage, autocast=contextlib.nullcontext):
        self.dit = dit
        self.autocast = autocast
        self.num_layers = dit.num_layers
        self.hidden_dim = dit.dim

    def forward(self, x, sigma_tokens, cond, capture_layer):
        prompt_embeds, attn_mask = cond
        timesteps = sigma_tokens.float() * moss_image_train_utils.NUM_TRAIN_TIMESTEPS
        with self.autocast():
            pred, features = per_token_forward(self.dit, x, timesteps, prompt_embeds, attn_mask, capture_layer)
        if not torch.is_grad_enabled():
            # No backward follows a no-grad forward (the teacher), so reset block swap for the next forward ourselves.
            self.dit.prepare_block_swap_before_forward()
        return pred, features
