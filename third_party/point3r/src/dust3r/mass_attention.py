"""ToMe proportional key-mass attention, retaining the installed efficient backend.

Only key weights enter logits. The model prepares one [B,1,1,N] log-mass
per decoder read; layers share it. No model parameters are introduced.
"""
import torch
import torch.nn.functional as F


def prepare_memory_log_mass(weights, shape, enabled=False):
    if weights is None:
        return None  # Original, non-aggregated memory represents unit mass.
    if weights.ndim == 1:
        weights = weights.unsqueeze(0)
    if tuple(weights.shape) != tuple(shape):
        raise ValueError(f"Pointer mass shape {tuple(weights.shape)} != memory {tuple(shape)}")
    # One validation/host synchronization per decoder read, not per layer.
    finite, positive, all_one = torch.stack((torch.isfinite(weights).all(),
                                            (weights > 0).all(),
                                            (weights == 1).all())).detach().cpu().tolist()
    if not finite or not positive:
        raise ValueError("Pointer masses must be finite and strictly positive")
    if not enabled or all_one:
        return None  # Includes the existing all-valid, all-unit-mass None fast path.
    log_mass = weights.log()
    return log_mass[:, None, None, :]


def mass_attention_sdpa(query, key, value, attn_mask=None, dropout_p=0.0,
                        scale=None, key_log_mass=None, original_sdpa=None):
    if key_log_mass is None:
        sdpa = F.scaled_dot_product_attention if original_sdpa is None else original_sdpa
        return sdpa(query=query, key=key, value=value, attn_mask=attn_mask,
                    dropout_p=dropout_p, scale=scale)
    if query.device.type != "cuda":
        raise RuntimeError("Mass attention requires the existing CUDA efficient SDPA backend")
    b, h, nq, _ = query.shape
    nk = key.shape[-2]
    if tuple(key_log_mass.shape) != (b, 1, 1, nk):
        raise ValueError("Key mass order/length must match projected memory K/V")
    bias = key_log_mass.to(dtype=query.dtype)
    if attn_mask is not None:
        # Preserve the legacy padding-query behavior, including all-masked rows.
        # Validity is shared by heads. Only this padding case needs query-dependent
        # storage [B,1,Nq,Nk]; the mass itself remains a key-only vector.
        shared = attn_mask[:, :1]
        if shared.dtype == torch.bool:
            combined = torch.zeros_like(shared, dtype=query.dtype)
            combined.masked_fill_(~shared, -float("inf"))
        else:
            combined = shared.to(dtype=query.dtype)
        bias = combined + bias
    # Torch2.1 public SDPA expands broadcast bias then materializes it in
    # preprocess_mask. Invoke the SAME aten efficient kernel directly to avoid
    # that redundant dense copy. Pad the compact storage row, then expand a VIEW.
    pad = (-nk) % 16
    if pad:
        bias = F.pad(bias, (0, pad))[..., :nk]
    bias_view = bias.expand(b, h, nq, nk)
    compute_lse = query.requires_grad or key.requires_grad or value.requires_grad
    output = torch.ops.aten._scaled_dot_product_efficient_attention.default(
        query, key, value, bias_view, compute_lse, dropout_p, False, scale=scale)[0]
    return output
