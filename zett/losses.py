from __future__ import annotations

import jax
import jax.numpy as jnp
import torch
import torch.nn.functional as F
from torchax import interop

from int.utils import LARGE_NEGATIVE

# Temperature dividing ALM chunk log-likelihoods before binarization.
ALM_TEMPERATURE = 5.0


def masked_mean(
    per_token_loss: torch.Tensor,  # [B, S-1] or [K, B, S-1]
    shift_mask: torch.Tensor,      # same shape
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean over the masked positions; keeps a leading K axis (rank >= 3)."""
    shift_mask = shift_mask.to(per_token_loss.dtype)
    if per_token_loss.dim() >= 3:
        dims = tuple(range(1, per_token_loss.dim()))
        denom = shift_mask.sum(dim=dims).clamp_min(eps)
        return (per_token_loss * shift_mask).sum(dim=dims) / denom
    denom = shift_mask.sum().clamp_min(eps)
    return (per_token_loss * shift_mask).sum() / denom


def matmul_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """bf16 operands, fp32 accumulation and output."""
    return interop.torch_view(lambda x, y: jnp.matmul(x, y, preferred_element_type=jnp.float32))(a, b)


def chunked_lm_loss(
    hidden: torch.Tensor,      # [B, S, H] or [K, B, S, H]
    classifier: torch.Tensor,  # [V, H] or [K, V, H]
    labels: torch.Tensor,      # [B, S] or [K, B, S]
    n_chunks: int,
    scored_mask: torch.Tensor,  # [B, S-1] or [K, B, S-1] bool
    target_token_mask: torch.Tensor | None = None,  # [V] or [K, V] bool
):
    """Per-token next-token CE [.., B, S-1] without materializing [M, V] logits.

    Logits are rebuilt per remat'd token chunk inside a lax.scan, log_softmax in
    fp32. Unscored positions are neutralized before the softmax so masking their
    loss cannot produce NaN.
    """
    if n_chunks < 1:
        raise ValueError(f"chunked_lm_loss needs n_chunks >= 1, got {n_chunks}")
    batched = hidden.dim() == 4
    if not batched:
        hidden = hidden.unsqueeze(0)
        classifier = classifier.unsqueeze(0)
        labels = labels.unsqueeze(0)
        scored_mask = scored_mask.unsqueeze(0)
        if target_token_mask is not None:
            target_token_mask = target_token_mask.unsqueeze(0)

    K, B, S, H = hidden.shape
    L = S - 1
    M = B * L
    h = hidden[:, :, :-1, :].reshape(K, M, H)
    y = labels[:, :, 1:].reshape(K, M).long()
    scored = scored_mask.reshape(K, M).to(torch.bool)
    V = int(classifier.shape[1])
    y = y.clamp(0, V - 1)

    chunk = (M + n_chunks - 1) // n_chunks
    Mp = chunk * n_chunks
    pad = Mp - M
    if pad:
        h = F.pad(h, (0, 0, 0, pad))
        y = F.pad(y, (0, pad))
        scored = F.pad(scored, (0, pad))
    h = h.reshape(K, n_chunks, chunk, H).permute(1, 0, 2, 3)  # [n_chunks, K, chunk, H]
    y = y.reshape(K, n_chunks, chunk).permute(1, 0, 2)
    scored = scored.reshape(K, n_chunks, chunk).permute(1, 0, 2)

    cls_t = classifier.to(torch.bfloat16).transpose(-1, -2)  # [K, H, V]
    class_mask = None if target_token_mask is None else target_token_mask.to(torch.bool).view(K, 1, V)

    def body(carry, xs):
        h_c, y_c, s_c = xs
        logits_c = matmul_f32(h_c.to(torch.bfloat16), cls_t)  # [K, chunk, V]
        if class_mask is not None:
            logits_c = torch.where(class_mask, logits_c, torch.full_like(logits_c, LARGE_NEGATIVE))
        logits_c = torch.where(s_c.unsqueeze(-1), logits_c, torch.zeros_like(logits_c))
        y_c = torch.where(s_c, y_c, torch.zeros_like(y_c))
        logp_c = F.log_softmax(logits_c, dim=-1)
        return carry, -logp_c.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)

    body = interop.gradient_checkpoint(body)
    scan = interop.torch_view(jax.lax.scan)
    _, losses = scan(body, None, (h, y, scored))  # [n_chunks, K, chunk]
    out = losses.permute(1, 0, 2).reshape(K, Mp)[:, :M].reshape(K, B, L)
    return out if batched else out.squeeze(0)


def chunked_target_scores(
    hidden: torch.Tensor,       # [B, S, H]
    classifier: torch.Tensor,   # [V, H]
    target_ids: torch.Tensor,   # [B, S]; position t is scored against target_ids[t]
    target_mask: torch.Tensor,  # [B, S]
    vocab_mask: torch.Tensor,   # [V] float; 0 = padding row
    n_chunks: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-position (log p(target) fp32, argmax == target, argmax int32), chunked over positions."""
    if n_chunks < 1:
        raise ValueError(f"chunked_target_scores needs n_chunks >= 1, got {n_chunks}")
    B, S, H = hidden.shape
    V = int(classifier.shape[0])
    M = B * S
    h = hidden.reshape(M, H)
    y = target_ids.reshape(M).long().clamp(0, V - 1)
    chunk = (M + n_chunks - 1) // n_chunks
    Mp = chunk * n_chunks
    pad = Mp - M
    if pad:
        h = F.pad(h, (0, 0, 0, pad))
        y = F.pad(y, (0, pad))
    h = h.reshape(n_chunks, chunk, H)
    y = y.reshape(n_chunks, chunk)

    cls_t = classifier.to(torch.bfloat16).transpose(-1, -2)  # [H, V]
    bias = ((1.0 - vocab_mask.to(torch.float32)) * LARGE_NEGATIVE).view(1, V)

    def body(carry, xs):
        h_c, y_c = xs
        logits_c = matmul_f32(h_c.to(torch.bfloat16), cls_t) + bias  # [chunk, V]
        shifted = logits_c - logits_c.amax(dim=-1, keepdim=True)
        log_z = shifted.exp().sum(dim=-1).log()
        gathered = torch.gather(shifted, -1, y_c.unsqueeze(-1)).squeeze(-1)
        argmax_c = logits_c.argmax(dim=-1).to(torch.int32)
        return carry, (gathered - log_z, argmax_c == y_c.to(torch.int32), argmax_c)

    scan = interop.torch_view(jax.lax.scan)
    _, (logp, match, argmax) = scan(body, None, (h, y))
    logp = logp.reshape(Mp)[:M].reshape(B, S)
    match = match.reshape(Mp)[:M].reshape(B, S)
    argmax = argmax.reshape(Mp)[:M].reshape(B, S)
    return logp, match, argmax


def lm_target_mask(
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    target_token_mask: torch.Tensor | None = None,  # [V] or [K, V]
    position_keep_mask: torch.Tensor | None = None,  # like attention_mask, True = keep
) -> torch.Tensor:
    """Shifted target positions that count towards the LM loss."""
    scored = attention_mask[..., 1:].to(torch.bool)
    if position_keep_mask is not None:
        scored = scored & position_keep_mask[..., 1:].to(torch.bool)
    if target_token_mask is None:
        return scored

    shift_labels = labels[..., 1:].long()
    num_classes = int(target_token_mask.shape[-1])
    safe_labels = shift_labels.clamp(0, max(num_classes - 1, 0))
    in_range = (shift_labels >= 0) & (shift_labels < num_classes)
    if target_token_mask.dim() == 1:
        valid_targets = target_token_mask.to(torch.bool)[safe_labels]
    else:
        K = target_token_mask.shape[0]
        gathered = torch.gather(target_token_mask.to(torch.bool), 1, safe_labels.reshape(K, -1))
        valid_targets = gathered.reshape(safe_labels.shape)
    return scored & in_range & valid_targets


# ---------------------------------------------------------------------------
# ALM self-distillation (https://arxiv.org/abs/2503.20083), no bias correction.
# ---------------------------------------------------------------------------


def chunked_lm_logp(
    hidden: torch.Tensor,
    classifier: torch.Tensor,
    labels: torch.Tensor,
    n_chunks: int,
    scored_mask: torch.Tensor,
    target_token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-token logprob of the realized next token (0 at unscored positions)."""
    return -chunked_lm_loss(hidden, classifier, labels, max(int(n_chunks), 1), scored_mask, target_token_mask)


def log1mexp(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable log(1 - exp(x)) for x <= 0."""
    return torch.where(x > -0.6931471805599453, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


def alm_binary_ce(log_y_true: torch.Tensor, log_y_pred: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Binary CE between the chunk probabilities exp(logp / T) of teacher and student."""
    log_y_true = log_y_true.float() / ALM_TEMPERATURE - epsilon
    log_y_pred = log_y_pred.float() / ALM_TEMPERATURE - epsilon
    return -(torch.exp(log_y_true) * log_y_pred + (-torch.expm1(log_y_true)) * log1mexp(log_y_pred))


def alm_main_path_loss(
    student_logp: torch.Tensor,    # [.., B, Ls-1]; position t scores token t+1
    teacher_logp: torch.Tensor,    # [.., B, Lt-1]
    align_student: torch.Tensor,   # [.., B, Ls, C] token -> chunk one-hot
    align_teacher: torch.Tensor,   # [.., B, Lt, C]
    student_scored_mask: torch.Tensor,  # [.., B, Ls-1] bool
) -> torch.Tensor:
    """ALM loss over chunks with a teacher token and a scored student token ([K] with a leading K axis).

    A chunk's log-likelihood is the sum of its tokens' logprobs; the alignment is
    shifted by one to line up with the next-token logprobs.
    """
    dt = torch.float32
    if student_logp.dim() == 3:
        red = lambda t: t.sum(dim=tuple(range(1, t.dim())))  # noqa: E731
    else:
        red = lambda t: t.sum()  # noqa: E731
    a_s = align_student[..., 1:, :].to(dt)
    a_t = align_teacher[..., 1:, :].to(dt)
    # Unscored student tokens carry no real logprob: drop them from the chunk sums.
    a_s = a_s * student_scored_mask.to(torch.bool).unsqueeze(-1).to(dt)
    s_chunk = torch.matmul(student_logp.to(dt).unsqueeze(-2), a_s).squeeze(-2).clamp(max=0.0)
    t_chunk = torch.matmul(teacher_logp.to(dt).unsqueeze(-2), a_t).squeeze(-2).clamp(max=0.0)
    valid_f = ((a_t.sum(dim=-2) > 0) & (a_s.sum(dim=-2) > 0)).to(dt)
    return red(alm_binary_ce(t_chunk, s_chunk) * valid_f) / red(valid_f).clamp_min(1.0)
