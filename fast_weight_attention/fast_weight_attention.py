from __future__ import annotations
from functools import partial
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import cat, nn, randn, roll, tensor
from torch.nn import Module, Linear, ParameterDict, Sequential

from einx import multiply
from einops import einsum, repeat, rearrange, reduce

from torch_einops_utils import dict_add, dict_combine, tree_map_detach
from torch_einops_utils.shape import shape, size

from adam_atan2_pytorch.muon_adam_atan2 import newtonschulz5
from adam_atan2_pytorch.polar_adam_atan2 import polar_express

# constants

LinearNoBias = partial(Linear, bias = False)

def AttentionMemory(*, wq, wk, wv, wo, wg = None):
    return remove_none_values(dict(wq = wq, wk = wk, wv = wv, wo = wo, wg = wg))

# state

class SegmentCache(NamedTuple):
    keys: torch.Tensor
    values: torch.Tensor

    def detach(self):
        return tree_map_detach(self)

class FastWeightState(NamedTuple):
    memory: dict
    token_count: int = 0
    last_segment: SegmentCache | None = None

    def detach(self):
        return tree_map_detach(self)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def remove_none_values(d):
    return {k: v for k, v in d.items() if exists(v)}

def divisible_by(num, den):
    return (num % den) == 0

def is_greater_than_zero(n):
    return n > 0

# differentiable clip weight norm

def softclamp(t, value):
    return (t / value).tanh() * value

def soft_clip_max_norm(weights, max_norm, dim, eps = 1e-5):
    assert max_norm > 0.
    norm = weights.norm(dim = dim, p = 2, keepdim = True).clamp_min(eps)
    softclamped_norm = softclamp(norm, max_norm)
    return weights * (softclamped_norm / norm)

# qk rmsnorm with analytical backward

def rms_norm(t, eps = 1e-6):
    inv_rms = torch.rsqrt(t.pow(2).mean(dim = -1, keepdim = True) + eps)
    return t * inv_rms, inv_rms

def rms_norm_backward(normed, inv_rms, dout):
    proj = (normed * dout).mean(dim = -1, keepdim = True)
    return inv_rms * (dout - normed * proj)

# classes

class ReverseCausalAttention(Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** -0.5
        self.to_qkv = LinearNoBias(dim, dim * 3)

    def forward(self, x):
        n, device = size(x, 'b [n] d'), x.device

        q, k, v = self.to_qkv(x).chunk(3, dim = -1)

        score = einsum(q, k, 'b n d, b m d -> b n m') * self.scale

        # reverse causal - each token attends to itself and future tokens

        mask = torch.ones((n, n), device = device, dtype = torch.bool).tril(-1)
        score = score.masked_fill(mask, -torch.finfo(score.dtype).max)

        attn = score.softmax(dim = -1)

        return einsum(attn, v, 'b n m, b m d -> b n d')

# main class

class FastWeightAttention(Module):
    def __init__(
        self,
        dim,
        dim_head = 64,
        dim_value_head = None,
        heads = 8,
        causal = True,
        chunk_size = None,
        use_forget_gate = False,
        max_learning_rate = 1e-2,
        max_muon_learning_rate = 1.,
        muon_update = True,
        use_polar_express = False,
        use_gates = True,
        qk_norm = True,
        max_fast_weight_norm = None,
        use_reverse_causal_target = False,
        use_boundary_embed = True,
        use_transformer_xl = False
    ):
        super().__init__()

        self.dim = dim

        self.use_gates = use_gates
        self.qk_norm = qk_norm
        self.use_transformer_xl = use_transformer_xl
        self.chunk_size = chunk_size

        assert not exists(chunk_size) or chunk_size >= 2, 'chunk size must be at least 2'

        dim_value_head = default(dim_value_head, dim_head)

        # boundary embedding - added to the hidden state of the last token of each completed chunk, and its query
        # replaced by the embedding itself, so all chunk boundaries route to the same memory region. the store
        # target for the boundary token is the chunk's first token, so the boundary slot comes to hold the previous
        # chunk's first token - resolving the boundary prediction without any lookahead

        self.boundary_embed = nn.Parameter(randn(dim) * (dim ** -0.5)) if use_boundary_embed else None

        self.norm = nn.RMSNorm(dim)

        # scale

        self.scale = dim_head ** -0.5

        self.causal = causal

        # memory parameters (fan-in scaled)

        shapes = dict(
            wq = (heads, dim, dim_head),
            wk = (heads, dim, dim_head),
            wv = (heads, dim, dim_value_head),
            wo = (heads, dim_value_head, dim)
        )

        if self.use_gates:
            shapes.update(wg = (heads, dim, dim_value_head))

        fan_in = dict(
            wq = dim,
            wk = dim,
            wv = dim,
            wo = heads * dim_value_head,
            wg = dim
        )

        self.attn_memory = ParameterDict({
            name: randn(shape) * (fan_in[name] ** -0.5)
            for name, shape in shapes.items()
        })

        # forget gate - chunk level, decays fast weight deltas back toward slow base weights
        # gdn update rule - mean of the stored input embeddings, then projected (not projected then averaged)

        self.use_forget_gate = use_forget_gate

        if use_forget_gate:
            self.to_forget_gates = nn.Linear(dim, heads, bias = True)
            nn.init.constant_(self.to_forget_gates.bias, -2.)
            self.forget_gate_decay_log = nn.Parameter(tensor(-1.))

        # to optimizer related

        self.to_learning_rate = Sequential(
            LinearNoBias(dim, 2 if muon_update else 1),
            nn.Sigmoid()
        )

        # muon related

        self.muon_update = muon_update

        if muon_update:
            self.muon_update_fn = partial(polar_express if use_polar_express else newtonschulz5, bypass_update_fn = lambda ndim: False)

        lr_scales = tensor([max_learning_rate, max_muon_learning_rate]) if muon_update else tensor([max_learning_rate])
        self.register_buffer('lr_scales', lr_scales, persistent = False)

        # target values

        if use_reverse_causal_target:
            self.to_target_values = ReverseCausalAttention(dim)
        else:
            self.to_target_values = LinearNoBias(dim, dim)

        # using the z-score as well as done for fast-weight PKM proposed by Sakana AI

        self.target_values_norm = nn.LayerNorm(dim, elementwise_affine = False)

        # whether to clip the fast weight norms
        # Volchkov et al. from Clip to Grok

        self.max_fast_weight_norm = max_fast_weight_norm
        self.should_clip_weight_norm = exists(max_fast_weight_norm)

        self.weight_name_to_row_dim = dict(wq = -2, wk = -2, wv = -2, wo = -1)

        if self.use_gates:
            self.weight_name_to_row_dim.update(wg = -2)

    def init_memories(self, batch):
        return {name: repeat(weights, '... -> b ...', b = batch) for name, weights in self.attn_memory.items()}

    def forward(
        self,
        tokens,
        return_next_memories = False,
        return_grads_only = False,
        past_mem: FastWeightState | None = None,
        detach_next_memories_every: int | None = None,
        ablate_mem: bool = False
    ):
        batch, seq_len = shape(tokens, '[b n] d', d = self.dim)
        chunk_size = max(default(self.chunk_size, seq_len), 2)

        base_memory = self.init_memories(batch) if (not exists(past_mem) or self.use_forget_gate or ablate_mem) else None

        if not exists(past_mem):
            past_mem = FastWeightState(base_memory)

        if seq_len == 0:
            return (tokens, past_mem) if return_next_memories else tokens

        # prenorm

        tokens = self.norm(tokens)

        # calc segments reaching chunk boundaries

        count, memory = past_mem.token_count, past_mem.memory
        last_segment = past_mem.last_segment if self.use_transformer_xl and not ablate_mem else None

        to_bound = chunk_size - (count % chunk_size)
        remainder = max(0, seq_len - to_bound)
        num_chunks, chunk_remainder = divmod(remainder, chunk_size)

        split_sizes = (min(seq_len, to_bound), *([chunk_size] * num_chunks), chunk_remainder)
        segments = tokens.split(tuple(filter(is_greater_than_zero, split_sizes)), dim = -2)

        out_list = []

        for chunk_index, segment in enumerate(segments):
            # periodic truncated bptt - detach memories every N chunks

            should_detach = exists(detach_next_memories_every) and divisible_by(chunk_index + 1, detach_next_memories_every)

            segment_len = size(segment, 'b [n] d')
            ends_boundary = divisible_by(count + segment_len, chunk_size)

            past_memory, past_segment = base_memory, None
            if exists(memory) and not ablate_mem:
                if self.use_forget_gate:
                    chunk_embedding = reduce(segment, 'b n d -> b d', 'mean')
                    forget_logits = self.to_forget_gates(chunk_embedding)
                    forget_gates = (-self.forget_gate_decay_log.exp() * F.softplus(forget_logits)).exp()
                    past_memory = dict_combine(
                        base_memory,
                        memory,
                        lambda base, mem: base + multiply('b h, b h ... -> b h ...', forget_gates, mem - base),
                        keys = 'strict'
                    )
                else:
                    past_memory = memory

                past_segment = last_segment

            out, next_memory, next_segment = self._forward_chunk(
                segment,
                past_mem = past_memory,
                past_segment = past_segment,
                mark_boundary = ends_boundary,
                return_next_memories = return_next_memories,
                return_grads_only = return_grads_only,
                detach_next_memories = should_detach
            )

            memory = next_memory
            last_segment = None if ablate_mem else next_segment
            count += segment_len

            out_list.append(out)

        res = cat(out_list, dim = -2)

        if not return_next_memories:
            return res

        return res, FastWeightState(memory = memory, token_count = count, last_segment = last_segment)

    def _forward_chunk(
        self,
        tokens,
        past_mem: dict | None = None,
        past_segment: SegmentCache | None = None,
        mark_boundary = False,
        return_next_memories = False,
        return_grads_only = False,
        detach_next_memories = False
    ):
        batch = size(tokens, '[b] n d')
        scale, muon_update, use_gates, qk_norm, should_clip_weight_norm = self.scale, self.muon_update, self.use_gates, self.qk_norm, self.should_clip_weight_norm

        # mark the last token of each completed chunk with the boundary embedding - added to its hidden state so
        # the model knows it is special, and its query replaced by the embedding itself

        if mark_boundary and exists(self.boundary_embed):
            tokens = cat((tokens[..., :-1, :], tokens[..., -1:, :] + self.boundary_embed), dim = -2)

        # add the fast weight memories

        memory = past_mem if exists(past_mem) else self.init_memories(batch)

        # get the memories

        wq, wk, wv, wo = (memory[name] for name in ('wq', 'wk', 'wv', 'wo'))

        gates = None

        if use_gates:
            wg = memory['wg']
            gates = einsum(tokens, wg, 'b n d, b h d dh -> b h n dh')
            gates = gates.sigmoid()

        # attention

        tokens_for_q = tokens

        if mark_boundary and exists(self.boundary_embed):
            # query for the boundary token is the boundary embedding itself, so all chunk boundaries
            # route to the same memory region

            boundary_embed = repeat(self.boundary_embed, 'd -> b 1 d', b = batch)
            tokens_for_q = cat((tokens[..., :-1, :], boundary_embed), dim = -2)

        q = einsum(tokens_for_q, wq, 'b n d, b h d dh -> b h n dh')
        k = einsum(tokens, wk, 'b n d, b h d dh -> b h n dh')
        v = einsum(tokens, wv, 'b n d, b h d dh -> b h n dh')

        if qk_norm:
            q, q_inv_rms = rms_norm(q)
            k, k_inv_rms = rms_norm(k)

        k_cur, v_cur = k, v

        if exists(past_segment):
            # transformer xl segment recurrence - the current segment attends to the very last segment

            k = cat((past_segment.keys, k), dim = -2)
            v = cat((past_segment.values, v), dim = -2)

        score = einsum(q, k, 'b h i dh, b h j dh -> b h i j') * scale

        if self.causal:
            # with the cached segment prepended, this allows all cached keys and a causal mask over current keys
            i, j = shape(score, 'b h [i j]')
            causal_mask = torch.ones((i, j), device = score.device, dtype = torch.bool).triu(j - i + 1)
            score = score.masked_fill(causal_mask, -torch.finfo(score.dtype).max)

        attn = score.softmax(dim = -1)

        out = einsum(attn, v, 'b h i j, b h j dh -> b h i dh')

        if use_gates:
            out_pre_gate = out
            out = out * gates

        pred_values = einsum(out, wo, 'b h n dh, b h dh d -> b n d')

        next_segment = None

        if self.use_transformer_xl:
            # cache k/v at segment time - re-projecting old tokens through the current fast weights
            # moves the short-term memory underneath the queries as the fast weights update
            next_segment = SegmentCache(k_cur, v_cur)

            if detach_next_memories:
                next_segment = next_segment.detach()

        if not return_next_memories:
            return pred_values, memory, next_segment

        target_values_full = self.to_target_values(tokens)
        target_values_full = self.target_values_norm(target_values_full)

        if mark_boundary:
            # store target for each token is the value of the following token, wrapping around at the chunk end - so
            # the boundary slot comes to hold the value of the chunk's first token, no lookahead needed

            target_values = roll(target_values_full, -1, dims = -2)
            pred_values_for_fast_weight = pred_values
        else:
            target_values = target_values_full[..., 1:, :]

            # base slicing for backwards pass - the last token of an incomplete chunk has no target yet

            tokens = tokens[..., :-1, :]
            tokens_for_q = tokens_for_q[..., :-1, :]
            pred_values_for_fast_weight = pred_values[..., :-1, :]
            out = out[..., :-1, :]

            if exists(gates):
                gates = gates[..., :-1, :]
                out_pre_gate = out_pre_gate[..., :-1, :]

            attn = attn[..., :-1, :-1]
            q, k_cur, v_cur = q[..., :-1, :], k_cur[..., :-1, :], v_cur[..., :-1, :]

            if qk_norm:
                q_inv_rms, k_inv_rms = q_inv_rms[..., :-1, :], k_inv_rms[..., :-1, :]

        if size(tokens, 'b [n] d') == 0:
            # nothing to update - lone token of an incomplete chunk has no target yet

            return pred_values, memory, next_segment

        # keys and values for the backward pass - includes the cached segment, but only the current
        # segment updates the fast weights

        if exists(past_segment):
            k = cat((past_segment.keys, k_cur), dim = -2)
            v = cat((past_segment.values, v_cur), dim = -2)
        else:
            k, v = k_cur, v_cur

        # per token learning rate related

        raw_learning_rates = self.to_learning_rate(tokens)
        learning_rates = raw_learning_rates * self.lr_scales

        if muon_update:
            learning_rate, muon_learning_rate = learning_rates.unbind(dim = -1)
            _, raw_muon_lr = raw_learning_rates.unbind(dim = -1)
        else:
            learning_rate = rearrange(learning_rates, '... 1 -> ...')

        # mse error
        # flipped sign so no need to -grad at end

        error = target_values - pred_values_for_fast_weight

        if not muon_update:
            error = error * rearrange(learning_rate, '... -> ... 1')

        # now go through the backwards pass of attention, using predicted loss to next target value (Sakana AI discovery)

        dout = einsum(error, wo, 'b n d, b h dh d -> b h n dh')

        du = dout * gates if exists(gates) else dout

        delta = reduce(dout * out, '... d -> ... 1', 'sum')

        if exists(gates):
            dgates_pre = dout * out_pre_gate * gates * (1. - gates)

        dv = einsum(attn, du, 'b h i j, b h i dh -> b h j dh')

        dattn = einsum(v, du, 'b h j dh, b h i dh -> b h i j')

        dscore = scale * attn * (dattn - delta)

        dq = einsum(k, dscore, 'b h j dh, b h i j -> b h i dh')
        dk = einsum(q, dscore, 'b h i dh, b h i j -> b h j dh')

        # the cached segment is context only - it does not update the fast weights

        n_cur = size(k_cur, 'b h [n] dh')
        dk = dk[..., -n_cur:, :]
        dv = dv[..., -n_cur:, :]

        if qk_norm:
            dq = rms_norm_backward(q, q_inv_rms, dq)
            dk = rms_norm_backward(k_cur, k_inv_rms, dk)

        # apply learning rates

        if muon_update:
            tokens_for_dwq = multiply('b n d, b n', tokens_for_q, learning_rate)
            tokens_for_dwk = multiply('b n d, b n', tokens, learning_rate)
            tokens_for_dwv = multiply('b n d, b n', tokens, raw_muon_lr)
            tokens_for_dwg = tokens_for_dwv
            out_for_dwo = multiply('b h n d, b n', out, raw_muon_lr)
        else:
            tokens_for_dwq = tokens_for_q
            tokens_for_dwk = tokens
            tokens_for_dwv = tokens
            tokens_for_dwg = tokens
            out_for_dwo = out

        # get the next memories

        dwq = einsum(dq, tokens_for_dwq, 'b h i dh, b i d -> b h d dh')
        dwk = einsum(dk, tokens_for_dwk, 'b h j dh , b j d -> b h d dh')
        dwv = einsum(dv, tokens_for_dwv, 'b h j dh , b j d -> b h d dh')
        dwo = einsum(error, out_for_dwo, 'b n d, b h n dh -> b h dh d')

        dwg = None

        if use_gates:
            dwg = einsum(dgates_pre, tokens_for_dwg, 'b h i dh, b i d -> b h d dh')

        if muon_update:
            chunk_muon_lr = reduce(muon_learning_rate, 'b n -> b 1 1 1', 'mean')

            dwv = self.muon_update_fn(dwv) * chunk_muon_lr
            dwo = self.muon_update_fn(dwo) * chunk_muon_lr

            if use_gates:
                dwg = self.muon_update_fn(dwg) * chunk_muon_lr

        # prep next memories

        next_mems = AttentionMemory(wq = dwq, wk = dwk, wv = dwv, wo = dwo, wg = dwg)

        if not return_grads_only:
            next_mems = dict_add(memory, next_mems, keys = 'strict')

        # maybe clip weight norms

        if should_clip_weight_norm and not return_grads_only:
            for weight_name, row_dim in self.weight_name_to_row_dim.items():
                weight = next_mems[weight_name]
                next_mems[weight_name] = soft_clip_max_norm(weight, self.max_fast_weight_norm, dim = row_dim)

        # maybe detach

        if detach_next_memories:
            next_mems = tree_map_detach(next_mems)

        return pred_values, next_mems, next_segment
