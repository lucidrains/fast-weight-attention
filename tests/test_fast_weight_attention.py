import torch
import random

import pytest
from einops import einsum
param = pytest.mark.parametrize

from fast_weight_attention import FastWeightAttention

# tests

@param('causal', (False, True))
@param('use_gates', (False, True))
@param('max_fast_weight_norm', (None, 2.))
@param('muon_update,use_polar_express', [
    (False, False),
    (True, False),
    (True, True)
])
def test_mem(
    causal,
    use_gates,
    muon_update,
    max_fast_weight_norm,
    use_polar_express
):
    mem = FastWeightAttention(512, causal = causal, muon_update = muon_update, use_polar_express = use_polar_express, use_gates = use_gates, max_fast_weight_norm = max_fast_weight_norm)

    tokens = torch.randn(1, 64, 512)

    past_mem = None

    retrieved, next_mem = mem(tokens, past_mem = past_mem, return_next_memories = True)
    retrieved, next_mem = mem(tokens, past_mem = next_mem, return_next_memories = True)
    retrieved, next_mem = mem(tokens, past_mem = next_mem, return_next_memories = True)

    assert retrieved.shape == tokens.shape

@param('causal', (False, True))
@param('use_gates', (False, True))
@param('use_transformer_xl', (False, True))
def test_chunked(causal, use_gates, use_transformer_xl):
    seq_len = 32
    chunk_size = 8

    net = FastWeightAttention(
        dim = 16,
        dim_head = 8,
        heads = 2,
        causal = causal,
        use_gates = use_gates,
        chunk_size = chunk_size,
        use_forget_gate = use_gates,
        use_transformer_xl = use_transformer_xl
    )
    tokens = torch.randn(1, seq_len, 16)

    # all at once

    out_all, state_all = net(tokens, return_next_memories = True)

    # streaming with call boundaries at multiples of the chunk size

    outs = []
    past_mem = None
    curr_idx = 0

    while curr_idx < seq_len:
        step_size = chunk_size * random.randint(1, 3)
        next_idx = min(curr_idx + step_size, seq_len)

        chunk = tokens[:, curr_idx:next_idx, :]
        out_chunk, past_mem = net(chunk, return_next_memories = True, past_mem = past_mem)

        outs.append(out_chunk)

        curr_idx = next_idx

    out_chunked = torch.cat(outs, dim = 1)

    # validate output parity

    assert torch.allclose(out_all, out_chunked, atol = 1e-4)

    # validate memory parity

    for k in state_all.memory:
        assert torch.allclose(state_all.memory[k], past_mem.memory[k], atol = 1e-4)

    # validate segment cache parity

    if use_transformer_xl:
        assert state_all.last_segment is not None
        assert torch.allclose(state_all.last_segment.keys, past_mem.last_segment.keys, atol = 1e-4)
        assert torch.allclose(state_all.last_segment.values, past_mem.last_segment.values, atol = 1e-4)

    # validate token count

    assert state_all.token_count == past_mem.token_count == seq_len

# sequential (chunk-by-chunk streaming) vs parallel (one-shot) must agree
# on outputs, next memories, and gradients, for any streaming that respects chunk boundaries

@param('use_reverse_causal_target', (False, True))
@param('max_fast_weight_norm', (None, 2.))
@param('use_transformer_xl', (False, True))
@param('muon_update,use_polar_express,use_forget_gate', [
    (False, False, False),
    (True, False, True),
    (True, True, True)
])
def test_sequential_parallel_parity(
    use_reverse_causal_target,
    muon_update,
    use_polar_express,
    max_fast_weight_norm,
    use_forget_gate,
    use_transformer_xl
):
    seq_len = 30
    chunk_size = 4

    def build():
        return FastWeightAttention(
            dim = 16,
            dim_head = 8,
            heads = 2,
            chunk_size = chunk_size,
            causal = True,
            use_gates = True,
            use_forget_gate = use_forget_gate,
            muon_update = muon_update,
            use_polar_express = use_polar_express,
            max_fast_weight_norm = max_fast_weight_norm,
            use_reverse_causal_target = use_reverse_causal_target,
            use_transformer_xl = use_transformer_xl
        )

    torch.manual_seed(0)
    tokens = torch.randn(2, seq_len, 16)

    # parallel - whole sequence in one shot

    torch.manual_seed(1)
    net_parallel = build()
    out_parallel, state_parallel = net_parallel(tokens, return_next_memories = True)
    out_parallel.pow(2).mean().backward()
    grads_parallel = {k: v.grad.clone() for k, v in net_parallel.named_parameters() if v.grad is not None}

    # sequential - stream chunk by chunk, respecting chunk boundaries

    torch.manual_seed(1)
    net_sequential = build()

    outs, past_mem, curr_idx = [], None, 0

    while curr_idx < seq_len:
        step_size = chunk_size * random.randint(1, 3)
        next_idx = min(curr_idx + step_size, seq_len)

        chunk = tokens[:, curr_idx:next_idx, :]
        out_chunk, past_mem = net_sequential(chunk, past_mem = past_mem, return_next_memories = True)

        outs.append(out_chunk)
        curr_idx = next_idx

    out_sequential = torch.cat(outs, dim = 1)
    out_sequential.pow(2).mean().backward()
    grads_sequential = {k: v.grad.clone() for k, v in net_sequential.named_parameters() if v.grad is not None}

    # forward parity

    assert torch.allclose(out_parallel, out_sequential, atol = 1e-4)

    # memory parity

    for k in state_parallel.memory:
        assert torch.allclose(state_parallel.memory[k], past_mem.memory[k], atol = 1e-4)

    if use_transformer_xl:
        assert state_parallel.last_segment is not None
        assert torch.allclose(state_parallel.last_segment.keys, past_mem.last_segment.keys, atol = 1e-4)
        assert torch.allclose(state_parallel.last_segment.values, past_mem.last_segment.values, atol = 1e-4)

    assert state_parallel.token_count == past_mem.token_count == seq_len

    # gradient parity

    assert set(grads_parallel) == set(grads_sequential)

    for name, grad in grads_parallel.items():
        assert torch.allclose(grad, grads_sequential[name], atol = 1e-4), name

def test_transformer_xl_attends_to_last_segment():
    net = FastWeightAttention(
        dim = 16,
        dim_head = 8,
        heads = 2,
        chunk_size = 4,
        muon_update = False,
        use_gates = False,
        use_boundary_embed = False,
        use_transformer_xl = True
    )

    tokens = torch.randn(1, 12, 16)

    _, state1 = net(tokens[:, :4], return_next_memories = True)

    assert state1.last_segment is not None
    assert state1.last_segment.keys.shape == (1, 2, 4, 8)
    assert state1.last_segment.values.shape == (1, 2, 4, 8)

    out2, state2 = net(tokens[:, 4:8], past_mem = state1, return_next_memories = True)

    # same fast weight memory, only the segment cache differs

    out2_no_cache, _ = net(
        tokens[:, 4:8],
        past_mem = state1._replace(last_segment = None),
        return_next_memories = True
    )

    assert not torch.allclose(out2, out2_no_cache)

    # the first token of a segment has no in-segment past, so any change must come from the cache

    assert not torch.allclose(out2[:, 0], out2_no_cache[:, 0])

    # the cache is exactly the most recent segment's keys and values

    normed = net.norm(tokens[:, 4:8])
    k = einsum(normed, state1.memory['wk'], 'b n d, b h d dh -> b h n dh')
    k = k * torch.rsqrt(k.pow(2).mean(dim = -1, keepdim = True) + 1e-6)
    v = einsum(normed, state1.memory['wv'], 'b n d, b h d dh -> b h n dh')

    assert torch.allclose(state2.last_segment.keys, k)
    assert torch.allclose(state2.last_segment.values, v)

def test_transformer_xl_state_detach():
    net = FastWeightAttention(
        dim = 16,
        dim_head = 8,
        heads = 2,
        chunk_size = 4,
        use_transformer_xl = True
    )

    tokens = torch.randn(1, 8, 16)

    _, state = net(tokens, return_next_memories = True)

    assert state.last_segment.keys.requires_grad
    assert state.last_segment.values.requires_grad

    detached = state.detach()

    assert not detached.last_segment.keys.requires_grad
    assert not detached.last_segment.values.requires_grad
    assert all(not v.requires_grad for v in detached.memory.values())

def test_chunked_streaming_partial():
    net = FastWeightAttention(dim = 16, dim_head = 8, heads = 2, chunk_size = 8)

    seq_len = 23
    tokens = torch.randn(1, seq_len, 16)

    # stream with arbitrary step sizes - partial chunks are processed immediately,
    # with the last token of each incomplete chunk excluded from the fast weight update

    outs = []
    past_mem = None
    curr_idx = 0

    while curr_idx < seq_len:
        step_size = random.randint(1, 5)
        next_idx = min(curr_idx + step_size, seq_len)

        chunk = tokens[:, curr_idx:next_idx, :]
        out_chunk, past_mem = net(chunk, return_next_memories = True, past_mem = past_mem)

        assert out_chunk.shape[-2] == chunk.shape[-2]

        outs.append(out_chunk)

        curr_idx = next_idx

    assert torch.cat(outs, dim = 1).shape[-2] == seq_len
    assert past_mem.token_count == seq_len

def test_muon_lr_scales_update():
    torch.manual_seed(0)
    tokens = torch.randn(2, 8, 32)

    m1 = FastWeightAttention(32, dim_head = 16, heads = 2, muon_update = True, use_polar_express = True, max_muon_learning_rate = 0.1)
    m2 = FastWeightAttention(32, dim_head = 16, heads = 2, muon_update = True, use_polar_express = True, max_muon_learning_rate = 0.5)
    m2.load_state_dict(m1.state_dict())

    _, s1 = m1(tokens, return_next_memories = True, return_grads_only = True)
    _, s2 = m2(tokens, return_next_memories = True, return_grads_only = True)

    for k in ('wv', 'wo', 'wg'):
        assert torch.allclose(s2.memory[k], s1.memory[k] * 5., atol = 1e-4)

def test_soft_clip_max_norm():
    from fast_weight_attention.fast_weight_attention import soft_clip_max_norm

    w = torch.randn(4, 16) * 50.
    clipped = soft_clip_max_norm(w, max_norm = 2., dim = -1)
    assert (clipped.norm(dim = -1) <= 2. + 1e-5).all()

@param('qk_norm', (False, True))
def test_analytical_backward_matches_autograd(qk_norm):
    from einops import repeat

    torch.manual_seed(0)
    net = FastWeightAttention(
        dim = 24,
        dim_head = 12,
        heads = 2,
        chunk_size = 4,
        muon_update = False,
        use_gates = True,
        qk_norm = qk_norm,
        max_learning_rate = 1.
    )

    with torch.no_grad():
        net.to_learning_rate[0].weight.zero_()

    tokens = torch.randn(2, 4, 24)
    _, state = net(tokens, return_next_memories = True, return_grads_only = True)

    x = net.norm(tokens)
    x = torch.cat((x[:, :-1], x[:, -1:] + net.boundary_embed), dim = -2)
    mem = net.init_memories(2)
    for v in mem.values():
        v.retain_grad()

    x_q = torch.cat((x[:, :-1], repeat(net.boundary_embed, 'd -> b 1 d', b = 2)), dim = -2)
    q = einsum(x_q, mem['wq'], 'b n d, b h d dh -> b h n dh')
    k = einsum(x, mem['wk'], 'b n d, b h d dh -> b h n dh')
    v = einsum(x, mem['wv'], 'b n d, b h d dh -> b h n dh')
    g = einsum(x, mem['wg'], 'b n d, b h d dh -> b h n dh').sigmoid()

    if qk_norm:
        q = q * torch.rsqrt(q.pow(2).mean(dim = -1, keepdim = True) + 1e-6)
        k = k * torch.rsqrt(k.pow(2).mean(dim = -1, keepdim = True) + 1e-6)

    score = einsum(q, k, 'b h i dh, b h j dh -> b h i j') * net.scale
    score = score.masked_fill(torch.ones((4, 4), dtype = torch.bool).triu(1), -torch.finfo(score.dtype).max)
    out = einsum(score.softmax(dim = -1), v, 'b h i j, b h j dh -> b h i dh') * g
    pred = einsum(out, mem['wo'], 'b h n dh, b h dh d -> b n d')
    tgt = torch.roll(net.target_values_norm(net.to_target_values(x)), -1, dims = -2).detach()

    loss = 0.5 * ((tgt - pred).pow(2) * 0.5).sum()
    loss.backward()

    for name, w in mem.items():
        assert torch.allclose(state.memory[name], -w.grad, atol = 1e-5), name
