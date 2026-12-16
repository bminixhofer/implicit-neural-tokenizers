"""CPU tests for zett/lora.py (LoRALinear, swap, dense merge export)."""
import pytest
import torch
import torch.nn as nn

from zett.lora import LoRALinear, lora_scale, merge_lora_state, swap_lora_linears

torch.manual_seed(0)


def make_linear(din=8, dout=6, bias=True):
    return nn.Linear(din, dout, bias=bias)


def test_lora_scale():
    assert lora_scale(4, 0.0) == 1.0
    assert lora_scale(4, 8.0) == 2.0
    assert lora_scale(16, 8.0) == 0.5


def test_zero_b_matches_base_bitwise():
    base = make_linear()
    lora = LoRALinear(base, rank=4, scale=1.0)
    x = torch.randn(3, 5, 8)
    assert torch.equal(lora(x), base(x))


def test_shared_tensors_and_state_dict_keys():
    base = make_linear()
    lora = LoRALinear(base, rank=4, scale=1.0)
    assert lora.weight is base.weight
    assert lora.bias is base.bias
    assert set(lora.state_dict().keys()) == {"weight", "bias", "lora_A", "lora_B"}
    assert lora.lora_A.shape == (4, 8)
    assert lora.lora_A.dtype == torch.float32
    assert lora.lora_B.shape == (6, 4)
    assert torch.all(lora.lora_B == 0)


def test_no_bias_linear():
    base = make_linear(bias=False)
    lora = LoRALinear(base, rank=2, scale=1.0)
    assert "bias" not in lora.state_dict()
    x = torch.randn(2, 8)
    assert torch.equal(lora(x), base(x))


def test_forward_matches_analytic_delta():
    base = make_linear()
    scale = 0.5
    lora = LoRALinear(base, rank=4, scale=scale)
    with torch.no_grad():
        lora.lora_B.normal_()
    x = torch.randn(3, 8)
    expected = base(x) + scale * x @ (lora.lora_B @ lora.lora_A).T
    torch.testing.assert_close(lora(x), expected)


def test_grads_flow_only_through_adapters():
    base = make_linear()
    lora = LoRALinear(base, rank=4, scale=1.0)
    with torch.no_grad():
        lora.lora_B.normal_()
    params = {k: v.detach().clone().requires_grad_(True) for k, v in lora.state_dict().items()}
    x = torch.randn(3, 8)
    out = torch.func.functional_call(lora, params, (x,))
    out.square().sum().backward()
    assert params["lora_A"].grad is not None and params["lora_A"].grad.abs().sum() > 0
    assert params["lora_B"].grad is not None and params["lora_B"].grad.abs().sum() > 0


def test_deterministic_init_from_generator():
    base = make_linear()
    a1 = LoRALinear(base, rank=4, scale=1.0, generator=torch.Generator().manual_seed(7)).lora_A
    a2 = LoRALinear(base, rank=4, scale=1.0, generator=torch.Generator().manual_seed(7)).lora_A
    assert torch.equal(a1, a2)


class ToyAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8)
        self.o_proj = nn.Linear(8, 8)

    def forward(self, x):
        return self.o_proj(self.q_proj(x))


class ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = ToyAttn()
        self.norm = nn.LayerNorm(8)

    def forward(self, x):
        return self.norm(self.self_attn(x))


def test_swap_targets_and_state_dict():
    layers = [ToyLayer(), ToyLayer()]
    n = swap_lora_linears(layers, ("q_proj",), rank=2, scale=1.0)
    assert n == 2
    for layer in layers:
        assert isinstance(layer.self_attn.q_proj, LoRALinear)
        assert isinstance(layer.self_attn.o_proj, nn.Linear)
        assert not isinstance(layer.self_attn.o_proj, LoRALinear)
        keys = set(layer.state_dict().keys())
        assert "self_attn.q_proj.lora_A" in keys
        assert "self_attn.q_proj.lora_B" in keys
        assert "self_attn.o_proj.lora_A" not in keys
    # idempotent: already-swapped modules are skipped
    assert swap_lora_linears(layers, ("q_proj",), rank=2, scale=1.0) == 0


def test_swap_rejects_non_linear():
    class Conv1DLike(nn.Module):
        pass

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.c_attn = Conv1DLike()

    with pytest.raises(NotImplementedError):
        swap_lora_linears([Layer()], ("c_attn",), rank=2, scale=1.0)


def test_merge_matches_unmerged_forward():
    layer = ToyLayer()
    swap_lora_linears([layer], ("q_proj", "o_proj"), rank=2, scale=0.5)
    for m in (layer.self_attn.q_proj, layer.self_attn.o_proj):
        with torch.no_grad():
            m.lora_B.normal_()
    x = torch.randn(4, 8)
    unmerged = layer(x)
    merged_state = merge_lora_state(dict(layer.state_dict()), scale=0.5)
    assert not any(k.endswith(("lora_A", "lora_B")) for k in merged_state)
    plain = ToyLayer()
    plain.load_state_dict(merged_state)
    torch.testing.assert_close(plain(x), unmerged, rtol=1e-5, atol=1e-5)


def test_merge_stacked_batched_over_leading_axis():
    # Scanned layout: W [L, out, in], A [L, r, in], B [L, out, r].
    L, dout, din, r = 3, 6, 8, 2
    w = torch.randn(L, dout, din)
    a = torch.randn(L, r, din)
    b = torch.randn(L, dout, r)
    state = {
        "scanned.params.q_proj___weight": w,
        "scanned.params.q_proj___lora_A": a,
        "scanned.params.q_proj___lora_B": b,
    }
    out = merge_lora_state(state, scale=2.0)
    torch.testing.assert_close(
        out["scanned.params.q_proj___weight"], w + 2.0 * (b @ a)
    )


def test_sharding_specs_for_lora_names():
    from jax.sharding import PartitionSpec as P

    from zett.sharding import get_partition_spec

    prefix = "model.layers_host.scanned.params."
    # col-parallel bases: A shards in (fsdp), B shards out (tp), rank unsharded
    for proj in ("self_attn___q_proj", "self_attn___k_proj", "self_attn___v_proj",
                 "mlp___gate_proj", "mlp___up_proj"):
        assert get_partition_spec(f"{prefix}{proj}___lora_A") == P(None, None, "fsdp")
        assert get_partition_spec(f"{prefix}{proj}___lora_B") == P(None, "tp", None)
    # row-parallel bases: A shards in (tp), B shards out (fsdp)
    for proj in ("self_attn___o_proj", "mlp___down_proj"):
        assert get_partition_spec(f"{prefix}{proj}___lora_A") == P(None, None, "tp")
        assert get_partition_spec(f"{prefix}{proj}___lora_B") == P(None, "fsdp", None)
    # base weight rules must not catch lora names or vice versa
    assert get_partition_spec(f"{prefix}self_attn___q_proj___weight") == P(None, "tp", "fsdp")
    with pytest.raises(ValueError):
        get_partition_spec("transformer.h_host.scanned.params.attn___c_attn___lora_A")


def test_swapped_layers_stack_into_scanned_params():
    from zett.scan import ScannedLayerStack

    layers = [ToyLayer(), ToyLayer(), ToyLayer()]
    swap_lora_linears(layers, ("q_proj",), rank=2, scale=1.0)
    stack = ScannedLayerStack(layers)
    params = dict(stack.params)
    assert params["self_attn___q_proj___lora_A"].shape == (3, 2, 8)
    assert params["self_attn___q_proj___lora_B"].shape == (3, 8, 2)
    assert params["self_attn___q_proj___lora_A"].dtype == torch.float32
    assert "self_attn.q_proj.lora_A" in stack._param_keys


def test_merge_preserves_dtype_and_passthrough():
    w = torch.randn(4, 4, dtype=torch.bfloat16)
    state = {
        "w___weight": w,
        "w___lora_A": torch.randn(2, 4),
        "w___lora_B": torch.randn(4, 2),
    }
    assert merge_lora_state(state, 1.0)["w___weight"].dtype == torch.bfloat16
    no_lora = {"w___weight": w, "other": torch.randn(3)}
    out = merge_lora_state(no_lora, 1.0)
    assert out["w___weight"] is w and out["other"] is no_lora["other"]
