"""Structural/meta tests for the timing-only model and wire-cost contract."""
import math

import pytest
import torch
from torch import nn


@pytest.mark.parametrize("model_id,boundary,client_params,server_params,total_params,bytes128", [
    ("vgg5", [64, 8, 8], 19584, 169546, 189130, 2097152),
    ("vgg9", [128, 8, 8], 260928, 1969290, 2230218, 4194304),
    ("resnet20_cifar", [32, 16, 16], 46992, 222730, 269722, 4194304),
    ("resnet18_cifar", [128, 16, 16], 675392, 10498570, 11173962, 16777216),
])
def test_split_models_have_literal_shapes_parameters_and_bytes(
        model_id, boundary, client_params, server_params, total_params, bytes128):
    from simulation.models import build_split_models
    from simulation.profiles import profile_model
    full, client, server, layout = build_split_models(model_id)
    assert all(p.device.type == "meta" for model in (full, client, server) for p in model.parameters())
    assert sum(p.numel() for p in client.parameters()) == client_params
    assert sum(p.numel() for p in server.parameters()) == server_params
    assert sum(p.numel() for p in full.parameters()) == total_params
    assert layout["boundary_shape_per_sample"] == boundary
    for batch in (1, 56, 128):
        x = torch.empty((batch, 3, 32, 32), device="meta")
        z = client(x)
        assert list(z.shape) == [batch, *boundary]
        assert list(server(z).shape) == [batch, 10]
        assert list(full(x).shape) == [batch, 10]
    profile = profile_model(model_id)
    assert profile["boundary_shape"] == boundary
    assert profile["total_params"] == total_params
    assert profile["client_params"] + profile["server_params"] == total_params
    assert [row["samples"] for row in profile["batches"]] == [1, 56, 128]
    assert profile["batches"][-1]["sd_bytes"] == bytes128
    assert profile["client_forward_flops_per_sample"] > 0
    assert profile["server_forward_flops_per_sample"] > 0
    assert profile["unsupported_operations"] == []


def test_existing_resnet18_classes_are_reused_at_cut2():
    from simulation.models import build_split_models
    from models.model import FullModel, ClientModel, ServerModel
    full, client, server, layout = build_split_models("resnet18_cifar")
    assert isinstance(full, FullModel)
    assert isinstance(client, ClientModel)
    assert isinstance(server, ServerModel)
    assert client.cut == server.cut == 2
    assert layout["cut_layer"] == "cut2"


def test_resnet20_cut_retains_five_whole_residual_blocks():
    from simulation.models import build_split_models, CifarBasicBlock
    _, client, server, layout = build_split_models("resnet20_cifar")
    assert sum(isinstance(m, CifarBasicBlock) for m in client.modules()) == 5
    assert sum(isinstance(m, CifarBasicBlock) for m in server.modules()) == 4
    assert layout["shortcut"] == "CIFAR Option A: stride slicing and zero channel padding"


@pytest.mark.parametrize("model_id", ["vgg5", "vgg9", "resnet20_cifar", "resnet18_cifar"])
def test_existing_dual_bn_sidecar_keeps_one_affine_parameter_set(model_id):
    from simulation.models import build_split_models
    from utils.na_sfl_bn import ServerBatchNorm
    _, _, server, layout = build_split_models(model_id)
    before = sum(p.numel() for p in server.parameters())
    sidecar = ServerBatchNorm(server, "dual_running_stats_shared_affine")
    assert sidecar.proto
    z = torch.empty((1, *layout["boundary_shape_per_sample"]), device="meta")
    with sidecar.domain("sd"):
        assert list(server(z).shape) == [1, 10]
    with sidecar.domain("proto"):
        assert list(server(z).shape) == [1, 10]
    assert sum(p.numel() for p in server.parameters()) == before
    assert sidecar.forward_calls == {"sd": 1, "proto": 1}
    sidecar.require_sd_domain()


def test_structural_counter_counts_mac_twice_bias_and_residual_add():
    from simulation.profiles import profile_module
    # Conv: 1*2*2*2 outputs * (3*3*3 MACs*2 + bias) = 440.
    model = nn.Conv2d(3, 2, 3, bias=True, device="meta")
    assert profile_module(model, (1, 3, 4, 4))["forward_flops"] == 440
    # Linear: two rows, three outputs, two MACs and one bias each = 30.
    linear = nn.Linear(2, 3, bias=True, device="meta")
    assert profile_module(linear, (2, 2))["forward_flops"] == 30

    class Add(nn.Module):
        def forward(self, x):
            return x + x

    result = profile_module(Add(), (2, 3, 4))
    assert result["forward_flops"] == 24
    assert result["unsupported_operations"] == []


def test_structural_counter_does_not_silently_drop_unknown_operations():
    from simulation.profiles import profile_module

    class Sine(nn.Module):
        def forward(self, x):
            return torch.sin(x)

    result = profile_module(Sine(), (1, 2))
    assert result["forward_flops"] == 0
    assert any("sin" in row["operation"] for row in result["unsupported_operations"])


def tiny_profile():
    # Deliberately unrelated to any model builder: hand-derived job-cost fixture.
    return {"boundary_shape": [2, 2, 2], "client_params": 3, "server_params": 5,
            "client_forward_flops_per_sample": 11, "server_forward_flops_per_sample": 17}


def test_fast_job_constructs_proto_on_server_and_has_one_adam_step():
    from simulation.profiles import job_cost
    cost = job_cost(tiny_profile(), 6, 2, "fast")
    assert cost["client_forward_flops"] == 66
    assert cost["client_backward_flops"] == 132
    assert cost["client_optimizer_flops"] == 42
    assert cost["server_forward_flops"] == 184
    assert cost["server_backward_flops"] == 368
    assert cost["server_optimizer_flops"] == 70
    assert cost["server_job_flops"] == 622
    assert (cost["upload_bytes"], cost["download_bytes"]) == (240, 192)
    assert (cost["selected_sd_count"], cost["prototype_count"]) == (6, 2)
    assert cost["details"]["server_sd_samples"] == 6
    assert cost["details"]["server_prototype_samples"] == 2


def test_slow_job_counts_mean_and_both_gradients_identity_tensors():
    from simulation.profiles import job_cost
    cost = job_cost(tiny_profile(), 6, 2, "slow")
    assert cost["client_forward_flops"] == 114
    assert cost["client_backward_flops"] == 188
    assert cost["client_optimizer_flops"] == 42
    assert cost["server_forward_flops"] == 51
    assert cost["server_backward_flops"] == 102
    assert cost["server_optimizer_flops"] == 70
    assert cost["server_job_flops"] == 223
    assert (cost["upload_bytes"], cost["download_bytes"]) == (140, 116)
    assert (cost["selected_sd_count"], cost["prototype_count"]) == (1, 2)


@pytest.mark.parametrize("samples,classes,selected,upload,download", [
    (128, 3, 13, 262348, 262220),
    (56, 2, 6, 131176, 131112),
    (14, 1, 1, 32796, 32780),
    (15, 1, 2, 49192, 49168),
    (1, 1, 1, 32796, 32780),
])
def test_fp32_int64_int32_wire_formulas_and_half_up_sampling(
        samples, classes, selected, upload, download):
    from simulation.profiles import job_cost
    profile = {**tiny_profile(), "boundary_shape": [64, 8, 8]}
    cost = job_cost(profile, samples, classes, "slow")
    assert cost["selected_sd_count"] == selected
    assert cost["upload_bytes"] == upload
    assert cost["download_bytes"] == download


def test_qzero_proto_only_and_configurable_compute_approximations():
    from simulation.profiles import job_cost
    cost = job_cost(tiny_profile(), 6, 2, "slow", sample_ratio=0,
                    backward_multiplier=1.5, adam_flops_per_param=10)
    assert cost["selected_sd_count"] == 0
    assert (cost["upload_bytes"], cost["download_bytes"]) == (96, 80)
    assert cost["server_backward_flops"] == 51
    assert cost["server_optimizer_flops"] == 50
    assert cost["client_optimizer_flops"] == 30


@pytest.mark.parametrize("samples,classes,kind,kwargs", [
    (0, 1, "slow", {}), (3, 4, "fast", {}), (3, 0, "fast", {}),
    (3, 1, "other", {}), (True, 1, "fast", {}),
    (3, 1, "slow", {"sample_ratio": math.nan}),
    (3, 1, "slow", {"sample_ratio": 1.1}),
    (3, 1, "slow", {"backward_multiplier": -1}),
    (3, 1, "slow", {"adam_flops_per_param": math.inf}),
])
def test_job_cost_rejects_invalid_sizes_types_and_capability_factors(samples, classes, kind, kwargs):
    from simulation.profiles import job_cost
    with pytest.raises(ValueError):
        job_cost(tiny_profile(), samples, classes, kind, **kwargs)


def test_model_builder_rejects_unknown_model_and_accidental_cuda():
    from simulation.models import build_split_models
    with pytest.raises(ValueError):
        build_split_models("other")
    with pytest.raises(ValueError):
        build_split_models("vgg5", device="cuda")


def test_profile_rejects_empty_or_invalid_batch_sizes():
    from simulation.profiles import profile_model
    for sizes in ((), (0,), (True,), (1.5,)):
        with pytest.raises(ValueError):
            profile_model("vgg5", sizes)
