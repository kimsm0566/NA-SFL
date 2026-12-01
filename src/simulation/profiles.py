"""Meta/FX structural operation counts and v5/v6 typed-tensor job costs.

These counts are a timing model, not measured throughput. Conv/Linear MACs
count as two FLOPs; bias and residual additions are explicit. BN, activations,
pooling, backward and Adam use the documented scalar-operation approximations.
No training, model evaluation on real data, CUDA allocation or profiler timing
is performed. Unsupported FX operations are returned, never silently hidden.
"""
from __future__ import annotations

from collections import Counter
import math
import operator

import torch
from torch import fx, nn
from torch.nn import functional as F

from simulation.models import build_split_models
from utils.na_sfl_hybrid import sample_count


FLOPS_CONVENTION = {
    "mac_flops": 2,
    "conv_linear": "2 * output_elements * input_fan_in; one addition/output for bias",
    "residual_add": "one addition/output element",
    "batchnorm": "7 operations/output element: approximate training reductions, normalization and affine",
    "relu": "one comparison/output element (included in scalar operation count)",
    "maxpool": "kernel_area-1 comparisons/output element (included in scalar operation count)",
    "average_pool": "one operation/input element (reduction additions plus division, disjoint bins)",
    "backward": "configurable multiplier * model forward; default 2.0, sensitivities 1.5/2/3",
    "adam": "14 scalar operations/learned parameter/step by default, explicit approximation",
    "prototype_mean_forward": "B*D operations: (B-C)*D sum additions and C*D divisions",
    "prototype_mean_backward": "B*D gradient scaling operations; scatter/branch accumulation counted separately",
    "linear_batch_scaling": "all included forward formulas are linear in sample count",
    "excluded": [
        "cross-entropy/softmax, weighted CE reductions and loss scalar arithmetic",
        "MSE prototype alignment and Global Prototype round-bank accumulation/update",
        "BN running-stat updates and per-channel scalar overhead",
        "unique/sort, class-mask comparisons, RNG/sample selection, integer/control operations",
        "copies, slicing, padding, flatten/view and tensor allocation/memory traffic",
        "autograd graph bookkeeping, optimizer state access, weight decay/bias-correction details",
        "JSON/TCP framing, headers, packetization, congestion and retransmission",
    ],
}


def _operation_name(target):
    return getattr(target, "__module__", "") + "." + getattr(target, "__name__", str(target))


class _OperationCounter(fx.Interpreter):
    def __init__(self, graph):
        super().__init__(graph)
        self.counts = Counter()
        self.unsupported = Counter()
        self.zero = Counter()

    def run_node(self, node):
        args, kwargs = self.fetch_args_kwargs_from_env(node)
        result = super().run_node(node)
        if node.op == "call_module":
            layer = self.fetch_attr(node.target)
            name = type(layer).__name__
            n = result.numel() if isinstance(result, torch.Tensor) else 0
            if isinstance(layer, nn.Conv2d):
                fan_in = (layer.in_channels // layer.groups) * math.prod(layer.kernel_size)
                value = n * (2 * fan_in + int(layer.bias is not None))
            elif isinstance(layer, nn.Linear):
                value = n * (2 * layer.in_features + int(layer.bias is not None))
            elif isinstance(layer, nn.modules.batchnorm._BatchNorm):
                value = 7 * n
            elif isinstance(layer, nn.ReLU):
                value = n
            elif isinstance(layer, nn.MaxPool2d):
                kernel = layer.kernel_size
                area = kernel * kernel if isinstance(kernel, int) else math.prod(kernel)
                value = n * (area - 1)
            elif isinstance(layer, nn.AdaptiveAvgPool2d):
                # All declared models use global pooling with disjoint bins.
                if tuple(result.shape[-2:]) != (1, 1):
                    self.unsupported[f"{name}(non-global)"] += 1
                    return result
                value = args[0].numel()
            elif isinstance(layer, (nn.Flatten, nn.Identity)):
                self.zero[name] += 1
                return result
            else:
                self.unsupported[name] += 1
                return result
            self.counts[name] += int(value)
        elif node.op == "call_function":
            if node.target in (operator.add, torch.add):
                self.counts["residual_or_elementwise_add"] += result.numel()
            elif node.target in (operator.getitem, getattr, torch.flatten, F.pad):
                self.zero[_operation_name(node.target)] += 1
            else:
                self.unsupported[_operation_name(node.target)] += 1
        elif node.op == "call_method":
            if node.target in ("flatten", "view", "reshape", "contiguous", "size", "dim"):
                self.zero[str(node.target)] += 1
            else:
                self.unsupported[str(node.target)] += 1
        return result


def profile_module(model, input_shape):
    """Count a real nn.Module graph on meta tensors and expose unknown FX ops.

    Wrapping the root allows even a bare Conv/Linear to be traced as a module.
    Caller modules must already be meta; refusing storage-bearing parameters
    avoids changing caller state or accidentally executing a CUDA model.
    """
    if not isinstance(model, nn.Module):
        raise ValueError("profile_module requires an nn.Module")
    if any(t.device.type != "meta" for t in (*model.parameters(), *model.buffers())):
        raise ValueError("structural profiling requires meta parameters and buffers")
    shape = tuple(input_shape)
    if not shape or any(type(x) is not int or x < 1 for x in shape):
        raise ValueError("input_shape must contain positive integer dimensions")
    graph = fx.symbolic_trace(nn.Sequential(model))
    counter = _OperationCounter(graph)
    result = counter.run(torch.empty(shape, device="meta", dtype=torch.float32))
    return {"forward_flops": sum(counter.counts.values()), "output_shape": list(result.shape),
            "operations": dict(sorted(counter.counts.items())),
            "unsupported_operations": [{"operation": name, "count": count}
                                       for name, count in sorted(counter.unsupported.items())],
            "zero_flop_operations": [{"operation": name, "count": count}
                                     for name, count in sorted(counter.zero.items())],
            "flops_convention": FLOPS_CONVENTION}


def profile_model(model_id, batch_sizes=(1, 56, 128)):
    """Profile the declared split and verify full/split shapes for every batch.

    All forwards use meta tensors, in ordinary training-mode model graphs. This
    validates structural compatibility only; it yields neither accuracy nor
    physical device timing. BN affine parameters are counted once, shared by
    SD/Proto via the existing sidecar rather than duplicated BN modules.
    """
    sizes = tuple(batch_sizes)
    if not sizes or any(type(b) is not int or b < 1 for b in sizes):
        raise ValueError("batch_sizes must contain positive integers")
    full, client, server, layout = build_split_models(model_id)
    boundary = layout["boundary_shape_per_sample"]
    cp = profile_module(client, (1, 3, 32, 32))
    sp = profile_module(server, (1, *boundary))
    counts = [sum(p.numel() for p in m.parameters()) for m in (full, client, server)]
    if counts[0] != counts[1] + counts[2]:
        raise RuntimeError("full and split parameter counts disagree")
    batches = []
    for batch in sizes:
        x = torch.empty((batch, 3, 32, 32), device="meta", dtype=torch.float32)
        with torch.no_grad():
            z = client(x)
            y = server(z)
            whole = full(x)
        if list(z.shape) != [batch, *boundary] or list(y.shape) != [batch, 10] or whole.shape != y.shape:
            raise RuntimeError("declared full/split model shapes disagree")
        batches.append({"samples": batch, "input_shape": list(x.shape), "boundary_shape": list(z.shape),
                        "client_output_shape": list(z.shape), "server_output_shape": list(y.shape),
                        "full_output_shape": list(whole.shape), "sd_bytes": z.numel() * z.element_size(),
                        "client_forward_flops": batch * cp["forward_flops"],
                        "server_forward_flops": batch * sp["forward_flops"]})
    unsupported = [{"side": side, **row} for side, prof in (("client", cp), ("server", sp))
                   for row in prof["unsupported_operations"]]
    return {"model_id": model_id, "cut_layer": layout["cut_layer"], "layout": layout,
            "total_params": counts[0], "client_params": counts[1], "server_params": counts[2],
            "boundary_shape": list(boundary), "feature_elements_per_sample": math.prod(boundary),
            "client_forward_flops_per_sample": cp["forward_flops"],
            "server_forward_flops_per_sample": sp["forward_flops"], "batches": batches,
            "client_operations": cp["operations"], "server_operations": sp["operations"],
            "unsupported_operations": unsupported,
            "zero_flop_operations": {"client": cp["zero_flop_operations"], "server": sp["zero_flop_operations"]},
            "flops_convention": FLOPS_CONVENTION,
            "validation": "meta train-mode full/client/server forwards; no real samples or learning"}


def _nonnegative(value, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def job_cost(profile, samples, classes, client_type, *, backward_multiplier=2.0,
             adam_flops_per_param=14.0, sample_ratio=0.1):
    """Return arithmetic/typed tensor bytes for one v5/v6 individual FCFS Job.

    ``classes`` is the actual number of present classes, never an assumed ten.
    ``selected_sd_count`` is the SD branch cardinality (B for Fast, K for Slow).
    A Client optimizer field is the cost of one whole update group; the event
    engine charges it once per group. Server Adam is always charged once/Job.
    Gradients' 1/group_size scaling changes no model branch cardinality.
    """
    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be a positive integer")
    if type(classes) is not int or not 1 <= classes <= min(samples, 10):
        raise ValueError("classes must be an actual CIFAR batch class cardinality")
    if client_type not in ("fast", "slow"):
        raise ValueError("client_type must be fast or slow")
    ratio = _nonnegative(backward_multiplier, "backward_multiplier")
    adam = _nonnegative(adam_flops_per_param, "adam_flops_per_param")
    k = sample_count(samples, sample_ratio)
    boundary = tuple(profile["boundary_shape"])
    if not boundary or any(type(x) is not int or x < 1 for x in boundary):
        raise ValueError("profile boundary_shape must contain positive integers")
    d = math.prod(boundary)
    cf = _nonnegative(profile["client_forward_flops_per_sample"], "client forward FLOPs") * samples
    sf = _nonnegative(profile["server_forward_flops_per_sample"], "server forward FLOPs")
    cp = _nonnegative(profile["client_params"], "client parameters")
    sp = _nonnegative(profile["server_params"], "server parameters")
    sd_rows = samples if client_type == "fast" else k
    model_server_forward = (sd_rows + classes) * sf
    mean_flops = samples * d
    client_mean = mean_flops if client_type == "slow" else 0
    server_mean = mean_flops if client_type == "fast" else 0
    # Mean gradients scale each member; selected SD gradients are scattered
    # and added to the dense mean gradient. Fast combines two dense branches.
    client_gradient_merge = k * d if client_type == "slow" else 0
    server_gradient_merge = samples * d if client_type == "fast" else 0
    client_forward = cf + client_mean
    client_backward = ratio * cf + client_mean + client_gradient_merge
    server_forward = model_server_forward + server_mean
    server_backward = ratio * model_server_forward + server_mean + server_gradient_merge
    float_bytes = 4 * d
    if client_type == "fast":
        upload_parts = {"sd_float32": samples * float_bytes, "labels_int64": samples * 8}
        download_parts = {"sd_gradient_float32": samples * float_bytes}
    else:
        upload_parts = {"prototypes_float32": classes * float_bytes, "classes_int64": classes * 8,
                        "counts_int64": classes * 8, "selected_sd_float32": k * float_bytes,
                        "selected_labels_int64": k * 8, "selected_indices_int32": k * 4}
        download_parts = {"prototype_gradient_float32": classes * float_bytes,
                          "selected_sd_gradient_float32": k * float_bytes,
                          "classes_int64": classes * 8, "selected_indices_int32": k * 4}
    return {"client_forward_flops": client_forward, "client_backward_flops": client_backward,
            "client_optimizer_flops": adam * cp, "server_forward_flops": server_forward,
            "server_backward_flops": server_backward, "server_optimizer_flops": adam * sp,
            "server_job_flops": server_forward + server_backward + adam * sp,
            "upload_bytes": sum(upload_parts.values()), "download_bytes": sum(download_parts.values()),
            "selected_sd_count": sd_rows, "prototype_count": classes,
            "details": {"server_sd_samples": sd_rows, "server_prototype_samples": classes,
                        "random_selected_sd_count": k if client_type == "slow" else 0,
                        "client_model_forward_flops": cf, "server_model_forward_flops": model_server_forward,
                        "client_prototype_mean_forward_flops": client_mean,
                        "client_prototype_mean_backward_flops": client_mean,
                        "client_gradient_merge_flops": client_gradient_merge,
                        "server_prototype_mean_forward_flops": server_mean,
                        "server_prototype_mean_backward_flops": server_mean,
                        "server_gradient_merge_flops": server_gradient_merge,
                        "backward_multiplier": ratio, "adam_flops_per_param": adam,
                        "server_optimizer_steps": 1, "client_optimizer_cost_unit": "one update group",
                        "upload_tensor_bytes": upload_parts, "download_tensor_bytes": download_parts,
                        "wire_overhead": "tensor bytes only; JSON/TCP headers and packet effects excluded",
                        "excluded_operations": list(FLOPS_CONVENTION["excluded"])}}
