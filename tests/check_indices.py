"""Check one experiment's production layer against an explicit COO weight update."""

import argparse
from pathlib import Path
import sys

import torch
from torch import nn


def native_layer(project, base, b, groups, depth, layer):
    if project == "image_classification":
        from goat.peta.src.goat.layer import LinearLoST
        from goat.peta.src.goat.pattern import Pattern

        pattern = Pattern.for_layer(base.in_features, b, groups, depth, layer)
        wrapped = LinearLoST(base, pattern, "default")
        return wrapped, wrapped.lost_values["default"], wrapped.get_delta_weight

    # Each language project carries the Linear class from its own PEFT fork.
    from peft.tuners.lora import Linear

    options = {"lora_dropout": 0} if project == "reasoning" else {}
    wrapped = Linear(base.in_features, base.out_features, layer_num=layer,
                     base_block_size=b, num_pattern_groups=groups, num_hidden_layers=depth,
                     bias=False, **options).to(base.weight)
    with torch.no_grad():
        wrapped.weight.copy_(base.weight)
    return wrapped, wrapped.lora_values, wrapped.get_delta_weight


def oracle_indices(din, dout, b, groups, depth, layer):
    # Construct each square diagonal explicitly. Cut off rows beyond dout
    # in the last square. Coordinates are PyTorch weight indices (out, in).
    step = (depth + groups - 1) // groups
    shift = (layer // step) * (b // groups)
    cuts = sorted({0, din, *range(shift, din, b)})
    entries = []
    for left, right in zip(cuts, cuts[1:]):
        width = right - left
        for top in range(0, dout, width):
            for j in range(min(width, dout - top)):
                entries.append((top + j, left + j))
    return torch.tensor(entries).T.contiguous()


def check(project, device):
    torch.manual_seed(8)
    cases = 0
    for din, dout, b, groups, depth in (
        (8, 8, 4, 4, 4), (16, 7, 8, 4, 7), (8, 3, 8, 4, 4),
        (256, 91, 128, 8, 8), (256, 128, 64, 8, 32),
    ):
        for layer in range(depth):
            base = nn.Linear(din, dout, bias=False).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                base.weight.zero_()
            wrapped, values, get_delta = native_layer(project, base, b, groups, depth, layer)
            # Test the unfused training path, including when the native layer
            # automatically merges into the base weight in evaluation mode.
            wrapped.train()
            indices = oracle_indices(din, dout, b, groups, depth, layer).to(device)
            assert indices.shape == (2, values.numel())
            # Distinct, nonzero values identify position AND checkpoint ordering.
            with torch.no_grad():
                values.copy_(torch.randperm(values.numel(), device=device) + 1)
            delta = torch.sparse_coo_tensor(indices, values.detach(), (dout, din)).coalesce()
            torch.testing.assert_close(get_delta(), delta.to_dense(), rtol=0, atol=0)
            with torch.no_grad():
                values.normal_()
            reference = values.detach().clone().requires_grad_()
            delta = torch.sparse_coo_tensor(indices, reference, (dout, din)).coalesce()
            x = torch.randn(2, 3, din, device=device, requires_grad=True)
            expected = torch.sparse.mm(delta, x.reshape(-1, din).T).T.reshape(2, 3, dout)
            observed = wrapped(x)
            torch.testing.assert_close(observed, expected)
            dy = torch.randn_like(observed)
            dx, dv = torch.autograd.grad(observed, (x, values), dy)
            rx, rv = torch.autograd.grad(expected, (x, reference), dy)
            torch.testing.assert_close(dx, rx)
            torch.testing.assert_close(dv, rv)
            cases += 1
    print(f"{project}: {cases} layouts passed on {device} (coordinates, values, forward and gradients)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", choices=["reasoning", "image_classification", "code_generation"])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    task_dir = Path(__file__).resolve().parents[1] / args.project
    sys.path.insert(0, str(task_dir))
    if args.project != "image_classification":
        sys.path.insert(0, str(task_dir / "peft" / "src"))
    torch.set_num_threads(1)
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for device in devices if args.device == "auto" else [args.device]:
        check(args.project, device)
