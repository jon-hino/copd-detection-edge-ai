"""Structured channel pruning for the resnet_icbhi ResNet18 (torch-pruning).

Unlike LEAN, torch-pruning's automatic dependency tracing works on this model:
it finds the channels coupled by the residual additions and slices them
together. Two entry points:

  prune_resnet(base, ratio)    remove the `ratio` lowest group-L2 channels of
                               every prunable group (uniform per layer; the
                               2-class fc output is never pruned)
  slice_zero_channels(model)   remove only channels that are already exactly
                               zero (used to materialise GETA's group-sparse
                               network, see geta_finalize_resnet.py)

Both return an equivalence error. For prune_resnet it compares the sliced
network with the ORIGINAL network in which the same channels were zeroed in
place (conv filters, and BatchNorm weight/bias/running_mean so the channel
outputs exactly 0); for slice_zero_channels it compares with the input model.
A wrong index or a missed coupling shows up as a large error or a crash.
"""
import copy
import os

os.environ.setdefault("COMPRESSION_MODEL", "resnet")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch_pruning as tp  # noqa: E402

import common as C  # noqa: E402


def _final_linear(model):
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    return linears[-1]


def resnet_arch(model):
    """Channel widths: stem+blocks for ResNet, or conv out_channels for generic CNNs."""
    if hasattr(model, "layer1") and hasattr(model, "conv1"):
        arch = {"stem": model.conv1.out_channels}
        for i in range(1, 5):
            arch[f"layer{i}"] = [[b.conv1.out_channels, b.conv2.out_channels]
                                 for b in getattr(model, f"layer{i}")]
        return arch
    return {name: m.out_channels for name, m in model.named_modules()
            if isinstance(m, nn.Conv2d)}


def _ints(idxs):
    return [int(getattr(i, "idx", i)) for i in idxs]


def _out_items(DG, group, names):
    """(module name, module, idxs) for the conv / BN layers whose OUTPUT channels
    this group removes."""
    for item in group:
        dep, idxs = item.dep, item.idxs
        mod = dep.target.module
        if mod in names and DG.is_out_channel_pruning_fn(dep.handler) and \
                isinstance(mod, (nn.Conv2d, nn.BatchNorm2d, nn.Linear)):
            yield names[mod], mod, _ints(idxs)


def _max_err(a, b, n=16):
    _, mel, _ = C.get_tensors("val")
    x = mel[:n].unsqueeze(1)
    with torch.no_grad():
        return float((a.cpu().eval()(x) - b.cpu().eval()(x)).abs().max())


def prune_resnet(base, ratio):
    """Returns (pruned model, {root conv: dropped channel indices}, equivalence err)."""
    model = copy.deepcopy(base).cpu().eval()
    if ratio <= 0:
        return model, {}, 0.0
    masked = copy.deepcopy(model)
    names = {m: n for n, m in model.named_modules()}
    pruner = tp.pruner.MetaPruner(
        model, C.example_inputs()[0],
        importance=tp.importance.GroupMagnitudeImportance(p=2),
        pruning_ratio=ratio, global_pruning=False, ignored_layers=[_final_linear(model)])
    dropped = {}
    for group in pruner.step(interactive=True):
        root = None
        for name, _, idxs in _out_items(pruner.DG, group, names):
            root = root or name
            tgt = masked.get_submodule(name)
            with torch.no_grad():
                if isinstance(tgt, (nn.Conv2d, nn.Linear)):
                    tgt.weight[idxs] = 0
                    if tgt.bias is not None:
                        tgt.bias[idxs] = 0
                else:
                    tgt.weight[idxs] = 0
                    tgt.bias[idxs] = 0
                    tgt.running_mean[idxs] = 0
            if name == root:
                dropped[name] = sorted(idxs)
        group.prune()
    model.eval()
    return model, dropped, _max_err(masked, model)


def _zero_mask(mod):
    if isinstance(mod, nn.Conv2d):
        z = mod.weight.detach().abs().sum(dim=(1, 2, 3)) == 0
        return z & (mod.bias.detach() == 0) if mod.bias is not None else z
    return (mod.weight.detach() == 0) & (mod.bias.detach() == 0)


def slice_zero_channels(model):
    """Returns (sliced model, stats, equivalence err). A channel is removed only
    if it is exactly zero in every coupled layer that produces it (conv filter
    all zero AND BatchNorm weight and bias zero), so the function is unchanged."""
    ref = copy.deepcopy(model).cpu().eval()
    model = copy.deepcopy(ref)
    names = {m: n for n, m in model.named_modules()}
    DG = tp.DependencyGraph().build_dependency(model, example_inputs=C.example_inputs()[0])
    plan, total, removed, per_group = [], 0, 0, {}
    for group in DG.get_all_groups(ignored_layers=[_final_linear(model)],
                                   root_module_types=[nn.Conv2d]):
        root = group[0].dep.target.module
        zero = torch.ones(root.out_channels, dtype=torch.bool)
        for _, mod, idxs in _out_items(DG, group, names):
            assert idxs == list(range(root.out_channels)), "unexpected index mapping"
            zero &= _zero_mask(mod)
        idxs = zero.nonzero().flatten().tolist()
        if len(idxs) == root.out_channels:   # keep one (zero) channel so the layer exists
            idxs = idxs[1:]
        total += root.out_channels
        removed += len(idxs)
        per_group[names[root]] = [len(idxs), root.out_channels]
        plan.append((root, idxs))
    for root, idxs in plan:
        if idxs:
            DG.get_pruning_group(root, tp.prune_conv_out_channels, idxs).prune()
    model.eval()
    stats = {"groups_total": total, "groups_removed": removed,
             "achieved_group_sparsity": removed / total if total else 0.0,
             "removed_per_group": per_group}
    return model, stats, _max_err(ref, model)
