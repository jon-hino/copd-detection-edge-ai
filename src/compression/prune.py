"""Structured (channel / unit) pruning of LEAN.

Uses the torch-pruning library's structural pruning primitives
(tp.prune_conv_out_channels, tp.prune_linear_in/out_channels) so pruned layers
are physically smaller -- the kind of pruning that speeds up an MCU.

Why the couplings are declared by hand instead of traced by
tp.DependencyGraph / tp.pruner.MagnitudePruner (torch-pruning 1.6.x):
  * build_dependency() crashes on LEAN: the `hidden[-2], hidden[-1]` indexing of
    the LSTM state followed by torch.cat leaves a channel count of None
    (TypeError in update_concat_index_mapping).
  * Tracing only the CNN+FC head (LSTM features as a graph input) runs, but the
    concat index mapping is wrong: at 50% it prunes fc1 to 544 inputs instead of
    64 + 8*64 = 576 and the model no longer runs.
  * tp's LSTMPruner.prune_out_channels slices weight_hh / weight_ih along the
    wrong dimensions, so LSTM hidden units are pruned here with explicit slicing.

LEAN has exactly three coupled groups:
  conv channel c   <->  fc1 input columns 2H + 64c .. 2H + 64c + 63
  fc1 unit j       <->  fc2 input column j
  LSTM hidden k    <->  fc1 input column k (forward) / H + k (reverse)
Importance is the group L2 norm over every coupled weight (the criterion of
tp.importance.GroupMagnitudeImportance); each group is pruned by the same ratio.
"""
import copy

import torch
import torch.nn as nn
import torch_pruning as tp

GATES = 4  # i, f, g, o


def lean_arch(model):
    conv = model.cnn[0]
    return {"conv_channels": conv.out_channels, "lstm_hidden": model.lstm.hidden_size,
            "fc1_units": model.fc1.out_features, "fc1_inputs": model.fc1.in_features}


def _sq(t, dims):
    return t.detach().pow(2).sum(dim=dims)


def group_importance(model):
    """Group L2 norms for the three coupled groups (LSTM split by direction)."""
    conv, fc1, fc2, lstm = model.cnn[0], model.fc1, model.fc2, model.lstm
    H, C = lstm.hidden_size, conv.out_channels
    per_ch = (fc1.in_features - 2 * H) // C            # 8*8 = 64 features / channel
    w1 = fc1.weight.detach()

    conv_imp = _sq(conv.weight, (1, 2, 3)) + conv.bias.detach().pow(2)
    conv_imp = conv_imp + w1[:, 2 * H:].pow(2).reshape(-1, C, per_ch).sum(dim=(0, 2))

    fc1_imp = _sq(fc1.weight, 1) + fc1.bias.detach().pow(2) + _sq(fc2.weight, 0)

    lstm_imp = []
    for d, sfx in enumerate(["", "_reverse"]):
        w_ih = getattr(lstm, "weight_ih_l0" + sfx).detach().reshape(GATES, H, -1)
        w_hh = getattr(lstm, "weight_hh_l0" + sfx).detach().reshape(GATES, H, H)
        b = (getattr(lstm, "bias_ih_l0" + sfx).detach().pow(2)
             + getattr(lstm, "bias_hh_l0" + sfx).detach().pow(2)).reshape(GATES, H)
        imp = (w_ih.pow(2).sum(dim=(0, 2)) + w_hh.pow(2).sum(dim=(0, 2))  # unit's rows
               + w_hh.pow(2).sum(dim=(0, 1))                              # unit's column
               + b.sum(0) + w1[:, d * H:(d + 1) * H].pow(2).sum(0))
        lstm_imp.append(imp.sqrt())
    return {"conv": conv_imp.sqrt(), "fc1": fc1_imp.sqrt(),
            "lstm_fwd": lstm_imp[0], "lstm_rev": lstm_imp[1]}


def _lowest(imp, ratio):
    n_prune = min(int(round(len(imp) * ratio)), len(imp) - 1)
    return sorted(torch.argsort(imp)[:n_prune].tolist())


def _prune_lstm_hidden(lstm, drop_fwd, drop_rev):
    """Physically removes hidden units (independent index sets per direction,
    equal counts so nn.LSTM keeps one hidden_size)."""
    H = lstm.hidden_size
    assert len(drop_fwd) == len(drop_rev)
    for sfx, drop in (("", drop_fwd), ("_reverse", drop_rev)):
        keep = torch.tensor([k for k in range(H) if k not in set(drop)])
        rows = torch.cat([keep + g * H for g in range(GATES)])
        for name, cols in (("weight_ih_l0", None), ("weight_hh_l0", keep),
                           ("bias_ih_l0", None), ("bias_hh_l0", None)):
            p = getattr(lstm, name + sfx).detach()[rows]
            if cols is not None:
                p = p[:, cols]
            setattr(lstm, name + sfx, nn.Parameter(p.clone()))
    lstm.hidden_size = H - len(drop_fwd)
    lstm.flatten_parameters()


def plan(model, ratio, prune_lstm=True):
    imp = group_importance(model)
    return {
        "conv": _lowest(imp["conv"], ratio),
        "fc1": _lowest(imp["fc1"], ratio),
        "lstm_fwd": _lowest(imp["lstm_fwd"], ratio) if prune_lstm else [],
        "lstm_rev": _lowest(imp["lstm_rev"], ratio) if prune_lstm else [],
    }


def apply_plan(model, drop):
    """Returns a physically smaller deep copy of `model`."""
    m = copy.deepcopy(model).cpu()
    conv, H, C = m.cnn[0], m.lstm.hidden_size, m.cnn[0].out_channels
    per_ch = (m.fc1.in_features - 2 * H) // C
    cols = list(drop["lstm_fwd"]) + [H + k for k in drop["lstm_rev"]]
    for c in drop["conv"]:
        cols.extend(range(2 * H + c * per_ch, 2 * H + (c + 1) * per_ch))

    tp.prune_conv_out_channels(conv, drop["conv"])
    tp.prune_linear_in_channels(m.fc1, sorted(cols))
    tp.prune_linear_out_channels(m.fc1, drop["fc1"])
    tp.prune_linear_in_channels(m.fc2, drop["fc1"])
    if drop["lstm_fwd"]:
        _prune_lstm_hidden(m.lstm, drop["lstm_fwd"], drop["lstm_rev"])
    return m.eval()


def prune_lean(model, ratio, prune_lstm=True):
    drop = plan(model, ratio, prune_lstm)
    return apply_plan(model, drop), drop


def selftest():
    """Removing a unit must equal zeroing everything that reads it."""
    import common as C
    torch.manual_seed(0)
    base = C.load_baseline()
    drop = plan(base, 0.5)
    pruned = apply_plan(base, drop)

    ref = copy.deepcopy(base)
    H, C_ = ref.lstm.hidden_size, ref.cnn[0].out_channels
    with torch.no_grad():
        for c in drop["conv"]:
            ref.fc1.weight[:, 2 * H + c * 64: 2 * H + (c + 1) * 64] = 0
        for j in drop["fc1"]:
            ref.fc2.weight[:, j] = 0
        for sfx, off, ks in (("", 0, drop["lstm_fwd"]), ("_reverse", H, drop["lstm_rev"])):
            for k in ks:
                getattr(ref.lstm, "weight_hh_l0" + sfx)[:, k] = 0  # nobody reads h_k
                ref.fc1.weight[:, off + k] = 0
    wave, mel, _ = C.get_tensors("val")
    wave, mel = wave[:8], mel[:8]
    with torch.no_grad():
        err = (ref(wave, mel) - pruned(wave, mel)).abs().max().item()
    print("arch", lean_arch(base), "->", lean_arch(pruned), "| max abs err", err)
    assert err < 1e-4, err
    print("prune selftest OK")


if __name__ == "__main__":
    selftest()
