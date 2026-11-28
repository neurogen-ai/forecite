"""Sweep-spec: per experiment, either a dict of lists (one cartesian grid) or
a list of dicts of lists (each dict's cartesian product, concatenated in
list order; stages never cross-multiply)."""

SWEEPS: dict[str, dict[str, list[object]] | list[dict[str, list[object]]]] = {
    "rhlm_class": [{"LR": [1e-4], "N_FINAL_STATES": [1]}],
    "transformer_class": [
        {"LR": [1e-3, 1e-4], "WEIGHT_DECAY": [1e-3]},
        {"LR": [1e-2, 5e-3], "WEIGHT_DECAY": [1e-2, 1e-3]},
    ],
}
