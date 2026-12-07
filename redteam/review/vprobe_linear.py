#!/usr/bin/env python3
"""Review probe: the USAM heads without hidden layers.

Runs the hardening variant trainer (redteam/hardening/variants.py) unchanged, except that every
head it trains is MLP(num_layers=1): one linear layer and the sigmoid, on the same features,
targets and recipes. Usage: python redteam/review/vprobe_linear.py --root <dir> --only <names>
"""
import sys

sys.path.insert(0, "/home/user/redteam/hardening")
import variants as V  # noqa: E402

_MLP = V.MLP


def linear_head(*a, **k):
    if "input_dim" in k:  # heads trained by variants.train(); the released heads keep their shape
        k["num_layers"] = 1
    return _MLP(*a, **k)


V.MLP = linear_head
V.VARIANTS = {
    "vprobe_linear_sgd": ("official", "train", {}, [0]),
    "vprobe_linear_adamw": ("official", "train", {"opt": "adamw"}, [0]),
    "vprobe_linear_rich_adamw": ("rich", "train", {"opt": "adamw"}, [0]),
}

if __name__ == "__main__":
    V.main()
