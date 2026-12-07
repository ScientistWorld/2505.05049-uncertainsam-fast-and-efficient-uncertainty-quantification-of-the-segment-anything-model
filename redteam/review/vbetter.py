#!/usr/bin/env python3
"""Review rerun of HARDENING.md's best variant (rich features, AdamW one-cycle, 3-seed ensemble),
at its stored seeds 0-2 and at new seeds 3-5, with the unchanged hardening variant trainer."""
import sys

sys.path.insert(0, "/home/user/redteam/hardening")
import variants as V  # noqa: E402

V.VARIANTS = {
    "better_rich_adamw_ens3": ("rich", "train", {"opt": "adamw"}, [0, 1, 2]),
    "vbetter_ens3_s345": ("rich", "train", {"opt": "adamw"}, [3, 4, 5]),
}

if __name__ == "__main__":
    V.main()
