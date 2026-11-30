# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "l40sx1"
# timeout = "2h"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Gestation (SPEC §3.5, §4 M2) on HF Jobs: one seed, checkpoint every 400 steps to the bucket,
resume from the latest checkpoint when relaunched (a preempted or timed-out job loses at most
400 steps). Keeps the checkpoints at 25/50/75/100% of the steps for gate G0.

    uv run scripts/launch.py jobs/gestate.py --ref <commit> -- --run g0 --seed 0 --gates-sha256 <sha256 of prereg/gates.yaml>
    # fixture dry run (seconds):
    uv run python jobs/gestate.py --data runs/j0/data --tokenizer-name tokenizer-fixture --out-root runs/j0/out --gates-sha256 unregistered \\
        --run gest --size fixture --steps 8 --ckpt-every 4 --n-human 4 --n-episode 4 --seq-len 64 --store-start 16 --store-end 32 --warmup 2
"""

from neoteny.gestation import cli_main

if __name__ == "__main__":
    cli_main()
