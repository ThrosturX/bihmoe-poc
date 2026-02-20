# runs/

This repository keeps *code + configs + docs* under git.
All training artifacts (checkpoints, logs, eval dumps) should go to a large-volume path, not $HOME.

Default suggestion:
  /store/speedy/dualbrain/out/bihmoe-poc/

The training script should accept:
  --out_dir /store/speedy/dualbrain/out/bihmoe-poc/<run_id>/

This directory is intentionally git-ignored.
