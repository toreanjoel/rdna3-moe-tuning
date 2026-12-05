# Launcher and overlay tools

`strata-rdna3.sh` is a copy of `~/work/rdna3/strata-rdna3.sh`, the launcher that runs (it sits one level above this
repository, next to `data/` and `logs/`). `tools/` and `patches/` are copies of the folders beside it: the MTP training
pipeline (`mtp_pipeline.sh`, `mtp_train.py`, ...), the sweeps and A/B scripts of the Flash-Next tuning, and
`draft_vocab_plus.bin` (the launcher's extended draft vocabulary). The patches are already committed in this repository's
history (commit 6cbc289f); they are kept for reference and the launcher skips them on a checkout that has them.

To run from a fresh clone: put this repository at `~/work/rdna3/engine` and copy this folder's contents to `~/work/rdna3/`
(`cp -r rdna3/launcher/* ..`), then `./strata-rdna3.sh install` (Flash-Next) or `./strata-rdna3.sh qwen4 setup` (Qwen4).
After editing the live launcher or tools, refresh the copies here: `cp ../strata-rdna3.sh rdna3/launcher/ &&
rsync -a --exclude __pycache__ --exclude mallbench ../tools/ rdna3/launcher/tools/`.

This repository was the overlay project `toreanjoel/rdna3-moe-tuning` until 2026-12-05; that version is the tag
`overlay-2026-11-23` (commit 055f052).
