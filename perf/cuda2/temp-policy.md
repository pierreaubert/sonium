# Temporary directory policy

The user requested `$HOME/tmp` instead of `/tmp`. Source `perf/cuda2/env.sh`
before running any further benchmark, compiler, sanitizer or profiler commands.
The shared lock is now `$HOME/tmp/sonium-cuda2-gpu.lock`.

CUDA2-owned initial logs and build temporary directories were moved to
`$HOME/tmp/cuda2-optim/`; `temp-migration.json` records each move. Compatibility
symlinks preserve old recorded commands and the shared lock inode. Historical
logs/metadata retain their actual executed paths. No unrelated `/tmp` data was moved.
Build outputs remain in each worktree's ignored target directory; temporary data
belongs under `$HOME/tmp`. The report/evidence remains in `perf/cuda2/`.
