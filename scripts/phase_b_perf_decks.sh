#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
cd "${repo_root}"

if [[ -n "$(git status --porcelain)" ]]; then
    echo "Phase B performance decks require a clean worktree" >&2
    exit 1
fi

commit="$(git rev-parse HEAD)"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
run_dir="target/phase-b-perf-decks/${commit:0:12}-${stamp}-$(hostname -s)"
mkdir -p "${run_dir}"
direct_output="${run_dir}/PERF.md"
iterative_output="${run_dir}/ITERATIVE_PERF.json"
{
    printf 'commit=%s\n' "${commit}"
    printf 'host=%s\n' "$(hostname)"
    printf 'architecture=%s\n' "$(uname -m)"
    printf 'utc_start=%s\n' "${stamp}"
    rustc --version
} > "${run_dir}/provenance.txt"

echo "Direct deck: ${run_dir}/direct.log"
DIRECT_PERF_DENSE_SIZES=128,256,512,1024,2048 \
DIRECT_PERF_SPARSE_GRIDS=16,24,32,40,64 \
DIRECT_PERF_REPEATS=7 \
    bash scripts/direct_solver_perf.sh "${direct_output}" 2>&1 | tee "${run_dir}/direct.log"

echo "Iterative deck: ${run_dir}/iterative.log"
ITERATIVE_PERF_SIZES=1000,10000,100000 \
ITERATIVE_PERF_QUICK=0 \
ITERATIVE_PERF_REPEATS=7 \
    bash scripts/iterative_solver_perf.sh "${iterative_output}" 2>&1 \
    | tee "${run_dir}/iterative.log"

# Keep both decks on the clean source revision during measurement; publish
# tracked reports only after both have completed successfully.
cp "${direct_output}" perf/PERF.md
cp "${iterative_output}" perf/ITERATIVE_PERF.json
printf 'utc_finish=%s\nstatus=complete\n' "$(date -u +%Y%m%dT%H%M%SZ)" >> "${run_dir}/provenance.txt"
echo "Phase B decks complete: ${run_dir}"
