#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "usage: $0 MODEL.json OUTPUT_DIR [--plan-only|--resume]" >&2
    exit 2
fi

caller_dir="${PWD}"
case "$1" in
    /*) model_json="$1" ;;
    *) model_json="${caller_dir}/$1" ;;
esac
case "$2" in
    /*) output_dir="$2" ;;
    *) output_dir="${caller_dir}/$2" ;;
esac
mode="${3:-}"
if [[ ! -f "${model_json}" ]]; then
    echo "model not found: ${model_json}" >&2
    exit 2
fi
if [[ "${mode}" != "" && "${mode}" != "--plan-only" && "${mode}" != "--resume" ]]; then
    echo "third argument must be --plan-only or --resume" >&2
    exit 2
fi
if [[ "${mode}" == "--resume" ]]; then
    if [[ ! -f "${output_dir}/optimization_checkpoint.json" ]]; then
        echo "resume requires an existing optimization checkpoint" >&2
        exit 2
    fi
elif [[ -e "${output_dir}" ]]; then
    echo "output directory already exists: ${output_dir}" >&2
    exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
cd "${repo_root}"
if [[ -n "$(git status --porcelain)" ]]; then
    echo "Phase B product acceptance requires a clean worktree" >&2
    exit 1
fi

mkdir -p "${output_dir}"
plan_file="${output_dir}/phase_b_validated_plan.json"
cat > "${plan_file}" <<'JSON'
{
  "version": 1,
  "design_space": "product",
  "derivative_policy": "ProductBoundedDerivativeFree",
  "coarse": {
    "resolution": {"frequency_start_hz": 500.0, "frequency_end_hz": 1000.0, "frequency_points": 2, "elements_per_wavelength": 16},
    "max_iterations": 20,
    "shortlist_size": 4,
    "distinct_distance": 0.1,
    "adjoint_max_dofs": 5000
  },
  "refinement": {
    "resolution": {"frequency_start_hz": 500.0, "frequency_end_hz": 2000.0, "frequency_points": 4, "elements_per_wavelength": 16},
    "max_evaluations": 24,
    "fgmres_tolerance": 1e-5,
    "aca_tolerance": 1e-6
  },
  "validation": {
    "frequency_start_hz": 200.0,
    "frequency_end_hz": 16000.0,
    "frequency_points": 7,
    "production_elements_per_wavelength": 8,
    "convergence_elements_per_wavelength": 10,
    "broadband_product_mesh_levels": [
      {"label": "coarse", "mesh_config": {"max_element_size_m": 0.018, "min_cells_per_axis": 2, "max_cells_per_axis": 256, "volume_target_edge_m": 0.08}, "volume_refinement_passes": 0},
      {"label": "medium", "mesh_config": {"max_element_size_m": 0.0179, "min_cells_per_axis": 2, "max_cells_per_axis": 256, "volume_target_edge_m": 0.06}, "volume_refinement_passes": 0},
      {"label": "fine", "mesh_config": {"max_element_size_m": 0.0178, "min_cells_per_axis": 2, "max_cells_per_axis": 256, "volume_target_edge_m": 0.04}, "volume_refinement_passes": 0}
    ]
  },
  "acceptance": {
    "minimum_preference_score_improvement": 0.05,
    "minimum_on_axis_rms_improvement_db": 0.05,
    "minimum_pir_rms_improvement_db": 0.05,
    "maximum_mesh_curve_rms_difference_db": 0.25,
    "maximum_mesh_score_difference": 0.1
  }
}
JSON

if [[ "${mode}" == "--resume" ]]; then
    printf 'utc_resume=%s\n' "$(date -u +%Y%m%dT%H%M%SZ)" \
        >> "${output_dir}/phase_b_provenance.txt"
else
    {
        printf 'commit=%s\n' "$(git rev-parse HEAD)"
        printf 'model=%s\n' "${model_json}"
        printf 'model_sha256=%s\n' "$(sha256sum "${model_json}" | cut -d ' ' -f 1)"
        printf 'host=%s\n' "$(hostname)"
        printf 'utc_start=%s\n' "$(date -u +%Y%m%dT%H%M%SZ)"
        rustc --version
    } > "${output_dir}/phase_b_provenance.txt"
fi

if [[ "${mode}" == "--plan-only" ]]; then
    echo "Phase B product validation plan: ${plan_file}"
    exit 0
fi

resume_args=()
if [[ "${mode}" == "--resume" ]]; then
    resume_args+=(--resume)
fi
RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-16}" \
    cargo run --release --locked -p sonium-sim-speaker --bin speaker-sim -- \
    --model "${model_json}" --opt-config "${plan_file}" \
    --output "${output_dir}" "${resume_args[@]}" \
    2>&1 | tee -a "${output_dir}/phase_b_run.log"
printf 'utc_finish=%s\n' "$(date -u +%Y%m%dT%H%M%SZ)" >> "${output_dir}/phase_b_provenance.txt"
