#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="ke"
JOBS="$(nproc)"
MODE="required" # required | all

usage() {
  cat <<'EOF'
Usage:
  build_all_native.sh [--env ENV] [--jobs N] [--all]

Options:
  --env ENV   Conda env name (default: ke)
  --jobs N    Parallel build jobs (default: nproc)
  --all       Build all native modules under improved_rrt_robot + xarm6_nmpc_rl
  -h, --help  Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env)
      ENV_NAME="${2:?missing env name}"
      shift 2
      ;;
    --jobs)
      JOBS="${2:?missing jobs count}"
      shift 2
      ;;
    --all)
      MODE="all"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown arg: $1" >&2
      usage
      exit 2
      ;;
  esac
done

ROOT_DIR="/home/kesl/ke"
RRT_NATIVE_ROOT="${ROOT_DIR}/improved_rrt_robot/src/motion_planning/trajectory_planning/path_planning"
GJK_NATIVE_DIR="${ROOT_DIR}/improved_rrt_robot/src/geometry/collision/gjk_cpp/native"
NMPC_NATIVE_DIR="${ROOT_DIR}/xarm6_nmpc_rl/src/xarm6_nmpc_rl/native"

required_dirs=(
  "${NMPC_NATIVE_DIR}"
  "${GJK_NATIVE_DIR}"
  "${RRT_NATIVE_ROOT}/nn_cpp/native"
  "${RRT_NATIVE_ROOT}/robot_collision_cpp/native"
  "${RRT_NATIVE_ROOT}/rrt_cpp/native"
  "${RRT_NATIVE_ROOT}/rrt_star_cpp/native"
  "${RRT_NATIVE_ROOT}/informed_rrt_star_cpp/native"
  "${RRT_NATIVE_ROOT}/rrt_star_fn_cpp/native"
  "${RRT_NATIVE_ROOT}/dual_seq_seg5_gmm_cpp/native"
)

declare -a native_dirs
if [[ "${MODE}" == "all" ]]; then
  mapfile -t native_dirs < <(
    find "${ROOT_DIR}/improved_rrt_robot" "${ROOT_DIR}/xarm6_nmpc_rl" \
      -type f -path '*/native/CMakeLists.txt' -printf '%h\n' | sort -u
  )
else
  native_dirs=("${required_dirs[@]}")
fi

if [[ ${#native_dirs[@]} -eq 0 ]]; then
  echo "[error] no native dirs found" >&2
  exit 1
fi

echo "[build] mode=${MODE}, env=${ENV_NAME}, jobs=${JOBS}"
echo "[build] total modules: ${#native_dirs[@]}"

for dir in "${native_dirs[@]}"; do
  if [[ ! -f "${dir}/CMakeLists.txt" ]]; then
    echo "[skip] no CMakeLists.txt: ${dir}"
    continue
  fi
  build_dir="${dir}/build"
  echo ""
  echo "[cmake] ${dir}"
  conda run -n "${ENV_NAME}" cmake -S "${dir}" -B "${build_dir}"
  echo "[make ] ${dir}"
  conda run -n "${ENV_NAME}" cmake --build "${build_dir}" -j "${JOBS}"
done

echo ""
echo "[done] all selected native modules built successfully."

