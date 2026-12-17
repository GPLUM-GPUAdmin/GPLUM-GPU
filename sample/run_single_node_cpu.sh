#!/bin/bash
# =============================================================================
# Launch the CPU version of gplum.out on a single node.
# Run from a directory containing gplum.out and parameter.dat with
# `bash run_single_node_cpu.sh`; no batch system (qsub/PBS) is needed.
# Build gplum.out with the following settings in src/Makefile (then `make clean; make`):
#   CC = mpicxx -std=c++17,  use_OpenMP = yes,  use_MPI = yes
#   (use_gpu_cuda stays commented out)
#
# Settings (override through environment variables):
#   NRANKS          : Number of MPI ranks (default: 10)
#   CORES_PER_NODE  : Number of CPU cores available to this job (default: 40)
#   CPU_MODULES     : Optional space-separated module names (default: no loading)
# OpenMP threads per rank are calculated as CORES_PER_NODE / NRANKS.
# Use the Open MPI environment matching the one used to build gplum.out.
# Existing modules are preserved; use `module avail` to find site module names.
#
# Example:
#   NRANKS=10 CORES_PER_NODE=40 bash run_single_node_cpu.sh
# =============================================================================
set -eu

### ---- Required settings ---------------------------------------------------
NRANKS=${NRANKS:-10}
CORES_PER_NODE=${CORES_PER_NODE:-40}

WORKDIR="$(pwd)"

for value in "${NRANKS}" "${CORES_PER_NODE}"; do
    if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: NRANKS and CORES_PER_NODE must be positive integers." >&2
        exit 1
    fi
done
if (( NRANKS > CORES_PER_NODE )); then
    echo "ERROR: NRANKS must not exceed CORES_PER_NODE." >&2
    exit 1
fi

if [[ -n "${CPU_MODULES:-}" ]]; then
    if ! type module >/dev/null 2>&1; then
        echo "ERROR: CPU_MODULES is set, but the module command is unavailable." >&2
        exit 1
    fi
    read -r -a cpu_modules <<< "${CPU_MODULES}"
    module load "${cpu_modules[@]}"
fi

if ! command -v mpirun >/dev/null 2>&1; then
    echo "ERROR: mpirun was not found in PATH. Activate the Open MPI environment used to build gplum.out." >&2
    echo "Use 'module avail' to find module names, then load them or set CPU_MODULES." >&2
    exit 1
fi

export OMP_STACKSIZE=512M
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export UCX_LOG_LEVEL=error

OMP_NUM_THREADS=$(( CORES_PER_NODE / NRANKS ))
export OMP_NUM_THREADS

echo "=== run config ==="
echo "cpu ranks=${NRANKS} omp=${OMP_NUM_THREADS} cores=${CORES_PER_NODE}"
if (( NRANKS * OMP_NUM_THREADS != CORES_PER_NODE )); then
    echo "WARNING: ranks x omp = $(( NRANKS * OMP_NUM_THREADS )) != ${CORES_PER_NODE} (does not match the number of cores)"
fi
echo "=================="

### ---- Run the application -------------------------------------------------
# Assign OMP_NUM_THREADS cores to each MPI rank on this node and bind to cores.
mpirun -np "${NRANKS}" \
       --map-by "ppr:${NRANKS}:node:pe=${OMP_NUM_THREADS}" \
       --bind-to core \
       --report-bindings \
       "${WORKDIR}/gplum.out" -p parameter.dat
