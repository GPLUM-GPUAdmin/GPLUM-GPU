#!/bin/bash
# =============================================================================
# Launch the GPU version of gplum.out on a single node with one GPU.
# Run from a directory containing gplum.out and parameter.dat with
# `bash run_single_node_gpu.sh`; no batch system (qsub/PBS) is needed.
#
# Several MPI ranks share one GPU through CUDA MPS, as in run_Miyabi.sh.
# With only one node, multi-node management such as PBS_NODEFILE is unnecessary.
#
# Build gplum.out with the following settings in src/Makefile (then `make clean; make`):
#   CC = mpicxx -std=c++17,  use_OpenMP = yes,  use_MPI = yes,  use_gpu_cuda = yes
#   gpu_arch = <value for your GPU: 90 for H100/GH200, 80 for A100, 70 for V100>
#   CUDA_HOME = <your CUDA installation>
#
# Settings (override through environment variables):
#   NRANKS          : Number of MPI ranks sharing this GPU (default: 10)
#   CORES_PER_NODE  : Number of CPU cores available to this job (default: 40)
#                     (If only part of the node is allocated to you, use that count.)
#   GPU_ID          : Index of the GPU to use on a node with several GPUs
#                     (default: empty = no override)
# OpenMP threads per rank are calculated as CORES_PER_NODE / NRANKS.
#
# Example:
#   NRANKS=10 CORES_PER_NODE=40 bash run_single_node_gpu.sh
# =============================================================================
set -u

### ---- Required settings ---------------------------------------------------
NRANKS=${NRANKS:-10}                  # Set to the number of MPI ranks sharing the GPU
CORES_PER_NODE=${CORES_PER_NODE:-40}  # Set to the number of available CPU cores
GPU_ID=${GPU_ID:-}                    # To use one GPU on a node with multiple visible GPUs,
                                       # specify its index (e.g. GPU_ID=0). Leave empty for no override.

WORKDIR="$(pwd)"

module purge
module load gcc cuda ompi   # Adjust module names to match your site.

export OMP_STACKSIZE=512M
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export UCX_LOG_LEVEL=error

OMP_NUM_THREADS=$(( CORES_PER_NODE / NRANKS ))
export OMP_NUM_THREADS

if [ -n "${GPU_ID}" ]; then
    export CUDA_VISIBLE_DEVICES=${GPU_ID}
fi

echo "=== run config ==="
echo "gpus=1 ranks=${NRANKS} omp=${OMP_NUM_THREADS} gpu_id=${GPU_ID:-<default>}"
if [ $(( NRANKS * OMP_NUM_THREADS )) -ne ${CORES_PER_NODE} ]; then
    echo "WARNING: ranks x omp = $(( NRANKS * OMP_NUM_THREADS )) != ${CORES_PER_NODE} (does not match the number of cores)"
fi
echo "=================="

### ---- MPS directories -----------------------------------------------------
JOBTAG="$(date +%Y%m%d%H%M%S)_$$"
RUN_USER="${USER:-$(id -un)}"
export CUDA_MPS_PIPE_DIRECTORY="/tmp/${RUN_USER}_mps_${JOBTAG}"
export CUDA_MPS_LOG_DIRECTORY="/tmp/${RUN_USER}_mps_log_${JOBTAG}"
mkdir -p "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"

### ---- Clean up on exit ----------------------------------------------------
cleanup() {
    echo quit | nvidia-cuda-mps-control 2>/dev/null
    rm -rf "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"
}
trap cleanup EXIT

### ---- Start the MPS daemon ------------------------------------------------
nvidia-cuda-mps-control -d
for i in $(seq 20); do
    [ -S "${CUDA_MPS_PIPE_DIRECTORY}/control" ] && break
    sleep 0.5
done
if [ ! -S "${CUDA_MPS_PIPE_DIRECTORY}/control" ]; then
    echo "MPS failed to start" >&2
    exit 1
fi
echo "MPS started (pipe: ${CUDA_MPS_PIPE_DIRECTORY})"

### ---- Run the application -------------------------------------------------
# On a single node, --map-by ppr:NRANKS:node:pe=OMP_NUM_THREADS assigns
# OMP_NUM_THREADS consecutive cores to each of NRANKS ranks and binds them.
mpirun -np ${NRANKS} \
       --map-by ppr:${NRANKS}:node:pe=${OMP_NUM_THREADS} \
       --bind-to core \
       --report-bindings \
       ${WORKDIR}/gplum.out -p parameter.dat
