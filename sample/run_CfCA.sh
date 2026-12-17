#!/bin/bash -l
# =============================================================================
# Sample job script for the GPU cluster of CfCA, NAOJ (Slurm, NVIDIA A100).
# One node; several MPI processes share each GPU through CUDA MPS.
#
# Build (on the login node g00), with the following settings in src/Makefile:
#   CC = mpicxx -std=c++17,  use_OpenMP = yes,  use_MPI = yes,  use_gpu_cuda = yes
#   gpu_arch = 80 (A100)
#   $ module load nvhpc-hpcx/25.7
#   $ export OMPI_CXX=g++        # mpicxx calls nvc++ by default
#   $ make clean; make
#
# Run: put gplum.out, parameter.dat, INIT3000.dat and this script in one
# directory, then
#   $ sbatch run_CfCA.sh
# parameter.dat reads the initial condition from the single file INIT3000.dat,
# so leave distributed_io off in src/Makefile (the default).
#
# Resources: the ga nodes have 24-28 cores for 4 GPUs and are shared with other
# users, so use about 6 cores per GPU.  --ntasks is the number of MPI processes
# and --cpus-per-task the number of OpenMP threads of each process; the best
# combination depends on the problem.
#   Short test (up to 10 min): --partition=debug-1ga --time=00:10:00
#   2 GPUs                   : --partition=ga80-2gpu --gres=gpu:2 --ntasks=4
#   Full DGX A100 (8 GPUs)   : --partition=dgx-full --gres=gpu:8 --ntasks=16
#                              --cpus-per-task=8 --mem=0
# =============================================================================
#SBATCH --job-name=gplum
#SBATCH --partition=ga80-1gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=3
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:TERM@60
#SBATCH --output=gplum_%j.log

cd "${SLURM_SUBMIT_DIR}" || exit 1

module purge
module load nvhpc-hpcx/25.7
# Set the paths of Open MPI and UCX, which are needed to start the program with srun
source "$(ls -d "${NVHPC_ROOT}"/comm_libs/*/hpcx/latest | tail -n 1)/hpcx-init.sh"
hpcx_load

ulimit -s unlimited
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OMP_STACKSIZE=512M
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export UCX_LOG_LEVEL=error

echo "=== run config ==="
echo "node=$(hostname) ranks=${SLURM_NTASKS} omp=${OMP_NUM_THREADS}"
nvidia-smi -L
echo "=================="

### ---- MPS (directories are private to this job) ----------------------------
export CUDA_MPS_PIPE_DIRECTORY=/tmp/${USER}_mps_${SLURM_JOB_ID}
export CUDA_MPS_LOG_DIRECTORY=/tmp/${USER}_mps_log_${SLURM_JOB_ID}
mkdir -p "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"

### ---- Clean up on exit, scancel and walltime (TERM 60 s before the end) -----
APP_PID=
cleanup() {
    if [ -n "${APP_PID}" ]; then
        kill "${APP_PID}" 2>/dev/null
        wait "${APP_PID}" 2>/dev/null
    fi
    echo quit | nvidia-cuda-mps-control 2>/dev/null
    rm -rf "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"
    echo "MPS stopped"
}
trap cleanup EXIT
trap 'echo "TERM received (walltime or scancel)"; exit 143' TERM

### ---- Start the MPS daemon --------------------------------------------------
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

### ---- Run the application (in the background, so that TERM is handled) ------
# Use srun, not mpirun: on these shared nodes mpirun tries to bind to cores that
# are not allocated to this job, and with --bind-to none the threads of all
# processes are put on the same cores.
srun --mpi=pmix --ntasks="${SLURM_NTASKS}" \
     --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
     --cpu-bind=verbose,cores \
     ./gplum.out -p parameter.dat &
APP_PID=$!
wait "${APP_PID}"
rc=$?
APP_PID=
echo "application exit code: ${rc}"
exit ${rc}
