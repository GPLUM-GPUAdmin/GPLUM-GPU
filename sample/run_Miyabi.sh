#!/bin/bash
#PBS -q regular-g
#PBS -l select=64:mpiprocs=18:ompthreads=4
#PBS -l walltime=00:15:00
# Replace YOUR_GROUP with your own project (group) name.
#PBS -W group_list=YOUR_GROUP
#PBS -j oe
#PBS -N 64_18procs

# Build gplum.out with the following settings in src/Makefile (then `make clean; make`):
#   CC = mpicxx -std=c++17,  use_OpenMP = yes,  use_MPI = yes,  use_gpu_cuda = yes
#   gpu_arch = 90 (GH200)
#   distributed_io = yes  (per-process files; recommended for large runs)

module purge
module load gcc cuda ompi

export OMP_NUM_THREADS=4
export OMP_STACKSIZE=512M
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export UCX_LOG_LEVEL=error
# Collision-record writer thread of rank 0: by default it inherits the master
# thread's core (the measured configuration).  Set 1 to bind it to the other
# cores of the rank instead (effect on the run time not yet established).
#export GPLUM_WRITER_BIND=1

export CUDA_MPS_PIPE_DIRECTORY=/tmp/${USER}_mps_${PBS_JOBID}
export CUDA_MPS_LOG_DIRECTORY=/tmp/${USER}_mps_log_${PBS_JOBID}

cd ${PBS_O_WORKDIR}

# === Derive and record the configuration (always matches the select directive; for later diagnosis) ===
PPN=$(sort ${PBS_NODEFILE} | uniq -c | awk 'NR==1{print $1}')
NNODES=$(sort -u ${PBS_NODEFILE} | wc -l)
echo "=== run config ==="
echo "nodes=${NNODES} ppn=${PPN} omp=${OMP_NUM_THREADS}"
if [ $(( PPN * OMP_NUM_THREADS )) -ne 72 ]; then
    echo "WARNING: ppn x omp = $(( PPN * OMP_NUM_THREADS )) != 72 (Grace cores/node)"
fi
echo "=== nodelist ==="
sort -u ${PBS_NODEFILE}
echo "=================="

# === Time budget ===
WT=$(qstat -f ${PBS_JOBID} 2>/dev/null | awk -F'= ' '/Resource_List.walltime/{print $2}')
if [ -n "${WT}" ]; then
    WT_SEC=$(echo ${WT} | awk -F: '{print $1*3600 + $2*60 + $3}')
else
    WT_SEC=900     # fallback: keep in sync with the walltime directive above
fi
CLEANUP_MARGIN=$(( 120 + NNODES / 2 ))        # 64 nodes -> 152 s, 1024 nodes -> 632 s
APP_TIMEOUT=$(( WT_SEC - CLEANUP_MARGIN ))
[ ${APP_TIMEOUT} -lt 60 ] && APP_TIMEOUT=60
STOP_TIMEOUT=$(( 60 + NNODES / 4 ))           # budget for one MPS stop pass
echo "walltime=${WT_SEC}s app_timeout=${APP_TIMEOUT}s cleanup_margin=${CLEANUP_MARGIN}s"

# === Generate scripts for remote execution ===
START_SCRIPT=${PBS_O_WORKDIR}/.mps_start_${PBS_JOBID}.sh
STOP_SCRIPT=${PBS_O_WORKDIR}/.mps_stop_${PBS_JOBID}.sh
WRAPPER=${PBS_O_WORKDIR}/.gplum_wrapper_${PBS_JOBID}.sh

cat > ${STOP_SCRIPT} << EOF
#!/bin/bash
export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY}
export CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY}
if [ -S \${CUDA_MPS_PIPE_DIRECTORY}/control ]; then
    timeout 10 bash -c 'echo quit | nvidia-cuda-mps-control' 2>/dev/null
fi
# NOTE: the kernel truncates process names to 15 characters ("nvidia-cuda-mps" for both the
# control daemon and the server), so match on the full command line (-f), not on the name (-x).
MPS_PAT='(^|/)nvidia-cuda-mps-(control|server)'
for i in 1 2 3 4 5; do
    pgrep -u ${USER} -f "\${MPS_PAT}" >/dev/null || break
    sleep 1
done
if pgrep -u ${USER} -f "\${MPS_PAT}" >/dev/null; then
    pkill -u ${USER} -f "\${MPS_PAT}" 2>/dev/null
    sleep 2
    pkill -9 -u ${USER} -f "\${MPS_PAT}" 2>/dev/null
    echo "MPS killed by signal on \$(hostname)"
fi
rm -rf \${CUDA_MPS_PIPE_DIRECTORY} \${CUDA_MPS_LOG_DIRECTORY}
# directories of earlier jobs: only those untouched for a day (another running job of this user keeps its own)
find /tmp -maxdepth 1 -user ${USER} -name "${USER}_mps_*" -mmin +1440 -exec rm -rf {} + 2>/dev/null
exit 0
EOF

# Start script: first remove any leftover MPS from an earlier job on this node, then start.
cat > ${START_SCRIPT} << EOF
#!/bin/bash
export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY}
export CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY}
if pgrep -u ${USER} -f '(^|/)nvidia-cuda-mps-' >/dev/null; then
    echo "leftover MPS found on \$(hostname), cleaning"
    ${STOP_SCRIPT}
fi
mkdir -p \${CUDA_MPS_PIPE_DIRECTORY} \${CUDA_MPS_LOG_DIRECTORY}
nvidia-cuda-mps-control -d
for i in \$(seq 20); do
    [ -S \${CUDA_MPS_PIPE_DIRECTORY}/control ] && exit 0
    sleep 0.5
done
echo "MPS failed on \$(hostname)" >&2
exit 1
EOF

cat > ${WRAPPER} << EOF
#!/bin/bash
export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY}
export CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY}
export OMP_NUM_THREADS=${OMP_NUM_THREADS}
export OMP_STACKSIZE=${OMP_STACKSIZE}
export OMP_PROC_BIND=${OMP_PROC_BIND}
export OMP_PLACES=${OMP_PLACES}
exec ${PBS_O_WORKDIR}/gplum.out "\$@"
EOF

chmod +x ${START_SCRIPT} ${STOP_SCRIPT} ${WRAPPER}

# === Inspect the generated script (for debugging) ===
echo "=== START_SCRIPT contents ==="
cat ${START_SCRIPT}
echo "=========================="

# === Clean up on exit, on SIGTERM from PBS, and on Ctrl-C/qdel ===
cleanup() {
    trap - EXIT TERM INT HUP
    echo "=== cleanup start $(date) ==="
    timeout -k 10 ${STOP_TIMEOUT} mpirun -npernode 1 ${STOP_SCRIPT}
    echo "--- second pass (pbsdsh) ---"
    n=0
    for h in $(sort -u ${PBS_NODEFILE}); do
        timeout 30 pbsdsh -h ${h} -- ${STOP_SCRIPT} &
        n=$(( n + 1 ))
        [ $(( n % 64 )) -eq 0 ] && wait
    done
    wait
    echo "=== cleanup done  $(date) ==="
    rm -f ${START_SCRIPT} ${STOP_SCRIPT} ${WRAPPER}
}
trap cleanup EXIT TERM INT HUP

# === Start the MPS daemon ===
timeout -k 10 ${STOP_TIMEOUT} mpirun -npernode 1 ${START_SCRIPT} || { echo "MPS startup failed"; exit 1; }
echo "MPS started (pipe: ${CUDA_MPS_PIPE_DIRECTORY})"

# === Run the application ===
timeout -k 60 ${APP_TIMEOUT} \
mpirun --map-by ppr:${PPN}:node:pe=${OMP_NUM_THREADS} \
       --bind-to core \
       --report-bindings \
       ${WRAPPER} -p parameter.dat
rc=$?
[ ${rc} -eq 124 ] && echo "application stopped by timeout (${APP_TIMEOUT}s) to leave time for MPS cleanup"
echo "application exit code: ${rc}"
