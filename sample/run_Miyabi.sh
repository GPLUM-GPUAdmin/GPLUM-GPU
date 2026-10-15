#!/bin/bash
#PBS -q regular-g
#PBS -l select=64:mpiprocs=18:ompthreads=4
#PBS -l walltime=00:15:00
#PBS -W group_list=gw96
#PBS -j oe
#PBS -N 64_18procs

module purge
module load gcc cuda ompi

export OMP_NUM_THREADS=4
export OMP_STACKSIZE=512M
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export UCX_LOG_LEVEL=error

export CUDA_MPS_PIPE_DIRECTORY=/tmp/${USER}_mps_${PBS_JOBID}
export CUDA_MPS_LOG_DIRECTORY=/tmp/${USER}_mps_log_${PBS_JOBID}

cd ${PBS_O_WORKDIR}

# === Derive and record the configuration (always matches the select directive; for later diagnosis) ===
# Derive PPN from repeated node entries in PBS_NODEFILE so it follows changes to the select directive.
PPN=$(sort ${PBS_NODEFILE} | uniq -c | awk 'NR==1{print $1}')
echo "=== run config ==="
echo "nodes=$(sort -u ${PBS_NODEFILE} | wc -l) ppn=${PPN} omp=${OMP_NUM_THREADS}"
if [ $(( PPN * OMP_NUM_THREADS )) -ne 72 ]; then
    echo "WARNING: ppn x omp = $(( PPN * OMP_NUM_THREADS )) != 72 (Grace cores/node)"
fi
echo "=== nodelist ==="
sort -u ${PBS_NODEFILE}
echo "=================="

# === Generate scripts for remote execution ===
START_SCRIPT=${PBS_O_WORKDIR}/.mps_start_${PBS_JOBID}.sh
STOP_SCRIPT=${PBS_O_WORKDIR}/.mps_stop_${PBS_JOBID}.sh
WRAPPER=${PBS_O_WORKDIR}/.gplum_wrapper_${PBS_JOBID}.sh

# In the here-document, ${VAR} is expanded immediately.
# \${VAR} is expanded during remote execution.
cat > ${START_SCRIPT} << EOF
#!/bin/bash
export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY}
export CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY}
mkdir -p \${CUDA_MPS_PIPE_DIRECTORY} \${CUDA_MPS_LOG_DIRECTORY}
nvidia-cuda-mps-control -d
for i in \$(seq 20); do
    [ -S \${CUDA_MPS_PIPE_DIRECTORY}/control ] && exit 0
    sleep 0.5
done
echo "MPS failed on \$(hostname)" >&2
exit 1
EOF

cat > ${STOP_SCRIPT} << EOF
#!/bin/bash
export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY}
export CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY}
echo quit | nvidia-cuda-mps-control 2>/dev/null
rm -rf \${CUDA_MPS_PIPE_DIRECTORY} \${CUDA_MPS_LOG_DIRECTORY}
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
echo "=== START_SCRIPT 内容 ==="
cat ${START_SCRIPT}
echo "=========================="

# === Clean up on exit ===
cleanup() {
    mpirun -npernode 1 ${STOP_SCRIPT}
    rm -f ${START_SCRIPT} ${STOP_SCRIPT} ${WRAPPER}
}
trap cleanup EXIT

# === Start the MPS daemon ===
mpirun -npernode 1 ${START_SCRIPT} || { echo "MPS startup failed"; exit 1; }
echo "MPS started (pipe: ${CUDA_MPS_PIPE_DIRECTORY})"

# === Run the application ===
# Explicit binding: place PPN ranks on each node and assign each rank
# OMP_NUM_THREADS consecutive cores (independent of OpenMPI version defaults).
# --report-bindings prints each rank's actual core mask to stderr to help diagnose stragglers.
mpirun --map-by ppr:${PPN}:node:pe=${OMP_NUM_THREADS} \
       --bind-to core \
       --report-bindings \
       ${WRAPPER} -p parameter.dat
