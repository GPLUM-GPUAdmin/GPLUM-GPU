#!/bin/bash
#PBS -q regular-g
#PBS -l select=1
#PBS -l walltime=00:45:00
# Replace YOUR_GROUP with your own project (group) name.
#PBS -W group_list=YOUR_GROUP
#PBS -j oe
#PBS -N split_ic
#

module purge
module load gcc

# ================= Configuration (edit only this block) =================
NODES=256                                              # Node count shared by all configurations
BASEDIR=/work/YOUR_GROUP/${USER}/weak/${NODES}nodes     # Parent of the per-ppn work directories
PPNS="4 8 12 18"                                       # Procs/node; output goes to ${BASEDIR}/${ppn}procs
SNAP_GLOB="${BASEDIR}/4procs/4_1/Results/snap000000.dat*"
                                                       # Source: ASCII snapshot set of an existing run (ALL ranks)
OUT_BASE=initial.dat                                   # Base name of the split files
SRC=${PBS_O_WORKDIR}/../analysis/split_snapshot.cpp    # Tool source path
# ============================================================

set -e
mkdir -p ${BASEDIR}
cd ${BASEDIR}

# --- Build the tool if needed (compute nodes also use Grace, so local compilation works) ---
if [ ! -x ./split_snapshot ] || [ ${SRC} -nt ./split_snapshot ]; then
    g++ -O2 -std=c++17 -pthread -o split_snapshot ${SRC}
    echo "compiled split_snapshot from ${SRC}"
fi

# --- Input list (a file list avoids the ARG_MAX limit for large rank counts) ---
LIST=${BASEDIR}/snap_list.txt
ls -1 ${SNAP_GLOB} | sort > ${LIST}
nfile=$(wc -l < ${LIST})
echo "source files: ${nfile}  (${SNAP_GLOB})"
if [ ${nfile} -eq 0 ]; then
    echo "ERROR: no source snapshot files found"; exit 1
fi

# --- Split for each ppn (skip a configuration whose output already exists) ---
for ppn in ${PPNS}; do
    outdir=${BASEDIR}/${ppn}procs
    nproc=$(( NODES * ppn ))
    last=$(printf "%s%d_r%04d" ${OUT_BASE} ${nproc} $(( nproc - 1 )))
    if [ -f ${outdir}/${last} ]; then
        echo "=== ${NODES} nodes x ${ppn} procs/node: ${outdir}/${last} exists, skipping ==="
        continue
    fi
    mkdir -p ${outdir}
    echo "=== splitting for ${NODES} nodes x ${ppn} procs/node -> ${outdir} (nproc=${nproc}) ==="
    ./split_snapshot --list ${LIST} --snap-in \
                     --nodes ${NODES} --ppn ${ppn} \
                     --out-base ${OUT_BASE} -o ${outdir}
    echo "parameter.dat init_file for this configuration: ${outdir}/${OUT_BASE}"
done

echo "done. check that the summary line 'N (particles)' is identical for every configuration."
