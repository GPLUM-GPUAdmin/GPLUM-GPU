#!/bin/bash
#PBS -q regular-g
#PBS -l select=1
#PBS -l walltime=00:45:00
#PBS -W group_list=gw96
#PBS -j oe
#PBS -N split_ic
#
# Single-node job to create (merge) initial.dat and split it for DISTRIBUTED_IO.
# No GPU, MPI, or OpenMP is used (split_snapshot is an I/O-bound std::thread tool).
# See initial_and_restart.md and the opening comments in analysis/split_snapshot.cpp for background.

module purge
module load gcc

# ================= Configuration (edit only this block) =================
WORKDIR=/work/gw96/${USER}/ic          # Destination for initial.dat and split files (work area)
SNAP_GLOB="/work/gw96/${USER}/result/snap000000.dat800_r0*"
                                       # Merge source: ASCII snapshots from an existing run (all ranks)
CONFIGS="200:4 200:8 200:24"           # Target configurations (nodes:ppn)
SRC=${PBS_O_WORKDIR}/../analysis/split_snapshot.cpp   # Tool source path
# ============================================================

set -e
mkdir -p ${WORKDIR}
cd ${WORKDIR}

# --- Build the tool if needed (compute nodes also use Grace, so local compilation works) ---
if [ ! -x ./split_snapshot ] || [ ${SRC} -nt ./split_snapshot ]; then
    g++ -O2 -std=c++17 -pthread -o split_snapshot ${SRC}
    echo "compiled split_snapshot from ${SRC}"
fi

# --- STEP 1: Merge initial.dat (skip if it already exists) ---
# Drop the first line (FileHeader) of each rank file and concatenate particle rows without a header.
if [ ! -f initial.dat ]; then
    echo "merging: ${SNAP_GLOB}"
    for f in ${SNAP_GLOB}; do
        tail -n +2 "$f"
    done > initial.dat.tmp
    mv initial.dat.tmp initial.dat        # Rename only after completion (protect against interruption)
fi
ls -lh initial.dat

# --- STEP 2: Split for each configuration ---
for cfg in ${CONFIGS}; do
    nodes=${cfg%%:*}
    ppn=${cfg##*:}
    echo "=== splitting for ${nodes} nodes x ${ppn} procs/node ==="
    ./split_snapshot initial.dat --nodes ${nodes} --ppn ${ppn}
done

echo "done. base path for parameter.dat: ${WORKDIR}/initial.dat"
