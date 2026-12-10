#!/bin/bash
#PBS -q regular-g
#PBS -l select=1
#PBS -l walltime=00:30:00
# Replace YOUR_GROUP with your own project (group) name.
#PBS -W group_list=YOUR_GROUP
#PBS -j oe
#PBS -N split_ic
#
# ============================================================================
# split_Miyabi.sh -- Generate split files for fixed initial conditions directly
#                    from snapshots (single-node, I/O-only job; no GPU or MPI)
# ============================================================================
#
# WHY FIXED INITIAL CONDITIONS ARE NEEDED
#   Internal generation with makeInit=1 uses srand48(seed + rank) (src/disk.h),
#   so changing the total rank count produces a different random realization
#   even with the same seed. Sharing a fixed particle set across configurations:
#     - keeps the physical system and workload identical across nodes x procs/node
#     - removes initial-condition differences from run-to-run variation
#       (also use short measurement runs for benchmarks)
#
# WHAT THIS JOB DOES
#   Passes an existing run's ASCII snapshots (one file per rank) directly to
#   split_snapshot in --snap-in mode. For each target configuration
#   (nodes x ppn = total rank count R), it generates:
#     initial.dat<R>_r0000 ... initial.dat<R>_r<R-1>
#   No intermediate merged initial.dat is created. split_snapshot skips the
#   first line (FileHeader) of each input and treats the particle rows as one
#   concatenated list. Each output automatically receives a GPLUM FileHeader
#   (time=0, n_body=that rank's particle count, id_next=max_id+2,
#   all 10 energy components=0). Names follow the FDPS rule "%s%.0d_r%04d".
#   See the opening comments in split_snapshot.cpp for options and performance.
#
# INPUT SNAPSHOTS
#   For a source run with P total ranks, one complete snapshot set consists of:
#     snap000000.dat<P>_r0000 ... snap000000.dat<P>_r<P-1>
#   SNAP_GLOB must match ALL P files.
#   - _r0* misses _r1000 and later when P>=1000. Use _r*.
#   - Missing files only reduce the particle count; they do not cause an error.
#     Always compare input snapshot files and N (particles) in the job log
#     against the expected values.
#   - %04d specifies a MINIMUM width, so P>=10000 (e.g. 1090 nodes x 24 = 26160
#     ranks) produces five-digit suffixes. This tool and FDPS handle them
#     consistently. However, passing tens of thousands of glob matches directly
#     as command arguments can exceed the kernel's ARG_MAX limit. This script
#     builds a file list using a shell-internal loop (not subject to that limit)
#     and passes it to split_snapshot via --list. Any glob expansion order
#     (lexicographic order) is physically equivalent because FDPS redistributes
#     particles at the first exchangeParticle call.
#
# USAGE
#   1. Edit the configuration block below.
#   2. Submit from this directory (where split_snapshot.cpp resides):
#        qsub split_Miyabi.sh
#      If submitting from elsewhere, set SRC to an absolute path.
#   3. Check the job log (split_ic.oXXXX):
#        - inputs = P file(s) (detect missing glob matches)
#        - N (particles) = the expected particle count
#        - files created = total rank count R (for each configuration)
#        - timing [s] (scan/boundaries/copy) is within a few minutes
#   4. Set the following in parameter.dat and submit production/benchmark jobs:
#        init_file = <WORKDIR>/initial.dat   (base path; do not append _rXXXX)
#        header    = 1
#        Restart   = 0                       (remove the makeInit line)
#      The job's total rank count must match nodes x ppn used for splitting.
#      A mismatch causes an immediate file-open error, not silent corruption.
#
# PRESERVING SNAPSHOT TIME (CONTINUING A RUN INSTEAD OF RESETTING TO t=0)
#   Add --header-in to split_snapshot to propagate time / id_next / energies
#   from the first input header to the output headers. This allows a restart
#   with a different rank count. The default is time=0 for benchmarking.
#
# RERUNNING
#   - To add configurations, edit CONFIGS and resubmit (a few minutes per
#     configuration). Existing split files with the same names are overwritten.
#   - Input snapshots are read-only and are never modified.
#
# PERFORMANCE NOTES
#   - split_snapshot is a parallel I/O tool: --threads controls both pass 1
#     (scan) and pass 2 (copy). It uses std::thread, so OMP_NUM_THREADS has no effect.
#   - Parallel read bandwidth depends on the input snapshots' Lustre striping.
#     Snapshots already use separate files per rank (spread across OSTs), so
#     parallel reads usually help without additional settings. When creating
#     WORKDIR, set lfs setstripe -c 4 (a modest count for relatively small files).
#   - On compute nodes, THREADS values up to about 32 are useful. Limit manual
#     runs on login nodes to --threads 4.
#   - Estimate: a few minutes per configuration for N=10^9 (~200 GB ASCII).
#
# CAPACITY AND PRESERVATION
#   - Required space is approximately input size x configuration count
#     (no intermediate file). Check lfs quota -g YOUR_GROUP /work beforehand.
#   - The original complete snapshot set is essential for reproducibility.
#     Keep a compressed tar archive in home or similar storage to protect it
#     from the work area's purge policy. Split files need not be archived,
#     since they can be regenerated in a few minutes.
#
# ============================================================================

module purge
module load gcc

# ================= Configuration (edit only this block) =================
WORKDIR=/work/YOUR_GROUP/${USER}/ic    # Split-file destination (work area)
SNAP_GLOB="/work/YOUR_GROUP/${USER}/result/snap000000.dat800_r*"
                                       # Input: ASCII snapshots from an existing run (match all P
                                       # files; _r0* does not work for 1000 or more ranks)
OUT_BASE=initial.dat                   # Output base name (init_file in parameter.dat)
CONFIGS="200:8 1090:8 1090:24"         # Target configurations (space-separated nodes:ppn pairs)
THREADS=32                             # split_snapshot thread count (32 recommended on compute nodes)
SRC=${PBS_O_WORKDIR}/split_snapshot.cpp   # Tool source path (relative to the submission directory)
# ============================================================

set -e

# --- Prepare the output directory (set striping when newly created) ---
if [ ! -d ${WORKDIR} ]; then
    mkdir -p ${WORKDIR}
    lfs setstripe -c 4 ${WORKDIR} 2>/dev/null || echo "note: lfs setstripe skipped"
fi
cd ${WORKDIR}

# --- Build the tool only if the binary is missing or the source is newer ---
# Compute and login nodes both use Grace (ARM), so compilation can run here.
if [ ! -x ./split_snapshot ] || [ ${SRC} -nt ./split_snapshot ]; then
    g++ -O2 -std=c++17 -pthread -o split_snapshot ${SRC}
    echo "compiled split_snapshot from ${SRC}"
fi

# --- Generate the input file list ---
# Shell-internal glob expansion and loops are not subject to ARG_MAX,
# so even tens of thousands of files can be listed safely (passed via --list).
SNAP_LIST=${WORKDIR}/.snap_list_$$
: > ${SNAP_LIST}
n_in=0
for f in ${SNAP_GLOB}; do
    [ -f "$f" ] || continue
    echo "$f" >> ${SNAP_LIST}
    n_in=$((n_in + 1))
done
if [ ${n_in} -eq 0 ]; then
    echo "ERROR: SNAP_GLOB matches no file: ${SNAP_GLOB}"
    rm -f ${SNAP_LIST}
    exit 1
fi
echo "input snapshot files: ${n_in}   (expected: the writing run's rank count)"

# --- Split directly from snapshots for each configuration ---
for cfg in ${CONFIGS}; do
    nodes=${cfg%%:*}
    ppn=${cfg##*:}
    echo "=== splitting for ${nodes} nodes x ${ppn} procs/node ==="
    ./split_snapshot --list ${SNAP_LIST} --snap-in \
        --nodes ${nodes} --ppn ${ppn} \
        --out-base ${OUT_BASE} -o ${WORKDIR} \
        --threads ${THREADS}
done
rm -f ${SNAP_LIST}

echo "done. base path for parameter.dat: ${WORKDIR}/${OUT_BASE}"
