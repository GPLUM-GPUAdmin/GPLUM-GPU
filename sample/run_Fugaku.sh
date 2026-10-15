#!/bin/sh
#PJM -N node128_4
#PJM -L "node=128"
#PJM -L "rscgrp=small"
#PJM -L "elapse=00:05:00"
#PJM -o out.log
#PJM -e err.log
#PJM -g hp??????
#PJM --llio localtmp-size=10Gi
#PJM --llio async-close=on
#PJM -S
#PJM -x PJM_LLIO_GFSCACHE=/vol???
#PJM --mpi "max-proc-per-node=4"
export OMP_NUM_THREADS=12
mpiexec -n 512 ./gplum.out -e 1   ##Fugaku 128 nodes, 4 MPI processes per node, 12 OpenMP threads per process
