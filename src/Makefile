PS_PATH_FDPS = ../FDPS/src/
PS_PATH_PIKG = ../PIKG/
INC = -I$(PS_PATH_FDPS) -I$(PS_PATH_PIKG)inc

####################
###   Compiler   ###
####################
CC = g++ -std=c++17
#CC = mpic++ -std=c++17
#CC = mpicxx -std=c++17  ## GCC + OpenMPI (e.g. Miyabi-G: module load gcc ompi cuda)
#CC = time FCCpx -Nclang	 ## Fugaku: Fujitsu Compiler
#CC = time mpiFCCpx -Nclang -std=c++17  ## Fugaku: Fujitsu Compiler + MPI

##############################
###   OpenMP, MPI & GPU    ###
##############################
#use_OpenMP = yes
#use_MPI = yes
#use_gpu_cuda = yes

################
###   SIMD   ###
################
#use_AVX2 = yes
#use_AVX512 = yes
#use_SVE = yes

#########################
###   Other Options   ###
#########################
individual_cutoff = yes
quadrupole = yes
#gpu_use_double = yes
# GPU-returned neighbor list length (default 8; must be a multiple of 4)
#ngb_list_max = 16
polar_coordinate = yes
#isotropic = yes
#gas_drag = yes
#type_I_migration = yes
#integrate_6th = yes
#absorb_particle = yes
#test_particle = yes
#use_KS = yes

collision = yes
#Kominami = yes
#Chambers = yes
#Shibata = yes
#merge_binary = yes

#without_sun = yes
#constant_random_velocity = yes
#correct_interaction_gravity = yes

output_detail = yes
calc_time = yes
# Add a barrier before every phase timer (phase totals then equal the slowest rank). 
#wtime_barrier = yes
#weight_balance = yes
#distributed_io = yes
#snap_binary = yes

p2p_fast = yes
reuse_list = yes
#reuse_list_check = yes

#use_PIKG = yes
#debug_time = yes


CFLAGS = -O3
CFLAGS += -Wall
CFLAGS += -funroll-loops

#CFLAGS += -DPARTICLE_SIMULATOR_USE_STD_SORT
#CFLAGS += -DPARTICLE_SIMULATOR_USE_SAMPLE_SORT


ifeq ($(use_OpenMP),yes)
CFLAGS += -DPARTICLE_SIMULATOR_THREAD_PARALLEL -fopenmp
endif
ifeq ($(use_MPI),yes)
CFLAGS += -DPARTICLE_SIMULATOR_MPI_PARALLEL
endif

CFLAGS_KERNEL_EPEP = --kernel-name CalcForceLongEPEP --epi-name EPI_t --epj-name EPJ_t --force-name Force_t
CFLAGS_KERNEL_EPSP = --kernel-name CalcForceLongEPSP --epi-name EPI_t --epj-name SPJ_t --force-name Force_t

## No SIMD conversion
CFLAGS_KERNEL_EPEP += --conversion-type reference
CFLAGS_KERNEL_EPSP += --conversion-type reference

## SIMD conversion
ifeq ($(use_AVX2),yes)
#CFLAGS += -march=core-avx2
CFLAGS += -mavx2 -mfma -ffast-math
CFLAGS_KERNEL_EPEP += --conversion-type AVX2
CFLAGS_KERNEL_EPSP += --conversion-type AVX2
else
ifeq ($(use_AVX512),yes)
#CFLAGS += -march=skylake-avx512
CFLAGS += -mavx512f -mavx512dq -ffast-math
CFLAGS_KERNEL_EPEP += --conversion-type AVX-512
CFLAGS_KERNEL_EPSP += --conversion-type AVX-512
else
ifeq ($(use_SVE),yes)
CFLAGS += -Ofast
CFLAGS_KERNEL_EPEP += --conversion-type A64FX
CFLAGS_KERNEL_EPSP += --conversion-type A64FX
endif
endif
endif

################
###   CUDA   ###
################
ifeq ($(use_gpu_cuda),yes)
CUDA_HOME ?= /usr/local/cuda
NVCC = $(CUDA_HOME)/bin/nvcc
## GPU architecture: H100/GH200 = 90, A100 = 80, V100 = 70
gpu_arch = 90
NVCC_FLAGS = -std=c++17 -O3 -arch=sm_$(gpu_arch) --compiler-options '-O3'
CFLAGS += -DENABLE_GPU_CUDA -DMULTI_WALK_INDEX -I$(CUDA_HOME)/include
CLIBS += -L$(CUDA_HOME)/lib64 -lcudart

ifeq ($(gpu_use_double),yes)
CFLAGS += -DGPU_USE_DOUBLE
endif

ifneq ($(ngb_list_max),)
CFLAGS += -DNGB_LIST_MAX=$(ngb_list_max)
endif

ifeq ($(use_OpenMP),yes)
NVCC_FLAGS += --compiler-options '-fopenmp'
CLIBS += -lgomp
endif

ifeq ($(use_MPI),yes)
NVCC_FLAGS += $(filter -I%, $(shell mpicxx --showme:compile 2>/dev/null))
endif

ifeq ($(quadrupole),yes)
GPU_SRC = force_gpu_cuda_quad.cu
else
GPU_SRC = force_gpu_cuda_mono.cu
endif

GPU_OBJ = $(GPU_SRC:.cu=.o)
GPU_HEADERS = force_gpu_cuda.hpp cuda_pointer.h particle.h cutfunc.h
endif


ifeq ($(use_KS),yes)
# KS does not support these switches so far; stop instead of silently running Hermite only.
# "make clean" is exempt.
ifneq ($(MAKECMDGOALS),clean)
KS_UNSUPPORTED := $(strip \
  $(if $(filter yes,$(without_sun)),without_sun) \
  $(if $(filter yes,$(merge_binary)),merge_binary) \
  $(if $(filter yes,$(test_particle)),test_particle))
ifneq ($(KS_UNSUPPORTED),)
$(error use_KS=yes cannot be combined with: $(KS_UNSUPPORTED))
endif
endif
CFLAGS := $(filter-out -ffast-math -Ofast,$(CFLAGS))
CFLAGS += -DKS_INTEGRATION -fno-fast-math
ifeq ($(ks_solar_only),yes)
CFLAGS += -DKS_SOLAR_ONLY
endif
endif

ifeq ($(individual_cutoff),yes)
CFLAGS += -DUSE_INDIVIDUAL_CUTOFF
endif

ifeq ($(quadrupole),yes)
CFLAGS += -DUSE_QUAD
endif
ifeq ($(polar_coordinate),yes)
CFLAGS += -DUSE_POLAR_COORDINATE
endif
ifeq ($(isotropic),yes)
CFLAGS += -DISOTROPIC
endif
ifeq ($(gas_drag),yes)
CFLAGS += -DGAS_DRAG
endif
ifeq ($(type_I_migration),yes)
CFLAGS += -DTYPE_I_MIGRATION
endif
ifeq ($(integrate_6th),yes)
CFLAGS += -DINTEGRATE_6TH_SUN
endif
ifeq ($(absorb_particle),yes)
CFLAGS += -DABSORB_PTCL
endif
ifeq ($(test_particle),yes)
CFLAGS += -DTEST_PTCL
endif

ifeq ($(collision),yes)
CFLAGS += -DCOLLISION
endif
ifeq ($(Kominami),yes)
CFLAGS += -DKOMINAMI
else
ifeq ($(Chambers),yes)
CFLAGS += -DCHAMBERS
else
ifeq ($(Shibata),yes)
CFLAGS += -DSHIBATA
endif
endif
endif
ifeq ($(merge_binary),yes)
CFLAGS += -DMERGE_BINARY
endif
ifeq ($(without_sun),yes)
CFLAGS += -DWITHOUT_SUN
endif
ifeq ($(constant_random_velocity),yes)
CFLAGS += -DCONSTANT_RANDOM_VELOCITY
endif
ifeq ($(correct_interaction_gravity),yes)
CFLAGS += -DCORRECT_INTERACTION_GRAVITY
endif

ifeq ($(output_detail),yes)
CFLAGS += -DOUTPUT_DETAIL
endif
ifeq ($(distributed_io),yes)
CFLAGS += -DDISTRIBUTED_IO
endif
ifeq ($(snap_binary),yes)
CFLAGS += -DSNAP_BINARY
endif
ifeq ($(calc_time),yes)
CFLAGS += -DCALC_WTIME
endif
ifeq ($(weight_balance),yes)
CFLAGS += -DWEIGHTED_DECOMP
endif
ifeq ($(wtime_barrier),yes)
CFLAGS += -DWTIME_BARRIER
endif

ifeq ($(p2p_fast),yes)
CFLAGS += -DUSE_P2P_FAST
endif
ifeq ($(reuse_list),yes)
CFLAGS += -DREUSE_INTERACTION_LIST
endif
ifeq ($(reuse_list_check),yes)
CFLAGS += -DREUSE_LIST_CHECK
endif
ifeq ($(debug_time),yes)
CFLAGS += -DDEBUG_TIME_MISMATCH
endif
ifeq ($(use_PIKG),yes)
CFLAGS += -DUSE_PIKG
endif

CFLAGS += -DMONAR
CFLAGS += -g

# Extract all -D flags from CFLAGS to pass to nvcc
GPU_DEFS = $(filter-out -DPARTICLE_SIMULATOR_USE_SAMPLE_SORT -DPARTICLE_SIMULATOR_USE_STD_SORT, $(filter -D%, $(CFLAGS)))

SRC = main_p3t.cpp
PROGRAM = gplum.out
HEADER = mathfunc.h kepler.h energy.h particle.h disk.h gravity.h gravity_kernel.hpp collisionA.h collisionB.h hermite.h hard.h read.h time.h func.h async_writer.h

ifeq ($(use_PIKG),yes)
PIKG_HPP = gravity_kernel_epep.hpp gravity_kernel_epsp.hpp
else
PIKG_HPP =
endif

ifeq ($(use_gpu_cuda),yes)
$(PROGRAM): $(SRC) $(GPU_OBJ) $(PIKG_HPP)
	$(CC) -MMD $(INC) $(CFLAGS) -o $@ $(SRC) $(GPU_OBJ) $(CLIBS)
else
$(PROGRAM): $(SRC) $(PIKG_HPP)
	$(CC) -MMD $(INC) $(CFLAGS) -o $@ $(SRC)
endif

ifeq ($(use_gpu_cuda),yes)
$(GPU_OBJ): $(GPU_SRC) $(GPU_HEADERS)
	$(NVCC) $(INC) -c -o $@ $< $(NVCC_FLAGS) $(GPU_DEFS)
endif

gravity_kernel_epep.hpp: gravity_kernel_epep.pikg
	./removeif.sh gravity_kernel_epep.pikg gravity_kernel_epep_noif.pikg $(CFLAGS)
	$(PS_PATH_PIKG)bin/pikg -i gravity_kernel_epep_noif.pikg -o gravity_kernel_epep.hpp $(CFLAGS_KERNEL_EPEP)
	sed -i -e 's/__DOT__/./g' gravity_kernel_epep.hpp

gravity_kernel_epsp.hpp: gravity_kernel_epsp.pikg
	./removeif.sh gravity_kernel_epsp.pikg gravity_kernel_epsp_noif.pikg $(CFLAGS)
	$(PS_PATH_PIKG)bin/pikg -i gravity_kernel_epsp_noif.pikg -o gravity_kernel_epsp.hpp $(CFLAGS_KERNEL_EPSP)
	sed -i -e 's/__DOT__/./g' gravity_kernel_epsp.hpp


all: clean $(PROGRAM)

clean:
	rm -f *.out *.o *.d *~
	rm -f gravity_kernel_*.hpp* gravity_kernel_*_noif.pikg*
