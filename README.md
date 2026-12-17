# GPLUM-GPU
GPLUM-GPU is a high-performance GPU-accelerated N-body simulation code for planetary system formation with a particle-particle particle-tree scheme.

GPLUM-GPU is a modified version based on [GPLUM](https://github.com/YotaIshigaki/GPLUM/tree/master).
The original GPLUM is no longer maintained. Development continues in GPLUM-GPU: support for new versions of FDPS, new physics and numerical schemes, and bug fixes are added only here.

GPLUM-GPU can also be built as a CPU-only code. The GPU is switched on or off by an option at compile time (`use_gpu_cuda`). With it off, GPLUM-GPU performs the same calculations as GPLUM on CPUs only, as a serial, OpenMP, or OpenMP + MPI program, and needs neither a GPU nor CUDA. It is built on FDPS 8.0a. Please use GPLUM-GPU for CPU-only calculations as well; the [Quick-start guide](https://gplum-gpuadmin.github.io/quickstart/) explains how to build and run the CPU-only versions.

The current version is 1.0.

**Website: <https://gplum-gpuadmin.github.io/>** (quick-start guide, animation gallery, publications and contact; English and Japanese)

Users guide of GPLUM in Japanese is [here](/doc/UsersGuide_GPLUM_japanese.pdf) .

Users guide of GPLUM-GPU in English is [here](/doc/UsersGuide_GPLUM-GPU_english.pdf) .

## Installation

### Environment Requirements
At a minimum, the following are required to compile the code:

- C++ compiler that supports the C++17 standard
- GNU Make

To use OpenMP, MPI, or CUDA, a compiler that supports each of them is also required.

### Get the code

You can get the code by:
```
git clone https://github.com/GPLUM-GPUAdmin/GPLUM-GPU.git
```
FDPS and PIKG, the libraries GPLUM-GPU depends on, are included in the repository. Nothing else has to be installed.

### How to build
You build in the directory `src`, and the result is one executable, `gplum.out`.
```
cd src
make clean
make <switches>
```

The switches are written as `name=yes` or `name=no`.
A switch given on the command line overrides the value written in `src/Makefile`, so users do not have to edit the Makefile.
Users can also modify the Makefile directly.

With no switches, the serial version is built.
The [Quick-start guide](https://gplum-gpuadmin.github.io/quickstart/) on the website explains, step by step, how to build and run the serial, OpenMP, OpenMP + MPI, and OpenMP + MPI + GPU versions.

### Build options

First of all, users have to select an appropriate compiler to build GPLUM-GPU.
The default is `CC = g++ -std=c++17`; when MPI is used, select an MPI compiler such as `mpicxx`.
This code has been tested on Miyabi and Fugaku.
If you use such supercomputers, please select as indicated in the comments in the `src/Makefile`.

The main build options defined in `src/Makefile` are listed below:
- `use_OpenMP` (default: `no`): Enable OpenMP parallelization.
- `use_MPI` (default: `no`): Enable MPI parallelization.
- `use_gpu_cuda` (default: `no`): Enable GPU mode. When using a GPU, set `gpu_arch` in `src/Makefile` according to your GPU architecture:

| GPU          | `gpu_arch` |
|--------------|------------|
| H100 / GH200 | `90` (default) |
| A100         | `80` |
| V100         | `70` |

- `individual_cutoff` (default: `yes`): Use an individual cutoff radius for each particle, depending on its mass and distance from the central body. It is strongly recommended that users should turn on this option for high performance.
- `quadrupole` (default: `yes`): Include quadrupole moments when computing the gravitational force from distant tree cells. This gives more accurate results so we recommend keeping this enabled.
- `polar_coordinate` (default: `yes`): Use polar coordinates instead of Cartesian coordinates for the domain decomposition and tree construction in FDPS. This suits disk or ring-shaped particle distributions.
- `gas_drag` (default: `no`): Switch for gas drag on particles in the disk
- `use_KS` (default: `no`): Integrate close binaries with KS regularization scheme (Mikkola & Aarseth 1998, NewA, 3, 309). Enable this when long-lived binaries form in your simulations. This options is not supported with `without_sun` and `merge_binary`.
- `collision` (default: `yes`): Enable collisions between particles. Every collision results in perfect accretion. To use a fragmentation model instead, set one of `Kominami`, `Chambers` or `Shibata` to `yes` (Ishigaki et al. 2021, PASJ, 73, 660; Chambers 2013, Icarus, 224, 43; Shibata et al. 2021, ApJ, 921, 163).
- `merge_binary` (default: `no`): If a binary is formed in the disk, merge two particles. This assumption is physically incorrect, but it accelarates the computational speed. If you want to use KS scheme (`use_KS=yes`), this option must to be `no`.

## Quick test

Once you have built the code, please test the code to confirm it works correctly.
There is the sample initial condition with N=3000 particles in `sample` directory (`INIT3000.dat`).
Copy the executable in the `sample` directory and run `gplum.out`.
The parameters that used for test calculation is defined in the `parameter.dat` in `sample` directory.

```
./gplum.out -p parameter.dat
```

If the calculation is done correctly, the system is integrated to Time: 10 and the snapshots are written to the `Results` directory.

For running with OpenMP, MPI and GPUs, see the [Quick-start guide](https://gplum-gpuadmin.github.io/quickstart/).

The `sample` directory also contains example job scripts:

| Script | For |
|---|---|
| `run_single_node_cpu.sh` | CPU version (OpenMP + MPI) on a single node without a batch system |
| `run_single_node_gpu.sh` | GPU version on a single node with one GPU, shared by several MPI processes through CUDA MPS, without a batch system |
| `run_Miyabi.sh` | GPU version on Miyabi-G (PBS) |
| `run_CfCA.sh` | GPU version on the GPU cluster of CfCA, NAOJ (Slurm, NVIDIA A100) |
| `run_Fugaku.sh` | CPU version on Fugaku |

## Citation

When you publish results obtained using GPLUM-GPU, please cite the following papers:

1. Jinno, T., Ishigaki, Y., Iwakura, R., Saitoh, T. R., Funato, Y., Makino, J., in prep.
   GPLUM-GPU: A high-performance GPU-accelerated N-body simulation code for planet formation with a particle-particle particle-tree scheme.
   Publications of the Astronomical Society of Japan.
2. Ishigaki, Y., Kominami, J., Makino, J., Fujimoto, M., Iwasawa, M., 2021.
   Particle-particle Particle-tree Code for Planetary System Formation with Individual Cut-off Method: GPLUM.
   Publications of the Astronomical Society of Japan, 73 (3), 660-676.
   https://doi.org/10.1093/pasj/psab028
3. Iwasawa, M., Tanikawa, A., Hosono, N., Nitadori, K., Muranushi, T., Makino, J., 2016.
   Implementation and performance of FDPS: A framework for developing parallel particle simulation codes.
   Publications of the Astronomical Society of Japan, 68 (4), 54.
   https://doi.org/10.1093/pasj/psw053

## License

GPLUM-GPU is distributed under the MIT License. See [LICENSE](/LICENSE).
