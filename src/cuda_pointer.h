#pragma once
#include <assert.h>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cuda_runtime.h>

#define CUDA_SAFE_CALL(call) do { \
    cudaError_t err = (call); \
    if(err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

template <typename T>
struct cudaPointer{
	T *dev_pointer;
	T *host_pointer;
	size_t size;
	cudaPointer(){
		dev_pointer = NULL;
		host_pointer = NULL;
		size = 0;
	}
	void allocate(int _size){
		size = _size;
		void *p;
		CUDA_SAFE_CALL(cudaMalloc(&p, size * sizeof(T)));
		assert(p);
		dev_pointer = (T*)p;
		CUDA_SAFE_CALL(cudaMallocHost(&p, size * sizeof(T)));
		assert(p);
		host_pointer = (T*)p;
	}
	void free(){
		CUDA_SAFE_CALL(cudaFree(dev_pointer));
		CUDA_SAFE_CALL(cudaFreeHost(host_pointer));
		dev_pointer = NULL;
		host_pointer = NULL;
		size = 0;
	}
	void htod(int count){
		CUDA_SAFE_CALL(cudaMemcpy(dev_pointer, host_pointer, count * sizeof(T), cudaMemcpyHostToDevice));
	}
	void htod(){
		this->htod(size);
	}
	void htod(int count, cudaStream_t stream){
		CUDA_SAFE_CALL(cudaMemcpyAsync(dev_pointer, host_pointer,
		                                count * sizeof(T),
		                                cudaMemcpyHostToDevice, stream));
	}
	void dtoh(int count){
		CUDA_SAFE_CALL(cudaMemcpy(host_pointer, dev_pointer, count * sizeof(T), cudaMemcpyDeviceToHost));
	}
	void dtoh(){
		this->dtoh(size);
	}
	void dtoh(int count, cudaStream_t stream){
		CUDA_SAFE_CALL(cudaMemcpyAsync(host_pointer, dev_pointer,
		                                count * sizeof(T),
		                                cudaMemcpyDeviceToHost, stream));
	}
	T &operator[] (int i){
		return host_pointer[i];
	}
	operator T* (){
		return dev_pointer;
	}
};
