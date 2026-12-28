// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/include/fls/gpu/cuda/cuda_macros.cuh
// ────────────────────────────────────────────────────────
#ifndef FLS_GPU_CUDA_CUDA_MACROS_CUH
#define FLS_GPU_CUDA_CUDA_MACROS_CUH

#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace fastlanes::gpu::memory {

// Exception type raised by CUDA_SAFE_CALL when a CUDA Runtime API call fails.
// Carries the raw cudaError_t so callers can distinguish recoverable
// (e.g. cudaErrorMemoryAllocation) from fatal errors.
class CudaError : public std::runtime_error {
public:
	CudaError(cudaError_t code, const char* expr, const char* file, int line)
	    : std::runtime_error(build_message(code, expr, file, line))
	    , code_(code) {
	}

	cudaError_t code() const noexcept {
		return code_;
	}

private:
	static std::string build_message(cudaError_t code, const char* expr, const char* file, int line) {
		std::string msg = "CUDA error ";
		msg += cudaGetErrorString(code);
		msg += " while evaluating `";
		msg += expr;
		msg += "` at ";
		msg += file;
		msg += ":";
		msg += std::to_string(line);
		return msg;
	}

	cudaError_t code_;
};

} // namespace fastlanes::gpu::memory

// CUDA_SAFE_CALL throws fastlanes::gpu::memory::CudaError on failure.
// Use CUDA_LOG_CALL in destructors and other noexcept cleanup paths.
#define CUDA_SAFE_CALL(call)                                                                                           \
	do {                                                                                                               \
		cudaError_t _fls_cuda_err = (call);                                                                            \
		if (_fls_cuda_err != cudaSuccess) {                                                                            \
			throw ::fastlanes::gpu::memory::CudaError(_fls_cuda_err, #call, __FILE__, __LINE__);                       \
		}                                                                                                              \
	} while (0)

// CUDA_LOG_CALL logs failures to stderr without throwing.
#define CUDA_LOG_CALL(call)                                                                                            \
	do {                                                                                                               \
		cudaError_t _fls_cuda_err = (call);                                                                            \
		if (_fls_cuda_err != cudaSuccess) {                                                                            \
			std::fprintf(stderr,                                                                                       \
			             "CUDA error in file '%s' at line %d: %s (call: %s)\n",                                        \
			             __FILE__,                                                                                     \
			             __LINE__,                                                                                     \
			             cudaGetErrorString(_fls_cuda_err),                                                            \
			             #call);                                                                                       \
		}                                                                                                              \
	} while (0)

#endif // FLS_GPU_CUDA_CUDA_MACROS_CUH
