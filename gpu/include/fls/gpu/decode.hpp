// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/include/fls/gpu/decode.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_GPU_DECODE_HPP
#define FLS_GPU_DECODE_HPP

#include "fls/gpu/cuda/memory/cuda_raii.cuh"
#include "fls/gpu/cuda/memory/upload_metrics.cuh"
#include "fls/gpu/format/reader.cuh"
#include <memory>
#include <span>

namespace fastlanes::gpu {

namespace execution {
void free_rowgroup(Rowgroup& rowgroup);
}

namespace runtime {
void compact_selected_vectors(execution::Rowgroup& rowgroup, const std::vector<uint32_t>& selected_vectors);
}

// Resolve external dictionaries before selecting or compacting physical columns.
void resolve_dependencies(execution::Rowgroup& rowgroup);

struct RowgroupRequest {
	// Each decoded column has n_values = n_vecs * 1024 physical values.
	// n_tuples counts logical rows, with padding only in the final vector.
	const execution::Rowgroup& rowgroup;
	size_t                     output_base = 0;
	// Empty selects all columns. Output indices retain the original physical
	// column numbers. An alias uses the output of its source column.
	std::span<const uint8_t> columns {};
	// Null selects the whole rowgroup. A non-null list must contain at least
	// one start index, each covering unpack_n_vectors complete vectors.
	const std::vector<uint32_t>* vectors = nullptr;
};

struct DecodeOptions {
	unsigned unpack_n_vectors     = 1;
	size_t   minimum_output_bytes = 0;
	size_t   minimum_upload_bytes = 0;
};

struct DecodeMetrics {
	double                   build_ms  = 0;
	double                   upload_ms = 0;
	runtime::UploadBreakdown upload {};
	size_t                   launches     = 0;
	bool                     async_upload = false;
};

template <typename T>
struct DeviceColumn {
	size_t   index;
	const T* data;
};

class DecodeContext;

// Owns a lease on the output arena, compute stream and timing events. The
// input backing must stay alive until completion. Join consumer streams
// before releasing the batch; the views are invalid after release.
class DecodedBatch {
public:
	DecodedBatch(DecodedBatch&&) noexcept = default;
	~DecodedBatch() noexcept;
	DecodedBatch(const DecodedBatch&)            = delete;
	DecodedBatch& operator=(const DecodedBatch&) = delete;

	[[nodiscard]] std::span<const DeviceColumn<int8_t>>  i8() const noexcept;
	[[nodiscard]] std::span<const DeviceColumn<int16_t>> i16() const noexcept;
	[[nodiscard]] cudaStream_t                           stream() const noexcept;
	[[nodiscard]] const memory::CudaEvent*               ready_event() const noexcept;
	[[nodiscard]] const DecodeMetrics&                   metrics() const noexcept;
	[[nodiscard]] double                                 elapsed_ms_after_wait() const;
	// Transfer event ownership to a caller that records deferred timings.
	void take_timing_events(memory::CudaEvent& start, memory::CudaEvent& stop);
	void release_after_wait();

private:
	friend class DecodeContext;
	struct State;
	explicit DecodedBatch(std::shared_ptr<State> state);
	std::shared_ptr<State> state_;
};

// Use one context per outstanding decode. Reusing a context retains its
// buffers and streams. Independent contexts share the SDK allocation pools.
class DecodeContext {
public:
	DecodeContext();
	DecodeContext(const DecodeContext&)                        = delete;
	DecodeContext&             operator=(const DecodeContext&) = delete;
	void                       set_stream_priority(int priority);
	[[nodiscard]] cudaStream_t upload_stream() const noexcept;
	[[nodiscard]] cudaStream_t compute_stream() const noexcept;
	[[nodiscard]] DecodedBatch decode_async(std::span<const RowgroupRequest> requests,
	                                        const DecodeOptions&             options = {});

private:
	std::shared_ptr<DecodedBatch::State> state_;
};

} // namespace fastlanes::gpu

#endif // FLS_GPU_DECODE_HPP
