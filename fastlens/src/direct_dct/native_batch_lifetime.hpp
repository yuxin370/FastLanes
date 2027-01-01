#ifndef FASTLENS_DIRECT_DCT_NATIVE_BATCH_LIFETIME_HPP
#define FASTLENS_DIRECT_DCT_NATIVE_BATCH_LIFETIME_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace fastlens::jpeg {
class DirectDctBatch;
}

namespace fastlens::direct_dct {

// ATen-free identity forwarded by an adapter that observes a real consumer
// stream. A zero stream identity is valid and denotes CUDA's default stream.
struct ConsumerDependency final {
	enum class Source : uint8_t {
		kGetterCompatibility,
		kExplicitConsumer,
	};

	int       cuda_device    = -1;
	uintptr_t stream_identity = 0U;
	Source    source           = Source::kGetterCompatibility;
	uint64_t  registration_ordinal = 0U;
	bool      complete             = false;
};

struct NativeBatchCompletionSnapshot final {
	uint64_t  batch_identity                    = 0U;
	uintptr_t producer_completion_event_identity = 0U;
	bool      producer_complete                 = false;
	bool      release_requested                 = false;
	size_t    consumer_dependency_count         = 0U;
	size_t    explicit_consumer_dependency_count = 0U;
	size_t    pending_consumer_dependency_count = 0U;
	size_t    consumer_completion_event_count   = 0U;
	bool      consumer_completion_events_recorded = false;
	bool      reclaim_eligible                  = false;
};

// The producer event belongs to DirectDctBatch. Only consumer events are owned here.
class NativeBatchCompletion final {
public:
	explicit NativeBatchCompletion(uint64_t batch_identity,
	                               uintptr_t producer_completion_event_identity = 0U,
	                               int producer_cuda_device = -1);
	~NativeBatchCompletion();

	// Returns true for a new stream dependency. Re-registering the same stream
	// is allocation-free; explicit registration upgrades getter compatibility.
	bool register_consumer(ConsumerDependency dependency);
	void mark_producer_complete() noexcept;
	void mark_consumer_complete(int cuda_device, uintptr_t stream_identity);
	void request_release() noexcept;
	void record_consumer_completion_events();
	void poll_cuda_dependencies();
	void wait_cuda_dependencies();

	[[nodiscard]] NativeBatchCompletionSnapshot snapshot() const;
	[[nodiscard]] std::vector<ConsumerDependency> consumer_dependencies() const;

private:
	struct CudaState;

	mutable std::mutex              mutex_;
	uint64_t                        batch_identity_ = 0U;
	uintptr_t                       producer_completion_event_identity_ = 0U;
	int                             producer_cuda_device_ = -1;
	std::vector<ConsumerDependency> consumers_;
	uint64_t                        next_registration_ordinal_ = 1U;
	bool                            producer_complete_ = false;
	bool                            release_requested_ = false;
	std::unique_ptr<CudaState>      cuda_state_;
};

struct NativeBatchLeaseSnapshot final {
	NativeBatchCompletionSnapshot completion;
	size_t                        storage_reference_count = 0U;
	size_t                        released_storage_reference_count = 0U;
	bool                          all_storage_references_released = true;
	size_t                        owner_reference_count = 0U;
	size_t                        released_owner_reference_count = 0U;
	bool                          backing_storage_present = false;
	bool                          reclaim_executed = false;
};

struct NativeBatchReclaimQueueStats final {
	size_t pending_reclaim_count = 0U;
	size_t pending_reclaim_peak = 0U;
	size_t live_batch_count = 0U;
	size_t live_batch_peak = 0U;
	size_t enqueued_batch_count = 0U;
	size_t reclaimed_batch_count = 0U;
	size_t consumer_event_count = 0U;
};

class NativeBatchLease final : public std::enable_shared_from_this<NativeBatchLease> {
public:
	NativeBatchLease(std::shared_ptr<NativeBatchCompletion> completion,
	                 std::shared_ptr<jpeg::DirectDctBatch> backing_batch);
	NativeBatchLease(std::shared_ptr<NativeBatchCompletion> completion,
	                 std::shared_ptr<void>                 backing_owner);

	bool register_consumer(ConsumerDependency dependency);
	void mark_producer_complete() noexcept;
	void mark_consumer_complete(int cuda_device, uintptr_t stream_identity);

	// A reference represents one independent Tensor/Storage deleter that owns
	// the native batch. The lease requests final release only after every
	// retained storage reference has executed its deleter.
	void retain_storage_reference();
	[[nodiscard]] bool release_storage_reference() noexcept;
	void retain_owner_reference();
	[[nodiscard]] bool release_owner_reference() noexcept;

	[[nodiscard]] NativeBatchLeaseSnapshot snapshot() const;
	[[nodiscard]] jpeg::DirectDctBatch* backing_batch() const noexcept;

	static size_t reclaim_finished() noexcept;
	static NativeBatchReclaimQueueStats reclaim_queue_stats() noexcept;

private:
	friend class NativeBatchReclaimQueue;
	[[nodiscard]] bool all_references_released_locked() const noexcept;
	void request_release_if_final() noexcept;
	[[nodiscard]] bool try_reclaim();
	void wait_and_reclaim_noexcept() noexcept;

	std::shared_ptr<NativeBatchCompletion> completion_;
	mutable std::mutex                    mutex_;
	std::shared_ptr<void>                  backing_owner_;
	jpeg::DirectDctBatch*                  backing_batch_ = nullptr;
	size_t                                storage_reference_count_ = 0U;
	size_t                                released_storage_reference_count_ = 0U;
	size_t                                owner_reference_count_ = 0U;
	size_t                                released_owner_reference_count_ = 0U;
	bool                                  release_requested_ = false;
	bool                                  reclaim_executed_ = false;
};

} // namespace fastlens::direct_dct

#endif // FASTLENS_DIRECT_DCT_NATIVE_BATCH_LIFETIME_HPP
