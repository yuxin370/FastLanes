#include "direct_dct/native_batch_lifetime.hpp"
#include "fastlens/direct_dct.hpp"
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>

namespace {

using fastlens::direct_dct::ConsumerDependency;
using fastlens::direct_dct::NativeBatchCompletion;
using fastlens::direct_dct::NativeBatchLease;

ConsumerDependency consumer(
    const uintptr_t stream,
    const ConsumerDependency::Source source = ConsumerDependency::Source::kExplicitConsumer) {
	ConsumerDependency dependency;
	dependency.cuda_device     = 0;
	dependency.stream_identity = stream;
	dependency.source          = source;
	return dependency;
}

TEST(NativeBatchCompletionTest, ProducerAndConsumerCompletionAreBothRequired) {
	NativeBatchCompletion completion(17U, 0xCAFEU);
	EXPECT_TRUE(completion.register_consumer(consumer(101U)));
	completion.request_release();

	auto snapshot = completion.snapshot();
	EXPECT_FALSE(snapshot.reclaim_eligible);
	EXPECT_EQ(snapshot.pending_consumer_dependency_count, 1U);

	completion.mark_producer_complete();
	EXPECT_FALSE(completion.snapshot().reclaim_eligible);
	completion.mark_consumer_complete(0, 101U);
	EXPECT_TRUE(completion.snapshot().reclaim_eligible);
}

TEST(NativeBatchCompletionTest, DuplicateStreamRegistrationIsDeduplicatedAndUpgraded) {
	NativeBatchCompletion completion(18U);
	EXPECT_TRUE(completion.register_consumer(
	    consumer(0U, ConsumerDependency::Source::kGetterCompatibility)));
	EXPECT_FALSE(completion.register_consumer(consumer(0U)));
	const auto dependencies = completion.consumer_dependencies();
	ASSERT_EQ(dependencies.size(), 1U);
	EXPECT_EQ(dependencies.front().source, ConsumerDependency::Source::kExplicitConsumer);
	EXPECT_EQ(dependencies.front().registration_ordinal, 1U);
	EXPECT_EQ(completion.snapshot().explicit_consumer_dependency_count, 1U);
}

TEST(NativeBatchCompletionTest, MultipleConsumersMustAllComplete) {
	NativeBatchCompletion completion(19U);
	EXPECT_TRUE(completion.register_consumer(consumer(101U)));
	EXPECT_TRUE(completion.register_consumer(consumer(202U)));
	completion.mark_producer_complete();
	completion.request_release();
	completion.mark_consumer_complete(0, 101U);
	EXPECT_FALSE(completion.snapshot().reclaim_eligible);
	completion.mark_consumer_complete(0, 202U);
	EXPECT_TRUE(completion.snapshot().reclaim_eligible);
}

TEST(NativeBatchCompletionTest, EveryTensorStorageReferenceMustRelease) {
	auto completion = std::make_shared<NativeBatchCompletion>(23U);
	auto lease      = std::make_shared<NativeBatchLease>(completion, std::make_shared<int>(7));
	EXPECT_TRUE(lease->register_consumer(consumer(101U)));
	lease->retain_storage_reference();
	lease->retain_storage_reference();
	lease->mark_producer_complete();
	lease->mark_consumer_complete(0, 101U);

	EXPECT_FALSE(lease->release_storage_reference());
	auto snapshot = lease->snapshot();
	EXPECT_EQ(snapshot.storage_reference_count, 2U);
	EXPECT_EQ(snapshot.released_storage_reference_count, 1U);
	EXPECT_FALSE(snapshot.all_storage_references_released);
	EXPECT_FALSE(snapshot.completion.release_requested);
	EXPECT_FALSE(snapshot.completion.reclaim_eligible);

	EXPECT_TRUE(lease->release_storage_reference());
	snapshot = lease->snapshot();
	EXPECT_TRUE(snapshot.all_storage_references_released);
	EXPECT_TRUE(snapshot.completion.release_requested);
	EXPECT_TRUE(snapshot.completion.reclaim_eligible);
	EXPECT_FALSE(lease->release_storage_reference());
}

TEST(NativeBatchCompletionTest, ExplicitConsumerStillBlocksAfterGetterCompletes) {
	NativeBatchCompletion completion(20U);
	EXPECT_TRUE(completion.register_consumer(consumer(0U, ConsumerDependency::Source::kGetterCompatibility)));
	EXPECT_TRUE(completion.register_consumer(consumer(303U)));
	completion.mark_producer_complete();
	completion.mark_consumer_complete(0, 0U);
	completion.request_release();

	auto snapshot = completion.snapshot();
	EXPECT_FALSE(snapshot.reclaim_eligible);
	EXPECT_EQ(snapshot.pending_consumer_dependency_count, 1U);

	completion.mark_consumer_complete(0, 303U);
	snapshot = completion.snapshot();
	EXPECT_TRUE(snapshot.reclaim_eligible);
}

TEST(NativeBatchCompletionTest, InvalidTransitionsAreRejected) {
	NativeBatchCompletion completion(22U);
	auto invalid_device = consumer(1U);
	invalid_device.cuda_device = -1;
	EXPECT_THROW(completion.register_consumer(invalid_device), std::invalid_argument);
	EXPECT_THROW(completion.mark_consumer_complete(0, 404U), std::invalid_argument);
	EXPECT_TRUE(completion.register_consumer(consumer(404U)));
	completion.request_release();
	EXPECT_THROW(completion.register_consumer(consumer(505U)), std::logic_error);
}

TEST(NativeBatchCompletionTest, LeaseReclaimsBackingAfterFinalReference) {
	auto completion = std::make_shared<NativeBatchCompletion>(24U);
	auto backing = std::make_shared<fastlens::jpeg::DirectDctBatch>();
	std::weak_ptr<fastlens::jpeg::DirectDctBatch> backing_observer = backing;
	auto lease = std::make_shared<NativeBatchLease>(completion, std::move(backing));
	lease->retain_owner_reference();

	EXPECT_TRUE(lease->release_owner_reference());
	static_cast<void>(NativeBatchLease::reclaim_finished());

	const auto snapshot = lease->snapshot();
	EXPECT_TRUE(snapshot.completion.producer_complete);
	EXPECT_TRUE(snapshot.completion.reclaim_eligible);
	EXPECT_TRUE(snapshot.reclaim_executed);
	EXPECT_FALSE(snapshot.backing_storage_present);
	EXPECT_TRUE(backing_observer.expired());
}

TEST(NativeBatchCompletionTest, LeaseSupportsOpaqueNativeBacking) {
	auto completion = std::make_shared<NativeBatchCompletion>(25U);
	auto backing = std::make_shared<int>(7);
	std::weak_ptr<int> backing_observer = backing;
	auto lease = std::make_shared<NativeBatchLease>(
	    completion, std::static_pointer_cast<void>(std::move(backing)));
	lease->retain_owner_reference();

	EXPECT_EQ(lease->backing_batch(), nullptr);
	EXPECT_TRUE(lease->release_owner_reference());
	static_cast<void>(NativeBatchLease::reclaim_finished());

	const auto snapshot = lease->snapshot();
	EXPECT_TRUE(snapshot.reclaim_executed);
	EXPECT_FALSE(snapshot.backing_storage_present);
	EXPECT_TRUE(backing_observer.expired());
}

} // namespace
