// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// test/src/unit_tests/buffer_test.cpp
// ────────────────────────────────────────────────────────
#include "fls/cor/lyt/buf.hpp"
#include "fls/footer/segment_descriptor.hpp"
#include "fls/reader/segment.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace fastlanes {

static_assert(!std::is_copy_constructible_v<Buf> && !std::is_copy_assignable_v<Buf>);
static_assert(std::is_nothrow_move_constructible_v<Buf> && std::is_nothrow_move_assignable_v<Buf>);

TEST(Buffer, MoveTransfersOwnershipAndAllowsReuse) {
	const std::array<uint8_t, 3> input {4, 5, 6};
	Buf                          source(3);
	source.Append(input.data(), input.size());
	const auto* data = source.data();
	Buf         moved(std::move(source));
	EXPECT_EQ(moved.data(), data);
	EXPECT_EQ(source.Size(), 0U);
	source.Append(input.data(), 1);
	EXPECT_NE(source.data(), data);
	Buf target(1);
	target = std::move(moved);
	EXPECT_EQ(target.data(), data);
	EXPECT_EQ(target.Size(), input.size());
	moved.Clone(target);
	moved.mutable_data()[0] = 7;
	EXPECT_TRUE(std::equal(input.begin(), input.end(), target.data()));
}

TEST(Buffer, BorrowedStorageRemainsBorrowedAcrossMoves) {
	Buf           owner(8);
	const uint8_t value = 9;
	owner.Append(&value, 1);
	Buf         view(2);
	const auto* own_data = view.data();
	view.Swap(owner);
	Buf moved(std::move(view));
	Buf target(4);
	target = std::move(moved);
	EXPECT_EQ(target.data(), owner.data());
	EXPECT_EQ(target.Capacity(), owner.Capacity());
	target.Reset();
	EXPECT_EQ(target.data(), own_data);
	EXPECT_EQ(target.Capacity(), 2U);
	target.Swap(owner);
	target.Append(&value, 1);
	owner = std::move(target);
	ASSERT_EQ(owner.Size(), 2U);
	EXPECT_EQ(owner.data()[1], value);

	std::array<uint8_t, 8> external {};
	owner.Swap(external.data());
	Buf borrowed(std::move(owner));
	borrowed.Append(&value, 1);
	EXPECT_EQ(external[0], value);
	EXPECT_THROW(borrowed.Resize(16), std::runtime_error);
}

TEST(Buffer, RewindChecksOwnedCapacityBeforeLeavingBorrowedStorage) {
	Buf owner(8);
	Buf view(2);
	view.Append("xy", 2);
	const auto* owned = view.data();
	owner.Append("abcd", 4);
	view.Swap(owner);

	EXPECT_THROW(view.Rewind(3), std::length_error);
	EXPECT_EQ(view.data(), owner.data());
	EXPECT_EQ(view.Size(), 4U);
	EXPECT_EQ(view.Capacity(), 8U);

	view.Rewind(2);
	EXPECT_EQ(view.data(), owned);
	EXPECT_EQ(view.Size(), 2U);
	EXPECT_EQ(view.Capacity(), 2U);
	EXPECT_THROW(view.Rewind(3), std::length_error);
	EXPECT_EQ(view.Size(), 2U);
}

TEST(Buffer, ResizePreservesContentAndUpdatesActiveCapacity) {
	Buf                          buf(4);
	const std::array<uint8_t, 4> data {1, 2, 3, 4};
	std::copy(data.begin(), data.end(), buf.mutable_data());
	buf.Advance(1);
	buf.Resize(8);
	ASSERT_EQ(buf.Capacity(), 8U);
	EXPECT_EQ(buf.Size(), 1U);
	EXPECT_TRUE(std::equal(data.begin(), data.end(), buf.data()));
	Buf view(12);
	view.Swap(buf);
	EXPECT_EQ(view.Capacity(), 8U);
	EXPECT_THROW(view.Resize(9), std::runtime_error);
	view.Reset();
	EXPECT_EQ(view.Capacity(), 12U);
}

TEST(Buffer, BorrowedBufferWritesUseActiveCapacity) {
	const std::array<uint8_t, 8> data {1, 2, 3, 4, 5, 6, 7, 8};
	for (const n_t borrowed_capacity : {4U, 8U}) {
		Buf source(borrowed_capacity);
		Buf view(12 - borrowed_capacity);
		view.Swap(source);
		ASSERT_EQ(view.Capacity(), borrowed_capacity);
		view.Append(data.data(), borrowed_capacity);
		EXPECT_EQ(view.Size(), borrowed_capacity);
		EXPECT_EQ(std::memcmp(source.data(), data.data(), borrowed_capacity), 0);
		EXPECT_THROW(view.Append(data.data(), 1), std::length_error);
		EXPECT_EQ(view.Size(), borrowed_capacity);
		EXPECT_EQ(view.data(), source.data());

		view.Swap(source);
		EXPECT_THROW(view.Append(data.data(), borrowed_capacity + 1), std::length_error);
		EXPECT_THROW(view.GetFixedSizeArray<i08_pt>(borrowed_capacity + 1), std::length_error);
		view.Advance(borrowed_capacity);
		EXPECT_THROW(view.Advance(1), std::length_error);
		EXPECT_EQ(view.Size(), borrowed_capacity);
	}
}

TEST(Buffer, BufferBoundsRejectOffsetsPastCapacity) {
	Buf           buf(4);
	const uint8_t value = 1;
	buf.UnsafeAdvance(5);
	EXPECT_THROW(buf.Append(&value, 1), std::length_error);
	EXPECT_THROW(buf.Advance(1), std::length_error);
	EXPECT_EQ(buf.Size(), 5U);
#ifndef NDEBUG
	EXPECT_DEATH(buf.UnsafeAppend(&value, 0), "Failed:");
	buf.Reset();
	buf.Advance(1);
	EXPECT_DEATH(buf.UnsafeAppend(&value, std::numeric_limits<n_t>::max()), "Failed:");
#endif
}

TEST(Buffer, GrowthPreservesRawWritesAndChecksBounds) {
	Buf                          buf(4);
	const std::array<uint8_t, 4> input {1, 2, 3, 4};
	std::copy(input.begin(), input.end(), buf.mutable_data());
	buf.Advance(1);
	buf.Resize(6);
	ASSERT_EQ(buf.Size(), 1U);
	EXPECT_TRUE(std::equal(input.begin(), input.end(), buf.data()));
	buf.Advance(3);
	buf.Append(buf.data(), input.size());
	ASSERT_EQ(buf.Size(), 8U);
	EXPECT_TRUE(std::equal(input.begin(), input.end(), buf.data() + 4));
	EXPECT_THROW(buf.Advance(std::numeric_limits<n_t>::max()), std::length_error);
	EXPECT_THROW(buf.Append(input.data(), std::numeric_limits<n_t>::max()), std::overflow_error);

	Buf borrowed(20);
	borrowed.Swap(buf);
	const auto remaining = buf.Capacity() - buf.Size();
	borrowed.Advance(remaining);
	EXPECT_THROW(borrowed.Append(input.data(), 1), std::length_error);
	EXPECT_EQ(borrowed.mutable_data(), buf.data());
	EXPECT_EQ(borrowed.Size(), buf.Capacity());
}

template <typename T>
void check_unaligned_entry_points(EntryPointType type) {
	const std::array<T, 3>                                offsets {3, 3, 8};
	alignas(T) std::array<std::byte, 1 + sizeof(offsets)> packed {};
	auto                                                  points = std::span(packed).subspan(1);
	std::memcpy(points.data(), offsets.data(), points.size());
	std::array<std::byte, 8> data {};
	auto                     segment = make_segment_view(type, points, data);
	segment.PointTo(1);
	EXPECT_EQ(segment.Size(), 0U);
	segment.PointTo(2);
	EXPECT_EQ(segment.data, data.data() + 3);
	EXPECT_EQ(segment.Size(), 5U);
	EXPECT_THROW(make_segment_view(type, points.first(points.size() - 1), data), std::runtime_error);
}

TEST(Buffer, PackedEntryPointsPreserveEmptyAndNonemptyVectors) {
	check_unaligned_entry_points<uint16_t>(EntryPointType::UINT16);
	check_unaligned_entry_points<uint32_t>(EntryPointType::UINT32);
}

TEST(Buffer, SegmentGrowsWithinTheFileOffsetRange) {
	Segment segment;
	ASSERT_EQ(segment.buf->Capacity(), 64U * 1024U);
	const std::vector<uint8_t> payload(segment.buf->Capacity(), 0xab);
	segment.Flush(payload.data(), payload.size());
	segment.Flush(payload.data(), 1);
	ASSERT_EQ(segment.entry_points.size(), 2U);
	EXPECT_EQ(segment.entry_points.back(), payload.size() + 1);
	EXPECT_EQ(segment.buf->Size(), payload.size() + 1);
	EXPECT_TRUE(std::equal(payload.begin(), payload.end(), segment.buf->data()));
	EXPECT_THROW(segment.Flush(payload.data(), std::numeric_limits<entry_point_t>::max()), std::overflow_error);
	EXPECT_EQ(segment.entry_points.size(), 2U);
	EXPECT_EQ(segment.buf->Size(), payload.size() + 1);
}

} // namespace fastlanes
