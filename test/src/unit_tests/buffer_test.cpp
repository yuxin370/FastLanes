// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// test/src/unit_tests/buffer_test.cpp
// ────────────────────────────────────────────────────────
#include "fls/cor/lyt/buf.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

namespace fastlanes {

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

} // namespace fastlanes
