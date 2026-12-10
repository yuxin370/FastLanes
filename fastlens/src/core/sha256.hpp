#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace fastlens::detail {
class Sha256 {
public:
	void update(const std::string_view value) {
		for (const auto ch : value) {
			buffer_[buffer_size_++] = static_cast<uint8_t>(ch);
			if (buffer_size_ == buffer_.size()) {
				transform(buffer_.data());
				bit_count_ += 512U;
				buffer_size_ = 0U;
			}
		}
	}

	std::array<uint8_t, 32> finish() {
		bit_count_ += static_cast<uint64_t>(buffer_size_) * 8U;
		buffer_[buffer_size_++] = 0x80U;
		if (buffer_size_ > 56U) {
			std::fill(buffer_.begin() + static_cast<std::ptrdiff_t>(buffer_size_), buffer_.end(), 0U);
			transform(buffer_.data());
			buffer_size_ = 0U;
		}
		std::fill(buffer_.begin() + static_cast<std::ptrdiff_t>(buffer_size_), buffer_.begin() + 56, 0U);
		for (size_t index = 0U; index < 8U; ++index) {
			buffer_[63U - index] = static_cast<uint8_t>(bit_count_ >> (index * 8U));
		}
		transform(buffer_.data());
		std::array<uint8_t, 32> digest {};
		for (size_t word = 0U; word < state_.size(); ++word) {
			for (size_t byte = 0U; byte < 4U; ++byte) {
				digest[word * 4U + byte] = static_cast<uint8_t>(state_[word] >> (24U - byte * 8U));
			}
		}
		return digest;
	}

private:
	static constexpr std::array<uint32_t, 64> kRoundConstants {
	    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
	    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
	    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
	    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
	    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
	    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
	    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
	    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
	};

	static uint32_t choose(const uint32_t x, const uint32_t y, const uint32_t z) {
		return (x & y) ^ (~x & z);
	}
	static uint32_t majority(const uint32_t x, const uint32_t y, const uint32_t z) {
		return (x & y) ^ (x & z) ^ (y & z);
	}
	static uint32_t sigma0(const uint32_t x) {
		return std::rotr(x, 2) ^ std::rotr(x, 13) ^ std::rotr(x, 22);
	}
	static uint32_t sigma1(const uint32_t x) {
		return std::rotr(x, 6) ^ std::rotr(x, 11) ^ std::rotr(x, 25);
	}
	static uint32_t gamma0(const uint32_t x) {
		return std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3U);
	}
	static uint32_t gamma1(const uint32_t x) {
		return std::rotr(x, 17) ^ std::rotr(x, 19) ^ (x >> 10U);
	}

	void transform(const uint8_t* block) {
		std::array<uint32_t, 64> schedule {};
		for (size_t index = 0U; index < 16U; ++index) {
			schedule[index] = (static_cast<uint32_t>(block[index * 4U]) << 24U) |
			                  (static_cast<uint32_t>(block[index * 4U + 1U]) << 16U) |
			                  (static_cast<uint32_t>(block[index * 4U + 2U]) << 8U) |
			                  static_cast<uint32_t>(block[index * 4U + 3U]);
		}
		for (size_t index = 16U; index < schedule.size(); ++index) {
			schedule[index] = gamma1(schedule[index - 2U]) + schedule[index - 7U] + gamma0(schedule[index - 15U]) +
			                  schedule[index - 16U];
		}
		auto a = state_[0];
		auto b = state_[1];
		auto c = state_[2];
		auto d = state_[3];
		auto e = state_[4];
		auto f = state_[5];
		auto g = state_[6];
		auto h = state_[7];
		for (size_t index = 0U; index < schedule.size(); ++index) {
			const auto t1 = h + sigma1(e) + choose(e, f, g) + kRoundConstants[index] + schedule[index];
			const auto t2 = sigma0(a) + majority(a, b, c);
			h             = g;
			g             = f;
			f             = e;
			e             = d + t1;
			d             = c;
			c             = b;
			b             = a;
			a             = t1 + t2;
		}
		state_[0] += a;
		state_[1] += b;
		state_[2] += c;
		state_[3] += d;
		state_[4] += e;
		state_[5] += f;
		state_[6] += g;
		state_[7] += h;
	}

	std::array<uint32_t, 8> state_ {
	    0x6a09e667U,
	    0xbb67ae85U,
	    0x3c6ef372U,
	    0xa54ff53aU,
	    0x510e527fU,
	    0x9b05688cU,
	    0x1f83d9abU,
	    0x5be0cd19U,
	};
	std::array<uint8_t, 64> buffer_ {};
	size_t                  buffer_size_ = 0U;
	uint64_t                bit_count_   = 0U;
};

} // namespace fastlens::detail
