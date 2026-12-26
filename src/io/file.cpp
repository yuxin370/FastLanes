// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/io/file.cpp
// ────────────────────────────────────────────────────────
#include "fls/io/file.hpp"
#include "fls/common/alias.hpp"
#include "fls/cor/lyt/buf.hpp"
#include "fls/io/read_source.hpp"
#include "fls/std/filesystem.hpp"
#include "fls/std/string.hpp"
#include <algorithm>
#include <limits>
#include <mutex>
#include <span>
#include <utility>
#if !defined(_WIN32)
#include <cerrno>
#endif
#if defined(__linux__)
#include <climits>
#include <cstdio>
#include <exception>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#endif
#include <cstddef>
#include <cstdint> // for int64_t
#if !defined(_WIN32)
#include <cstring>
#include <fcntl.h>
#endif
#include <filesystem>
#include <fstream> // for std::ofstream
#include <ios>     // for std::ios, std::streamsize
#include <memory>  // for std::make_unique
#include <sstream>
#include <string>
#if !defined(_WIN32)

#include <sys/types.h>
#if defined(FLS_HAVE_PREADV)
#include <sys/uio.h>
#endif
#include <unistd.h>
#endif
#include <stdexcept> // for std::runtime_error
#include <vector>

namespace fastlanes {

namespace {

// The last byte, and the completed offset used by short-read loops, must be representable.
void check_position(n_t offset, n_t size) {
#if defined(_WIN32)
	constexpr n_t limit = std::numeric_limits<std::streamoff>::max();
	if (size > static_cast<n_t>(std::numeric_limits<std::streamsize>::max())) {
		throw std::overflow_error("read size is not representable");
	}
#else
	constexpr n_t limit = std::numeric_limits<off_t>::max();
#endif
	if (offset > limit || size > limit - offset) {
		throw std::overflow_error("read position is not representable");
	}
}

#if !defined(_WIN32)
std::runtime_error make_io_error(const path& file_path, const std::string& action) {
	return std::runtime_error(action + ": " + file_path.string() + ": " + std::strerror(errno));
}

n_t pread_exact(const int fd, const path& file_path, void* dst, const n_t offset, const n_t size) {
	auto* out     = reinterpret_cast<std::byte*>(dst);
	n_t   done    = 0;
	n_t   count   = 0;
	auto  cur_off = static_cast<off_t>(offset);

	while (done < size) {
		const auto chunk = static_cast<size_t>(std::min<n_t>(size - done, std::numeric_limits<ssize_t>::max()));
		const auto nread = ::pread(fd, out + done, chunk, cur_off);
		if (nread == 0) {
			throw std::runtime_error("unexpected EOF while reading: " + file_path.string());
		}
		if (nread < 0) {
			if (errno == EINTR) {
				continue;
			}
			throw make_io_error(file_path, "pread failed");
		}
		++count;
		done += static_cast<n_t>(nread);
		cur_off += static_cast<off_t>(nread);
	}
	return count;
}
#endif

} // namespace

#if defined(__linux__)
struct File::IoUringState {
	explicit IoUringState(const path& file_path) {
		constexpr uint32_t requested_entries = 64;
		io_uring_params    params {};
		ring_fd = static_cast<int>(::syscall(SYS_io_uring_setup, requested_entries, &params));
		if (ring_fd < 0) {
			// A kernel without io_uring, or a container policy denying setup,
			// can still perform synchronous positioned reads on this file.
			if (errno == ENOSYS || errno == EPERM || errno == EACCES) {
				return;
			}
			throw make_io_error(file_path, "io_uring_setup failed");
		}
		try {
			entries = params.sq_entries;
			if (entries == 0U || params.cq_entries == 0U) {
				throw std::runtime_error("io_uring_setup returned an empty queue: " + file_path.string());
			}
			sq_ring_bytes          = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
			cq_ring_bytes          = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
			const bool single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0U;
			if (single_mmap) {
				const size_t combined_bytes = std::max(sq_ring_bytes, cq_ring_bytes);
				sq_ring                     = map_ring(combined_bytes, IORING_OFF_SQ_RING, file_path);
				cq_ring                     = sq_ring;
				sq_ring_bytes               = combined_bytes;
				cq_ring_bytes               = 0U;
			} else {
				sq_ring = map_ring(sq_ring_bytes, IORING_OFF_SQ_RING, file_path);
				cq_ring = map_ring(cq_ring_bytes, IORING_OFF_CQ_RING, file_path);
			}
			sqes_bytes = params.sq_entries * sizeof(io_uring_sqe);
			sqes       = static_cast<io_uring_sqe*>(map_ring(sqes_bytes, IORING_OFF_SQES, file_path));

			auto* const sq_base = static_cast<std::byte*>(sq_ring);
			auto* const cq_base = static_cast<std::byte*>(cq_ring);
			sq_head             = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.head);
			sq_tail             = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.tail);
			sq_mask             = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.ring_mask);
			sq_entries          = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.ring_entries);
			sq_array            = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.array);
			cq_head             = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.head);
			cq_tail             = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.tail);
			cq_mask             = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.ring_mask);
			cq_entries          = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.ring_entries);
			cqes                = reinterpret_cast<io_uring_cqe*>(cq_base + params.cq_off.cqes);
			if (*sq_entries < requested_entries || *sq_entries != entries || *cq_entries < entries) {
				throw std::runtime_error("io_uring queue geometry is smaller than requested: " + file_path.string());
			}
		} catch (...) {
			cleanup();
			throw;
		}
	}

	~IoUringState() {
		cleanup();
	}

	IoUringState(const IoUringState&)            = delete;
	IoUringState& operator=(const IoUringState&) = delete;

	void read(const int fd, const path& file_path, const std::span<const FileRangeReadTarget> targets) {
		struct Pending {
			std::byte*         data      = nullptr;
			n_t                offset    = 0U;
			n_t                size      = 0U;
			n_t                completed = 0U;
			std::vector<iovec> scatter;
		};
		std::vector<Pending> pending;
		pending.reserve(targets.size());
		constexpr n_t max_read_size = std::numeric_limits<uint32_t>::max();
		for (const auto& target : targets) {
			check_position(target.offset, target.size);
			if (target.scatter.empty()) {
				if (target.size && !target.data) {
					throw std::invalid_argument("range read destination is null");
				}
				for (n_t done = 0; done < target.size;) {
					const auto size = std::min(target.size - done, max_read_size);
					pending.push_back({static_cast<std::byte*>(target.data) + done, target.offset + done, size, 0, {}});
					done += size;
				}
				continue;
			}
			Pending item {nullptr, target.offset, 0, 0, {}};
			n_t     remaining = target.size;
			for (const auto& part : target.scatter) {
				if (part.size > remaining) {
					throw std::invalid_argument("scatter size mismatch");
				}
				remaining -= part.size;
				if (part.size && !part.data) {
					throw std::invalid_argument("scatter read destination is null");
				}
				for (n_t done = 0; done < part.size;) {
					// NOLINTNEXTLINE(misc-include-cleaner): IOV_MAX is provided by <climits> on Linux.
					if (item.scatter.size() == IOV_MAX || item.size == max_read_size) {
						const auto next_offset = item.offset + item.size;
						pending.push_back(std::move(item));
						item = {nullptr, next_offset, 0, 0, {}};
					}
					const auto size = std::min(part.size - done, max_read_size - item.size);
					item.scatter.push_back({static_cast<std::byte*>(part.data) + done, static_cast<size_t>(size)});
					item.size += size;
					done += size;
				}
			}
			if (remaining != 0) {
				throw std::invalid_argument("scatter size mismatch");
			}
			if (item.size != 0) {
				pending.push_back(std::move(item));
			}
		}

		// Reuse completion storage across queue-sized submissions. Clearing the
		// entire request list for every submission made fragmented reads quadratic.
		std::vector<int32_t> completions(pending.size(), std::numeric_limits<int32_t>::min());
		try {
			for (size_t batch_begin = 0U; batch_begin < pending.size(); batch_begin += entries) {
				const size_t        batch_end = std::min(pending.size(), batch_begin + entries);
				std::vector<size_t> active;
				active.reserve(batch_end - batch_begin);
				for (size_t index = batch_begin; index < batch_end; ++index) {
					active.push_back(index);
				}
				while (!active.empty()) {
					publish(active, fd, pending, file_path);
					submit(active.size(), file_path);

					wait_and_collect(active.size(), completions, file_path);
					std::vector<size_t> retry;
					retry.reserve(active.size());
					for (const size_t index : active) {
						const int32_t result = completions[index];
						if (result == std::numeric_limits<int32_t>::min()) {
							throw std::runtime_error("io_uring omitted a submitted completion: " + file_path.string());
						}
						if (result < 0) {
							errno = -result;
							throw make_io_error(file_path, "io_uring read failed");
						}
						if (result == 0) {
							throw std::runtime_error("unexpected EOF while io_uring-reading: " + file_path.string());
						}
						auto&     item      = pending[index];
						const n_t remaining = item.size - item.completed;
						if (static_cast<n_t>(result) > remaining) {
							throw std::runtime_error("io_uring completed more bytes than requested: " +
							                         file_path.string());
						}
						item.completed += static_cast<n_t>(result);
						if (item.completed != item.size) {
							if (!item.scatter.empty()) {
								size_t consumed = static_cast<size_t>(result), first = 0;
								while (consumed >= item.scatter[first].iov_len) {
									consumed -= item.scatter[first++].iov_len;
								}
								item.scatter.erase(item.scatter.begin(),
								                   item.scatter.begin() + static_cast<std::ptrdiff_t>(first));
								item.scatter.front().iov_base =
								    static_cast<std::byte*>(item.scatter.front().iov_base) + consumed;
								item.scatter.front().iov_len -= consumed;
							}
							completions[index] = std::numeric_limits<int32_t>::min();
							retry.push_back(index);
						}
					}
					active = std::move(retry);
				}
			}
		} catch (...) {
			// No SQPOLL: after enter returns, SQ head counts exactly the consumed
			// requests. Discard unsubmitted entries and drain their predecessors
			// before destroying iovecs or releasing caller-owned buffers.
			const uint32_t submitted = load_acquire(sq_head);
			store_release(sq_tail, submitted);
			for (;;) {
				const uint32_t completed = load_acquire(cq_tail);
				store_release(cq_head, completed);
				if (completed == submitted) {
					break;
				}
				if (::syscall(SYS_io_uring_enter, ring_fd, 0U, 1U, IORING_ENTER_GETEVENTS, nullptr, 0U) < 0 &&
				    errno != EINTR) {
					// Returning while the kernel can still access these buffers is unsafe.
					std::perror("io_uring drain failed");
					std::terminate();
				}
			}
			cleanup();
			throw;
		}
	}

	uint32_t      entries       = 0U;
	int           ring_fd       = -1;
	void*         sq_ring       = MAP_FAILED;
	void*         cq_ring       = MAP_FAILED;
	io_uring_sqe* sqes          = nullptr;
	size_t        sq_ring_bytes = 0U;
	size_t        cq_ring_bytes = 0U;
	size_t        sqes_bytes    = 0U;
	uint32_t*     sq_head       = nullptr;
	uint32_t*     sq_tail       = nullptr;
	uint32_t*     sq_mask       = nullptr;
	uint32_t*     sq_entries    = nullptr;
	uint32_t*     sq_array      = nullptr;
	uint32_t*     cq_head       = nullptr;
	uint32_t*     cq_tail       = nullptr;
	uint32_t*     cq_mask       = nullptr;
	uint32_t*     cq_entries    = nullptr;
	io_uring_cqe* cqes          = nullptr;

private:
	void* map_ring(const size_t bytes, const off_t offset, const path& file_path) const {
		void* const mapped = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ring_fd, offset);
		if (mapped == MAP_FAILED) {
			throw make_io_error(file_path, "io_uring mmap failed");
		}
		return mapped;
	}

	static uint32_t load_acquire(const uint32_t* value) noexcept {
		return __atomic_load_n(value, __ATOMIC_ACQUIRE);
	}

	static void store_release(uint32_t* value, const uint32_t updated) noexcept {
		__atomic_store_n(value, updated, __ATOMIC_RELEASE);
	}

	template <typename Pending>
	void publish(const std::vector<size_t>&  active,
	             const int                   fd,
	             const std::vector<Pending>& pending,
	             const path&                 file_path) {
		const uint32_t head = load_acquire(sq_head);
		const uint32_t tail = load_acquire(sq_tail);
		if (active.size() > entries || tail - head > entries - active.size()) {
			throw std::runtime_error("io_uring submission queue has insufficient space: " + file_path.string());
		}
		for (size_t position = 0U; position < active.size(); ++position) {
			const size_t   target_index = active[position];
			const auto&    item         = pending[target_index];
			const uint32_t sqe_index    = (tail + static_cast<uint32_t>(position)) & *sq_mask;
			auto&          sqe          = sqes[sqe_index];
			std::memset(&sqe, 0, sizeof(sqe));
			sqe.opcode = item.scatter.empty() ? IORING_OP_READ : IORING_OP_READV;
			sqe.fd     = fd;
			sqe.off    = item.offset + item.completed;
			sqe.addr   = item.scatter.empty() ? reinterpret_cast<uint64_t>(item.data + item.completed)
			                                  : reinterpret_cast<uint64_t>(item.scatter.data());
			sqe.len    = static_cast<uint32_t>(item.scatter.empty() ? item.size - item.completed : item.scatter.size());
			sqe.user_data       = target_index;
			sq_array[sqe_index] = sqe_index;
		}
		store_release(sq_tail, tail + static_cast<uint32_t>(active.size()));
	}

	void submit(const size_t count, const path& file_path) const {
		size_t remaining = count;
		while (remaining != 0U) {
			const int submitted =
			    static_cast<int>(::syscall(SYS_io_uring_enter, ring_fd, remaining, 0U, 0U, nullptr, 0U));
			if (submitted < 0) {
				if (errno == EINTR) {
					continue;
				}
				throw make_io_error(file_path, "io_uring submission failed");
			}
			if (submitted == 0 || static_cast<size_t>(submitted) > remaining) {
				throw std::runtime_error("io_uring made invalid submission progress: " + file_path.string());
			}
			remaining -= static_cast<size_t>(submitted);
		}
	}

	void wait_and_collect(const size_t expected, std::vector<int32_t>& completions, const path& file_path) const {
		size_t observed = 0U;
		while (observed < expected) {
			uint32_t       head = load_acquire(cq_head);
			const uint32_t tail = load_acquire(cq_tail);
			while (head != tail && observed < expected) {
				const auto& cqe = cqes[head & *cq_mask];
				if (cqe.user_data >= completions.size() ||
				    completions[cqe.user_data] != std::numeric_limits<int32_t>::min()) {
					throw std::runtime_error("io_uring returned an invalid or duplicate completion: " +
					                         file_path.string());
				}
				completions[cqe.user_data] = cqe.res;
				++head;
				++observed;
			}
			store_release(cq_head, head);
			if (observed == expected) {
				break;
			}
			const int ready = static_cast<int>(
			    ::syscall(SYS_io_uring_enter, ring_fd, 0U, expected - observed, IORING_ENTER_GETEVENTS, nullptr, 0U));
			if (ready < 0) {
				if (errno == EINTR) {
					continue;
				}
				throw make_io_error(file_path, "io_uring completion wait failed");
			}
		}
	}

	void cleanup() noexcept {
		if (sqes != nullptr && sqes != MAP_FAILED) {
			::munmap(sqes, sqes_bytes);
			sqes = nullptr;
		}
		if (cq_ring != MAP_FAILED && cq_ring != sq_ring) {
			::munmap(cq_ring, cq_ring_bytes);
		}
		cq_ring = MAP_FAILED;
		if (sq_ring != MAP_FAILED) {
			::munmap(sq_ring, sq_ring_bytes);
			sq_ring = MAP_FAILED;
		}
		if (ring_fd >= 0) {
			::close(ring_fd);
			ring_fd = -1;
		}
	}
};
#endif

File::File(const path& path) // NOLINT
    : m_path(path) {
}

File::~File() {
	close_read_handle();
}

void File::CloseOutput() {
	if (m_of_stream) {
		auto stream = std::move(m_of_stream);
		stream->close();
		if (!*stream) {
			throw std::runtime_error("close failed: " + m_path.string());
		}
	}
}

void File::Write(const Buf& buf) {
	if (m_of_stream == nullptr) {
		m_of_stream = make_unique<std::ofstream>(FileSystem::open_w(m_path));
	}
	//
	m_of_stream->write(reinterpret_cast<char*>(buf.data()), static_cast<int64_t>(buf.Size()));
	if (!*m_of_stream) {
		throw std::runtime_error("write failed: " + m_path.string());
	}
	close_read_handle();
}

void File::Read(Buf& buf) {
	ReadRange(buf, 0, Size());
}

void File::ReadRange(Buf& buf, const n_t offset, const n_t size) {
	if (size > buf.Capacity()) {
		throw std::length_error("range exceeds destination capacity");
	}
	ReadRange(buf.mutable_data(), offset, size);
}

void File::ReadRange(void* dst, const n_t offset, const n_t size) {
	ReadSource(*this).ReadRange(dst, offset, size);
}

void File::ReadRangeUnchecked(void* dst, const n_t offset, const n_t size) {
	check_position(offset, size);
	if (size == 0) {
		return;
	}
	if (!dst) {
		throw std::invalid_argument("range read destination is null");
	}
#if defined(_WIN32)
	std::lock_guard lock(m_read_mutex);
	if (!m_if_stream) {
		m_if_stream = make_unique<std::ifstream>(FileSystem::open_r_binary(m_path));
	}
	auto& stream = *m_if_stream;
	stream.clear();
	stream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
	if (!stream) {
		throw std::runtime_error("seek failed while reading: " + m_path.string());
	}
	stream.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(size));
	if (!stream) {
		throw std::runtime_error("read failed: " + m_path.string());
	}
#else
	open_read_handle();
	pread_exact(m_fd, m_path, dst, offset, size);
#endif
}

bool File::ReadRangesUnchecked(const std::span<const FileRangeReadTarget> targets) {
#if defined(__linux__)
	if (std::any_of(targets.begin(), targets.end(), [](const auto& target) { return target.size != 0; })) {
		open_read_handle();
		std::lock_guard lock(m_read_mutex);
		if (!m_io_uring) {
			m_io_uring = make_unique<IoUringState>(m_path);
		}
		if (m_io_uring->ring_fd >= 0) {
			try {
				m_io_uring->read(m_fd, m_path, targets);
			} catch (...) {
				m_io_uring.reset();
				throw;
			}
			return true;
		}
	}
#endif
	for (const auto& target : targets) {
		if (target.scatter.empty()) {
			ReadRangeUnchecked(target.data, target.offset, target.size);
			continue;
		}
		n_t remaining = target.size;
		for (const auto& part : target.scatter) {
			if (part.size > remaining) {
				throw std::invalid_argument("scatter size mismatch");
			}
			remaining -= part.size;
		}
		if (remaining != 0) {
			throw std::invalid_argument("scatter size mismatch");
		}
		ReadScatterUnchecked(target.scatter, target.offset);
	}
	return false;
}

n_t File::ReadScatterUnchecked(const std::span<const FileScatterReadTarget> targets, const n_t offset) {
	n_t end = offset;
	for (const auto& part : targets) {
		check_position(end, part.size);
		if (part.size && !part.data) {
			throw std::invalid_argument("scatter read destination is null");
		}
		end += part.size;
	}
	if (end == offset) {
		return 0;
	}
#if !defined(FLS_HAVE_PREADV)

	n_t current_offset = offset;
	n_t read_count     = 0;
	for (const auto& target : targets) {
		if (target.size == 0) {
			continue;
		}
#if defined(_WIN32)
		ReadRangeUnchecked(target.data, current_offset, target.size);
		++read_count;
#else
		open_read_handle();
		read_count += pread_exact(m_fd, m_path, target.data, current_offset, target.size);
#endif
		current_offset += target.size;
	}
	return read_count;
#else
	open_read_handle();
	const auto         configured_iov_max = ::sysconf(_SC_IOV_MAX);
	const size_t       iov_max            = configured_iov_max > 0 ? static_cast<size_t>(configured_iov_max) : 16U;
	n_t                current_offset     = offset;
	n_t                read_count         = 0;
	std::vector<iovec> iovecs; // NOLINT(misc-include-cleaner): POSIX declares iovec in <sys/uio.h>.
	iovecs.reserve(std::min(iov_max, targets.size()));
	n_t batch_bytes = 0;

	const auto flush = [&]() {
		if (iovecs.empty()) {
			return;
		}
		size_t first = 0;
		while (first < iovecs.size()) {
			const auto nread = ::preadv(m_fd,
			                            iovecs.data() + first,
			                            static_cast<int>(iovecs.size() - first),
			                            static_cast<off_t>(current_offset));
			if (nread == 0) {
				throw std::runtime_error("unexpected EOF while scatter-reading: " + m_path.string());
			}
			if (nread < 0) {
				if (errno == EINTR) {
					continue;
				}
				throw make_io_error(m_path, "preadv failed");
			}
			++read_count;
			current_offset += static_cast<n_t>(nread);
			auto consumed = static_cast<size_t>(nread);
			while (first < iovecs.size() && consumed >= iovecs[first].iov_len) {
				consumed -= iovecs[first].iov_len;
				++first;
			}
			if (consumed != 0U) {
				auto* const bytes      = static_cast<std::byte*>(iovecs[first].iov_base);
				iovecs[first].iov_base = bytes + consumed;
				iovecs[first].iov_len -= consumed;
			}
		}
		iovecs.clear();
		batch_bytes = 0;
	};

	for (const auto& target : targets) {
		if (target.size == 0) {
			continue;
		}
		if (iovecs.size() == iov_max ||
		    target.size > static_cast<n_t>(std::numeric_limits<ssize_t>::max()) - batch_bytes) {
			flush();
		}
		batch_bytes += target.size;
		iovecs.push_back(iovec {target.data, static_cast<size_t>(target.size)});
	}
	flush();
	return read_count;
#endif
}

n_t File::Size() const {
	if (!exists(m_path)) {
		throw std::runtime_error("File does not exist");
	}
	return static_cast<n_t>(fs::file_size(m_path));
}

void File::Append(const Buf& buf) {
	close_read_handle();
	if (m_of_stream == nullptr) {
		// Open file in append mode
		m_of_stream = std::make_unique<std::ofstream>(m_path, std::ios::binary | std::ios::app);
	}
	m_of_stream->write(reinterpret_cast<char*>(buf.data()), static_cast<int64_t>(buf.Size()));
	if (!*m_of_stream) {
		throw std::runtime_error("append failed: " + m_path.string());
	}
}

void File::Append(const char* pointer, n_t size) {
	close_read_handle();
	if (m_of_stream == nullptr) {
		// Open file in append mode
		m_of_stream = std::make_unique<std::ofstream>(m_path, std::ios::binary | std::ios::app);
	}
	m_of_stream->write(pointer, static_cast<int64_t>(size));
	if (!*m_of_stream) {
		throw std::runtime_error("append failed: " + m_path.string());
	}
}

/*--------------------------------------------------------------------------------------------------------------------*\
 * STATIC
\*--------------------------------------------------------------------------------------------------------------------*/
string File::read(const path& file_path) {
	std::ifstream     json_stream = FileSystem::open_r(file_path);
	std::stringstream buffer;
	buffer << json_stream.rdbuf();
	return buffer.str();
}

void File::write(const path& dir_path, const string& dump) {
	auto file = FileSystem::open_w(dir_path);

	file << dump;

	FileSystem::close(file);
	if (!file) {
		throw std::runtime_error("write failed: " + dir_path.string());
	}
}

void File::append(const path& dir_path, const string& dump) {
	auto file = FileSystem::opend_app(dir_path);

	file << dump;

	FileSystem::close(file);
}

#if !defined(_WIN32)
void File::open_read_handle() {
	std::lock_guard<std::mutex> lock(m_read_mutex);
	if (m_fd >= 0) {
		return;
	}

	m_fd = ::open(m_path.c_str(), O_RDONLY);
	if (m_fd < 0) {
		throw make_io_error(m_path, "open failed");
	}
}
#endif

void File::close_read_handle() {
	std::lock_guard lock(m_read_mutex);
#if defined(__linux__)
	m_io_uring.reset();
#endif
#if defined(_WIN32)
	m_if_stream.reset();
#else
	if (m_fd >= 0) {
		::close(m_fd);
		m_fd = -1;
	}
#endif
}
} // namespace fastlanes
