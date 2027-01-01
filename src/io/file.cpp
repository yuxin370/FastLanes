// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/io/file.cpp
// ────────────────────────────────────────────────────────
#include "fls/io/file.hpp"
#include "fls/common/alias.hpp"
#include "fls/common/assert.hpp"
#include "fls/cor/lyt/buf.hpp"
#include "fls/std/filesystem.hpp"
#include "fls/std/string.hpp"
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <system_error>
#include <cstdint>    // for int64_t
#include <filesystem> // for std::filesystem::file_size, std::filesystem::exists
#include <fstream>    // for std::ifstream, std::ofstream
#include <ios>        // for std::ios, std::streamoff, std::streamsize
#include <memory>     // for std::make_unique
#include <sstream>
#include <stdexcept> // for std::runtime_error
#include <utility>

namespace fastlanes {

File::File(const path& path) // NOLINT
    : m_path(path) {
}

File::~File() {
	if (m_output) {
		std::fclose(m_output);
	}
	if (m_if_stream) {
		FileSystem::close(*m_if_stream);
	}
}

void File::open_output(const char* mode) {
#if defined(_WIN32)
	const std::wstring wide_mode(mode, mode + std::strlen(mode));
	const int          error = _wfopen_s(&m_output, m_path.c_str(), wide_mode.c_str());
#else
	m_output            = std::fopen(m_path.c_str(), mode);
	const int error     = m_output ? 0 : errno;
#endif
	if (error != 0) {
		throw std::system_error(error, std::generic_category(), m_path.string());
	}
}

void File::CloseOutput() {
	if (m_output && std::fclose(std::exchange(m_output, nullptr)) != 0) {
		throw std::runtime_error("close failed: " + m_path.string());
	}
}

void File::Write(const Buf& buf) {
	if (!m_output) {
		open_output("w");
	}
	Append(buf);
}

void File::Read(Buf& buf) {
	if (m_if_stream == nullptr) {
		m_if_stream = make_unique<std::ifstream>(FileSystem::open_r_binary(m_path));
	}

	auto file_size = fs::file_size(m_path);
	FLS_ASSERT_LE(file_size, buf.Capacity())

	m_if_stream->read(reinterpret_cast<char*>(buf.mutable_data()), static_cast<int64_t>(file_size));
}

void File::ReadRange(Buf& buf, const n_t offset, const n_t size) {
	if (m_if_stream == nullptr) {
		m_if_stream = make_unique<std::ifstream>(FileSystem::open_r_binary(m_path));
	}

	[[maybe_unused]] auto file_size = fs::file_size(m_path);
	FLS_ASSERT_LE(offset + size, file_size);
	FLS_ASSERT_LE(size, buf.Capacity());

	m_if_stream->seekg(static_cast<std::streamoff>(offset), std::ios::beg);
	m_if_stream->read(reinterpret_cast<char*>(buf.mutable_data()), static_cast<std::streamsize>(size));
}

n_t File::Size() const {
	if (!exists(m_path)) {
		throw std::runtime_error("File does not exist");
	}
	return static_cast<n_t>(std::filesystem::file_size(m_path));
}

void File::Append(const Buf& buf) {
	Append(reinterpret_cast<const char*>(buf.data()), buf.Size());
}

void File::Append(const char* pointer, n_t size) {
	if (!m_output) {
		open_output("ab");
	}
	if (size && (std::fwrite(pointer, 1, size, m_output) != size || std::ferror(m_output))) {
		throw std::runtime_error("write failed: " + m_path.string());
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

} // namespace fastlanes
