// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/file/file_header.cpp
// ────────────────────────────────────────────────────────
#include "fls/file/file_header.hpp"
#include "file_writer.hpp"
#include "fls/common/alias.hpp"
#include "fls/common/status.hpp"
#include "fls/connection.hpp"
#include "fls/file/file_footer.hpp"
#include "fls/info.hpp"
#include "fls/io/file.hpp"
#include "fls/io/read_source.hpp"
#include "fls/std/filesystem.hpp"
#include <algorithm>

namespace fastlanes {

void FileHeader::Write(const Connection& connection, const path& file_path) {
	File file(file_path);
	file_writer::append_header(file, connection.is_footer_inlined());
	file.CloseOutput();
}

void file_writer::append_header(File& file, fls_bool inline_footer) {
	FileHeader file_header {};

	file_header.magic_bytes            = Info::get_magic_bytes();
	file_header.version                = Info::get_version_bytes();
	file_header.settings.inline_footer = inline_footer;

	file.Append(reinterpret_cast<const char*>(&file_header), sizeof(file_header));
}

Status FileHeader::Load(FileHeader& file_header, const path& file_path) {
	File file(file_path);
	return Load(file_header, file);
}

Status FileHeader::Load(FileHeader& file_header, const ReadSource& source) {
	if (const auto file_size = source.Size(); file_size < sizeof(FileHeader) + sizeof(FileFooter)) {
		return Status::Error(Status::ErrorCode::ERR_1_SMALL_FILE_SIZE);
	}
	source.ReadRange(&file_header, 0, sizeof(FileHeader));
	return file_header.Validate();
}

Status FileHeader::Validate() const {
	if (magic_bytes != Info::get_magic_bytes()) {
		return Status::Error(Status::ErrorCode::ERR_5_INVALID_MAGIC_BYTES);
	}
	constexpr auto versions = Info::get_all_versions();
	if (std::find(versions.begin(), versions.end(), version) == versions.end()) {
		return Status::Error(Status::ErrorCode::ERR_6_INVALID_VERSION_BYTES);
	}
	return Status::Ok();
}
} // namespace fastlanes
