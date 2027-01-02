// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/flatbuffers/flatbuffers.cpp
// ────────────────────────────────────────────────────────
#include "fls/flatbuffers/flatbuffers.hpp"
#include "../file/file_writer.hpp"
#include "flatbuffers/flatbuffer_builder.h"
#include "fls/common/alias.hpp"
#include "fls/connection.hpp"
#include "fls/footer/table_descriptor_generated.h"
#include "fls/io/file.hpp"
#include <filesystem>

namespace fastlanes {

n_t FlatBuffers::Write(const Connection&            conn,
                       const std::filesystem::path& file_path,
                       TableDescriptorT&            table_descriptor) {
	const auto inlined = conn.is_footer_inlined();
	File       file(inlined ? file_path : file_path.parent_path() / FOOTER_NAME);
	if (!inlined) {
		file.open_output("wb");
	}
	const auto size = file_writer::append_descriptor(file, table_descriptor);
	file.CloseOutput();
	return size;
}

n_t file_writer::append_descriptor(File& file, const TableDescriptorT& table_descriptor) {
	// build the FlatBuffer in memory
	flatbuffers::FlatBufferBuilder builder(1024);
	auto                           tbl_off = TableDescriptor::Pack(builder, &table_descriptor);
	builder.Finish(tbl_off);

	file.Append(reinterpret_cast<const char*>(builder.GetBufferPointer()), builder.GetSize());
	return builder.GetSize();
}

} // namespace fastlanes
