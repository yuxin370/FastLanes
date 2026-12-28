// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/include/fls/flatbuffers/flatbuffers.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_FLATBUFFER_FLATBUFFER_HPP
#define FLS_FLATBUFFER_FLATBUFFER_HPP

#include "fls/common/common.hpp"
#include "fls/std/filesystem.hpp"

namespace fastlanes {
/*--------------------------------------------------------------------------------------------------------------------*/
struct TableDescriptorT;
class Connection;
class File;
/*--------------------------------------------------------------------------------------------------------------------*/
/*--------------------------------------------------------------------------------------------------------------------*\
 * FLATBUFFERS
\*--------------------------------------------------------------------------------------------------------------------*/
class FlatBuffers {
public:
	static constexpr auto FOOTER_NAME = "table_descriptor.fbb";
	static n_t Write(const Connection& connection, const path& file_path, TableDescriptorT& table_descriptor);

private:
	friend class Connection;
	static n_t Append(File& file, const TableDescriptorT& table_descriptor);
};

/// write the footer or profiling as json file

} // namespace fastlanes

#endif // FLS_FLATBUFFER_FLATBUFFER_HPP
