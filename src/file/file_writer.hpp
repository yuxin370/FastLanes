// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/file/file_writer.hpp
// ────────────────────────────────────────────────────────
#ifndef FLS_FILE_FILE_WRITER_HPP
#define FLS_FILE_FILE_WRITER_HPP

#include "fls/common/alias.hpp"

namespace fastlanes {
class File;
class FileFooter;
struct TableDescriptorT;

// Write through an open handle. The caller owns the file and checks CloseOutput().
namespace file_writer {
void append_header(File& file, fls_bool inline_footer);
void append_footer(File& file, const FileFooter& footer);
n_t  append_descriptor(File& file, const TableDescriptorT& descriptor);
void append_json(File& file, const TableDescriptorT& descriptor);
} // namespace file_writer
} // namespace fastlanes

#endif // FLS_FILE_FILE_WRITER_HPP
