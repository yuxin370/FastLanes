// CPU preparation for the paper's matched compressed/raw-int16 transfer control.
#include "fls/connection.hpp"
#include "fls/file/file_footer.hpp"
#include "fls/footer/table_descriptor.hpp"
#include "fls/io/file.hpp"
#include "fls/json/nlohmann/json.hpp"
#include "fls/table/memory_table.hpp"
#include "format/descriptor_slice.hpp"
#include "format/read_columns.hpp"
#include "jpeg/jpeg_dct_container.hpp"
#include "jpeg/jpeg_dct_shard_reader.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
fastlanes::TableDescriptorHandle descriptor(const std::filesystem::path& path) {
	fastlanes::File       file(path);
	fastlanes::FileFooter footer {};
	if (!fastlanes::FileFooter::Load(footer, file).success) {
		throw std::runtime_error("cannot read FLS footer: " + path.string());
	}
	return fastlens::format::descriptor_slice(file, footer.table_descriptor_offset, footer.table_descriptor_size, true);
}
} // namespace

int main(int argc, char** argv) try {
	if (argc == 2 && std::string_view(argv[1]) == "--help") {
		std::cout
		    << "Usage: fastlens_raw_dct_control MANIFEST SOURCE_ID OUTPUT NEW_ID FIRST_IMAGE SOURCE_SHA256 raw|copy\n";
		return 0;
	}
	if (argc != 8) {
		throw std::runtime_error("expected MANIFEST SOURCE_ID OUTPUT NEW_ID FIRST_IMAGE SOURCE_SHA256 raw|copy");
	}
	namespace jpeg   = fastlens::jpeg;
	namespace detail = fastlens::jpeg::detail;
	const std::filesystem::path manifest_path(argv[1]), output(argv[3]);
	auto                        manifest = detail::read_container_manifest(manifest_path);
	auto                        entry    = manifest.shards.at(std::stoul(argv[2]));
	const auto                  source   = manifest_path.parent_path() / entry.fls_file_name;
	if (std::filesystem::exists(output)) {
		throw std::runtime_error("refusing to replace output: " + output.string());
	}
	entry.shard_id                 = static_cast<uint32_t>(std::stoul(argv[4]));
	entry.first_global_image_index = std::stoull(argv[5]);
	entry.payload_crc64            = 0;
	const std::string digest(argv[6]);
	if (digest.size() != 64)
		throw std::runtime_error("expected source-order SHA256");
	for (size_t i = 0; i < 32; ++i)
		manifest.source_order_sha256[i] = static_cast<uint8_t>(std::stoul(digest.substr(2 * i, 2), nullptr, 16));
	const auto metadata    = detail::read_container_metadata(source);
	const auto directory   = detail::read_container_directory(source);
	const auto jpeg_header = detail::read_container_region(source, {directory.sections[2].offset, 12});
	const jpeg::JpegDctMetadataWriterOptions options {static_cast<jpeg::JpegMetadataProfile>(jpeg_header[10])};
	const auto                               publish = [&] {
        detail::append_partition_container(output, manifest, entry, metadata, options);
	};
	if (std::string_view(argv[7]) == "copy") {
		std::filesystem::copy_file(source, output);
		std::filesystem::resize_file(output, directory.sections[0].size);
		publish();
		return 0;
	}
	if (std::string_view(argv[7]) != "raw")
		throw std::runtime_error("mode must be raw or copy");
	const auto  input  = descriptor(source);
	const auto* groups = input->m_rowgroup_descriptors();
	if (groups->size() == 0U) {
		throw std::runtime_error("source has no rowgroups");
	}
	std::array<std::vector<int16_t>, 64>                       columns;
	std::vector<fastlanes::n_t>                                rows;
	fastlens::jpeg::detail::JpegDctSelectedVectorProfileReader reader(source);
	for (uint32_t group = 0U; group < groups->size(); ++group) {
		const auto* record = groups->Get(group);
		if (record->m_column_descriptors()->size() != columns.size()) {
			throw std::runtime_error("raw control requires exactly 64 int16 DCT columns");
		}
		const auto start = columns.front().size();
		reader.AppendFullRowgroup(group, columns);
		rows.push_back(record->m_n_tuples());
		for (auto& column : columns) {
			column.resize(start + static_cast<size_t>(record->m_n_tuples()));
		}
	}
	std::array<fastlanes::MemoryColumn, 64> inputs;
	for (size_t column = 0U; column < columns.size(); ++column) {
		inputs[column].name =
		    groups->Get(0U)->m_column_descriptors()->Get(static_cast<flatbuffers::uoffset_t>(column))->name()->str();
		inputs[column].data = std::span<const int16_t>(columns[column]);
	}
	fastlanes::Connection writer;
	writer.force_schema(
	    fastlanes::vector<fastlanes::OperatorToken>(columns.size(), fastlanes::OperatorToken::EXP_UNCOMPRESSED_I16));
	fastlens::format::read_columns(writer, inputs, manifest.rowgroup_vectors, rows);
	writer.inline_footer();
	writer.to_fls(output);
	const auto encoded = descriptor(output);
	if (encoded->m_rowgroup_descriptors()->size() != groups->size()) {
		throw std::runtime_error("raw control changed rowgroup count");
	}
	fastlens::jpeg::detail::JpegDctSelectedVectorProfileReader check(output);
	size_t                                                     offset = 0U;
	for (uint32_t group = 0U; group < groups->size(); ++group) {
		const auto* before = groups->Get(group);
		const auto* after  = encoded->m_rowgroup_descriptors()->Get(group);
		if (before->m_n_tuples() != after->m_n_tuples() || before->m_n_vec() != after->m_n_vec()) {
			throw std::runtime_error("raw control changed rowgroup geometry");
		}
		std::array<std::vector<int16_t>, 64> decoded;
		check.AppendFullRowgroup(group, decoded);
		const auto count = static_cast<size_t>(rows[group]);
		for (size_t column = 0U; column < columns.size(); ++column) {
			if (!std::equal(
			        decoded[column].begin(), decoded[column].begin() + count, columns[column].begin() + offset)) {
				throw std::runtime_error("raw control changed DCT coefficients");
			}
		}
		offset += count;
	}
	publish();
	std::cout << nlohmann::json({{"source", source.string()},
	                             {"destination", output.string()},
	                             {"coefficients_and_rowgroups_exact", true},
	                             {"rowgroups", rows.size()}})
	                 .dump()
	          << '\n';
	return 0;
} catch (const std::exception& error) {
	std::cerr << "raw DCT control: " << error.what() << '\n';
	return 1;
}
