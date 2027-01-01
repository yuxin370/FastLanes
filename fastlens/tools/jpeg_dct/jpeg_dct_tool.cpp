#include "fastlens/jpeg_dct_diagnostics.hpp"
#include "fastlens/jpeg_dct_storage.hpp"
#include "fastlens/profiles/rgbnomore.hpp"
#include "fls/connection.hpp"
#include "fls/expression/rpn.hpp"
#include "fls/file/file_footer.hpp"
#include "fls/file/file_header.hpp"
#include "fls/footer/table_descriptor.hpp"
#include "fls/footer/table_descriptor_generated.h"
#include "fls/io/file.hpp"
#include "fls/table/memory_table.hpp"
#include "format/compact_descriptor_v3.hpp"
#include "jpeg/jpeg_dct_exact_verifier.hpp"
#include "jpeg/jpeg_dct_expression_validation.hpp"
#include "jpeg/jpeg_dct_metadata.hpp"
#include "jpeg/jpeg_dct_shard_reader.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

struct Options {
	std::filesystem::path                 output_dir;
	std::filesystem::path                 verify_manifest;
	std::filesystem::path                 inspect_crop_manifest;
	std::filesystem::path                 benchmark_rowgroup_read_source;
	std::filesystem::path                 input_list;
	std::vector<std::filesystem::path>    inputs;
	fastlens::jpeg::JpegMetadataProfile       metadata_profile = fastlens::jpeg::JpegMetadataProfile::kDctDatasetOnly;
	fastlens::jpeg::JpegDctShardPreset        shard_preset     = fastlens::jpeg::JpegDctShardPreset::kBalanced;
	fastlens::jpeg::JpegDctPhysicalLayout     physical_layout  = fastlens::jpeg::JpegDctPhysicalLayout::kSpatialMajorImageMinor;
	size_t                                shard_images     = 8192;
	uint32_t                              rowgroup_vectors = 128;
	uint32_t                              rowgroups_per_shard           = 256;
	size_t                                threads                       = 1;
	size_t                                layout_threads                = 1;
	size_t                                shard_decode_threads          = 1;
	size_t                                shard_workers                 = 1;
	size_t                                encoding_workers_per_shard    = 1;
	size_t                                verify_workers                = 1;
	bool                                  shard_mode                    = false;
	bool                                  threads_specified             = false;
	bool                                  layout_threads_specified      = false;
	bool                                  shard_decode_threads_specified = false;
	bool                                  encoding_workers_per_shard_specified = false;
	bool                                  metadata_profile_specified    = false;
	bool                                  shard_images_specified        = false;
	bool                                  rowgroup_vectors_specified    = false;
	bool                                  rowgroups_per_shard_specified = false;
	bool                                  physical_layout_specified      = false;
	bool                                  verify_mode                    = false;
	bool                                  inspect_encodings_mode          = false;
	bool                                  inspect_crop_plan_mode           = false;
	bool                                  benchmark_rowgroup_read_mode       = false;
	size_t                                benchmark_repeats                  = 5U;
	uint32_t                              verify_image_index             = 0;
	bool                                  verify_image_index_specified   = false;
};

void print_usage(const char* prog) {
	std::cerr << "Usage:\n  " << prog
	          << " --shard --out-dir STORE [--metadata-profile dct|reconstruct|preserve]"
	             " [--preset crop-latency|balanced|throughput] [--shard-images N]"
	             " [--physical-layout spatial-major|image-major]"
	             " [--rowgroup-vectors N] [--rowgroups-per-shard N] [--threads N]"
	             " [--layout-threads N] [--shard-decode-threads N] [--shard-workers N]"
	             " [--encoding-workers-per-shard N] (input_dir | --input-list ordered_paths.txt)\n"
	          << "  " << prog
	          << " --verify-manifest manifest.bin [--verify-workers N] (input_dir | --input-list paths.txt)\n"
	          << "  " << prog << " --inspect-encodings partition.container\n"
	          << "  " << prog << " --inspect-crop-plan manifest.bin [--image-index N]\n"
	          << "  " << prog << " --benchmark-rowgroup-read partition.container [--repeats N]\n"
	          << "Writes release v1 manifest.bin and partitions/NNNNNN.container.\n";
}

int verify_manifest_image(const std::filesystem::path& manifest_path,
                          const uint32_t               image_index,
                          const std::filesystem::path& source_path) {
	using BlockKey = std::tuple<uint32_t, uint32_t, uint32_t>;
	using BlockMap = std::map<BlockKey, fastlens::jpeg::JpegDctCoefficientRow>;

	const auto source_table = fastlens::jpeg::read_jpeg_dct_file(source_path);
	BlockMap   expected;
	for (const auto& group : source_table.metadata.block_group_index) {
		for (uint32_t row_offset = 0; row_offset < group.row_count; ++row_offset) {
			const auto row = static_cast<size_t>(group.row_start + row_offset);
			if (row >= source_table.row_count) {
				throw std::runtime_error("source JPEG block-group row is outside the coefficient table");
			}
			fastlens::jpeg::JpegDctCoefficientRow coefficients {};
			for (size_t coefficient = 0; coefficient < coefficients.size(); ++coefficient) {
				coefficients[coefficient] = source_table.columns[coefficient].at(row);
			}
			const BlockKey key {group.semantic_slot_id, group.block_y, group.block_x};
			if (!expected.emplace(key, coefficients).second) {
				throw std::runtime_error("source JPEG contains a duplicate component/block coordinate");
			}
		}
	}

	fastlens::jpeg::JpegDctShardDatasetReader reader(manifest_path);
	if (image_index >= reader.image_count()) {
		throw std::runtime_error("--image-index is outside the manifest image range");
	}
	const auto materialized = reader.MaterializeImageDct(image_index);
	BlockMap   actual;
	for (const auto& block : materialized.blocks) {
		const BlockKey key {block.semantic_slot_id, block.block_y, block.block_x};
		if (!actual.emplace(key, block.coefficients).second) {
			throw std::runtime_error("manifest image contains a duplicate component/block coordinate");
		}
	}

	size_t                 missing_blocks          = 0;
	size_t                 extra_blocks            = 0;
	size_t                 coefficient_mismatches  = 0;
	int                    max_abs_difference      = 0;
	bool                   have_first_mismatch     = false;
	BlockKey               first_mismatch_key {};
	size_t                 first_mismatch_coeff    = 0;
	int16_t                first_mismatch_expected = 0;
	int16_t                first_mismatch_actual   = 0;
	for (const auto& [key, expected_coefficients] : expected) {
		const auto actual_it = actual.find(key);
		if (actual_it == actual.end()) {
			++missing_blocks;
			continue;
		}
		for (size_t coefficient = 0; coefficient < expected_coefficients.size(); ++coefficient) {
			const auto expected_value = expected_coefficients[coefficient];
			const auto actual_value   = actual_it->second[coefficient];
			if (expected_value == actual_value) {
				continue;
			}
			++coefficient_mismatches;
			const auto difference = std::abs(static_cast<int>(expected_value) - static_cast<int>(actual_value));
			max_abs_difference     = std::max(max_abs_difference, difference);
			if (!have_first_mismatch) {
				have_first_mismatch     = true;
				first_mismatch_key      = key;
				first_mismatch_coeff    = coefficient;
				first_mismatch_expected = expected_value;
				first_mismatch_actual   = actual_value;
			}
		}
	}
	for (const auto& [key, coefficients] : actual) {
		(void)coefficients;
		if (!expected.contains(key)) {
			++extra_blocks;
		}
	}

	const bool exact = missing_blocks == 0 && extra_blocks == 0 && coefficient_mismatches == 0;
	std::cout << "manifest: " << manifest_path << '\n'
	          << "image_index: " << image_index << '\n'
	          << "source: " << source_path << '\n'
	          << "expected_blocks: " << expected.size() << '\n'
	          << "actual_blocks: " << actual.size() << '\n'
	          << "missing_blocks: " << missing_blocks << '\n'
	          << "extra_blocks: " << extra_blocks << '\n'
	          << "coefficient_mismatches: " << coefficient_mismatches << '\n'
	          << "max_abs_difference: " << max_abs_difference << '\n';
	if (have_first_mismatch) {
		const auto [component, block_y, block_x] = first_mismatch_key;
		std::cout << "first_mismatch: component=" << component << " block_y=" << block_y << " block_x=" << block_x
		          << " coefficient=" << first_mismatch_coeff << " expected=" << first_mismatch_expected
		          << " actual=" << first_mismatch_actual << '\n';
	}
	std::cout << "exact: " << (exact ? "true" : "false") << '\n';
	return exact ? 0 : 3;
}

int verify_manifest_dataset(const std::filesystem::path&              manifest_path,
                            const std::vector<std::filesystem::path>& source_paths,
                            const size_t                              verify_workers) {
	const auto result = fastlens::jpeg::verify_jpeg_dct_manifest_exact(manifest_path, source_paths, verify_workers);
	std::cout << "manifest: " << manifest_path << '\n'
	          << "source_images: " << result.source_images << '\n'
	          << "expected_blocks: " << result.expected_blocks << '\n'
	          << "actual_blocks: " << result.actual_blocks << '\n'
	          << "missing_blocks: " << result.missing_blocks << '\n'
	          << "extra_blocks: " << result.extra_blocks << '\n'
	          << "coefficient_mismatches: " << result.coefficient_mismatches << '\n'
	          << "max_abs_difference: " << result.max_abs_difference << '\n';
	if (result.first_mismatch.present) {
		const auto& mismatch = result.first_mismatch;
		std::cout << "first_mismatch: image=" << mismatch.global_image_index
		          << " component=" << mismatch.semantic_slot_id << " block_y=" << mismatch.block_y
		          << " block_x=" << mismatch.block_x << " coefficient=" << mismatch.coefficient
		          << " expected=" << mismatch.expected << " actual=" << mismatch.actual << '\n';
	}
	std::cout << "exact: " << (result.exact() ? "true" : "false") << '\n';
	return result.exact() ? 0 : 3;
}

bool is_jpeg_path(const std::filesystem::path& path) {
	auto ext = path.extension().string();
	std::transform(ext.begin(), ext.end(), ext.begin(), [](const unsigned char ch) {
		return static_cast<char>(std::tolower(ch));
	});
	return ext == ".jpg" || ext == ".jpeg" || ext == ".jpe";
}

std::vector<std::filesystem::path> expand_inputs(const std::vector<std::filesystem::path>& inputs) {
	std::vector<std::filesystem::path> expanded;
	for (const auto& input : inputs) {
		if (std::filesystem::is_directory(input)) {
			for (const auto& entry : std::filesystem::recursive_directory_iterator(input)) {
				if (entry.is_regular_file() && is_jpeg_path(entry.path())) {
					expanded.push_back(entry.path());
				}
			}
			continue;
		}
		expanded.push_back(input);
	}

	std::sort(expanded.begin(), expanded.end());
	if (expanded.empty()) {
		throw std::runtime_error("no JPEG files found in input path(s)");
	}
	return expanded;
}

std::vector<std::filesystem::path> read_ordered_input_list(const std::filesystem::path& input_list) {
	std::ifstream stream(input_list);
	if (!stream) {
		throw std::runtime_error("failed to open --input-list: " + input_list.string());
	}

	std::vector<std::filesystem::path> ordered;
	std::string                        line;
	size_t                             line_number = 0;
	while (std::getline(stream, line)) {
		++line_number;
		if (!line.empty() && line.back() == '\r') {
			line.pop_back();
		}
		if (line.empty()) {
			continue;
		}
		const std::filesystem::path path(line);
		if (!std::filesystem::is_regular_file(path) || !is_jpeg_path(path)) {
			throw std::runtime_error("--input-list line " + std::to_string(line_number) +
			                         " is not a readable JPEG file: " + line);
		}
		ordered.push_back(path);
	}
	if (ordered.empty()) {
		throw std::runtime_error("--input-list contains no JPEG files: " + input_list.string());
	}
	return ordered;
}

uint32_t parse_u32_arg(const std::string_view name, const char* value) {
	const auto parsed = std::stoull(value);
	if (parsed > std::numeric_limits<uint32_t>::max()) {
		throw std::runtime_error(std::string(name) + " is outside uint32_t range");
	}
	return static_cast<uint32_t>(parsed);
}

size_t parse_size_arg(const std::string_view name, const char* value) {
	const auto parsed = std::stoull(value);
	if (parsed > std::numeric_limits<size_t>::max()) {
		throw std::runtime_error(std::string(name) + " is outside size_t range");
	}
	return static_cast<size_t>(parsed);
}

int inspect_encodings(const std::vector<std::filesystem::path>& paths) {
	std::map<std::string, size_t> token_counts;
	size_t                        rowgroup_count = 0;
	size_t                        column_count   = 0;

	for (const auto& path : paths) {

		fastlanes::FileHeader header {};
		fastlanes::FileFooter footer {};
		fastlanes::FileHeader::Load(header, path);
		fastlanes::FileFooter::Load(footer, path);
		auto descriptor =
		    header.settings.inline_footer
		        ? fastlanes::TableDescriptorHandle::FromFileSlice(
		              path, footer.table_descriptor_offset, footer.table_descriptor_size, true)
		        : fastlanes::TableDescriptorHandle::FromFile(path.parent_path() / "table_descriptor.fbb", true);
		const auto* table     = descriptor.Get();
		const auto* rowgroups = table->m_rowgroup_descriptors();
		if (rowgroups == nullptr) {
			throw std::runtime_error("missing rowgroup descriptors in " + path.string());
		}
		for (flatbuffers::uoffset_t rowgroup_index = 0; rowgroup_index < rowgroups->size(); ++rowgroup_index) {
			const auto* rowgroup = rowgroups->Get(rowgroup_index);
			const auto* columns  = rowgroup == nullptr ? nullptr : rowgroup->m_column_descriptors();
			if (columns == nullptr) {
				throw std::runtime_error("missing column descriptors in " + path.string());
			}
			for (flatbuffers::uoffset_t column_index = 0; column_index < columns->size(); ++column_index) {
				const auto* column = columns->Get(column_index);
				const auto* rpn    = column == nullptr ? nullptr : column->encoding_rpn();
				const auto* tokens = rpn == nullptr ? nullptr : rpn->operator_tokens();
				if (tokens == nullptr || tokens->empty()) {
					throw std::runtime_error("missing encoding tokens in " + path.string());
				}
				for (flatbuffers::uoffset_t token_index = 0; token_index < tokens->size(); ++token_index) {
					const auto name = fastlanes::token_to_string(tokens->Get(token_index));
					++token_counts[name];
				}
			}
			++rowgroup_count;
			column_count += columns->size();
		}
	}

	std::cout << "files: " << paths.size() << '\n'
	          << "rowgroups: " << rowgroup_count << '\n'
	          << "columns: " << column_count << '\n'
	          << "token,count\n";
	for (const auto& [token, count] : token_counts) {
		std::cout << token << ',' << count << '\n';
	}
	return 0;
}

int inspect_crop_plan(const std::filesystem::path& manifest_path, const uint32_t image_index) {
	fastlens::jpeg::JpegDctShardDatasetReader reader(manifest_path);
	if (image_index >= reader.image_count()) {
		throw std::runtime_error("--image-index is outside the manifest image range");
	}
	fastlens::jpeg::JpegDctDeviceBatchOptions options;
	options.layout                    = fastlens::jpeg::JpegDctDeviceLayout::kTransformedDctGrid;
	options.grid_transform            = fastlens::profiles::rgbnomore_val_dct_grid_transform();
	options.crop_execution_mode       = fastlens::jpeg::JpegDctCropExecutionMode::kVectorRangeReadSelectedDecode;
	options.enable_planless_execution = true;
	const auto preview                = reader.PlanDeviceDctBatch(
        std::vector<fastlens::jpeg::JpegDctImageCropRequest> {{image_index, {}, false, {}, {}}}, options);
	std::cout << "manifest: " << manifest_path << '\n'
	          << "image_index: " << image_index << '\n'
	          << "full_vectors: " << preview.full_vector_count << '\n'
	          << "selected_vectors: " << preview.planned_selected_vector_count << '\n';
	for (const auto& rowgroup_plan : preview.rowgroup_vector_plans) {
		std::cout << "rowgroup: shard=" << rowgroup_plan.rowgroup.shard_id
		          << " index=" << rowgroup_plan.rowgroup.rowgroup_index << " vectors=";
		for (size_t index = 0; index < rowgroup_plan.selected_vectors.size(); ++index) {
			if (index != 0U) {
				std::cout << ',';
			}
			std::cout << rowgroup_plan.selected_vectors[index];
		}
		std::cout << '\n';
	}
	return 0;
}

int benchmark_rowgroup_read(const std::filesystem::path& path, const size_t repeats) {
	if (repeats == 0U) {
		throw std::invalid_argument("--repeats must be greater than zero");
	}
	fastlanes::File                            file(path);
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	if (const auto compact = fastlens::format::open_compact_vector_source(path)) {
		ranges.reserve(compact->rowgroup_count());
		for (size_t i = 0; i < compact->rowgroup_count(); ++i) {
			const auto payload = compact->payload(i);
			ranges.emplace_back(payload.payload_offset, payload.payload_size);
		}
	} else {
		fastlanes::FileHeader header {};
		fastlanes::FileFooter footer {};
		if (const auto status = fastlanes::FileHeader::Load(header, file); !status.success) {
			throw std::runtime_error(std::string(fastlanes::Status::message_for(status.code)));
		}
		if (const auto status = fastlanes::FileFooter::Load(footer, file); !status.success) {
			throw std::runtime_error(std::string(fastlanes::Status::message_for(status.code)));
		}
		auto descriptor =
		    header.settings.inline_footer
		        ? fastlanes::TableDescriptorHandle::FromSourceSlice(
		              file, footer.table_descriptor_offset, footer.table_descriptor_size, true)
		        : fastlanes::TableDescriptorHandle::FromFile(path.parent_path() / "table_descriptor.fbb", true);
		const auto* rowgroups = descriptor.Get()->m_rowgroup_descriptors();
		if (rowgroups == nullptr || rowgroups->empty()) {
			throw std::runtime_error("rowgroup read benchmark input has no rowgroups");
		}
		ranges.reserve(rowgroups->size());
		for (const auto* entry : *rowgroups) {
			ranges.emplace_back(entry->m_offset(), entry->m_size());
		}
	}

	// Constant-only rowgroups have no payload and issue no read.
	std::erase_if(ranges, [](const auto& range) { return range.second == 0; });
	size_t max_rowgroup_bytes = 0;
	size_t bytes              = 0;
	for (const auto& range : ranges) {
		max_rowgroup_bytes = std::max(max_rowgroup_bytes, static_cast<size_t>(range.second));
		bytes += range.second;
	}
	std::vector<std::byte> backing(max_rowgroup_bytes);
	for (size_t repeat = 0; repeat < repeats; ++repeat) {
		const auto start = std::chrono::steady_clock::now();
		for (const auto& [offset, size] : ranges) {
			file.ReadRangeUnchecked(backing.data(), offset, size);
		}
		const auto end = std::chrono::steady_clock::now();
		std::cout << "repeat=" << repeat
		          << " wall_ms=" << std::chrono::duration<double, std::milli>(end - start).count() << " bytes=" << bytes
		          << " preads=" << ranges.size() << '\n';
	}
	return 0;
}

void apply_shard_preset(Options& options) {
	size_t   preset_shard_images        = 8192;
	uint32_t preset_rowgroup_vectors    = 128;
	uint32_t preset_rowgroups_per_shard = 256;
	switch (options.shard_preset) {
	case fastlens::jpeg::JpegDctShardPreset::kCropLatency:
		preset_shard_images     = 4096;
		preset_rowgroup_vectors = 64;
		break;
	case fastlens::jpeg::JpegDctShardPreset::kBalanced:
		break;
	case fastlens::jpeg::JpegDctShardPreset::kThroughput:
		preset_rowgroup_vectors = 256;
		break;
	}
	if (!options.shard_images_specified) {
		options.shard_images = preset_shard_images;
	}
	if (!options.rowgroup_vectors_specified) {
		options.rowgroup_vectors = preset_rowgroup_vectors;
	}
	if (!options.rowgroups_per_shard_specified) {
		options.rowgroups_per_shard = preset_rowgroups_per_shard;
	}
}

bool parse_args(const int argc, char** argv, Options& options) {
	for (int i = 1; i < argc; ++i) {
		const std::string_view arg = argv[i];
		if (arg == "--shard") {
			options.shard_mode = true;
			continue;
		}
		if (arg == "--verify-manifest" && i + 1 < argc) {
			options.verify_manifest = argv[++i];
			options.verify_mode     = true;
			continue;
		}

		if (arg == "--inspect-encodings") {
			options.inspect_encodings_mode = true;
			continue;
		}
		if (arg == "--inspect-crop-plan" && i + 1 < argc) {
			options.inspect_crop_manifest = argv[++i];
			options.inspect_crop_plan_mode = true;
			continue;
		}
		if (arg == "--benchmark-rowgroup-read" && i + 1 < argc) {
			options.benchmark_rowgroup_read_source = argv[++i];
			options.benchmark_rowgroup_read_mode = true;
			continue;
		}

		if (arg == "--input-list" && i + 1 < argc) {
			options.input_list = argv[++i];
			continue;
		}
		if (arg == "--repeats" && i + 1 < argc) {
			options.benchmark_repeats = parse_size_arg(arg, argv[++i]);
			continue;
		}

		if (arg == "--image-index" && i + 1 < argc) {
			options.verify_image_index = parse_u32_arg(arg, argv[++i]);
			options.verify_image_index_specified = true;
			continue;
		}
		if (arg == "--verify-workers" && i + 1 < argc) {
			options.verify_workers = parse_size_arg(arg, argv[++i]);
			if (options.verify_workers == 0U ||
			    options.verify_workers > fastlens::jpeg::kMaxJpegDctExactVerificationWorkers) {
				throw std::runtime_error("--verify-workers must be in [1, 32]");
			}
			continue;
		}
		if (arg == "--out-dir" && i + 1 < argc) {
			options.output_dir = argv[++i];
			continue;
		}

		if (arg == "--policy" && i + 1 < argc) {
			const std::string_view policy = argv[++i];
			if (policy != "ragged") {
				throw std::runtime_error("unknown --policy value; only ragged is supported");
			}
			continue;
		}
		if (arg == "--metadata-profile" && i + 1 < argc) {
			const std::string_view profile     = argv[++i];
			options.metadata_profile_specified = true;
			if (profile == "dct") {
				options.metadata_profile = fastlens::jpeg::JpegMetadataProfile::kDctDatasetOnly;
			} else if (profile == "reconstruct") {
				options.metadata_profile = fastlens::jpeg::JpegMetadataProfile::kReconstructableJpeg;
			} else if (profile == "preserve") {
				options.metadata_profile = fastlens::jpeg::JpegMetadataProfile::kPreserveOriginalMarkers;
			} else {
				throw std::runtime_error("unknown --metadata-profile value; expected dct, reconstruct, or preserve");
			}
			continue;
		}
		if (arg == "--preset" && i + 1 < argc) {
			const std::string_view preset = argv[++i];
			if (preset == "crop-latency") {
				options.shard_preset = fastlens::jpeg::JpegDctShardPreset::kCropLatency;
			} else if (preset == "balanced") {
				options.shard_preset = fastlens::jpeg::JpegDctShardPreset::kBalanced;
			} else if (preset == "throughput") {
				options.shard_preset = fastlens::jpeg::JpegDctShardPreset::kThroughput;
			} else {
				throw std::runtime_error("unknown --preset value; expected crop-latency, balanced, or throughput");
			}
			continue;
		}
		if (arg == "--physical-layout" && i + 1 < argc) {
			const std::string_view layout = argv[++i];
			options.physical_layout_specified = true;
			if (layout == "spatial-major") {
				options.physical_layout = fastlens::jpeg::JpegDctPhysicalLayout::kSpatialMajorImageMinor;
			} else if (layout == "image-major") {
				options.physical_layout = fastlens::jpeg::JpegDctPhysicalLayout::kImageMajor;
			} else {
				throw std::runtime_error("expected --physical-layout spatial-major or image-major");
			}
			continue;
		}

		if (arg == "--shard-images" && i + 1 < argc) {
			options.shard_images           = parse_size_arg(arg, argv[++i]);
			options.shard_images_specified = true;
			continue;
		}
		if (arg == "--rowgroup-vectors" && i + 1 < argc) {
			options.rowgroup_vectors           = parse_u32_arg(arg, argv[++i]);
			options.rowgroup_vectors_specified = true;
			continue;
		}
		if (arg == "--rowgroups-per-shard" && i + 1 < argc) {
			options.rowgroups_per_shard           = parse_u32_arg(arg, argv[++i]);
			options.rowgroups_per_shard_specified = true;
			continue;
		}
		if (arg == "--threads" && i + 1 < argc) {
			options.threads           = parse_size_arg(arg, argv[++i]);
			options.threads_specified = true;
			if (options.threads == 0) {
				throw std::runtime_error("--threads must be greater than zero");
			}
			continue;
		}
		if (arg == "--layout-threads" && i + 1 < argc) {
			options.layout_threads           = parse_size_arg(arg, argv[++i]);
			options.layout_threads_specified = true;
			if (options.layout_threads == 0U) {
				throw std::runtime_error("--layout-threads must be greater than zero");
			}
			continue;
		}
		if (arg == "--shard-decode-threads" && i + 1 < argc) {
			options.shard_decode_threads           = parse_size_arg(arg, argv[++i]);
			options.shard_decode_threads_specified = true;
			if (options.shard_decode_threads == 0U) {
				throw std::runtime_error("--shard-decode-threads must be greater than zero");
			}
			continue;
		}
		if (arg == "--shard-workers" && i + 1 < argc) {
			options.shard_workers = parse_size_arg(arg, argv[++i]);
			if (options.shard_workers == 0) {
				throw std::runtime_error("--shard-workers must be greater than zero");
			}
			continue;
		}
		if (arg == "--encoding-workers-per-shard" && i + 1 < argc) {
			options.encoding_workers_per_shard           = parse_size_arg(arg, argv[++i]);
			options.encoding_workers_per_shard_specified = true;
			if (options.encoding_workers_per_shard == 0U) {
				throw std::runtime_error("--encoding-workers-per-shard must be greater than zero");
			}
			continue;
		}
		if (arg == "--help" || arg == "-h") {
			return false;
		}
		options.inputs.emplace_back(argv[i]);
	}

	apply_shard_preset(options);
	if (!options.input_list.empty() && !options.inputs.empty()) {
		throw std::runtime_error("--input-list cannot be combined with positional input paths");
	}
	const unsigned hw              = std::thread::hardware_concurrency();
	const size_t   default_threads = hw == 0U ? 1U : static_cast<size_t>(hw);
	if (options.threads_specified) {
		if (options.layout_threads_specified && options.layout_threads != options.threads) {
			throw std::runtime_error("--threads conflicts with --layout-threads");
		}
		if (options.shard_decode_threads_specified && options.shard_decode_threads != options.threads) {
			throw std::runtime_error("--threads conflicts with --shard-decode-threads");
		}
		options.layout_threads       = options.threads;
		options.shard_decode_threads = options.threads;
	} else {
		if (!options.layout_threads_specified) {
			options.layout_threads = default_threads;
		}
		if (!options.shard_decode_threads_specified) {
			options.shard_decode_threads = default_threads;
		}
	}
	if (options.shard_mode) {
		return !options.output_dir.empty() && (!options.inputs.empty() || !options.input_list.empty());
	}
	if (options.verify_mode) {
		return !options.verify_manifest.empty() && (!options.inputs.empty() || !options.input_list.empty());
	}

	if (options.inspect_encodings_mode) {
		return !options.inputs.empty();
	}
	if (options.inspect_crop_plan_mode) {
		return !options.inspect_crop_manifest.empty();
	}
	if (options.benchmark_rowgroup_read_mode) {
		return !options.benchmark_rowgroup_read_source.empty();
	}

	return false;
}

} // namespace

int main(const int argc, char** argv) {
	try {
		Options options;
		if (!parse_args(argc, argv, options)) {
			print_usage(argv[0]);
			return 1;
		}

		if (options.inspect_encodings_mode) {
			return inspect_encodings(options.inputs);
		}
		if (options.inspect_crop_plan_mode) {
			return inspect_crop_plan(options.inspect_crop_manifest, options.verify_image_index);
		}
		if (options.benchmark_rowgroup_read_mode) {
			return benchmark_rowgroup_read(options.benchmark_rowgroup_read_source, options.benchmark_repeats);
		}

		options.inputs = options.input_list.empty() ? expand_inputs(options.inputs)
		                                           : read_ordered_input_list(options.input_list);
		if (options.verify_mode) {
			if (options.verify_image_index_specified && options.verify_workers != 1U) {
				throw std::runtime_error("--verify-workers cannot be combined with --image-index");
			}
			if (options.inputs.size() == 1 && options.verify_workers == 1U &&
			    (options.input_list.empty() || options.verify_image_index_specified)) {
				return verify_manifest_image(
				    options.verify_manifest, options.verify_image_index, options.inputs.front());
			}
			if (options.verify_image_index_specified) {
				throw std::runtime_error("--image-index cannot be combined with multi-image verification");
			}
			return verify_manifest_dataset(options.verify_manifest, options.inputs, options.verify_workers);
		}

		fastlens::jpeg::JpegDctReaderOptions reader_options;
		reader_options.capture_metadata_markers =
		    options.metadata_profile == fastlens::jpeg::JpegMetadataProfile::kPreserveOriginalMarkers;
		fastlens::jpeg::JpegDctMetadataWriterOptions writer_options;
		writer_options.profile = options.metadata_profile;
		if (options.shard_mode) {
			fastlens::jpeg::JpegDctShardOptions shard_options;
			shard_options.shard_images        = options.shard_images;
			shard_options.rowgroup_vectors    = options.rowgroup_vectors;
			shard_options.rowgroups_per_shard = options.rowgroups_per_shard;
			shard_options.threads             = options.threads;
			shard_options.layout_threads      = options.layout_threads;
			shard_options.shard_decode_threads = options.shard_decode_threads;
			shard_options.shard_workers       = options.shard_workers;
			shard_options.encoding_workers_per_shard = options.encoding_workers_per_shard;
			shard_options.threads_specified             = options.threads_specified;
			shard_options.layout_threads_specified      = options.layout_threads_specified;
			shard_options.shard_decode_threads_specified = options.shard_decode_threads_specified;
			shard_options.encoding_workers_per_shard_specified =
			    options.encoding_workers_per_shard_specified;
			shard_options.preset              = options.shard_preset;
			shard_options.shard_images_specified        = options.shard_images_specified;
			shard_options.rowgroup_vectors_specified    = options.rowgroup_vectors_specified;
			shard_options.rowgroups_per_shard_specified = options.rowgroups_per_shard_specified;
			shard_options.physical_layout              = options.physical_layout;
			shard_options.physical_layout_specified    = options.physical_layout_specified;
			fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls(
			    options.inputs, options.output_dir, reader_options, shard_options, writer_options);
			return 0;
		}
		return 0;
	} catch (const std::exception& e) {
		std::cerr << "fastlens_jpeg_dct_tool: " << e.what() << '\n';
		return 2;
	}
}
