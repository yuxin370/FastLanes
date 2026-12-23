#include "api/direct_dct_pls_postprocess.hpp"
#include "fls/gpu/operator_capabilities.hpp"
#include "fls/gpu/cuda/memory/cuda_raii.cuh"
#include "fls/gpu/cuda/memory/gpu_array.cuh"
#include "fastlens/direct_dct.hpp"
#include "fastlens/jpeg_dct.hpp"
#include "fastlens/jpeg_dct_block_major_access.hpp"
#include "fastlens/profiles/rgbnomore.hpp"
#include "fastlens_tools/benchmark_support/pipeline.cuh"
#include "fls/connection.hpp"
#include "fls/expression/rpn.hpp"
#include "fls/file/file_footer.hpp"
#include "fls/file/file_header.hpp"
#include "fls/footer/table_descriptor.hpp"
#include "fls/io/file.hpp"
#include "fls/table/memory_table.hpp"
#include "jpeg/jpeg_dct_container.hpp"
#include "jpeg/jpeg_dct_cuda_internal.cuh"
#include "jpeg/jpeg_dct_expression_validation.hpp"
#include "jpeg/jpeg_dct_order.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <iterator>
#include <jpeglib.h>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

struct FileCloser {
	void operator()(FILE* file) const {
		if (file != nullptr) {
			std::fclose(file);
		}
	}
};

using FilePtr = std::unique_ptr<FILE, FileCloser>;

enum class TestJpegFormat {
	kDefault420,
	kYcbcr444,
	kYcbcr422,
	kYcbcr440,
	kYcbcr411,
	kGrayscale,
};

void write_test_jpeg(const std::filesystem::path& path,
                     const int                    width  = 16,
                     const int                    height = 8,
                     const TestJpegFormat         format = TestJpegFormat::kDefault420) {
	FilePtr file(std::fopen(path.string().c_str(), "wb"));
	if (!file) {
		throw std::runtime_error("failed to create test JPEG");
	}

	jpeg_compress_struct cinfo {};
	jpeg_error_mgr       jerr {};
	cinfo.err = jpeg_std_error(&jerr);
	jpeg_create_compress(&cinfo);
	jpeg_stdio_dest(&cinfo, file.get());

	cinfo.image_width      = static_cast<JDIMENSION>(width);
	cinfo.image_height     = static_cast<JDIMENSION>(height);
	cinfo.input_components = format == TestJpegFormat::kGrayscale ? 1 : 3;
	cinfo.in_color_space   = format == TestJpegFormat::kGrayscale ? JCS_GRAYSCALE : JCS_RGB;
	jpeg_set_defaults(&cinfo);
	if (format == TestJpegFormat::kYcbcr444 || format == TestJpegFormat::kYcbcr422 ||
	    format == TestJpegFormat::kYcbcr440 || format == TestJpegFormat::kYcbcr411) {
		for (int component = 0; component < cinfo.num_components; ++component) {
			cinfo.comp_info[component].h_samp_factor = 1;
			cinfo.comp_info[component].v_samp_factor = 1;
		}
		if (format == TestJpegFormat::kYcbcr422) {
			cinfo.comp_info[0].h_samp_factor = 2;
		} else if (format == TestJpegFormat::kYcbcr440) {
			cinfo.comp_info[0].v_samp_factor = 2;
		} else if (format == TestJpegFormat::kYcbcr411) {
			cinfo.comp_info[0].h_samp_factor = 4;
		}
	}
	jpeg_set_quality(&cinfo, 90, TRUE);
	jpeg_start_compress(&cinfo, TRUE);

	const auto                 components = static_cast<size_t>(cinfo.input_components);
	std::vector<unsigned char> row(static_cast<size_t>(width) * components);
	while (cinfo.next_scanline < cinfo.image_height) {
		for (int x = 0; x < width; ++x) {
			if (format == TestJpegFormat::kGrayscale) {
				row[static_cast<size_t>(x)] = static_cast<unsigned char>(x * 11 + cinfo.next_scanline * 7);
			} else {
				row[static_cast<size_t>(x) * 3 + 0] = static_cast<unsigned char>(x * 11);
				row[static_cast<size_t>(x) * 3 + 1] = static_cast<unsigned char>(cinfo.next_scanline * 19);
				row[static_cast<size_t>(x) * 3 + 2] = static_cast<unsigned char>(x * 7 + cinfo.next_scanline);
			}
		}
		JSAMPROW row_ptr = row.data();
		jpeg_write_scanlines(&cinfo, &row_ptr, 1);
	}

	jpeg_finish_compress(&cinfo);
	jpeg_destroy_compress(&cinfo);
}

std::vector<uint8_t> all_dct_coefficients() {
	std::vector<uint8_t> coefficients;
	coefficients.reserve(fastlens::jpeg::detail::kJpegDctCoefficientCount);
	for (uint8_t coeff = 0; coeff < fastlens::jpeg::detail::kJpegDctCoefficientCount; ++coeff) {
		coefficients.push_back(coeff);
	}
	return coefficients;
}

std::vector<fastlanes::OperatorToken> read_first_rowgroup_root_tokens(const std::filesystem::path& fls_path) {
	fastlanes::File       file(fls_path);
	fastlanes::FileHeader header {};
	fastlanes::FileFooter footer {};
	fastlanes::FileHeader::Load(header, file);
	fastlanes::FileFooter::Load(footer, file);
	if (!header.settings.inline_footer) {
		throw std::runtime_error("expected inline footer in synthetic mixed-expression shard");
	}
	const auto descriptor =
	    fastlanes::TableDescriptorHandle::FromSourceSlice(file, footer.table_descriptor_offset, footer.table_descriptor_size, true);
	if (descriptor.Get() == nullptr || descriptor.Get()->m_rowgroup_descriptors() == nullptr ||
	    descriptor.Get()->m_rowgroup_descriptors()->size() != 1U) {
		throw std::runtime_error("expected one rowgroup in synthetic mixed-expression shard");
	}
	const auto* rowgroup = descriptor.Get()->m_rowgroup_descriptors()->Get(0);
	if (rowgroup == nullptr || rowgroup->m_column_descriptors() == nullptr) {
		throw std::runtime_error("missing synthetic mixed-expression rowgroup descriptor");
	}
	std::vector<fastlanes::OperatorToken> tokens;
	tokens.reserve(rowgroup->m_column_descriptors()->size());
	for (const auto* column : *rowgroup->m_column_descriptors()) {
		if (column == nullptr || column->encoding_rpn() == nullptr ||
		    column->encoding_rpn()->operator_tokens() == nullptr ||
		    column->encoding_rpn()->operator_tokens()->size() != 1U) {
			throw std::runtime_error("invalid synthetic mixed-expression column descriptor");
		}
		tokens.push_back(column->encoding_rpn()->operator_tokens()->Get(0));
	}
	return tokens;
}

void rewrite_shard_expression(const fastlens::jpeg::JpegDctTable& table,
                              const std::filesystem::path&        fls_path,
                              const uint32_t                      shard_id,
                              const uint32_t                      rowgroup_vectors,
                              const fastlanes::OperatorToken      target_token,
                              const bool                          force_expression) {
	std::array<std::vector<int16_t>, 64> values;
	std::array<fastlanes::MemoryColumn, 64> columns;
	for (size_t coefficient = 0; coefficient < columns.size(); ++coefficient) {
		auto& column_values = values[coefficient];
		column_values.resize(table.row_count);
		for (size_t row = 0; row < column_values.size(); ++row) {
			int16_t value = 0;
			switch (target_token) {
			case fastlanes::OperatorToken::EXP_CONSTANT_I16:
				value = static_cast<int16_t>(static_cast<int>(coefficient) - 32);
				break;
			case fastlanes::OperatorToken::EXP_RLE_I16_U16:
				value = static_cast<int16_t>(static_cast<int>((row / 128U + coefficient) % 19U) - 9);
				break;
			case fastlanes::OperatorToken::EXP_FREQUENCY_I16:
				value = static_cast<int16_t>(static_cast<int>((row * 7U + coefficient) % 11U) - 5);
				break;
			case fastlanes::OperatorToken::EXP_DICT_I16_FFOR_U08:
				value = static_cast<int16_t>((row * 37U + coefficient * 13U) % 127U);
				break;
			case fastlanes::OperatorToken::EXP_DELTA_I16:
				value = static_cast<int16_t>(-16000 + static_cast<int>(row) + static_cast<int>(coefficient));
				break;
			case fastlanes::OperatorToken::EXP_DICT_I16_U08:
			case fastlanes::OperatorToken::EXP_DICT_I16_U16: {
				const uint32_t cardinality = target_token == fastlanes::OperatorToken::EXP_DICT_I16_U08 ? 127U : 300U;
				uint32_t multiplier = static_cast<uint32_t>(coefficient * 2U + 1U);
				while (std::gcd(multiplier, cardinality) != 1U) {
					multiplier += 2U;
				}
				const uint32_t rank = static_cast<uint32_t>(row % cardinality);
				value               = static_cast<int16_t>(1000 +
                                             static_cast<int>((rank * multiplier + coefficient * 17U) % cardinality));
				break;
			}
			default: {
				const uint32_t hash = static_cast<uint32_t>(row) * 2654435761U +
				                      static_cast<uint32_t>(coefficient) * 2246822519U + shard_id * 3266489917U;
				value = static_cast<int16_t>(hash & 0xffffU);
				break;
			}
			}
			column_values[row] = value;
		}
		columns[coefficient].name = "dct_zz_" + std::to_string(coefficient);
		columns[coefficient].data = std::span<const int16_t>(column_values);
	}

	const std::array<fastlanes::n_t, 1> rowgroup_n_tuples {static_cast<fastlanes::n_t>(table.row_count)};
	fastlanes::Connection               connection;
	if (force_expression) {
		connection.force_schema(fastlanes::vector<fastlanes::OperatorToken>(columns.size(), target_token));
	}

	const auto staged_path = fls_path.string() + ".mixed.tmp";
	connection.set_n_vectors_per_rowgroup(rowgroup_vectors).read_memory(columns, rowgroup_n_tuples);
	connection.inline_footer();
	connection.to_fls(staged_path);
	fastlens::jpeg::detail::validate_jpeg_dct_fls_gpu_expressions(staged_path, shard_id);
	std::filesystem::rename(staged_path, fls_path);
}

TEST(JpegDct, ProjectedAugmentationPreservesSequentialStatistics) {
	int device_count = 0;
	if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
		GTEST_SKIP() << "CUDA device is not available";
	using namespace fastlens::jpeg;
	using namespace fastlens::jpeg::detail;
	const std::array<JpegDctOutputChannel, 3>      channels {{{0, 0, 0.F, 1.F}, {1, 0, 0.F, 1.F}, {2, 0, 0.F, 1.F}}};
	const std::array<int64_t, 3>                   labels {0, 1, 2};
	const std::array<DirectDctPlsMixupDecision, 2> mixup {{{0.75F, 0.25F}, {0.5F, 0.5F}}};
	std::array<DirectDctPlsRandAugmentDecision, 3> decisions {};
	for (auto& decision : decisions) {
		decision.operations = {DirectDctPlsRandAugmentOp::kBrightness, DirectDctPlsRandAugmentOp::kContrast};
		// At 140x140 this exposes a changed FP32 summation order after rounding.
		decision.magnitudes = {0.29999F, 0.F};
	}
	decisions[1].operations[0] = DirectDctPlsRandAugmentOp::kAutoContrast;
	decisions[2].operations[0] = DirectDctPlsRandAugmentOp::kAutoSaturation;
	auto stream                = std::make_shared<DirectDctPlsCudaPostprocess::Stream>(0);
	for (const size_t side : {28U, 112U, 140U}) {
		const size_t       pixels = side * side;
		std::vector<float> input(3 * channels.size() * pixels);
		for (size_t i = 0; i < input.size(); ++i)
			input[i] = (i % 3 == 0) ? -1023.F : 1016.F;
		auto expected = input;
		for (size_t image = 0; image < 3; ++image) {
			const size_t base     = image * channels.size() * pixels;
			float        mean_abs = 0.F;
			for (size_t p = 0; p < pixels; ++p)
				mean_abs += std::abs(input[base + p]);
			mean_abs /= static_cast<float>(pixels);
			for (size_t c = 0; c < 3; ++c) {
				for (size_t p = 0; p < pixels; ++p) {
					auto& value = expected[base + c * pixels + p];
					if (image == 0 && c == 0)
						value = std::fma(mean_abs, decisions[0].magnitudes[0], value);
					if ((image == 1 && c == 0) || (image == 2 && c != 0))
						value = value < 0.F ? -1024.F : 1016.F;
					value = std::nearbyint(std::clamp(value, -1024.F, 1016.F));
				}
			}
		}
		const auto augmented = expected;
		const auto per_image = channels.size() * pixels;
		for (size_t i = 0; i < 2 * per_image; ++i) {
			const auto partner = i < per_image ? i + per_image : i - per_image;
			expected[i]        = augmented[i] * mixup[0].original + augmented[partner] * mixup[0].rolled;
		}
		fastlanes::gpu::GPUArray<float>         device_input(input.size(), input.data());
		fastlanes::gpu::GPUArray<float>         targets(9);
		fastlanes::gpu::memory::CudaEvent ready;
		ready.create_with_flags(cudaEventDisableTiming);
		ready.record(nullptr);
		DirectDctGridTensorDescriptor descriptor {nullptr,
		                                          device_input.get(),
		                                          {3, channels.size(), side, side, 1, 1},
		                                          {channels.size() * pixels, pixels, side, 1, 1, 1},
		                                          DirectDctTensorDataType::kFloat32,
		                                          DirectDctTensorDevice::kCuda,
		                                          0};
		DirectDctPlsCudaPostprocess   postprocess(
            descriptor, ready.get(), targets.get(), labels, decisions, mixup, 2, 3, stream, channels, channels);
		// The tail microbatch has one image. Its event covers both input and
		// targets, without a device-wide barrier or changing Mixup partners.
		ASSERT_NE(postprocess.microbatch_completion_event(0), postprocess.microbatch_completion_event(1));
		ASSERT_EQ(cudaEventSynchronize(static_cast<cudaEvent_t>(postprocess.microbatch_completion_event(1))),
		          cudaSuccess);
		std::vector<float> actual(input.size());
		ASSERT_EQ(cudaMemcpy(actual.data(), device_input.get(), actual.size() * sizeof(float), cudaMemcpyDeviceToHost),
		          cudaSuccess);
		EXPECT_EQ(actual, expected) << "grid side " << side;
		std::vector<float> actual_targets(9);
		ASSERT_EQ(
		    cudaMemcpy(
		        actual_targets.data(), targets.get(), actual_targets.size() * sizeof(float), cudaMemcpyDeviceToHost),
		    cudaSuccess);
		EXPECT_EQ(actual_targets, (std::vector<float> {0.75F, 0.25F, 0.F, 0.25F, 0.75F, 0.F, 0.F, 0.F, 1.F}));
	}
}

TEST(JpegDct, PublicAggregatesSupportPositionalInitialization) {
	fastlens::jpeg::JpegDctReaderOptions options {fastlens::jpeg::JpegComponentMode::kSingleComponent,
	                                          0,
	                                          fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor,
	                                          false,
	                                          true};
	EXPECT_FALSE(options.use_zigzag_columns);
	EXPECT_TRUE(options.use_z_curve_block_order);

	fastlens::jpeg::JpegComponentMetadata component {0, 1, 2, 3, 4, 5, 6, 7, false};
	EXPECT_EQ(component.component_index, 0U);
	EXPECT_EQ(component.component_id, 1);
	EXPECT_FALSE(component.present);

	fastlens::jpeg::JpegImageMetadata image {std::filesystem::path("input.jpg"), 16, 8, 3, true, {component}};
	EXPECT_EQ(image.source_path, std::filesystem::path("input.jpg"));
	EXPECT_TRUE(image.progressive);
	ASSERT_EQ(image.components.size(), 1U);

	fastlens::jpeg::JpegDctDatasetMetadata metadata {{image},
	                                             fastlens::jpeg::JpegDctRowOrdering::kSingleImageComponentMajorBlockMajor,
	                                             fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor,
	                                             false,
	                                             true,
	                                             1};
	EXPECT_FALSE(metadata.zigzag_columns);
	EXPECT_TRUE(metadata.z_curve_block_order);
	EXPECT_EQ(metadata.image_count, 1U);

	fastlens::jpeg::JpegDctDeviceBatchOptions default_batch_options;
	EXPECT_EQ(default_batch_options.layout, fastlens::jpeg::JpegDctDeviceLayout::kImageMajorComponentBlockCoeff);
	EXPECT_FALSE(default_batch_options.grid_transform.has_value());
	EXPECT_EQ(default_batch_options.cache_capacity_bytes, 0U);
	EXPECT_EQ(default_batch_options.decode_batch_rowgroups, fastlens::jpeg::kDefaultJpegDctDecodeBatchRowgroups);
	EXPECT_TRUE(default_batch_options.coefficient_selection.empty());
	EXPECT_EQ(default_batch_options.coefficient_selection.size(), fastlens::jpeg::detail::kJpegDctCoefficientCount);
	EXPECT_TRUE(default_batch_options.enable_rowgroup_prefetch);
	EXPECT_EQ(default_batch_options.rowgroup_prefetch_depth, fastlens::jpeg::kDefaultJpegDctDeviceRowgroupPrefetchDepth);
	EXPECT_EQ(default_batch_options.rowgroup_prefetch_depth, 4U);
	EXPECT_EQ(default_batch_options.rowgroup_prefetch_workers,
	          fastlens::jpeg::kDefaultJpegDctDeviceRowgroupPrefetchWorkers);
	EXPECT_EQ(default_batch_options.rowgroup_prefetch_workers, 1U);
	EXPECT_EQ(default_batch_options.rowgroup_prefetch_min_decode_batches,
	          fastlens::jpeg::kDefaultJpegDctDeviceRowgroupPrefetchMinDecodeBatches);

	fastlens::jpeg::JpegDctDeviceBatchOptions batch_options {
	    fastlens::jpeg::JpegDctDeviceLayout::kImageMajorComponentBlockCoeff, std::nullopt, 4096U};
	EXPECT_EQ(batch_options.cache_capacity_bytes, 4096U);
	EXPECT_EQ(batch_options.decode_batch_rowgroups, fastlens::jpeg::kDefaultJpegDctDecodeBatchRowgroups);
	EXPECT_TRUE(batch_options.enable_rowgroup_prefetch);

	fastlens::jpeg::JpegDctDeviceBatchOptions prefetch_options {
	    fastlens::jpeg::JpegDctDeviceLayout::kImageMajorComponentBlockCoeff,
	    std::nullopt,
	    4096U,
	    8U,
	    fastlens::jpeg::kDefaultJpegDctDevicePlanCacheCapacity,
	    false,
	    2U,
	    3U,
	    4U};
	EXPECT_EQ(prefetch_options.cache_capacity_bytes, 4096U);
	EXPECT_EQ(prefetch_options.decode_batch_rowgroups, 8U);
	EXPECT_FALSE(prefetch_options.enable_rowgroup_prefetch);
	EXPECT_EQ(prefetch_options.rowgroup_prefetch_depth, 2U);
	EXPECT_EQ(prefetch_options.rowgroup_prefetch_workers, 3U);
	EXPECT_EQ(prefetch_options.rowgroup_prefetch_min_decode_batches, 4U);
	EXPECT_TRUE(prefetch_options.coefficient_selection.empty());
}

TEST(JpegDct, SynchronousDeviceAccessPropagatesStoredCompletionFailure) {
	auto batch = fastlens::jpeg::detail::make_failed_device_batch_for_testing("controlled completion failure");

	EXPECT_EQ(batch.device_coefficients_async(), nullptr);
	EXPECT_EQ(batch.y_coefficients_async(), nullptr);
	EXPECT_EQ(batch.cbcr_coefficients_async(), nullptr);
	EXPECT_EQ(batch.y_float_coefficients_async(), nullptr);
	EXPECT_EQ(batch.cbcr_float_coefficients_async(), nullptr);
	EXPECT_NO_THROW(static_cast<void>(batch.execution_stats_ref()));

	const auto expect_controlled_failure = [](const auto& operation) {
		try {
			operation();
			FAIL() << "synchronous access unexpectedly ignored the completion failure";
		} catch (const std::runtime_error& error) { EXPECT_STREQ(error.what(), "controlled completion failure"); }
	};
	expect_controlled_failure([&] { static_cast<void>(batch.device_coefficients()); });
	expect_controlled_failure([&] { static_cast<void>(batch.y_coefficients()); });
	expect_controlled_failure([&] { static_cast<void>(batch.cbcr_coefficients()); });
	expect_controlled_failure([&] { static_cast<void>(batch.y_float_coefficients()); });
	expect_controlled_failure([&] { static_cast<void>(batch.cbcr_float_coefficients()); });
	expect_controlled_failure([&] { static_cast<void>(batch.execution_stats()); });
	expect_controlled_failure([&] { batch.synchronize(); });
}

TEST(JpegDct, SharedReaderSerializesDeviceSubmissionAcrossHostThreads) {
	int        device_count  = 0;
	const auto device_status = cudaGetDeviceCount(&device_count);
	if (device_status != cudaSuccess || device_count == 0) {
		GTEST_SKIP() << "CUDA device is not available";
	}
	int device = 0;
	ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);

	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_concurrent_reader_" + std::to_string(suffix));
	const auto path0 = dir / "input0.jpg";
	const auto path1 = dir / "input1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 16, 16);
	write_test_jpeg(path1, 16, 16);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 2;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctShardDatasetReader reader(output_dir / "manifest.bin");
	fastlens::jpeg::JpegDctDeviceBatchOptions  options;
	options.cache_capacity_bytes = 1U << 20U;

	std::promise<void> start_promise;
	auto               start = start_promise.get_future().share();
	const auto submit = [&](const uint32_t image_index) {
		return std::async(std::launch::async, [&, image_index] {
			if (cudaSetDevice(device) != cudaSuccess) {
				throw std::runtime_error("failed to select the CUDA device in the reader test worker");
			}
			start.wait();
			auto batch = reader.ReadDeviceDctBatch(
                {fastlens::jpeg::JpegDctImageCropRequest {image_index, fastlens::jpeg::JpegDctCropBox {0, 0, 8, 8}}}, options);
			const auto* coefficients = batch.device_coefficients();
			if (coefficients == nullptr || batch.coefficient_count() == 0U) {
				throw std::runtime_error("concurrent reader submission produced an empty device batch");
			}
			return batch.coefficient_count();
		});
	};
	auto first  = submit(0U);
	auto second = submit(1U);
	start_promise.set_value();
	EXPECT_GT(first.get(), 0U);
	EXPECT_GT(second.get(), 0U);
	std::filesystem::remove_all(dir);
}

TEST(JpegDct, SpatialOrderRanksMatchWriterOrderOnRaggedTiles) {
	constexpr uint32_t width  = 67;
	constexpr uint32_t height = 35;
	const std::array<fastlens::jpeg::JpegDctSpatialOrder, 4> orders {
	    fastlens::jpeg::JpegDctSpatialOrder::kRaster,
	    fastlens::jpeg::JpegDctSpatialOrder::kTiledRaster32,
	    fastlens::jpeg::JpegDctSpatialOrder::kZOrder,
	    fastlens::jpeg::JpegDctSpatialOrder::kTiledZ32,
	};
	for (const auto spatial_order : orders) {
		const auto block_order = fastlens::jpeg::detail::make_block_order(width, height, spatial_order);
		ASSERT_EQ(block_order.size(), static_cast<size_t>(width) * height);
		std::vector<bool> seen(block_order.size(), false);
		for (size_t rank = 0; rank < block_order.size(); ++rank) {
			const auto& coord = block_order[rank];
			ASSERT_LT(coord.x, width);
			ASSERT_LT(coord.y, height);
			EXPECT_EQ(fastlens::jpeg::detail::block_order_rank(width, height, coord.x, coord.y, spatial_order), rank);
			const auto raster_index = static_cast<size_t>(coord.y) * width + coord.x;
			ASSERT_FALSE(seen[raster_index]);
			seen[raster_index] = true;
		}
		EXPECT_TRUE(std::all_of(seen.begin(), seen.end(), [](const bool value) { return value; }));
	}
}

TEST(JpegDct, DctCoefficientSelectionParserAndNormalization) {
	fastlens::jpeg::JpegDctCoefficientSelection selection;

	ASSERT_TRUE(fastlens::jpeg::parse_jpeg_dct_coefficient_selection("all", selection));
	EXPECT_TRUE(selection.coefficients.empty());
	EXPECT_EQ(fastlens::jpeg::detail::normalize_coefficient_selection(selection), all_dct_coefficients());

	ASSERT_TRUE(fastlens::jpeg::parse_jpeg_dct_coefficient_selection("first:3", selection));
	EXPECT_EQ(selection.coefficients, (std::vector<uint8_t> {0U, 1U, 2U}));
	EXPECT_EQ(fastlens::jpeg::detail::normalize_coefficient_selection(selection), (std::vector<uint8_t> {0U, 1U, 2U}));

	ASSERT_TRUE(fastlens::jpeg::parse_jpeg_dct_coefficient_selection("list:5,0,2", selection));
	const std::vector<uint8_t> listed {5U, 0U, 2U};
	EXPECT_EQ(selection.coefficients, listed);
	EXPECT_EQ(fastlens::jpeg::detail::normalize_coefficient_selection(selection), listed);

	EXPECT_FALSE(fastlens::jpeg::parse_jpeg_dct_coefficient_selection("first:0", selection));
	EXPECT_FALSE(fastlens::jpeg::parse_jpeg_dct_coefficient_selection("first:65", selection));
	EXPECT_FALSE(fastlens::jpeg::parse_jpeg_dct_coefficient_selection("list:", selection));
	EXPECT_FALSE(fastlens::jpeg::parse_jpeg_dct_coefficient_selection("list:1,1", selection));
	EXPECT_FALSE(fastlens::jpeg::parse_jpeg_dct_coefficient_selection("list:64", selection));
	EXPECT_FALSE(fastlens::jpeg::parse_jpeg_dct_coefficient_selection("list:1,,2", selection));
	EXPECT_FALSE(fastlens::jpeg::parse_jpeg_dct_coefficient_selection("0,1,2", selection));
	EXPECT_EQ(selection.coefficients, listed);

	fastlens::jpeg::JpegDctCoefficientSelection duplicate_selection;
	duplicate_selection.coefficients = {1U, 1U};
	EXPECT_THROW((void)fastlens::jpeg::detail::normalize_coefficient_selection(duplicate_selection), std::invalid_argument);
	fastlens::jpeg::JpegDctCoefficientSelection out_of_range_selection;
	out_of_range_selection.coefficients = {64U};
	EXPECT_THROW((void)fastlens::jpeg::detail::normalize_coefficient_selection(out_of_range_selection), std::out_of_range);
	fastlens::jpeg::JpegDctCoefficientSelection oversized_selection;
	oversized_selection.coefficients.resize(65U, 0U);
	EXPECT_THROW((void)fastlens::jpeg::detail::normalize_coefficient_selection(oversized_selection),
	             std::invalid_argument);
}

TEST(JpegDct, ClassifiesNormalizedDctCoefficientSelectionShapes) {
	const auto all = fastlens::jpeg::detail::normalize_coefficient_selection(fastlens::jpeg::JpegDctCoefficientSelection {});
	const auto all_shape = fastlens::jpeg::detail::classify_coefficient_selection(all);
	EXPECT_EQ(all_shape.kind, fastlens::jpeg::detail::JpegDctCoefficientSelectionKind::kAll);
	EXPECT_EQ(all_shape.count, fastlens::jpeg::detail::kJpegDctCoefficientCount);
	EXPECT_TRUE(all_shape.is_contiguous_prefix());

	fastlens::jpeg::JpegDctCoefficientSelection prefix_selection;
	prefix_selection.coefficients = {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U};
	const auto prefix             = fastlens::jpeg::detail::normalize_coefficient_selection(prefix_selection);
	const auto prefix_shape       = fastlens::jpeg::detail::classify_coefficient_selection(prefix);
	EXPECT_EQ(prefix_shape.kind, fastlens::jpeg::detail::JpegDctCoefficientSelectionKind::kPrefix);
	EXPECT_EQ(prefix_shape.count, 8U);
	EXPECT_TRUE(prefix_shape.is_contiguous_prefix());

	fastlens::jpeg::JpegDctCoefficientSelection list_selection;
	list_selection.coefficients = {0U, 2U, 5U};
	const auto list             = fastlens::jpeg::detail::normalize_coefficient_selection(list_selection);
	const auto list_shape       = fastlens::jpeg::detail::classify_coefficient_selection(list);
	EXPECT_EQ(list_shape.kind, fastlens::jpeg::detail::JpegDctCoefficientSelectionKind::kList);
	EXPECT_EQ(list_shape.count, 3U);
	EXPECT_FALSE(list_shape.is_contiguous_prefix());
}

TEST(JpegDct, DctGatherLayoutCompressesCoefficientAxisBySelectedSlotOrder) {
	const std::vector<uint8_t> selected_coefficients {5U, 0U, 2U};
	const size_t               coefficients_per_block = selected_coefficients.size();
	const size_t               block_count            = 2;

	std::vector<int16_t> full(block_count * fastlens::jpeg::detail::kJpegDctCoefficientCount);
	for (size_t block_idx = 0; block_idx < block_count; ++block_idx) {
		for (size_t coeff_idx = 0; coeff_idx < fastlens::jpeg::detail::kJpegDctCoefficientCount; ++coeff_idx) {
			full[block_idx * fastlens::jpeg::detail::kJpegDctCoefficientCount + coeff_idx] =
			    static_cast<int16_t>(block_idx * 100U + coeff_idx);
		}
	}

	std::vector<int16_t> gathered(block_count * coefficients_per_block);
	for (size_t block_idx = 0; block_idx < block_count; ++block_idx) {
		for (size_t coeff_slot = 0; coeff_slot < coefficients_per_block; ++coeff_slot) {
			const auto coeff_idx = selected_coefficients[coeff_slot];
			gathered[fastlens::jpeg::detail::selected_dct_output_offset(block_idx, coeff_slot, coefficients_per_block)] =
			    full[block_idx * fastlens::jpeg::detail::kJpegDctCoefficientCount + coeff_idx];
		}
	}

	EXPECT_EQ(fastlens::jpeg::detail::selected_dct_binding_offset(0, 0, coefficients_per_block), 0U);
	EXPECT_EQ(fastlens::jpeg::detail::selected_dct_binding_offset(1, 2, coefficients_per_block), 5U);
	EXPECT_EQ(fastlens::jpeg::detail::selected_dct_output_offset(0, 2, coefficients_per_block), 2U);
	EXPECT_EQ(fastlens::jpeg::detail::selected_dct_output_offset(1, 0, coefficients_per_block), 3U);
	EXPECT_EQ(gathered, (std::vector<int16_t> {5, 0, 2, 105, 100, 102}));
}

TEST(JpegDct, DatasetReadPreservesImageMetadata) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto path =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_metadata_test_" + std::to_string(suffix) + ".jpg");
	write_test_jpeg(path);

	const auto file_table    = fastlens::jpeg::read_jpeg_dct_file(path);
	const auto dataset_table = fastlens::jpeg::read_jpeg_dct_dataset({path});

	ASSERT_EQ(file_table.metadata.images.size(), 1);
	ASSERT_EQ(dataset_table.metadata.images.size(), 1);
	const auto& expected = file_table.metadata.images.front();
	const auto& actual   = dataset_table.metadata.images.front();
	EXPECT_EQ(actual.source_path, expected.source_path);
	EXPECT_EQ(actual.image_width, expected.image_width);
	EXPECT_EQ(actual.image_height, expected.image_height);
	EXPECT_EQ(actual.jpeg_color_space, expected.jpeg_color_space);
	EXPECT_EQ(actual.progressive, expected.progressive);
	EXPECT_EQ(actual.data_precision, expected.data_precision);
	EXPECT_EQ(actual.quant_tables.size(), expected.quant_tables.size());
	ASSERT_EQ(actual.components.size(), expected.components.size());

	std::filesystem::remove(path);
}

TEST(JpegDct, ShardedDatasetWritesManifestAndShardFiles) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir    = std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_shards_" + std::to_string(suffix));
	const auto path0  = dir / "input0.jpg";
	const auto path1  = dir / "input1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0);
	write_test_jpeg(path1);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 1;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;

	const auto output_dir = dir / "out";
	const auto manifest =
	    fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	ASSERT_EQ(manifest.shards.size(), 2U);
	EXPECT_EQ(manifest.shards[0].first_global_image_index, 0U);
	EXPECT_EQ(manifest.shards[1].first_global_image_index, 1U);
	EXPECT_EQ(manifest.shards[0].image_count, 1U);
	EXPECT_EQ(manifest.shards[1].image_count, 1U);
	EXPECT_GT(manifest.shards[0].rowgroup_count, 0U);
	EXPECT_TRUE(std::filesystem::exists(output_dir / "manifest.bin"));
	const auto generation_dir = std::filesystem::path(manifest.shards.front().fls_file_name).parent_path();
	ASSERT_FALSE(generation_dir.empty());
	for (const auto& shard : manifest.shards) {
		EXPECT_EQ(std::filesystem::path(shard.fls_file_name).parent_path(), generation_dir);
		EXPECT_EQ(std::filesystem::path(shard.metadata_file_name).parent_path(), generation_dir);
		EXPECT_TRUE(std::filesystem::exists(output_dir / shard.fls_file_name));
		EXPECT_TRUE(std::filesystem::exists(output_dir / shard.metadata_file_name));
	}
	for (const auto& entry : std::filesystem::directory_iterator(output_dir)) {
		EXPECT_NE(entry.path().extension(), ".tmp");
	}

	fastlens::jpeg::JpegDctShardDatasetReader reader(output_dir / "manifest.bin");
	const auto                            row_ref = reader.LocateRow(0, 0, 0, 0);
	EXPECT_TRUE(row_ref.present);
	EXPECT_EQ(row_ref.shard_id, 0U);
	const auto block_group = reader.ReadBlockGroup(row_ref.shard_id, 0, 0, 0);
	EXPECT_GT(block_group.rows.size(), 0U);
	const auto materialized = reader.MaterializeImageDct(0);
	EXPECT_GT(materialized.blocks.size(), 0U);

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, StagedExpressionValidationRejectsUnsupportedTokenWithFullLocation) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_unsupported_expression_" + std::to_string(suffix));
	std::filesystem::create_directories(dir);
	const auto fls_path = dir / "staged.fls.tmp";

	std::vector<int16_t> values(2U * 1024U);
	for (size_t row = 0; row < values.size(); ++row) {
		values[row] = static_cast<int16_t>(row % 257U);
	}
	std::array<fastlanes::MemoryColumn, 64> columns;
	for (size_t coefficient = 0; coefficient < columns.size(); ++coefficient) {
		columns[coefficient].name = "dct_zz_" + std::to_string(coefficient);
		columns[coefficient].data = std::span<const int16_t>(values);
	}
	fastlanes::Connection connection;
	fastlanes::vector<fastlanes::OperatorToken> schema(columns.size(), fastlanes::OperatorToken::EXP_FFOR_I16);
	schema.front() = fastlanes::OperatorToken::EXP_NULL_I16;

	connection.force_schema(schema);
	connection.set_n_vectors_per_rowgroup(2).read_memory(columns);
	connection.inline_footer();
	connection.to_fls(fls_path);

	try {
		fastlens::jpeg::detail::validate_jpeg_dct_fls_gpu_expressions(fls_path, 7U);
		FAIL() << "unsupported staged expression was accepted";
	} catch (const std::runtime_error& error) {
		const std::string message = error.what();
		EXPECT_NE(message.find("shard=7"), std::string::npos);
		EXPECT_NE(message.find("rowgroup=0"), std::string::npos);
		EXPECT_NE(message.find("column=0"), std::string::npos);
		EXPECT_NE(message.find("coefficient=0"), std::string::npos);
		EXPECT_NE(message.find("token=EXP_NULL_I16"), std::string::npos);
	}

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, ShardedReconstructableMetadataPreservesQuantTables) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_shards_reconstruct_" + std::to_string(suffix));
	const auto path = dir / "input.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path, 32, 24);

	const auto file_table = fastlens::jpeg::read_jpeg_dct_file(path);
	ASSERT_EQ(file_table.metadata.images.size(), 1U);
	const auto& expected = file_table.metadata.images.front();
	ASSERT_FALSE(expected.quant_tables.empty());
	ASSERT_FALSE(expected.components.empty());

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 1;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	fastlens::jpeg::JpegDctMetadataWriterOptions metadata_options;
	metadata_options.profile = fastlens::jpeg::JpegMetadataProfile::kReconstructableJpeg;

	const auto output_dir = dir / "out";
	(void)fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls(
	    {path}, output_dir, reader_options, shard_options, metadata_options);

	fastlens::jpeg::JpegDctShardDatasetReader reader(output_dir / "manifest.bin");
	const auto                            actual = reader.ImageMetadata(0);
	EXPECT_EQ(actual.image_width, expected.image_width);
	EXPECT_EQ(actual.image_height, expected.image_height);
	EXPECT_EQ(actual.quant_tables.size(), expected.quant_tables.size());
	ASSERT_EQ(actual.components.size(), expected.components.size());
	ASSERT_FALSE(actual.quant_tables.empty());

	for (size_t i = 0; i < actual.components.size(); ++i) {
		const auto& component          = actual.components[i];
		const auto& expected_component = expected.components[i];
		EXPECT_EQ(component.component_id, expected_component.component_id);
		EXPECT_EQ(component.h_samp_factor, expected_component.h_samp_factor);
		EXPECT_EQ(component.v_samp_factor, expected_component.v_samp_factor);
		EXPECT_EQ(component.quant_tbl_no, expected_component.quant_tbl_no);
		EXPECT_NE(component.quant_table_fingerprint, 0U);
		const auto table = std::find_if(actual.quant_tables.begin(),
		                                actual.quant_tables.end(),
		                                [&](const fastlens::jpeg::JpegQuantTableMetadata& candidate) {
			                                return candidate.table_id == component.quant_tbl_no;
		                                });
		ASSERT_NE(table, actual.quant_tables.end());
		EXPECT_NE(
		    std::find_if(table->values.begin(), table->values.end(), [](const uint16_t value) { return value != 0; }),
		          table->values.end());
	}

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, DeviceBatchReadsCropIntoImageMajorDctBlocks) {
	int        device_count  = 0;
	const auto device_status = cudaGetDeviceCount(&device_count);
	if (device_status != cudaSuccess || device_count == 0) {
		GTEST_SKIP() << "CUDA device is not available";
	}

	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir = std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_device_batch_" + std::to_string(suffix));
	const auto path0 = dir / "input0.jpg";
	const auto path1 = dir / "input1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 16, 16);
	write_test_jpeg(path1, 16, 16);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 2;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctShardDatasetReader                  reader(output_dir / "manifest.bin");
	const std::vector<fastlens::jpeg::JpegDctImageCropRequest> requests {
	    fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {0, 0, 8, 8}},
	    fastlens::jpeg::JpegDctImageCropRequest {1, fastlens::jpeg::JpegDctCropBox {0, 0, 8, 8}},
	};
	auto batch = reader.ReadDeviceDctBatch(requests);

	ASSERT_EQ(batch.layout(), fastlens::jpeg::JpegDctDeviceLayout::kImageMajorComponentBlockCoeff);
	ASSERT_EQ(batch.image_count(), requests.size());
	ASSERT_NE(batch.device_coefficients(), nullptr);
	ASSERT_EQ(batch.coefficients_per_block(), fastlens::jpeg::detail::kJpegDctCoefficientCount);
	ASSERT_EQ(batch.selected_coefficients(), all_dct_coefficients());
	ASSERT_EQ(batch.coefficient_count(), batch.block_count() * batch.coefficients_per_block());
	ASSERT_EQ(batch.image_layouts().size(), requests.size());
	ASSERT_EQ(batch.block_metadata().size(), batch.block_count());
	ASSERT_EQ(batch.rowgroups().size(), batch.rowgroup_count());
	EXPECT_GT(batch.rowgroup_count(), 0U);
	EXPECT_EQ(batch.image_layouts()[0].block_offset, 0U);
	EXPECT_GT(batch.image_layouts()[0].block_count, 0U);
	EXPECT_EQ(batch.image_layouts()[1].block_offset, batch.image_layouts()[0].block_count);
	EXPECT_GT(batch.image_layouts()[1].block_count, 0U);

	const auto expect_batch_matches_materialized = [&](const fastlens::jpeg::JpegDctDeviceBatch& batch_to_check) {
		ASSERT_EQ(batch_to_check.coefficient_count(),
		          batch_to_check.block_count() * batch_to_check.coefficients_per_block());
		ASSERT_EQ(batch_to_check.selected_coefficients().size(), batch_to_check.coefficients_per_block());
		ASSERT_NE(batch_to_check.device_coefficients(), nullptr);

		std::vector<int16_t> host(batch_to_check.coefficient_count());
		ASSERT_EQ(cudaMemcpy(host.data(),
		                     batch_to_check.device_coefficients(),
		                     batch_to_check.coefficient_bytes(),
		                     cudaMemcpyDeviceToHost),
		          cudaSuccess);

		for (size_t output_block_idx = 0; output_block_idx < batch_to_check.block_metadata().size();
		     ++output_block_idx) {
			const auto& meta         = batch_to_check.block_metadata()[output_block_idx];
			const auto  materialized = reader.MaterializeImageDct(meta.global_image_index);
			const auto* expected     = static_cast<const fastlens::jpeg::MaterializedJpegDctBlock*>(nullptr);
			for (const auto& block : materialized.blocks) {
				if (block.semantic_slot_id == meta.semantic_slot_id && block.block_x == meta.block_x &&
				    block.block_y == meta.block_y) {
					expected = &block;
					break;
				}
			}
			ASSERT_NE(expected, nullptr);
			for (size_t coeff_slot = 0; coeff_slot < batch_to_check.coefficients_per_block(); ++coeff_slot) {
				const auto coeff_idx = batch_to_check.selected_coefficients()[coeff_slot];
				EXPECT_EQ(host[output_block_idx * batch_to_check.coefficients_per_block() + coeff_slot],
				          expected->coefficients[coeff_idx]);
			}
		}
		};

		expect_batch_matches_materialized(batch);
		const auto dense_stats = batch.execution_stats();
		EXPECT_GT(dense_stats.decoded_gather_item_count, 0U);
		EXPECT_EQ(dense_stats.decoded_projection_item_count, 0U);

		fastlens::jpeg::JpegDctDeviceBatchOptions selected_options;
		const std::vector<uint8_t>            selected_coefficients {0U, 2U, 5U};
	selected_options.coefficient_selection.coefficients = selected_coefficients;

	auto selected_crop_batch = reader.ReadDeviceDctBatch(requests, selected_options);
	ASSERT_EQ(selected_crop_batch.coefficients_per_block(), selected_coefficients.size());
	ASSERT_EQ(selected_crop_batch.selected_coefficients(), selected_coefficients);
	ASSERT_EQ(selected_crop_batch.coefficient_count(),
	          selected_crop_batch.block_count() * selected_coefficients.size());
	expect_batch_matches_materialized(selected_crop_batch);
	const auto selected_crop_stats = selected_crop_batch.execution_stats();
	EXPECT_EQ(selected_crop_stats.decoded_gather_item_count, selected_crop_batch.block_count());
	EXPECT_GT(selected_crop_stats.gather_kernel_launch_count, 0U);
	EXPECT_EQ(selected_crop_stats.decoded_projection_item_count, 0U);

	const std::vector<fastlens::jpeg::JpegDctImageCropRequest> full_image_requests {
	    fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {}},
	};
	auto selected_full_batch = reader.ReadDeviceDctBatch(full_image_requests, selected_options);
	ASSERT_EQ(selected_full_batch.image_count(), 1U);
	ASSERT_EQ(selected_full_batch.coefficients_per_block(), selected_coefficients.size());
	ASSERT_EQ(selected_full_batch.selected_coefficients(), selected_coefficients);
	ASSERT_EQ(selected_full_batch.coefficient_count(),
	          selected_full_batch.block_count() * selected_coefficients.size());
	expect_batch_matches_materialized(selected_full_batch);

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, DeviceBatchReadsTransformedGridWithRgbNoMoreProfile) {
	int        device_count  = 0;
	const auto device_status = cudaGetDeviceCount(&device_count);
	if (device_status != cudaSuccess || device_count == 0) {
		GTEST_SKIP() << "CUDA device is not available";
	}

	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_transformed_grid_device_" + std::to_string(suffix));
	const auto path0 = dir / "input0.jpg";
	const auto path1 = dir / "input1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 32, 32);
	write_test_jpeg(path1, 64, 40);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 2;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctDeviceBatchOptions options;
	options.enable_planless_execution = false;
	options.layout               = fastlens::jpeg::JpegDctDeviceLayout::kTransformedDctGrid;
	options.grid_transform       = fastlens::profiles::rgbnomore_val_dct_grid_transform();
	options.cache_capacity_bytes = 1U << 20U;

	fastlens::jpeg::JpegDctShardDatasetReader reader(output_dir / "manifest.bin");
	const std::vector<fastlens::jpeg::JpegDctImageCropRequest> requests {
	    fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {}},
	    fastlens::jpeg::JpegDctImageCropRequest {1, fastlens::jpeg::JpegDctCropBox {}},
	};
	auto batch = reader.ReadDeviceDctBatch(requests, options);

	EXPECT_EQ(batch.layout(), fastlens::jpeg::JpegDctDeviceLayout::kTransformedDctGrid);
	EXPECT_EQ(batch.image_count(), requests.size());
	EXPECT_EQ(batch.selected_coefficients(), all_dct_coefficients());
	EXPECT_EQ(batch.coefficients_per_block(), fastlens::jpeg::detail::kJpegDctCoefficientCount);
	EXPECT_EQ(batch.ycbcr_dct_grid_shape().y, (std::array<size_t, 6> {2U, 1U, 28U, 28U, 8U, 8U}));
	EXPECT_EQ(batch.ycbcr_dct_grid_shape().cbcr, (std::array<size_t, 6> {2U, 2U, 14U, 14U, 8U, 8U}));
	EXPECT_EQ(batch.y_coefficient_count(), batch.ycbcr_dct_grid_shape().y_count());
	EXPECT_EQ(batch.cbcr_coefficient_count(), batch.ycbcr_dct_grid_shape().cbcr_count());
	ASSERT_NE(batch.y_coefficients(), nullptr);
	ASSERT_NE(batch.cbcr_coefficients(), nullptr);

	std::vector<int16_t> y_host(batch.y_coefficient_count());
	std::vector<int16_t> cbcr_host(batch.cbcr_coefficient_count());
	ASSERT_EQ(
	    cudaMemcpy(y_host.data(), batch.y_coefficients(), y_host.size() * sizeof(int16_t), cudaMemcpyDeviceToHost),
	          cudaSuccess);
	ASSERT_EQ(
	    cudaMemcpy(
	        cbcr_host.data(), batch.cbcr_coefficients(), cbcr_host.size() * sizeof(int16_t), cudaMemcpyDeviceToHost),
	          cudaSuccess);
	const auto stats = batch.execution_stats();
	EXPECT_EQ(stats.plan_cache_hits, 0U);
	EXPECT_EQ(stats.plan_cache_misses, 1U);
	EXPECT_EQ(stats.projection_item_count, 0U);
	EXPECT_EQ(stats.decoded_projection_item_count, 0U);
	EXPECT_GT(stats.fixed_transform_item_count, 0U);
	EXPECT_EQ(stats.fixed_transform_image_count, requests.size());
	EXPECT_EQ(stats.fixed_transform_component_count, requests.size() * 3U);
	EXPECT_EQ(stats.fixed_transform_source_block_count, batch.block_count());
	EXPECT_EQ(stats.fixed_transform_output_block_count,
	          (batch.y_coefficient_count() + batch.cbcr_coefficient_count()) / 64U);
	EXPECT_GT(stats.materialize_kernel_launch_count, 0U);
	EXPECT_GT(stats.fixed_grid_round_ms, 0.0);

	auto cached_plan_batch = reader.ReadDeviceDctBatch(requests, options);
	const auto cached_plan_stats = cached_plan_batch.execution_stats();
	EXPECT_EQ(cached_plan_stats.plan_cache_hits, 1U);
	EXPECT_EQ(cached_plan_stats.plan_cache_misses, 0U);
	EXPECT_GT(cached_plan_batch.cache_stats().hits, 0U);
	EXPECT_EQ(cached_plan_stats.fixed_transform_component_count, stats.fixed_transform_component_count);
	EXPECT_EQ(cached_plan_stats.fixed_transform_source_block_count, stats.fixed_transform_source_block_count);
	EXPECT_EQ(cached_plan_stats.fixed_transform_output_block_count, stats.fixed_transform_output_block_count);
	EXPECT_GT(cached_plan_stats.fixed_transform_ms, 0.0);
	EXPECT_EQ(cached_plan_stats.cached_gather_ms, 0.0);
	EXPECT_EQ(cached_plan_stats.resize_weight_build_ms, 0.0);
	EXPECT_EQ(cached_plan_stats.dct_resize_weight_cache_hits, 0U);
	EXPECT_EQ(cached_plan_stats.dct_resize_weight_cache_misses, 0U);
	EXPECT_EQ(cached_plan_stats.dct_conversion_matrix_cache_hits, 0U);
	EXPECT_EQ(cached_plan_stats.dct_conversion_matrix_cache_misses, 0U);

	{
		fastlens::jpeg::JpegDctShardDatasetReader cache_reader(output_dir / "manifest.bin");
		auto cache_options                 = options;
		cache_options.cache_capacity_bytes = 0;
		cache_options.plan_cache_capacity  = 3;
		const std::vector<fastlens::jpeg::JpegDctImageCropRequest> requests0 {
		    fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {}},
		};
		const std::vector<fastlens::jpeg::JpegDctImageCropRequest> requests1 {
		    fastlens::jpeg::JpegDctImageCropRequest {1, fastlens::jpeg::JpegDctCropBox {}},
		};
		EXPECT_EQ(cache_reader.ReadDeviceDctBatch(requests0, cache_options).execution_stats().plan_cache_misses, 1U);
		EXPECT_EQ(cache_reader.ReadDeviceDctBatch(requests1, cache_options).execution_stats().plan_cache_misses, 1U);
		EXPECT_EQ(cache_reader.ReadDeviceDctBatch(requests, cache_options).execution_stats().plan_cache_misses, 1U);

		cache_options.plan_cache_capacity = 1;
		const auto shrink_stats = cache_reader.ReadDeviceDctBatch(requests0, cache_options).execution_stats();
		EXPECT_EQ(shrink_stats.plan_cache_hits, 1U);
		EXPECT_EQ(shrink_stats.plan_cache_misses, 0U);
		EXPECT_EQ(shrink_stats.plan_cache_evictions, 2U);

		cache_options.plan_cache_capacity = 0;
		const auto disabled_stats = cache_reader.ReadDeviceDctBatch(requests0, cache_options).execution_stats();
		EXPECT_EQ(disabled_stats.plan_cache_misses, 1U);
		EXPECT_EQ(disabled_stats.plan_cache_evictions, 1U);

		cache_options.plan_cache_capacity = 1;
		const auto reenabled_stats = cache_reader.ReadDeviceDctBatch(requests0, cache_options).execution_stats();
		EXPECT_EQ(reenabled_stats.plan_cache_hits, 0U);
		EXPECT_EQ(reenabled_stats.plan_cache_misses, 1U);
	}

	// Explicit expanded execution uses a grouped reduction. With no decoded
	// cache, identical executions must use the plan-wide grouped reduction rather than unordered atomic
	// accumulation into the same output coefficients. Use a separate reader so this regression does not
	// alter the cache state checked above.
	{
		fastlens::jpeg::JpegDctShardDatasetReader deterministic_reader(output_dir / "manifest.bin");
		auto                                  deterministic_options = options;
		deterministic_options.cache_capacity_bytes                  = 0U;
		deterministic_options.plan_cache_capacity                   = 0U;
		deterministic_options.decode_batch_rowgroups                = 1U;
		deterministic_options.enable_rowgroup_prefetch              = false;
		const auto copy_transformed_grid                            = [](const fastlens::jpeg::JpegDctDeviceBatch& source) {
            std::pair<std::vector<int16_t>, std::vector<int16_t>> host {
                std::vector<int16_t>(source.y_coefficient_count()),
                std::vector<int16_t>(source.cbcr_coefficient_count()),
            };
            EXPECT_EQ(cudaMemcpy(host.first.data(),
                                 source.y_coefficients(),
                                 host.first.size() * sizeof(int16_t),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(cudaMemcpy(host.second.data(),
                                 source.cbcr_coefficients(),
                                 host.second.size() * sizeof(int16_t),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            return host;
		};
		const auto deterministic_batch = deterministic_reader.ReadDeviceDctBatch(requests, deterministic_options);
		const auto deterministic_grid  = copy_transformed_grid(deterministic_batch);
		const auto repeated_batch      = deterministic_reader.ReadDeviceDctBatch(requests, deterministic_options);
		const auto repeated_grid       = copy_transformed_grid(repeated_batch);
		EXPECT_EQ(deterministic_grid, repeated_grid);
	}

	auto empty_batch = reader.ReadDeviceDctBatch({}, options);
	EXPECT_EQ(empty_batch.layout(), fastlens::jpeg::JpegDctDeviceLayout::kTransformedDctGrid);
	EXPECT_EQ(empty_batch.image_count(), 0U);
	EXPECT_EQ(empty_batch.y_coefficient_count(), 0U);
	EXPECT_EQ(empty_batch.cbcr_coefficient_count(), 0U);
	EXPECT_EQ(empty_batch.y_coefficients(), nullptr);
	EXPECT_EQ(empty_batch.cbcr_coefficients(), nullptr);
	EXPECT_EQ(empty_batch.ycbcr_dct_grid_shape().y, (std::array<size_t, 6> {0U, 1U, 28U, 28U, 8U, 8U}));
	EXPECT_EQ(empty_batch.ycbcr_dct_grid_shape().cbcr, (std::array<size_t, 6> {0U, 2U, 14U, 14U, 8U, 8U}));

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, TransformedGridSupportsArbitraryCoefficientSelections) {
	int device_count = 0;
	if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
		GTEST_SKIP() << "CUDA device is not available";
	}

	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir = std::filesystem::temp_directory_path() /
	                 ("fastlens_jpeg_dct_generic_coefficient_selection_" + std::to_string(suffix));
	const auto path0 = dir / "input0.jpg";
	const auto path1 = dir / "input1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 32, 32);
	write_test_jpeg(path1, 64, 40);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 2U;
	shard_options.rowgroup_vectors    = 1U;
	shard_options.rowgroups_per_shard = 256U;
	const auto output_dir = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls(
	    {path0, path1}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctShardDatasetReader reader(output_dir / "manifest.bin");
	const std::vector<fastlens::jpeg::JpegDctImageCropRequest> requests {
	    {0U, {}},
	    {1U, {}},
	};
	const auto copy_grid = [](const fastlens::jpeg::JpegDctDeviceBatch& batch) {
		std::pair<std::vector<int16_t>, std::vector<int16_t>> host {
		    std::vector<int16_t>(batch.y_coefficient_count()),
		    std::vector<int16_t>(batch.cbcr_coefficient_count()),
		};
		EXPECT_EQ(cudaMemcpy(host.first.data(),
		                     batch.y_coefficients(),
		                     host.first.size() * sizeof(int16_t),
		                     cudaMemcpyDeviceToHost),
		          cudaSuccess);
		EXPECT_EQ(cudaMemcpy(host.second.data(),
		                     batch.cbcr_coefficients(),
		                     host.second.size() * sizeof(int16_t),
		                     cudaMemcpyDeviceToHost),
		          cudaSuccess);
		return host;
	};

	std::vector<uint8_t> all(64U);
	std::iota(all.begin(), all.end(), uint8_t {0U});
	const std::array<std::vector<uint8_t>, 3> selections {{
	    {5U},
	    {5U, 0U, 2U},
	    all,
	}};
	for (const auto& selection : selections) {
		for (const bool identity : {false, true}) {
			fastlens::jpeg::JpegDctDeviceBatchOptions planless_options;
			planless_options.layout                             = fastlens::jpeg::JpegDctDeviceLayout::kTransformedDctGrid;
			planless_options.grid_transform                     = fastlens::profiles::rgbnomore_val_dct_grid_transform();
			planless_options.enable_planless_execution          = true;
			planless_options.cache_capacity_bytes               = 0U;
			planless_options.plan_cache_capacity                = 0U;
			planless_options.coefficient_selection.coefficients = selection;
			auto selected_requests                              = requests;
			if (identity) {
				auto& transform                 = *planless_options.grid_transform;
				transform.y_output_width_blocks = transform.y_output_height_blocks = 4U;
				transform.cbcr_output_width_blocks = transform.cbcr_output_height_blocks = 2U;
				transform.crop_reference_width_blocks = transform.crop_reference_height_blocks = 4U;
				for (auto& request : selected_requests) {
					request.source_crop = fastlens::jpeg::JpegDctCropBox {0U, 0U, 32U, 32U};
				}
			}
			auto reference_options                      = planless_options;
			reference_options.enable_planless_execution = false;

			auto actual    = reader.ReadDeviceDctBatch(selected_requests, planless_options);
			auto reference = reader.ReadDeviceDctBatch(selected_requests, reference_options);
			EXPECT_EQ(copy_grid(actual), copy_grid(reference)) << "selection size " << selection.size();
			EXPECT_EQ(actual.selected_coefficients(), selection);
			EXPECT_EQ(actual.coefficients_per_block(), selection.size());
			EXPECT_EQ(actual.grid_output_data_type(), fastlens::jpeg::JpegDctGridOutputDataType::kInt16);
			EXPECT_EQ(actual.ycbcr_dct_grid_shape().y,
			          (std::array<size_t, 6> {2U, 1U, identity ? 4U : 28U, identity ? 4U : 28U, 8U, 8U}));
			EXPECT_EQ(actual.ycbcr_dct_grid_shape().cbcr,
			          (std::array<size_t, 6> {2U, 2U, identity ? 2U : 14U, identity ? 2U : 14U, 8U, 8U}));
		}
	}

	// Arbitrary component/channel order, normalization, flip, and frequency-mixing chroma resize.
	for (const auto layout : {fastlens::jpeg::JpegDctPhysicalLayout::kSpatialMajorImageMinor}) {
		auto projected_shards                      = shard_options;
		projected_shards.physical_layout           = layout;
		projected_shards.physical_layout_specified = true;
		std::vector<std::filesystem::path> projected_paths {path0, path1};
		if (layout == fastlens::jpeg::JpegDctPhysicalLayout::kSpatialMajorImageMinor) {
			// Match the production-profile fixture's scale so the real sidecar
			// satisfies its 1% storage limit. Requests below still read four crops.
			const auto block_input = dir / "block_input.jpg";
			write_test_jpeg(block_input, 512, 512);
			projected_paths.assign(64U, block_input);
			projected_shards.shard_images                  = 64U;
			projected_shards.shard_images_specified        = true;
			projected_shards.rowgroup_vectors_specified    = true;
			projected_shards.rowgroups_per_shard           = 512U;
			projected_shards.rowgroups_per_shard_specified = true;
		}
		const auto projected_dir =
		    dir / (layout == fastlens::jpeg::JpegDctPhysicalLayout::kSpatialMajorImageMinor ? "block_projected"
		                                                                                : "image_projected");
		fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls(
		    projected_paths, projected_dir, reader_options, projected_shards);
		fastlens::jpeg::JpegDctShardDatasetReader projected_reader(projected_dir / "manifest.bin");
		for (const uint32_t size : {4U, 2U, 7U, 8U, 12U, 16U, 32U}) {
			fastlens::jpeg::JpegDctDeviceBatchOptions options;
			options.layout                 = fastlens::jpeg::JpegDctDeviceLayout::kTransformedDctGrid;
			options.grid_transform         = fastlens::profiles::rgbnomore_val_dct_grid_transform();
			options.cache_capacity_bytes   = 0;
			options.plan_cache_capacity    = 0;
			options.decode_batch_rowgroups = 1;
			auto& spec                     = *options.grid_transform;
			spec.y_output_width_blocks = spec.y_output_height_blocks = size;
			spec.cbcr_output_width_blocks = spec.cbcr_output_height_blocks = size;
			spec.crop_reference_width_blocks = spec.crop_reference_height_blocks = 4;
			spec.require_all_coefficients                                        = true;
			spec.output_data_type = fastlens::jpeg::JpegDctGridOutputDataType::kFloat32;
			spec.output_add       = 0.25F;
			spec.output_scale     = 0.75F;
			auto cropped          = requests;
			cropped.insert(cropped.end(), requests.begin(), requests.end());
			for (auto& request : cropped)
				request.source_crop = {0, 0, 32, 32};
			if (layout == fastlens::jpeg::JpegDctPhysicalLayout::kSpatialMajorImageMinor) {
				// Two repeated geometries exercise the mixed-template task stream.
				cropped[2].source_crop = {16, 16, 32, 32};
				cropped[3].source_crop = {16, 16, 32, 32};
			}
			cropped[1].horizontal_flip = true;
			auto               full    = projected_reader.ReadDeviceDctBatch(cropped, options);
			std::vector<float> y(full.y_coefficient_count()), c(full.cbcr_coefficient_count());
			ASSERT_EQ(
			    cudaMemcpy(y.data(), full.y_float_coefficients(), y.size() * sizeof(float), cudaMemcpyDeviceToHost),
			    cudaSuccess);
			ASSERT_EQ(
			    cudaMemcpy(c.data(), full.cbcr_float_coefficients(), c.size() * sizeof(float), cudaMemcpyDeviceToHost),
			    cudaSuccess);
			spec.output_channels = {{2, 7, 0.125F, 1.7F}, {0, 0, -2.0F, 3.0F}, {1, 4, 0.5F, 0.7F}};
			// Mixed luma/chroma expansion must preserve whole source tiles while
			// respecting a budget that is not divisible by their output counts.
			if (size == 8U || size == 32U) {
				options.scheduling_policy           = fastlens::jpeg::JpegDctSchedulingPolicy::kLimitedOverlap;
				options.transform_blocks_per_launch = 513U;
				options.transform_ctas_per_launch   = 7U;
			}
			options.output_batch_images = 2U;
			auto         projected = projected_reader.ReadDeviceDctBatch(cropped, options);
			const size_t spatial   = size * size;
			if (size == 8U || size == 32U) {
				const auto stats = projected.execution_stats();
				EXPECT_LE(stats.planless_transform_max_output_blocks_per_launch, 513U);
				EXPECT_LE(stats.planless_transform_max_blocks_per_launch, 7U);
				EXPECT_GT(stats.planless_transform_kernel_launch_count, 1U);
			}
			if (layout == fastlens::jpeg::JpegDctPhysicalLayout::kSpatialMajorImageMinor) {
				const auto stats = projected.execution_stats();
				EXPECT_GT(stats.planless_transform_active_output_schedule_build_count, 0U);
				EXPECT_EQ(stats.planless_transform_output_block_count,
				          full.execution_stats().planless_transform_output_block_count);
				EXPECT_EQ(stats.planless_transform_dense_output_block_count,
				          stats.planless_transform_output_block_count);
				if (size % 4U == 0)
					EXPECT_EQ(stats.fixed_grid_finalize_kernel_launch_count, 0U);
			}
			ASSERT_EQ(projected.projected_shape(), (std::array<size_t, 6> {4, 3, size, size, 1, 1}));
			ASSERT_EQ(projected.cbcr_coefficient_count(), 0U);
			ASSERT_EQ(projected.y_coefficient_count(), 4U * 3U * spatial);
			std::vector<float> actual(projected.y_coefficient_count());
			cudaStream_t       consumer;
			ASSERT_EQ(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking), cudaSuccess);
			for (size_t image = 0; image < cropped.size(); ++image) {
				ASSERT_EQ(cudaStreamWaitEvent(
				              consumer, static_cast<cudaEvent_t>(projected.cuda_image_completion_event(image)), 0),
				          cudaSuccess);
				EXPECT_EQ(cudaMemcpyAsync(actual.data() + image * 3U * spatial,
				                          projected.y_float_coefficients_async() + image * 3U * spatial,
				                          3U * spatial * sizeof(float),
				                          cudaMemcpyDeviceToHost,
				                          consumer),
				          cudaSuccess);
			}
			EXPECT_EQ(cudaStreamSynchronize(consumer), cudaSuccess);
			EXPECT_EQ(cudaStreamDestroy(consumer), cudaSuccess);
			for (size_t image = 0; image < 4; ++image) {
				for (size_t channel = 0; channel < spec.output_channels.size(); ++channel) {
					const auto& entry = spec.output_channels[channel];
					for (size_t xy = 0; xy < spatial; ++xy) {
						const float value =
						    entry.component == 0
						        ? y[(image * spatial + xy) * 64 + entry.frequency]
						        : c[((image * 2 + entry.component - 1) * spatial + xy) * 64 + entry.frequency];
						EXPECT_FLOAT_EQ(actual[(image * 3 + channel) * spatial + xy],
						                (value - entry.subtract) / entry.divide);
					}
				}
			}
			spec.output_channels.push_back(spec.output_channels[0]);
			EXPECT_THROW(projected_reader.ReadDeviceDctBatch(cropped, options), std::runtime_error);
		}
	}

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, TransformedGridHonorsExplicitPerImageTrainingCrops) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_training_crop_plan_" + std::to_string(suffix));
	const auto path0 = dir / "input0.jpg";
	const auto path1 = dir / "input1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 64, 64);
	write_test_jpeg(path1, 64, 64);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 2;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctDeviceBatchOptions options;
	options.enable_planless_execution = false;
	options.layout         = fastlens::jpeg::JpegDctDeviceLayout::kTransformedDctGrid;
	options.grid_transform = fastlens::profiles::rgbnomore_val_dct_grid_transform();
	const std::vector<fastlens::jpeg::JpegDctImageCropRequest> requests {
	    {0U, {0U, 0U, 32U, 32U}, false, "train/zero.jpg", "augmentation-zero"},
	    {1U, {32U, 32U, 32U, 32U}, true, "train/one.jpg", "augmentation-one"},
	};
	fastlens::jpeg::JpegDctShardDatasetReader reader(output_dir / "manifest.bin");
	const auto preview = reader.PlanDeviceDctBatch(requests, options);
	bool       first_has_top_left_y     = false;
	bool       second_has_bottom_right_y = false;
	for (const auto& block : preview.block_metadata) {
		if (block.request_index == 0U && block.semantic_slot_id == 0U && block.block_x == 0U && block.block_y == 0U) {
			first_has_top_left_y = true;
		}
		if (block.request_index == 1U && block.semantic_slot_id == 0U && block.block_x == 7U && block.block_y == 7U) {
			second_has_bottom_right_y = true;
		}
	}
	EXPECT_TRUE(first_has_top_left_y);
	EXPECT_TRUE(second_has_bottom_right_y);
	std::filesystem::remove_all(dir);
}

TEST(JpegDct, DirectDctTrainingFlipMatchesDctRuleAndPreservesProvenance) {
	int        device_count  = 0;
	const auto device_status = cudaGetDeviceCount(&device_count);
	if (device_status != cudaSuccess || device_count == 0) {
		GTEST_SKIP() << "CUDA device is not available";
	}

	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir = std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_training_flip_" + std::to_string(suffix));
	const auto path = dir / "input.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path, 64, 64);
	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 1;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctDeviceBatchOptions options;
	options.layout                 = fastlens::jpeg::JpegDctDeviceLayout::kTransformedDctGrid;
	options.grid_transform         = fastlens::profiles::rgbnomore_val_dct_grid_transform();
	options.plan_cache_capacity    = 0;
	options.enable_planless_execution = true;
	fastlens::jpeg::DirectDctRuntime runtime(output_dir / "manifest.bin");
	const std::vector<fastlens::jpeg::JpegDctImageCropRequest> plain_request {
	    {0U, {0U, 0U, 64U, 64U}, false, "train/sample.jpg", "plain-key"},
	};
	const std::vector<fastlens::jpeg::JpegDctImageCropRequest> flipped_request {
	    {0U, {0U, 0U, 64U, 64U}, true, "train/sample.jpg", "flipped-key"},
	};
	auto plain   = runtime.ReadBatch(plain_request, options);
	auto flipped = runtime.ReadBatch(flipped_request, options);
	ASSERT_EQ(flipped.transform_requests().size(), 1U);
	EXPECT_TRUE(flipped.transform_requests()[0].horizontal_flip);
	EXPECT_EQ(flipped.transform_requests()[0].logical_sample_id, "train/sample.jpg");
	EXPECT_EQ(flipped.transform_requests()[0].augmentation_key, "flipped-key");

	std::vector<int16_t> plain_y(plain.y_coefficient_count());
	std::vector<int16_t> flipped_y(flipped.y_coefficient_count());
	std::vector<int16_t> plain_cbcr(plain.cbcr_coefficient_count());
	std::vector<int16_t> flipped_cbcr(flipped.cbcr_coefficient_count());
	ASSERT_EQ(
	    cudaMemcpy(plain_y.data(), plain.y_device_data(), plain_y.size() * sizeof(int16_t), cudaMemcpyDeviceToHost),
	          cudaSuccess);
	ASSERT_EQ(
	    cudaMemcpy(
	        flipped_y.data(), flipped.y_device_data(), flipped_y.size() * sizeof(int16_t), cudaMemcpyDeviceToHost),
	          cudaSuccess);
	ASSERT_EQ(
	    cudaMemcpy(
	        plain_cbcr.data(), plain.cbcr_device_data(), plain_cbcr.size() * sizeof(int16_t), cudaMemcpyDeviceToHost),
	          cudaSuccess);
	ASSERT_EQ(cudaMemcpy(flipped_cbcr.data(),
	                     flipped.cbcr_device_data(),
	                     flipped_cbcr.size() * sizeof(int16_t),
	                     cudaMemcpyDeviceToHost),
	          cudaSuccess);
	const auto check_flip = [](const std::vector<int16_t>& source,
	                           const std::vector<int16_t>& actual,
	                           const uint32_t channels,
	                           const uint32_t height,
	                           const uint32_t width) {
		for (uint32_t channel = 0; channel < channels; ++channel) {
			for (uint32_t y = 0; y < height; ++y) {
				for (uint32_t x = 0; x < width; ++x) {
					for (uint32_t coefficient = 0; coefficient < 64U; ++coefficient) {
						const auto source_index =
						    ((static_cast<size_t>(channel) * height + y) * width + (width - 1U - x)) * 64U +
						    coefficient;
						const auto actual_index =
						    ((static_cast<size_t>(channel) * height + y) * width + x) * 64U + coefficient;
						const auto sign = coefficient % 8U % 2U == 0U ? 1 : -1;
						const auto expected = static_cast<int16_t>(sign * source[source_index]);
						if (actual[actual_index] != expected) {
							ADD_FAILURE() << "DCT horizontal flip mismatch at channel=" << channel << ", y=" << y
							              << ", x=" << x << ", coefficient=" << coefficient << ": expected " << expected
							              << ", got " << actual[actual_index];
							return;
						}
					}
				}
			}
		}
	};
	check_flip(plain_y, flipped_y, 1U, 28U, 28U);
	check_flip(plain_cbcr, flipped_cbcr, 2U, 14U, 14U);
	std::filesystem::remove_all(dir);
}

TEST(JpegDct, DirectDctRuntimeExposesStayOnGpuTensorDescriptor) {
	int        device_count  = 0;
	const auto device_status = cudaGetDeviceCount(&device_count);
	if (device_status != cudaSuccess || device_count == 0) {
		GTEST_SKIP() << "CUDA device is not available";
	}

	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir    = std::filesystem::temp_directory_path() / ("fastlens_direct_dct_runtime_" + std::to_string(suffix));
	const auto path0  = dir / "input0.jpg";
	const auto path1  = dir / "input1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 16, 16);
	write_test_jpeg(path1, 16, 16);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 2;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	const std::vector<uint32_t> image_ids {0U, 1U};
	const std::vector<uint8_t>  selected_coefficients {5U, 0U, 2U};
	fastlens::jpeg::JpegDctDeviceBatchOptions options;
	options.coefficient_selection.coefficients = selected_coefficients;

	fastlens::jpeg::DirectDctRuntime runtime(output_dir / "manifest.bin");
	auto                         batch = runtime.ReadBatch(image_ids, fastlens::jpeg::JpegDctCropBox {0, 0, 8, 8}, options);

	EXPECT_EQ(runtime.image_count(), 2U);
	EXPECT_EQ(batch.global_image_ids(), image_ids);
	EXPECT_EQ(batch.image_count(), image_ids.size());
	EXPECT_EQ(batch.selected_coefficients(), selected_coefficients);
	EXPECT_EQ(batch.coefficients_per_block(), selected_coefficients.size());
	EXPECT_EQ(batch.coefficient_count(), batch.block_count() * selected_coefficients.size());
	ASSERT_EQ(batch.image_layouts().size(), image_ids.size());
	ASSERT_EQ(batch.block_metadata().size(), batch.block_count());
	EXPECT_GT(batch.rowgroups().size(), 0U);

	const auto descriptor = batch.tensor();
	EXPECT_EQ(descriptor.data, batch.device_data());
	EXPECT_EQ(descriptor.shape[0], batch.block_count());
	EXPECT_EQ(descriptor.shape[1], selected_coefficients.size());
	EXPECT_EQ(descriptor.strides[0], selected_coefficients.size());
	EXPECT_EQ(descriptor.strides[1], 1U);
	EXPECT_EQ(descriptor.dtype, fastlens::jpeg::DirectDctTensorDataType::kInt16);
	EXPECT_EQ(descriptor.device, fastlens::jpeg::DirectDctTensorDevice::kCuda);
	EXPECT_GE(descriptor.cuda_device, 0);
	ASSERT_NE(descriptor.data, nullptr);

	auto moved_batch       = std::move(batch);
	const auto moved_tensor = moved_batch.tensor();
	ASSERT_NE(moved_tensor.data, nullptr);
	EXPECT_EQ(moved_tensor.shape[0], moved_batch.block_count());
	EXPECT_EQ(moved_tensor.shape[1], moved_batch.coefficients_per_block());

	std::vector<int16_t> host(moved_batch.coefficient_count());
	ASSERT_EQ(
	    cudaMemcpy(host.data(), moved_batch.device_data(), moved_batch.coefficient_bytes(), cudaMemcpyDeviceToHost),
	          cudaSuccess);

	fastlens::jpeg::JpegDctShardDatasetReader reference_reader(output_dir / "manifest.bin");
	for (size_t output_block_idx = 0; output_block_idx < moved_batch.block_metadata().size(); ++output_block_idx) {
		const auto& meta         = moved_batch.block_metadata()[output_block_idx];
		const auto  materialized = reference_reader.MaterializeImageDct(meta.global_image_index);
		const auto* expected     = static_cast<const fastlens::jpeg::MaterializedJpegDctBlock*>(nullptr);
		for (const auto& block : materialized.blocks) {
			if (block.semantic_slot_id == meta.semantic_slot_id && block.block_x == meta.block_x &&
			    block.block_y == meta.block_y) {
				expected = &block;
				break;
			}
		}
		ASSERT_NE(expected, nullptr);
		for (size_t coeff_slot = 0; coeff_slot < moved_batch.coefficients_per_block(); ++coeff_slot) {
			const auto coeff_idx = moved_batch.selected_coefficients()[coeff_slot];
			EXPECT_EQ(host[output_block_idx * moved_batch.coefficients_per_block() + coeff_slot],
			          expected->coefficients[coeff_idx]);
		}
	}

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, DirectDctRuntimeExposesTransformedGridTensorDescriptors) {
	int        device_count  = 0;
	const auto device_status = cudaGetDeviceCount(&device_count);
	if (device_status != cudaSuccess || device_count == 0) {
		GTEST_SKIP() << "CUDA device is not available";
	}

	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir =
	    std::filesystem::temp_directory_path() / ("fastlens_direct_dct_transformed_grid_runtime_" + std::to_string(suffix));
	const auto path0 = dir / "input0.jpg";
	const auto path1 = dir / "input1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 32, 32);
	write_test_jpeg(path1, 64, 40);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 2;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctDeviceBatchOptions options;
	options.layout         = fastlens::jpeg::JpegDctDeviceLayout::kTransformedDctGrid;
	options.grid_transform = fastlens::profiles::rgbnomore_val_dct_grid_transform();

	const std::vector<uint32_t> image_ids {0U, 1U};
	fastlens::jpeg::DirectDctRuntime runtime(output_dir / "manifest.bin");
	auto                         batch = runtime.ReadBatch(image_ids, fastlens::jpeg::JpegDctCropBox {}, options);

	EXPECT_EQ(batch.global_image_ids(), image_ids);
	EXPECT_EQ(batch.image_count(), image_ids.size());
	EXPECT_EQ(batch.device_batch().layout(), fastlens::jpeg::JpegDctDeviceLayout::kTransformedDctGrid);
	EXPECT_THROW((void)batch.tensor(), std::logic_error);

	const auto y = batch.y_tensor();
	const auto cbcr = batch.cbcr_tensor();
	EXPECT_EQ(y.data, batch.y_device_data());
	EXPECT_EQ(cbcr.data, batch.cbcr_device_data());
	EXPECT_EQ(y.shape, (std::array<size_t, 6> {2U, 1U, 28U, 28U, 8U, 8U}));
	EXPECT_EQ(cbcr.shape, (std::array<size_t, 6> {2U, 2U, 14U, 14U, 8U, 8U}));
	EXPECT_EQ(y.strides, (std::array<size_t, 6> {50176U, 50176U, 1792U, 64U, 8U, 1U}));
	EXPECT_EQ(cbcr.strides, (std::array<size_t, 6> {25088U, 12544U, 896U, 64U, 8U, 1U}));
	EXPECT_EQ(y.dtype, fastlens::jpeg::DirectDctTensorDataType::kInt16);
	EXPECT_EQ(cbcr.dtype, fastlens::jpeg::DirectDctTensorDataType::kInt16);
	EXPECT_EQ(y.device, fastlens::jpeg::DirectDctTensorDevice::kCuda);
	EXPECT_EQ(cbcr.device, fastlens::jpeg::DirectDctTensorDevice::kCuda);
	EXPECT_GE(y.cuda_device, 0);
	EXPECT_EQ(cbcr.cuda_device, y.cuda_device);
	EXPECT_EQ(y.element_count(), batch.y_coefficient_count());
	EXPECT_EQ(cbcr.element_count(), batch.cbcr_coefficient_count());
	ASSERT_NE(y.data, nullptr);
	ASSERT_NE(cbcr.data, nullptr);
	EXPECT_EQ(y.float_data, nullptr);
	EXPECT_EQ(cbcr.float_data, nullptr);

	auto float_options                    = options;
	auto float_transform                  = *float_options.grid_transform;
	float_transform.output_data_type      = fastlens::jpeg::JpegDctGridOutputDataType::kFloat32;
	float_transform.output_add            = 4.0F;
	float_transform.output_scale          = 1.0F / 1020.0F;
	float_options.grid_transform           = float_transform;
	auto float_batch = runtime.ReadBatch(image_ids, fastlens::jpeg::JpegDctCropBox {}, float_options);

	const auto float_y    = float_batch.y_tensor();
	const auto float_cbcr = float_batch.cbcr_tensor();
	EXPECT_EQ(float_y.data, nullptr);
	EXPECT_EQ(float_cbcr.data, nullptr);
	EXPECT_EQ(float_y.float_data, float_batch.y_float_device_data());
	EXPECT_EQ(float_cbcr.float_data, float_batch.cbcr_float_device_data());
	EXPECT_EQ(float_y.raw_data(), float_y.float_data);
	EXPECT_EQ(float_cbcr.raw_data(), float_cbcr.float_data);
	EXPECT_EQ(float_y.shape, y.shape);
	EXPECT_EQ(float_cbcr.shape, cbcr.shape);
	EXPECT_EQ(float_y.strides, y.strides);
	EXPECT_EQ(float_cbcr.strides, cbcr.strides);
	EXPECT_EQ(float_y.dtype, fastlens::jpeg::DirectDctTensorDataType::kFloat32);
	EXPECT_EQ(float_cbcr.dtype, fastlens::jpeg::DirectDctTensorDataType::kFloat32);
	ASSERT_NE(float_y.float_data, nullptr);
	ASSERT_NE(float_cbcr.float_data, nullptr);

	std::vector<int16_t> y_int16(y.element_count());
	std::vector<int16_t> cbcr_int16(cbcr.element_count());
	std::vector<float>   y_float(float_y.element_count());
	std::vector<float>   cbcr_float(float_cbcr.element_count());
	ASSERT_EQ(cudaMemcpy(y_int16.data(), y.data, y_int16.size() * sizeof(int16_t), cudaMemcpyDeviceToHost),
	          cudaSuccess);
	ASSERT_EQ(cudaMemcpy(cbcr_int16.data(), cbcr.data, cbcr_int16.size() * sizeof(int16_t), cudaMemcpyDeviceToHost),
	          cudaSuccess);
	ASSERT_EQ(cudaMemcpy(y_float.data(), float_y.float_data, y_float.size() * sizeof(float), cudaMemcpyDeviceToHost),
	          cudaSuccess);
	ASSERT_EQ(
	    cudaMemcpy(cbcr_float.data(), float_cbcr.float_data, cbcr_float.size() * sizeof(float), cudaMemcpyDeviceToHost),
	          cudaSuccess);
	const auto expect_scaled = [](const std::vector<int16_t>& integer, const std::vector<float>& actual) {
		ASSERT_EQ(integer.size(), actual.size());
		for (size_t index = 0; index < integer.size(); ++index) {
			const float shifted = static_cast<float>(integer[index]) + 4.0F;
			const float expected = shifted * (1.0F / 1020.0F);
			EXPECT_EQ(actual[index], expected) << "coefficient index " << index;
		}
	};
	expect_scaled(y_int16, y_float);
	expect_scaled(cbcr_int16, cbcr_float);
	const auto float_stats = float_batch.execution_stats();
	EXPECT_EQ(float_stats.plan_cache_hits, 0U);
	EXPECT_EQ(float_stats.plan_cache_misses, 0U);
	EXPECT_TRUE(float_stats.fixed_grid_output_float32);
	EXPECT_TRUE(float_stats.fixed_grid_output_affine_applied);
	EXPECT_EQ(float_stats.fixed_grid_finalize_kernel_launch_count, 1U);
	EXPECT_FLOAT_EQ(float_stats.fixed_grid_output_add, 4.0F);
	EXPECT_FLOAT_EQ(float_stats.fixed_grid_output_scale, 1.0F / 1020.0F);

	// The checkpoint transform observes division and subtraction rounding;
	// reducing it to (q+4)/1020 changes the model input.
	float_transform.output_add    = 1024.0F;
	float_transform.output_divide = 2040.0F;
	float_transform.output_scale  = 2.0F;
	float_transform.output_shift  = -1.0F;
	float_options.grid_transform  = float_transform;
	auto ordered_batch            = runtime.ReadBatch(image_ids, fastlens::jpeg::JpegDctCropBox {}, float_options);
	ASSERT_EQ(cudaMemcpy(y_float.data(),
	                     ordered_batch.y_float_device_data(),
	                     y_float.size() * sizeof(float),
	                     cudaMemcpyDeviceToHost),
	          cudaSuccess);
	ASSERT_EQ(cudaMemcpy(cbcr_float.data(), ordered_batch.cbcr_float_device_data(), cbcr_float.size() * sizeof(float),
	                     cudaMemcpyDeviceToHost), cudaSuccess);
	const auto expect_range = [](const std::vector<int16_t>& integer, const std::vector<float>& actual) {
		for (size_t i = 0; i < integer.size(); ++i) {
			const float quotient = static_cast<float>((static_cast<double>(integer[i]) + 1024.0) / 2040.0);
			EXPECT_EQ(actual[i], quotient * 2.0F - 1.0F) << "coefficient index " << i;
		}
	};
	expect_range(y_int16, y_float);
	expect_range(cbcr_int16, cbcr_float);

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, PipelineCompareValidatesDctCoefficientSelectionForCropAndFullImage) {
	int        device_count  = 0;
	const auto device_status = cudaGetDeviceCount(&device_count);
	if (device_status != cudaSuccess || device_count == 0) {
		GTEST_SKIP() << "CUDA device is not available";
	}

	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_pipeline_dct_coeffs_" + std::to_string(suffix));
	const auto path0 = dir / "input0.jpg";
	const auto path1 = dir / "input1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 16, 16);
	write_test_jpeg(path1, 16, 16);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 2;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	fastlens::execution::PipelineBenchmarkConfig cfg;
	cfg.mode                                    = fastlens::execution::PipelineBenchmarkMode::Compare;
	cfg.window_images                           = 1;
	cfg.decode_batch_rowgroups                  = 1;
	cfg.enable_rowgroup_prefetch                = false;
	cfg.coefficient_selection.coefficients      = {0U, 2U, 5U};
	constexpr size_t selected_coefficient_count = 3;
	constexpr double selected_coefficient_ratio = static_cast<double>(selected_coefficient_count) /
	                                              static_cast<double>(fastlens::jpeg::detail::kJpegDctCoefficientCount);
	const auto assert_selected_compare_stage = [&](const fastlens::execution::PipelineBenchmarkStageResult& stage) {
		EXPECT_EQ(stage.coefficients_per_block, selected_coefficient_count);
		EXPECT_EQ(stage.selected_coefficient_count, selected_coefficient_count);
		EXPECT_EQ(stage.full_coefficient_count, fastlens::jpeg::detail::kJpegDctCoefficientCount);
		EXPECT_DOUBLE_EQ(stage.selected_coefficient_ratio, selected_coefficient_ratio);
		EXPECT_GT(stage.output_blocks, 0U);
		EXPECT_EQ(stage.output_coefficients, stage.output_blocks * selected_coefficient_count);
		EXPECT_EQ(stage.output_bytes, stage.output_coefficients * sizeof(int16_t));
	};
	const auto assert_dct_pushdown_stage = [&](const fastlens::execution::PipelineBenchmarkStageResult& stage) {
		assert_selected_compare_stage(stage);
		EXPECT_EQ(stage.decoded_coefficients_per_block, selected_coefficient_count);
		EXPECT_EQ(stage.decoded_coefficients, stage.output_blocks * selected_coefficient_count);
		EXPECT_EQ(stage.decoded_bytes, stage.decoded_coefficients * sizeof(int16_t));
	};
	const auto assert_post_decode_stage = [&](const fastlens::execution::PipelineBenchmarkStageResult& stage) {
		assert_selected_compare_stage(stage);
		EXPECT_EQ(stage.decoded_coefficients_per_block, fastlens::jpeg::detail::kJpegDctCoefficientCount);
		EXPECT_EQ(stage.decoded_coefficients, stage.input_blocks * fastlens::jpeg::detail::kJpegDctCoefficientCount);
		EXPECT_EQ(stage.decoded_bytes, stage.decoded_coefficients * sizeof(int16_t));
	};

	cfg.crop           = fastlens::jpeg::JpegDctCropBox {0, 0, 8, 8};
	const auto cropped = fastlens::execution::benchmark_jpeg_dct_pipeline(output_dir / "manifest.bin", cfg);
	EXPECT_TRUE(cropped.outputs_match) << cropped.mismatch;
	assert_dct_pushdown_stage(cropped.pushdown);
	assert_post_decode_stage(cropped.full_then_crop);

	cfg.crop        = fastlens::jpeg::JpegDctCropBox {};
	const auto full = fastlens::execution::benchmark_jpeg_dct_pipeline(output_dir / "manifest.bin", cfg);
	EXPECT_TRUE(full.outputs_match) << full.mismatch;
	assert_dct_pushdown_stage(full.pushdown);
	assert_post_decode_stage(full.full_then_crop);

	cfg.mode               = fastlens::execution::PipelineBenchmarkMode::DctCompare;
	cfg.crop               = fastlens::jpeg::JpegDctCropBox {0, 0, 8, 8};
	const auto dct_compare = fastlens::execution::benchmark_jpeg_dct_pipeline(output_dir / "manifest.bin", cfg);
	EXPECT_TRUE(dct_compare.outputs_match) << dct_compare.mismatch;
	EXPECT_EQ(dct_compare.full_then_crop.windows, 0U);
	EXPECT_GT(dct_compare.pushdown.windows, 0U);
	EXPECT_GT(dct_compare.dct_post_decode.windows, 0U);
	assert_dct_pushdown_stage(dct_compare.pushdown);
	assert_post_decode_stage(dct_compare.dct_post_decode);

	cfg.mode                  = fastlens::execution::PipelineBenchmarkMode::Auto;
	cfg.crop                  = fastlens::jpeg::JpegDctCropBox {};
		const auto automatic_full = fastlens::execution::benchmark_jpeg_dct_pipeline(output_dir / "manifest.bin", cfg);
		EXPECT_TRUE(automatic_full.outputs_match) << automatic_full.mismatch;
		EXPECT_EQ(automatic_full.auto_pushdown_windows, 0U);
		EXPECT_EQ(automatic_full.auto_full_then_crop_windows, 0U);
		EXPECT_EQ(automatic_full.auto_no_dct_pushdown_windows, 2U);
		EXPECT_EQ(automatic_full.auto_policy_coefficient_pushdown_windows, 0U);
		EXPECT_EQ(automatic_full.auto_policy_savings_too_small_windows, 2U);
		EXPECT_NE(automatic_full.auto_policy_reason.find("savings_too_small"), std::string::npos);
		EXPECT_EQ(automatic_full.pushdown.windows, 0U);
		EXPECT_EQ(automatic_full.full_then_crop.windows, 0U);
		assert_post_decode_stage(automatic_full.auto_no_dct_pushdown);

		cfg.crop                         = fastlens::jpeg::JpegDctCropBox {0, 0, 16, 16};
		const auto automatic_full_crop   = fastlens::execution::benchmark_jpeg_dct_pipeline(output_dir / "manifest.bin", cfg);
		EXPECT_TRUE(automatic_full_crop.outputs_match) << automatic_full_crop.mismatch;
		EXPECT_EQ(automatic_full_crop.auto_policy_fast_gate_windows, 0U);
		EXPECT_EQ(automatic_full_crop.auto_policy_estimate_windows, 2U);
		EXPECT_EQ(automatic_full_crop.auto_pushdown_windows, 0U);
		EXPECT_EQ(automatic_full_crop.auto_full_then_crop_windows, 0U);
		EXPECT_EQ(automatic_full_crop.auto_no_dct_pushdown_windows, 2U);
		EXPECT_EQ(automatic_full_crop.auto_policy_coefficient_pushdown_windows, 0U);
		EXPECT_EQ(automatic_full_crop.auto_policy_savings_too_small_windows, 2U);
		EXPECT_NE(automatic_full_crop.auto_policy_reason.find("savings_too_small"), std::string::npos);
		EXPECT_EQ(automatic_full_crop.pushdown.windows, 0U);
		EXPECT_EQ(automatic_full_crop.full_then_crop.windows, 0U);
		assert_post_decode_stage(automatic_full_crop.auto_no_dct_pushdown);

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, DeviceBatchPlanPreviewMapsPixelCropsToDctBlocks) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir  = std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_plan_preview_" + std::to_string(suffix));
	const auto path = dir / "input.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path, 16, 16);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.component_mode           = fastlens::jpeg::JpegComponentMode::kSingleComponent;
	reader_options.selected_component_index = 0;
	reader_options.validation_mode          = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 1;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctShardDatasetReader reader(output_dir / "manifest.bin");
	const auto                            aligned =
	    reader.PlanDeviceDctBatch({fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {0, 0, 8, 8}}});
	ASSERT_EQ(aligned.image_layouts.size(), 1U);
	EXPECT_EQ(aligned.image_layouts[0].block_offset, 0U);
	EXPECT_EQ(aligned.image_layouts[0].block_count, 1U);
	ASSERT_EQ(aligned.block_metadata.size(), 1U);
	EXPECT_EQ(aligned.block_metadata[0].semantic_slot_id, 0U);
	EXPECT_EQ(aligned.block_metadata[0].block_x, 0U);
	EXPECT_EQ(aligned.block_metadata[0].block_y, 0U);
	EXPECT_EQ(aligned.rowgroups.size(), 1U);
	EXPECT_EQ(aligned.planned_selected_vector_count, 1U);
	EXPECT_EQ(aligned.estimated_selected_vector_count, 1U);
	EXPECT_EQ(aligned.full_vector_count, 1U);
	EXPECT_EQ(aligned.planned_saved_vector_count, 0U);
	EXPECT_EQ(aligned.estimated_saved_vector_count, 0U);
	EXPECT_DOUBLE_EQ(aligned.planned_selected_vector_ratio, 1.0);
	EXPECT_DOUBLE_EQ(aligned.estimated_selected_vector_ratio, 1.0);
	EXPECT_EQ(aligned.coefficients_per_block, fastlens::jpeg::detail::kJpegDctCoefficientCount);
	EXPECT_EQ(aligned.selected_coefficients, all_dct_coefficients());

	fastlens::jpeg::JpegDctDeviceBatchOptions selected_options;
	const std::vector<uint8_t>            selected_coefficients {0U, 2U, 5U};
	selected_options.coefficient_selection.coefficients = selected_coefficients;
	const auto selected                                 = reader.PlanDeviceDctBatch(
        {fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {0, 0, 8, 8}}}, selected_options);
	ASSERT_EQ(selected.image_layouts.size(), 1U);
	EXPECT_EQ(selected.image_layouts[0].block_count, 1U);
	ASSERT_EQ(selected.block_metadata.size(), 1U);
	EXPECT_EQ(selected.coefficients_per_block, selected_coefficients.size());
	EXPECT_EQ(selected.selected_coefficients, selected_coefficients);
	auto prepared_selected = reader.PrepareDeviceDctBatch(
	    {fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {0, 0, 8, 8}}}, selected_options);
	EXPECT_FALSE(prepared_selected.empty());
	EXPECT_EQ(prepared_selected.coefficients_per_block(), selected_coefficients.size());
	EXPECT_EQ(prepared_selected.selected_coefficients(), selected_coefficients);

	fastlens::jpeg::JpegDctDeviceBatchOptions duplicate_options;
	duplicate_options.coefficient_selection.coefficients = {2U, 2U};
	EXPECT_THROW(
	    (void)reader.PlanDeviceDctBatch(
	        {fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {0, 0, 8, 8}}}, duplicate_options),
	    std::invalid_argument);
	fastlens::jpeg::JpegDctDeviceBatchOptions out_of_range_options;
	out_of_range_options.coefficient_selection.coefficients = {64U};
	EXPECT_THROW(
	    (void)reader.PlanDeviceDctBatch(
	        {fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {0, 0, 8, 8}}}, out_of_range_options),
	    std::out_of_range);

	const auto unaligned =
	    reader.PlanDeviceDctBatch({fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {4, 4, 8, 8}}});
	ASSERT_EQ(unaligned.image_layouts.size(), 1U);
	EXPECT_EQ(unaligned.image_layouts[0].block_count, 4U);
	ASSERT_EQ(unaligned.block_metadata.size(), 4U);
	EXPECT_EQ(unaligned.block_metadata[0].block_x, 0U);
	EXPECT_EQ(unaligned.block_metadata[0].block_y, 0U);
	EXPECT_EQ(unaligned.block_metadata[1].block_x, 1U);
	EXPECT_EQ(unaligned.block_metadata[1].block_y, 0U);
	EXPECT_EQ(unaligned.block_metadata[2].block_x, 0U);
	EXPECT_EQ(unaligned.block_metadata[2].block_y, 1U);
	EXPECT_EQ(unaligned.block_metadata[3].block_x, 1U);
	EXPECT_EQ(unaligned.block_metadata[3].block_y, 1U);
	EXPECT_GT(unaligned.rowgroups.size(), 0U);
	EXPECT_LE(unaligned.rowgroups.size(), unaligned.block_metadata.size());
	EXPECT_EQ(unaligned.planned_selected_vector_count, 1U);
	EXPECT_EQ(unaligned.estimated_selected_vector_count, 1U);
	EXPECT_EQ(unaligned.full_vector_count, 1U);
	EXPECT_EQ(unaligned.planned_saved_vector_count, 0U);
	EXPECT_EQ(unaligned.estimated_saved_vector_count, 0U);
	EXPECT_DOUBLE_EQ(unaligned.planned_selected_vector_ratio, 1.0);
	EXPECT_DOUBLE_EQ(unaligned.estimated_selected_vector_ratio, 1.0);

	const auto clipped =
	    reader.PlanDeviceDctBatch({fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {8, 8, 64, 64}}});
	ASSERT_EQ(clipped.image_layouts.size(), 1U);
	EXPECT_EQ(clipped.image_layouts[0].block_count, 1U);
	ASSERT_EQ(clipped.block_metadata.size(), 1U);
	EXPECT_EQ(clipped.block_metadata[0].block_x, 1U);
	EXPECT_EQ(clipped.block_metadata[0].block_y, 1U);
	EXPECT_EQ(clipped.rowgroups.size(), 1U);
	EXPECT_EQ(clipped.planned_selected_vector_count, 1U);
	EXPECT_EQ(clipped.estimated_selected_vector_count, 1U);
	EXPECT_EQ(clipped.full_vector_count, 1U);
	EXPECT_EQ(clipped.planned_saved_vector_count, 0U);
	EXPECT_EQ(clipped.estimated_saved_vector_count, 0U);
	EXPECT_DOUBLE_EQ(clipped.planned_selected_vector_ratio, 1.0);
	EXPECT_DOUBLE_EQ(clipped.estimated_selected_vector_ratio, 1.0);

	const auto full_from_empty_sentinel =
	    reader.PlanDeviceDctBatch({fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {0, 0, 0, 0}}});
	ASSERT_EQ(full_from_empty_sentinel.image_layouts.size(), 1U);
	EXPECT_EQ(full_from_empty_sentinel.image_layouts[0].block_count, 4U);
	ASSERT_EQ(full_from_empty_sentinel.block_metadata.size(), 4U);
	EXPECT_EQ(full_from_empty_sentinel.block_metadata[0].block_x, 0U);
	EXPECT_EQ(full_from_empty_sentinel.block_metadata[0].block_y, 0U);
	EXPECT_EQ(full_from_empty_sentinel.block_metadata[3].block_x, 1U);
	EXPECT_EQ(full_from_empty_sentinel.block_metadata[3].block_y, 1U);

	EXPECT_THROW((void)reader.PlanDeviceDctBatch(
	                 {fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {16, 0, 8, 8}}}),
	             std::out_of_range);
	EXPECT_THROW((void)reader.PlanDeviceDctBatch(
	                 {fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {0, 16, 8, 8}}}),
	             std::out_of_range);

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, DeviceBatchPlanPreviewMapsCropsAcrossComponents) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_plan_preview_components_" + std::to_string(suffix));
	const auto path = dir / "input.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path, 16, 16);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 1;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctShardDatasetReader reader(output_dir / "manifest.bin");
	const auto                            preview =
	    reader.PlanDeviceDctBatch({fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {4, 4, 8, 8}}});
	ASSERT_EQ(preview.image_layouts.size(), 1U);
	ASSERT_EQ(preview.image_layouts[0].block_offset, 0U);
	EXPECT_EQ(preview.image_layouts[0].block_count, preview.block_metadata.size());
	EXPECT_GT(preview.block_metadata.size(), 0U);
	EXPECT_GT(preview.rowgroups.size(), 0U);

	std::set<uint32_t> semantic_slots;
	for (const auto& block : preview.block_metadata) {
		EXPECT_EQ(block.request_index, 0U);
		EXPECT_EQ(block.global_image_index, 0U);
		semantic_slots.insert(block.semantic_slot_id);
	}
	EXPECT_GE(semantic_slots.size(), 3U);

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, DeviceBatchPlanPreviewSupportsConfiguredTransformedGrid) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir    = std::filesystem::temp_directory_path() /
	                 ("fastlens_jpeg_dct_plan_preview_rgbnomore_fixed_" + std::to_string(suffix));
	const auto path0 = dir / "input0.jpg";
	const auto path1 = dir / "input1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 32, 32);
	write_test_jpeg(path1, 64, 40);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 2;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctShardDatasetReader reader(output_dir / "manifest.bin");
	const std::vector<fastlens::jpeg::JpegDctImageCropRequest> requests {
	    fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {}},
	    fastlens::jpeg::JpegDctImageCropRequest {1, fastlens::jpeg::JpegDctCropBox {}},
	};
	fastlens::jpeg::JpegDctDeviceBatchOptions options;
	options.enable_planless_execution = false;
	options.layout         = fastlens::jpeg::JpegDctDeviceLayout::kTransformedDctGrid;
	options.grid_transform = fastlens::profiles::rgbnomore_val_dct_grid_transform();

	const auto preview = reader.PlanDeviceDctBatch(requests, options);
	EXPECT_EQ(preview.layout, fastlens::jpeg::JpegDctDeviceLayout::kTransformedDctGrid);
	ASSERT_EQ(preview.image_layouts.size(), requests.size());
	EXPECT_GT(preview.block_metadata.size(), 0U);
	EXPECT_GT(preview.rowgroups.size(), 0U);
	EXPECT_EQ(preview.coefficients_per_block, fastlens::jpeg::detail::kJpegDctCoefficientCount);
	EXPECT_EQ(preview.selected_coefficients, all_dct_coefficients());
	EXPECT_EQ(preview.ycbcr_dct_grid_shape.y, (std::array<size_t, 6> {2U, 1U, 28U, 28U, 8U, 8U}));
	EXPECT_EQ(preview.ycbcr_dct_grid_shape.cbcr, (std::array<size_t, 6> {2U, 2U, 14U, 14U, 8U, 8U}));

	auto custom_transform                     = *options.grid_transform;
	custom_transform.y_output_width_blocks    = 16;
	custom_transform.y_output_height_blocks   = 12;
	custom_transform.cbcr_output_width_blocks = 8;
	custom_transform.cbcr_output_height_blocks = 6;
	custom_transform.clamp_min                 = -500;
	custom_transform.clamp_max                 = 500;
	fastlens::jpeg::JpegDctDeviceBatchOptions custom_options = options;
	custom_options.grid_transform = custom_transform;
	const auto custom_preview = reader.PlanDeviceDctBatch(requests, custom_options);
	EXPECT_EQ(custom_preview.ycbcr_dct_grid_shape.y, (std::array<size_t, 6> {2U, 1U, 12U, 16U, 8U, 8U}));
	EXPECT_EQ(custom_preview.ycbcr_dct_grid_shape.cbcr, (std::array<size_t, 6> {2U, 2U, 6U, 8U, 8U, 8U}));

	fastlens::jpeg::JpegDctDeviceBatchOptions missing_transform = options;
	missing_transform.grid_transform.reset();
	EXPECT_THROW((void)reader.PlanDeviceDctBatch(requests, missing_transform), std::runtime_error);

	fastlens::jpeg::JpegDctDeviceBatchOptions sparse_options = options;
	sparse_options.coefficient_selection.coefficients    = {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U};
	const auto sparse_preview = reader.PlanDeviceDctBatch(requests, sparse_options);
	EXPECT_EQ(sparse_preview.layout, fastlens::jpeg::JpegDctDeviceLayout::kTransformedDctGrid);
	EXPECT_EQ(sparse_preview.coefficients_per_block, sparse_options.coefficient_selection.coefficients.size());
	EXPECT_EQ(sparse_preview.selected_coefficients, sparse_options.coefficient_selection.coefficients);
	EXPECT_EQ(sparse_preview.ycbcr_dct_grid_shape.y, preview.ycbcr_dct_grid_shape.y);
	EXPECT_EQ(sparse_preview.ycbcr_dct_grid_shape.cbcr, preview.ycbcr_dct_grid_shape.cbcr);
	EXPECT_GT(sparse_preview.block_metadata.size(), 0U);
	EXPECT_GT(sparse_preview.rowgroups.size(), 0U);

	auto int16_affine_transform         = *options.grid_transform;
	int16_affine_transform.output_add   = 4.0F;
	auto int16_affine_options           = options;
	int16_affine_options.grid_transform = int16_affine_transform;
	EXPECT_THROW((void)reader.PlanDeviceDctBatch(requests, int16_affine_options), std::runtime_error);

	auto float_transform                    = *options.grid_transform;
	float_transform.output_data_type        = fastlens::jpeg::JpegDctGridOutputDataType::kFloat32;
	float_transform.output_add              = 4.0F;
	float_transform.output_scale            = 1.0F / 1020.0F;
	auto float_options                  = options;
	float_options.grid_transform        = float_transform;
	const auto float_preview            = reader.PlanDeviceDctBatch(requests, float_options);
	EXPECT_EQ(float_preview.ycbcr_dct_grid_shape.y, preview.ycbcr_dct_grid_shape.y);
	EXPECT_EQ(float_preview.ycbcr_dct_grid_shape.cbcr, preview.ycbcr_dct_grid_shape.cbcr);

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, BlockMajorProductionProfileOutputInitializationIsSelectorStable) {
	const auto* run_gpu_tests = std::getenv("FASTLENS_RUN_GPU_TESTS");
	if (run_gpu_tests == nullptr || std::string(run_gpu_tests) != "1") {
		GTEST_SKIP() << "set FASTLENS_RUN_GPU_TESTS=1 on the target-GPU host";
	}
	int device_count = 0;
	if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
		GTEST_SKIP() << "CUDA device is not available";
	}

	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir = std::filesystem::temp_directory_path() /
	                 ("fastlens_jpeg_dct_block_major_output_initialization_" + std::to_string(suffix));
	std::filesystem::create_directories(dir);
	const auto input_path = dir / "input.jpg";
	write_test_jpeg(input_path, 512, 512);
	constexpr size_t image_count = 64U;
	const std::vector<std::filesystem::path> input_paths(image_count, input_path);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images                  = image_count;
	shard_options.shard_images_specified        = true;
	// The center crop skips the first 16 luma vectors. Use 12 per rowgroup
	// so the crop cuts through a rowgroup and exercises bounded reads.
	shard_options.rowgroup_vectors              = 12U;
	shard_options.rowgroup_vectors_specified    = true;
	shard_options.rowgroups_per_shard           = 512U;
	shard_options.rowgroups_per_shard_specified = true;
	shard_options.physical_layout               = fastlens::jpeg::JpegDctPhysicalLayout::kSpatialMajorImageMinor;
	shard_options.physical_layout_specified     = true;
	const auto output_dir                       = dir / "dataset";
	const auto manifest = fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls(
	    input_paths, output_dir, reader_options, shard_options);
	ASSERT_EQ(manifest.shards.size(), 1U);
	fastlens::jpeg::JpegDctShardDatasetReader reader(output_dir / "manifest.bin");
	std::vector<fastlens::jpeg::JpegDctImageCropRequest> requests;
	requests.reserve(image_count);
	for (size_t image = 0U; image < image_count; ++image) {
		requests.push_back({static_cast<uint32_t>(image), {}});
	}

	auto omitted_options = fastlens::profiles::materialize_direct_dct_options(
	    fastlens::profiles::rgbnomore_validation_center_crop_512_profile());
	ASSERT_TRUE(omitted_options.grid_transform.has_value());
	EXPECT_EQ(omitted_options.grid_transform->crop_reference_width_blocks, 32U);
	EXPECT_EQ(omitted_options.grid_transform->crop_reference_height_blocks, 32U);
	auto explicit_all_options = omitted_options;
	explicit_all_options.coefficient_selection.coefficients = all_dct_coefficients();
	auto prefix_options = omitted_options;
	prefix_options.coefficient_selection.coefficients.resize(32U);
	std::iota(prefix_options.coefficient_selection.coefficients.begin(),
	          prefix_options.coefficient_selection.coefficients.end(),
	          uint8_t {0U});

	const auto preview = reader.PlanDeviceDctBatch(requests, omitted_options);
	EXPECT_TRUE(preview.uses_planless_fixed_transform);
	EXPECT_EQ(preview.compact_image_descriptor_count, image_count);
	EXPECT_TRUE(preview.block_metadata.empty());

	const auto copy_grid = [](const fastlens::jpeg::JpegDctDeviceBatch& batch) {
		std::pair<std::vector<float>, std::vector<float>> host {
		    std::vector<float>(batch.y_coefficient_count()),
		    std::vector<float>(batch.cbcr_coefficient_count())};
		if (!host.first.empty()) {
			EXPECT_EQ(cudaMemcpy(host.first.data(),
			                     batch.y_float_coefficients(),
			                     host.first.size() * sizeof(float),
			                     cudaMemcpyDeviceToHost),
			          cudaSuccess);
		}
		if (!host.second.empty()) {
			EXPECT_EQ(cudaMemcpy(host.second.data(),
			                     batch.cbcr_float_coefficients(),
			                     host.second.size() * sizeof(float),
			                     cudaMemcpyDeviceToHost),
			          cudaSuccess);
		}
		return host;
	};

	// Submit the next batch before synchronously reading the previous output.
	// This exercises the reader-owned asynchronous reuse fence as well as the
	// initialization handoff between non-blocking CUDA streams.
	auto omitted_first_batch = reader.ReadDeviceDctBatch(requests, omitted_options);
	auto explicit_all_batch  = reader.ReadDeviceDctBatch(requests, explicit_all_options);
	const auto omitted_first = copy_grid(omitted_first_batch);
	const auto explicit_all  = copy_grid(explicit_all_batch);
	EXPECT_EQ(omitted_first, explicit_all);
	const auto all_stats = explicit_all_batch.execution_stats();
	EXPECT_TRUE(all_stats.fixed_grid_output_float32);
	EXPECT_TRUE(all_stats.direct_dct_low_priority_streams);
	EXPECT_EQ(all_stats.scheduling_policy, "limited-overlap");
	fastlanes::File probe(input_path);
	std::byte first;
	const fastlanes::FileRangeReadTarget target[] {{&first, 0U, 1U}};
	const bool available = probe.ReadRangesUnchecked(target);
	EXPECT_GT(all_stats.bounded_physical_run_count, 0U);
	EXPECT_EQ(all_stats.bounded_io_backend, available ? "io-uring" : "sync-pread");
	EXPECT_EQ(all_stats.io_uring_read_request_count, available ? all_stats.bounded_physical_run_count : 0U);
	EXPECT_EQ(all_stats.io_uring_fallback_count, available ? 0U : all_stats.bounded_physical_run_count);
	EXPECT_GT(all_stats.full_coefficient_count, 0U);
	EXPECT_EQ(all_stats.selected_coefficient_count, all_stats.full_coefficient_count);
	EXPECT_DOUBLE_EQ(all_stats.selected_coefficient_ratio, 1.0);
	EXPECT_GT(all_stats.planless_transform_dense_kernel_launch_count, 0U);
	EXPECT_EQ(all_stats.planless_transform_sparse_kernel_launch_count, 0U);
	EXPECT_EQ(all_stats.planless_transform_dense_output_block_count,
	          all_stats.planless_transform_output_block_count);
	EXPECT_EQ(all_stats.planless_transform_sparse_output_block_count, 0U);
	EXPECT_EQ(all_stats.planless_transform_selected_coefficient_count, 64U);
	EXPECT_EQ(all_stats.planless_transform_compact_binding_count, 0U);
	omitted_first_batch = {};
	explicit_all_batch  = {};

	auto prefix_first_batch  = reader.ReadDeviceDctBatch(requests, prefix_options);
	auto prefix_second_batch = reader.ReadDeviceDctBatch(requests, prefix_options);
	const auto prefix_first  = copy_grid(prefix_first_batch);
	const auto prefix_second = copy_grid(prefix_second_batch);
	EXPECT_EQ(prefix_first, prefix_second);
	const auto prefix_stats = prefix_second_batch.execution_stats();
	EXPECT_GT(prefix_stats.full_coefficient_count, 0U);
	EXPECT_EQ(prefix_stats.selected_coefficient_count * 2U, prefix_stats.full_coefficient_count);
	EXPECT_DOUBLE_EQ(prefix_stats.selected_coefficient_ratio, 0.5);
	EXPECT_EQ(prefix_stats.planless_transform_dense_kernel_launch_count, 0U);
	EXPECT_GT(prefix_stats.planless_transform_sparse_kernel_launch_count, 0U);
	EXPECT_EQ(prefix_stats.planless_transform_dense_output_block_count, 0U);
	EXPECT_EQ(prefix_stats.planless_transform_sparse_output_block_count,
	          prefix_stats.planless_transform_output_block_count);
	EXPECT_EQ(prefix_stats.planless_transform_selected_coefficient_count, 32U);
	EXPECT_GT(prefix_stats.planless_transform_compact_binding_count, 0U);
	EXPECT_EQ(prefix_stats.planless_transform_compact_binding_count * 2U,
	          prefix_stats.planless_transform_dense_binding_equivalent_count);
	EXPECT_TRUE(std::all_of(prefix_first.first.begin(), prefix_first.first.end(), [](const float value) {
		return std::isfinite(value);
	}));
	prefix_first_batch  = {};
	prefix_second_batch = {};

	// Make the former race deterministic.  Planning and host I/O complete first,
	// then the legacy default stream is held while the production non-blocking
	// transform streams execute.  Output initialization must be part of the
	// transform dependency graph instead of relying on implicit default-stream
	// ordering.
	auto gated_prepared = reader.PrepareDeviceDctBatch(requests, omitted_options);
	reader.StagePreparedDeviceDctBatchIo(gated_prepared);
	fastlanes::gpu::memory::CudaEvent  default_stream_gate(cudaEventDisableTiming);
	fastlanes::gpu::memory::CudaStream gate_release_stream(cudaStreamNonBlocking);
	ASSERT_EQ(cudaLaunchHostFunc(
	              gate_release_stream.get(),
	              [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(500)); },
	              nullptr),
	          cudaSuccess);
	default_stream_gate.record(gate_release_stream.get());
	ASSERT_EQ(cudaStreamWaitEvent(nullptr, default_stream_gate.get(), 0), cudaSuccess);
	auto omitted_after_prefix_batch = reader.ReadPreparedDeviceDctBatch(std::move(gated_prepared));
	const auto omitted_after_prefix = copy_grid(omitted_after_prefix_batch);
	EXPECT_EQ(omitted_after_prefix, omitted_first);
	omitted_after_prefix_batch = {};

	// Reuse the bounded reader across chunks and batches, preserving output,
	// physical read order, and the existing double-buffer memory limit.
	auto bounded_options                             = omitted_options;
	bounded_options.async_planless_completion        = false;
	bounded_options.decode_batch_rowgroups           = 4U;
	bounded_options.decode_workset_capacity_bytes    = 8U * 1024U * 1024U;
	bounded_options.rowgroup_prefetch_workers        = 4U;
	bounded_options.block_major_double_buffer_policy = fastlens::jpeg::JpegDctBlockMajorDoubleBufferPolicy::kEnabled;
	for (size_t batch_index = 0U; batch_index < 2U; ++batch_index) {
		auto batch = reader.ReadDeviceDctBatch(requests, bounded_options);
		EXPECT_EQ(copy_grid(batch), omitted_first);
		const auto stats = batch.execution_stats();
		EXPECT_TRUE(stats.bounded_double_buffer_enabled);
		EXPECT_GT(stats.bounded_double_buffer_workset_count, 1U);
		EXPECT_EQ(stats.duplicate_physical_read_count, 0U);
		EXPECT_EQ(stats.physical_read_order_inversions, 0U);
		EXPECT_LE(stats.bounded_double_buffer_peak_estimated_bytes, bounded_options.decode_workset_capacity_bytes);
	}

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, DeviceBatchPlanPreviewCanSpanRowgroups) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_plan_preview_rowgroups_" + std::to_string(suffix));
	const auto path = dir / "wide.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path, 8200, 8);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.component_mode           = fastlens::jpeg::JpegComponentMode::kSingleComponent;
	reader_options.selected_component_index = 0;
	reader_options.validation_mode          = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 1;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctShardDatasetReader reader(output_dir / "manifest.bin");
	const auto                            preview = reader.PlanDeviceDctBatch(
        {fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {8184, 0, 16, 8}}});
	ASSERT_EQ(preview.image_layouts.size(), 1U);
	EXPECT_EQ(preview.image_layouts[0].block_count, 2U);
	ASSERT_EQ(preview.block_metadata.size(), 2U);
	EXPECT_EQ(preview.block_metadata[0].block_x, 1023U);
	EXPECT_EQ(preview.block_metadata[0].block_y, 0U);
	EXPECT_EQ(preview.block_metadata[1].block_x, 1024U);
	EXPECT_EQ(preview.block_metadata[1].block_y, 0U);
	ASSERT_EQ(preview.rowgroups.size(), 2U);
	EXPECT_EQ(preview.rowgroups[0].rowgroup_index, 0U);
	EXPECT_EQ(preview.rowgroups[1].rowgroup_index, 1U);
	EXPECT_EQ(preview.planned_selected_vector_count, 2U);
	EXPECT_EQ(preview.estimated_selected_vector_count, 2U);
	EXPECT_EQ(preview.full_vector_count, 2U);
	EXPECT_DOUBLE_EQ(preview.planned_selected_vector_ratio, 1.0);
	EXPECT_DOUBLE_EQ(preview.estimated_selected_vector_ratio, 1.0);

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, DeviceBatchPlanPreviewPreservesRequestMajorLayout) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_plan_preview_multi_" + std::to_string(suffix));
	const auto path0 = dir / "input0.jpg";
	const auto path1 = dir / "input1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 16, 16);
	write_test_jpeg(path1, 16, 16);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.component_mode           = fastlens::jpeg::JpegComponentMode::kSingleComponent;
	reader_options.selected_component_index = 0;
	reader_options.validation_mode          = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 2;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctShardDatasetReader                  reader(output_dir / "manifest.bin");
	const std::vector<fastlens::jpeg::JpegDctImageCropRequest> requests {
	    fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {0, 0, 8, 8}},
	    fastlens::jpeg::JpegDctImageCropRequest {1, fastlens::jpeg::JpegDctCropBox {8, 8, 8, 8}},
	};
	const auto preview = reader.PlanDeviceDctBatch(requests);
	ASSERT_EQ(preview.image_layouts.size(), requests.size());
	ASSERT_EQ(preview.block_metadata.size(), 2U);
	EXPECT_EQ(preview.image_layouts[0].global_image_index, 0U);
	EXPECT_EQ(preview.image_layouts[0].block_offset, 0U);
	EXPECT_EQ(preview.image_layouts[0].block_count, 1U);
	EXPECT_EQ(preview.image_layouts[1].global_image_index, 1U);
	EXPECT_EQ(preview.image_layouts[1].block_offset, 1U);
	EXPECT_EQ(preview.image_layouts[1].block_count, 1U);
	EXPECT_EQ(preview.block_metadata[0].request_index, 0U);
	EXPECT_EQ(preview.block_metadata[0].global_image_index, 0U);
	EXPECT_EQ(preview.block_metadata[0].block_x, 0U);
	EXPECT_EQ(preview.block_metadata[0].block_y, 0U);
	EXPECT_EQ(preview.block_metadata[1].request_index, 1U);
	EXPECT_EQ(preview.block_metadata[1].global_image_index, 1U);
	EXPECT_EQ(preview.block_metadata[1].block_x, 1U);
	EXPECT_EQ(preview.block_metadata[1].block_y, 1U);
	EXPECT_GT(preview.rowgroups.size(), 0U);
	EXPECT_LE(preview.rowgroups.size(), preview.block_metadata.size());

	auto prepared = reader.PrepareDeviceDctBatch(requests);
	EXPECT_FALSE(prepared.empty());
	EXPECT_EQ(prepared.layout(), preview.layout);
	EXPECT_EQ(prepared.image_layouts().size(), preview.image_layouts.size());
	EXPECT_EQ(prepared.block_metadata().size(), preview.block_metadata.size());
	EXPECT_EQ(prepared.rowgroups().size(), preview.rowgroups.size());
	EXPECT_EQ(prepared.planned_selected_vector_count(), preview.planned_selected_vector_count);
	EXPECT_EQ(prepared.estimated_selected_vector_count(), preview.estimated_selected_vector_count);
	EXPECT_EQ(prepared.full_vector_count(), preview.full_vector_count);
	EXPECT_EQ(prepared.planned_saved_vector_count(), preview.planned_saved_vector_count);
	EXPECT_EQ(prepared.estimated_saved_vector_count(), preview.estimated_saved_vector_count);
	EXPECT_DOUBLE_EQ(prepared.planned_selected_vector_ratio(), preview.planned_selected_vector_ratio);
	EXPECT_DOUBLE_EQ(prepared.estimated_selected_vector_ratio(), preview.estimated_selected_vector_ratio);
	fastlens::jpeg::JpegDctShardDatasetReader other_reader(output_dir / "manifest.bin");
	EXPECT_THROW(other_reader.ReadPreparedDeviceDctBatch(std::move(prepared)), std::runtime_error);
	EXPECT_THROW(reader.ReadPreparedDeviceDctBatch(fastlens::jpeg::JpegDctDeviceBatchPreparedPlan {}), std::runtime_error);

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, DeviceBatchPlanEstimateMatchesFullPlanSummary) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir = std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_plan_estimate_" + std::to_string(suffix));
	const auto path0 = dir / "input0.jpg";
	const auto path1 = dir / "input1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 16, 16);
	write_test_jpeg(path1, 32, 16);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.component_mode           = fastlens::jpeg::JpegComponentMode::kSingleComponent;
	reader_options.selected_component_index = 0;
	reader_options.validation_mode          = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 2;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctShardDatasetReader                  reader(output_dir / "manifest.bin");
	const std::vector<fastlens::jpeg::JpegDctImageCropRequest> requests {
	    fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {}},
	    fastlens::jpeg::JpegDctImageCropRequest {1, fastlens::jpeg::JpegDctCropBox {}},
	};
	const auto preview  = reader.PlanDeviceDctBatch(requests);
	const auto estimate = reader.EstimateDeviceDctBatch(requests);

	EXPECT_EQ(estimate.layout, preview.layout);
	EXPECT_EQ(estimate.block_count, preview.block_metadata.size());
	EXPECT_EQ(estimate.full_vector_count, preview.full_vector_count);
	ASSERT_EQ(estimate.rowgroups.size(), preview.rowgroups.size());
	for (size_t i = 0; i < estimate.rowgroups.size(); ++i) {
		EXPECT_EQ(estimate.rowgroups[i].shard_id, preview.rowgroups[i].shard_id);
		EXPECT_EQ(estimate.rowgroups[i].rowgroup_index, preview.rowgroups[i].rowgroup_index);
	}

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, DeviceBatchPlanPreviewEstimatesVectorSavings) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_plan_preview_vectors_" + std::to_string(suffix));
	const auto path0 = dir / "wide0.jpg";
	const auto path1 = dir / "wide1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 4800, 8);
	write_test_jpeg(path1, 4800, 8);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.component_mode           = fastlens::jpeg::JpegComponentMode::kSingleComponent;
	reader_options.selected_component_index = 0;
	reader_options.validation_mode          = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 2;
	shard_options.rowgroup_vectors    = 2;
	shard_options.rowgroups_per_shard = 256;
	const auto output_dir             = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctShardDatasetReader reader(output_dir / "manifest.bin");
	const auto                            preview =
	    reader.PlanDeviceDctBatch({fastlens::jpeg::JpegDctImageCropRequest {0, fastlens::jpeg::JpegDctCropBox {0, 0, 8, 8}}});
	ASSERT_EQ(preview.block_metadata.size(), 1U);
	ASSERT_EQ(preview.rowgroups.size(), 1U);
	EXPECT_EQ(preview.planned_selected_vector_count, 1U);
	EXPECT_EQ(preview.estimated_selected_vector_count, 2U);
	EXPECT_EQ(preview.full_vector_count, 2U);
	EXPECT_EQ(preview.planned_saved_vector_count, 1U);
	EXPECT_EQ(preview.estimated_saved_vector_count, 0U);
	EXPECT_DOUBLE_EQ(preview.planned_selected_vector_ratio, 0.5);
	EXPECT_DOUBLE_EQ(preview.estimated_selected_vector_ratio, 1.0);

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, RuntimePolicyUsesVectorPushdownOnlyForMeaningfulSavings) {
	using fastlens::jpeg::detail::choose_jpeg_dct_runtime_policy;
	using fastlens::jpeg::detail::JpegDctRuntimePolicyDecision;
	using fastlens::jpeg::detail::JpegDctRuntimePolicyReason;

	{
		const auto policy = choose_jpeg_dct_runtime_policy(8, 32, true);
		EXPECT_EQ(policy.decision, JpegDctRuntimePolicyDecision::kSelectedVectors);
		EXPECT_EQ(policy.reason, JpegDctRuntimePolicyReason::kCropSavesEnoughVectors);
	}
	{
		const auto policy = choose_jpeg_dct_runtime_policy(24, 32, true);
		EXPECT_EQ(policy.decision, JpegDctRuntimePolicyDecision::kFullRowgroup);
		EXPECT_EQ(policy.reason, JpegDctRuntimePolicyReason::kSelectedCoversMostVectors);
	}
	{
		const auto policy = choose_jpeg_dct_runtime_policy(5, 8, true);
		EXPECT_EQ(policy.decision, JpegDctRuntimePolicyDecision::kFullRowgroup);
		EXPECT_EQ(policy.reason, JpegDctRuntimePolicyReason::kSavingsTooSmall);
	}
	{
		const auto policy = choose_jpeg_dct_runtime_policy(8, 32, false);
		EXPECT_EQ(policy.decision, JpegDctRuntimePolicyDecision::kFullRowgroup);
		EXPECT_EQ(policy.reason, JpegDctRuntimePolicyReason::kTailChunkWouldOverrun);
	}
}

TEST(JpegDct, SparseStoragePolicyPricesFragmentationAndMaterialization) {
	using fastlens::jpeg::detail::choose_jpeg_dct_sparse_storage_policy;
	using fastlens::jpeg::detail::JpegDctSparseStorageCost;
	using fastlens::jpeg::detail::JpegDctSparseStoragePolicyReason;

	// Representative of the measured source-range path: modest byte savings
	// cannot pay for hundreds of physical reads per rowgroup.
	const auto fragmented =
	    choose_jpeg_dct_sparse_storage_policy(JpegDctSparseStorageCost {226020U, 181660U, 902U, true});
	EXPECT_FALSE(fragmented.use_sparse_read);
	EXPECT_EQ(fragmented.reason, JpegDctSparseStoragePolicyReason::kFragmentationDominates);
	EXPECT_GT(fragmented.sparse_estimated_ns, fragmented.full_estimated_ns);

	// A compact contiguous representation with substantial byte savings is a
	// legitimate automatic sparse backend even after reconstruction is priced.
	const auto compact =
	    choose_jpeg_dct_sparse_storage_policy(JpegDctSparseStorageCost {1024U * 1024U, 256U * 1024U, 1U, true});
	EXPECT_TRUE(compact.use_sparse_read);
	EXPECT_EQ(compact.reason, JpegDctSparseStoragePolicyReason::kPredictedFaster);
	EXPECT_LT(compact.sparse_estimated_ns, compact.full_estimated_ns);

	// One pread is not sufficient by itself: an envelope that saves few bytes
	// still loses to the required logical-rowgroup clear/scatter pass.
	const auto marginal_envelope =
	    choose_jpeg_dct_sparse_storage_policy(JpegDctSparseStorageCost {226020U, 199600U, 1U, true});
	EXPECT_FALSE(marginal_envelope.use_sparse_read);
	EXPECT_EQ(marginal_envelope.reason, JpegDctSparseStoragePolicyReason::kFragmentationDominates);
}

TEST(JpegDct, AdaptiveReadPolicyComparesRunBitmapFullAndMemoryBudget) {
	using fastlens::jpeg::detail::choose_jpeg_dct_adaptive_read_policy;
	using fastlens::jpeg::detail::JpegDctAdaptiveReadCost;
	using fastlens::jpeg::detail::JpegDctReadStrategy;
	constexpr size_t bytes_per_vector = 1024U * 64U * sizeof(int16_t);

	const auto compact_run = choose_jpeg_dct_adaptive_read_policy(JpegDctAdaptiveReadCost {
	    1024U * 1024U, 256U * 1024U, 1U, 2U, 16U, bytes_per_vector, 64U * 1024U * 1024U, true, true, true});
	EXPECT_EQ(compact_run.strategy, JpegDctReadStrategy::kRunIntervalExact);
	EXPECT_LT(compact_run.run_interval_estimated_ns, compact_run.bitmap_estimated_ns);
	EXPECT_TRUE(compact_run.selected_fits_memory);

	const auto fragmented = choose_jpeg_dct_adaptive_read_policy(JpegDctAdaptiveReadCost {
	    226020U, 181660U, 902U, 2U, 16U, bytes_per_vector, 64U * 1024U * 1024U, true, true, true});
	EXPECT_EQ(fragmented.strategy, JpegDctReadStrategy::kBitmapExact);
	EXPECT_GT(fragmented.run_interval_estimated_ns, fragmented.bitmap_estimated_ns);

	const auto dense = choose_jpeg_dct_adaptive_read_policy(JpegDctAdaptiveReadCost {
	    1024U * 1024U, 0U, 0U, 15U, 16U, bytes_per_vector, 64U * 1024U * 1024U, true, false, true});
	EXPECT_EQ(dense.strategy, JpegDctReadStrategy::kFullRowgroup);

	const auto memory_bounded = choose_jpeg_dct_adaptive_read_policy(JpegDctAdaptiveReadCost {
	    1024U * 1024U, 0U, 0U, 2U, 16U, bytes_per_vector, 3U * 1024U * 1024U, true, false, true});
	EXPECT_EQ(memory_bounded.strategy, JpegDctReadStrategy::kBitmapExact);
	EXPECT_TRUE(memory_bounded.selected_fits_memory);
	EXPECT_FALSE(memory_bounded.full_fits_memory);

	const auto selected_unsupported = choose_jpeg_dct_adaptive_read_policy(JpegDctAdaptiveReadCost {
	    1024U * 1024U, 0U, 0U, 2U, 16U, bytes_per_vector, 64U * 1024U * 1024U, false, false, true});
	EXPECT_EQ(selected_unsupported.strategy, JpegDctReadStrategy::kFullRowgroup);
}

TEST(JpegDct, BatchUnpackWidthFallsBackBeforeBuildingAWorkset) {
	using fastlens::jpeg::detail::constrain_jpeg_dct_batch_unpack_n_vectors;
	using fastlens::jpeg::detail::JpegDctDeviceRowgroupPlan;
	using fastlens::jpeg::detail::JpegDctRuntimePolicyDecision;

	JpegDctDeviceRowgroupPlan divisible_full;
	divisible_full.has_vector_plan         = true;
	divisible_full.full_vector_count       = 12;
	divisible_full.runtime_policy.decision = JpegDctRuntimePolicyDecision::kFullRowgroup;

	JpegDctDeviceRowgroupPlan selected_tail;
	selected_tail.has_vector_plan         = true;
	selected_tail.full_vector_count       = 10;
	selected_tail.runtime_policy.decision = JpegDctRuntimePolicyDecision::kSelectedVectors;

	unsigned unpack_n_vectors = 4;
	unpack_n_vectors = constrain_jpeg_dct_batch_unpack_n_vectors(unpack_n_vectors, divisible_full);
	unpack_n_vectors = constrain_jpeg_dct_batch_unpack_n_vectors(unpack_n_vectors, selected_tail);
	EXPECT_EQ(unpack_n_vectors, 4U);

	JpegDctDeviceRowgroupPlan incompatible_full = selected_tail;
	incompatible_full.runtime_policy.decision = JpegDctRuntimePolicyDecision::kFullRowgroup;
	unpack_n_vectors = constrain_jpeg_dct_batch_unpack_n_vectors(unpack_n_vectors, incompatible_full);
	EXPECT_EQ(unpack_n_vectors, 1U);
	EXPECT_EQ(constrain_jpeg_dct_batch_unpack_n_vectors(4U, JpegDctDeviceRowgroupPlan {}), 1U);
}

TEST(JpegDct, AutoPipelinePolicyAvoidsTinyRowgroupOverhead) {
	using fastlens::execution::detail::AutoPipelinePolicyReason;
	using fastlens::execution::detail::choose_auto_coefficient_selection_policy_from_estimates;
	using fastlens::execution::detail::choose_auto_pipeline_policy_from_block_estimate;
	using fastlens::execution::detail::choose_auto_pipeline_policy_from_counts;
	using fastlens::execution::detail::choose_auto_pipeline_policy_from_estimates;

	{
		const auto policy = choose_auto_pipeline_policy_from_counts(
		    /*selected_blocks=*/4096,
		    /*full_blocks=*/4096,
		    /*touched_rowgroups=*/4,
		    /*full_rowgroups=*/4,
		    /*selected_vectors=*/4,
		    /*full_vectors=*/4);
		EXPECT_FALSE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::CropCoversFullWindow);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_counts(
		    /*selected_blocks=*/768, /*full_blocks=*/3072, /*touched_rowgroups=*/1, /*full_rowgroups=*/2);
		EXPECT_TRUE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::CropSavesEnoughBlocks);
		EXPECT_EQ(policy.estimated_pushdown_worksets, 1U);
		EXPECT_EQ(policy.estimated_full_worksets, 1U);
		EXPECT_EQ(policy.estimated_pushdown_gather_items, 768U);
		EXPECT_EQ(policy.estimated_full_gather_items, 3072U);
	}
	{
		const auto svhn_policy = choose_auto_pipeline_policy_from_counts(
		    /*selected_blocks=*/1122, /*full_blocks=*/1584, /*touched_rowgroups=*/1, /*full_rowgroups=*/1);
		EXPECT_TRUE(svhn_policy.use_pushdown);
		EXPECT_EQ(svhn_policy.reason_code, AutoPipelinePolicyReason::CropSavesEnoughBlocks);

		const auto cifar_policy = choose_auto_pipeline_policy_from_counts(
		    /*selected_blocks=*/1632, /*full_blocks=*/2304, /*touched_rowgroups=*/1, /*full_rowgroups=*/2);
		EXPECT_TRUE(cifar_policy.use_pushdown);
		EXPECT_EQ(cifar_policy.reason_code, AutoPipelinePolicyReason::CropSavesEnoughBlocks);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_counts(
		    /*selected_blocks=*/128,
		    /*full_blocks=*/4096,
		    /*touched_rowgroups=*/1,
		    /*full_rowgroups=*/2,
		    /*selected_vectors=*/1,
		    /*full_vectors=*/32);
		EXPECT_FALSE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::SmallWindowFixedOverhead);
		EXPECT_LT(policy.selected_block_ratio, fastlens::execution::detail::kAutoVerySmallCropBlockRatio);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_counts(
		    /*selected_blocks=*/768, /*full_blocks=*/12288, /*touched_rowgroups=*/1, /*full_rowgroups=*/2);
		EXPECT_TRUE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::VerySmallCrop);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_counts(/*selected_blocks=*/3072,
		                                                            /*full_blocks=*/12288,
		                                                            /*touched_rowgroups=*/6,
		                                                            /*full_rowgroups=*/24,
		                                                            /*selected_vectors=*/24,
		                                                            /*full_vectors=*/96);
		EXPECT_TRUE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::CropSavesEnoughBlocks);
		EXPECT_LT(policy.avg_full_blocks_per_rowgroup, fastlens::execution::detail::kAutoMinAvgFullBlocksPerRowgroup);
		EXPECT_LE(policy.touched_rowgroup_ratio,
		          fastlens::execution::detail::kAutoMaxTinyRowgroupPushdownTouchedRowgroupRatio);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_counts(/*selected_blocks=*/3072,
		                                                            /*full_blocks=*/12288,
		                                                            /*touched_rowgroups=*/12,
		                                                            /*full_rowgroups=*/24,
		                                                            /*selected_vectors=*/24,
		                                                            /*full_vectors=*/96);
		EXPECT_FALSE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::TinyRowgroupsFixedOverhead);
		EXPECT_LT(policy.avg_full_blocks_per_rowgroup, fastlens::execution::detail::kAutoMinAvgFullBlocksPerRowgroup);
		EXPECT_GT(policy.touched_rowgroup_ratio,
		          fastlens::execution::detail::kAutoMaxTinyRowgroupPushdownTouchedRowgroupRatio);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_counts(/*selected_blocks=*/102400,
		                                                            /*full_blocks=*/128000,
		                                                            /*touched_rowgroups=*/10,
		                                                            /*full_rowgroups=*/100,
		                                                            /*selected_vectors=*/80,
		                                                            /*full_vectors=*/100);
		EXPECT_TRUE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::LargeWindowAmortizesPushdown);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_counts(/*selected_blocks=*/115200,
		                                                            /*full_blocks=*/128000,
		                                                            /*touched_rowgroups=*/10,
		                                                            /*full_rowgroups=*/100,
		                                                            /*selected_vectors=*/60,
		                                                            /*full_vectors=*/100);
		EXPECT_FALSE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::GatherOutputTooHigh);
		EXPECT_GT(policy.selected_block_ratio, 0.85);
		EXPECT_LT(policy.selected_vector_ratio, 0.85);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_counts(
		    /*selected_blocks=*/180000, /*full_blocks=*/200000, /*touched_rowgroups=*/90, /*full_rowgroups=*/100);
		EXPECT_FALSE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::TouchesMostRowgroups);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_counts(/*selected_blocks=*/1000,
		                                                            /*full_blocks=*/20000,
		                                                            /*touched_rowgroups=*/1,
		                                                            /*full_rowgroups=*/10,
		                                                            /*selected_vectors=*/90,
		                                                            /*full_vectors=*/100);
		EXPECT_FALSE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::WorksetOverheadTooHigh);
		EXPECT_DOUBLE_EQ(policy.selected_vector_ratio, 0.9);
		EXPECT_EQ(policy.estimated_pushdown_worksets, 1U);
		EXPECT_EQ(policy.estimated_full_worksets, 1U);
		EXPECT_EQ(policy.estimated_pushdown_gather_items, 1000U);
		EXPECT_EQ(policy.estimated_full_gather_items, 20000U);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_block_estimate(
		    /*selected_blocks=*/768, /*full_blocks=*/3072, /*image_count=*/128);
		ASSERT_TRUE(policy.has_value());
		EXPECT_TRUE(policy->use_pushdown);
		EXPECT_EQ(policy->reason_code, AutoPipelinePolicyReason::CropSavesEnoughBlocks);
		EXPECT_NE(policy->reason.find("metadata_fast=1"), std::string::npos);
	}
	{
		const auto svhn_policy = choose_auto_pipeline_policy_from_block_estimate(
		    /*selected_blocks=*/1122, /*full_blocks=*/1584, /*image_count=*/128);
		ASSERT_TRUE(svhn_policy.has_value());
		EXPECT_TRUE(svhn_policy->use_pushdown);
		EXPECT_EQ(svhn_policy->reason_code, AutoPipelinePolicyReason::CropSavesEnoughBlocks);
		EXPECT_NE(svhn_policy->reason.find("metadata_fast=1"), std::string::npos);

		const auto cifar_policy = choose_auto_pipeline_policy_from_block_estimate(
		    /*selected_blocks=*/1632, /*full_blocks=*/2304, /*image_count=*/128);
		ASSERT_TRUE(cifar_policy.has_value());
		EXPECT_TRUE(cifar_policy->use_pushdown);
		EXPECT_EQ(cifar_policy->reason_code, AutoPipelinePolicyReason::CropSavesEnoughBlocks);
		EXPECT_NE(cifar_policy->reason.find("metadata_fast=1"), std::string::npos);
	}
	{
		const auto svhn_policy = choose_auto_pipeline_policy_from_block_estimate(
		    /*selected_blocks=*/396, /*full_blocks=*/1584, /*image_count=*/128);
		ASSERT_TRUE(svhn_policy.has_value());
		EXPECT_TRUE(svhn_policy->use_pushdown);
		EXPECT_EQ(svhn_policy->reason_code, AutoPipelinePolicyReason::CropSavesEnoughBlocks);

		const auto cifar_policy = choose_auto_pipeline_policy_from_block_estimate(
		    /*selected_blocks=*/576, /*full_blocks=*/2304, /*image_count=*/128);
		ASSERT_TRUE(cifar_policy.has_value());
		EXPECT_TRUE(cifar_policy->use_pushdown);
		EXPECT_EQ(cifar_policy->reason_code, AutoPipelinePolicyReason::CropSavesEnoughBlocks);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_block_estimate(
		    /*selected_blocks=*/32000, /*full_blocks=*/100000, /*image_count=*/128);
		ASSERT_TRUE(policy.has_value());
		EXPECT_TRUE(policy->use_pushdown);
		EXPECT_EQ(policy->reason_code, AutoPipelinePolicyReason::LargeWindowAmortizesPushdown);
		EXPECT_NE(policy->reason.find("metadata_fast=1"), std::string::npos);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_block_estimate(
		    /*selected_blocks=*/1000, /*full_blocks=*/200000, /*image_count=*/128);
		EXPECT_FALSE(policy.has_value());
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_block_estimate(
		    /*selected_blocks=*/512, /*full_blocks=*/8192, /*image_count=*/256);
		ASSERT_TRUE(policy.has_value());
		EXPECT_FALSE(policy->use_pushdown);
		EXPECT_EQ(policy->reason_code, AutoPipelinePolicyReason::SmallWindowFixedOverhead);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_block_estimate(
		    /*selected_blocks=*/80000, /*full_blocks=*/100000, /*image_count=*/2000);
		ASSERT_TRUE(policy.has_value());
		EXPECT_FALSE(policy->use_pushdown);
		EXPECT_EQ(policy->reason_code, AutoPipelinePolicyReason::SmallWindowFixedOverhead);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_block_estimate(
		    /*selected_blocks=*/10000, /*full_blocks=*/20000, /*image_count=*/400);
		ASSERT_TRUE(policy.has_value());
		EXPECT_FALSE(policy->use_pushdown);
		EXPECT_EQ(policy->reason_code, AutoPipelinePolicyReason::SmallWindowFixedOverhead);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_block_estimate(
		    /*selected_blocks=*/102400, /*full_blocks=*/128000, /*image_count=*/128);
		ASSERT_TRUE(policy.has_value());
		EXPECT_FALSE(policy->use_pushdown);
		EXPECT_EQ(policy->reason_code, AutoPipelinePolicyReason::GatherOutputTooHigh);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_block_estimate(
		    /*selected_blocks=*/3072, /*full_blocks=*/12288, /*image_count=*/128);
		ASSERT_TRUE(policy.has_value());
		EXPECT_TRUE(policy->use_pushdown);
		EXPECT_EQ(policy->reason_code, AutoPipelinePolicyReason::CropSavesEnoughBlocks);
		EXPECT_NE(policy->reason.find("metadata_fast=1"), std::string::npos);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_block_estimate(
		    /*selected_blocks=*/10000, /*full_blocks=*/20000, /*image_count=*/128);
		EXPECT_FALSE(policy.has_value());
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_counts(/*selected_blocks=*/1000,
		                                                            /*full_blocks=*/200000,
		                                                            /*touched_rowgroups=*/1,
		                                                            /*full_rowgroups=*/128,
		                                                            /*selected_vectors=*/90,
		                                                            /*full_vectors=*/100);
		EXPECT_FALSE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::SavingsTooSmall);
		EXPECT_DOUBLE_EQ(policy.selected_vector_ratio, 0.9);
		EXPECT_EQ(policy.estimated_pushdown_worksets, 1U);
		EXPECT_EQ(policy.estimated_full_worksets, 2U);
	}
	{
		const auto policy =
		    choose_auto_pipeline_policy_from_estimates(/*selected_blocks=*/10000,
		                                                               /*full_blocks=*/20000,
		                                                               /*touched_rowgroups=*/2,
		                                                               /*full_rowgroups=*/10,
		                                                               /*selected_vectors=*/6,
		                                                               /*full_vectors=*/10,
		                                                               /*estimated_pushdown_worksets=*/1,
		                                                               /*estimated_full_worksets=*/2,
		                                                               /*selected_coefficients=*/64,
		                                                               /*active_physical_coefficients=*/64,
		                                                               /*estimated_pushdown_reuse_candidate_rowgroups=*/1,
		                                                               /*estimated_full_reuse_candidate_rowgroups=*/3);
		EXPECT_TRUE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::CropSavesEnoughBlocks);
		EXPECT_EQ(policy.estimated_pushdown_worksets, 1U);
		EXPECT_EQ(policy.estimated_full_worksets, 2U);
		EXPECT_EQ(policy.estimated_pushdown_reuse_candidate_rowgroups, 1U);
		EXPECT_EQ(policy.estimated_full_reuse_candidate_rowgroups, 3U);
		EXPECT_DOUBLE_EQ(policy.selected_blocks_per_pushdown_workset, 10000.0);
		EXPECT_NE(policy.reason.find("selected_blocks_per_pushdown_workset=10000.000000"), std::string::npos);
		EXPECT_NE(policy.reason.find("estimated_pushdown_reuse_candidate_rowgroups=1"), std::string::npos);
		EXPECT_NE(policy.reason.find("estimated_full_reuse_candidate_rowgroups=3"), std::string::npos);
	}
	{
		const auto policy = choose_auto_pipeline_policy_from_estimates(/*selected_blocks=*/10000,
		                                                               /*full_blocks=*/20000,
		                                                               /*touched_rowgroups=*/2,
		                                                               /*full_rowgroups=*/10,
		                                                               /*selected_vectors=*/6,
		                                                               /*full_vectors=*/10,
		                                                               /*estimated_pushdown_worksets=*/2,
		                                                               /*estimated_full_worksets=*/2);
		EXPECT_FALSE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::WorksetOverheadTooHigh);
		EXPECT_EQ(policy.estimated_pushdown_worksets, 2U);
		EXPECT_EQ(policy.estimated_full_worksets, 2U);
	}
	{
		const auto policy = choose_auto_coefficient_selection_policy_from_estimates(/*selected_blocks=*/360000,
		                                                                            /*full_blocks=*/360000,
		                                                                            /*touched_rowgroups=*/89,
		                                                                            /*full_rowgroups=*/89,
		                                                                            /*selected_vectors=*/2809,
		                                                                            /*full_vectors=*/11211,
		                                                                            /*estimated_pushdown_worksets=*/469,
		                                                                            /*estimated_full_worksets=*/469,
		                                                                            /*selected_coefficients=*/8);
		EXPECT_FALSE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::SavingsTooSmall);
		EXPECT_EQ(policy.selected_coefficient_count, 8U);
		EXPECT_EQ(policy.active_physical_coefficient_count, 8U);
		EXPECT_EQ(policy.estimated_pushdown_decoded_bytes,
		          2809U * fastlanes::gpu::codec::consts::VALUES_PER_VECTOR * 8U * sizeof(int16_t));
		EXPECT_EQ(policy.estimated_output_bytes, 360000U * 8U * sizeof(int16_t));
		EXPECT_NE(policy.reason.find("active_physical_coefficients=8"), std::string::npos);
		EXPECT_NE(policy.reason.find("estimated_pushdown_decoded_bytes="), std::string::npos);
		EXPECT_NE(policy.reason.find("estimated_output_bytes="), std::string::npos);
	}
	{
		const auto policy = choose_auto_coefficient_selection_policy_from_estimates(/*selected_blocks=*/321702,
		                                                                            /*full_blocks=*/321702,
		                                                                            /*touched_rowgroups=*/256,
		                                                                            /*full_rowgroups=*/256,
		                                                                            /*selected_vectors=*/1144,
		                                                                            /*full_vectors=*/1144,
		                                                                            /*estimated_pushdown_worksets=*/4,
		                                                                            /*estimated_full_worksets=*/4,
		                                                                            /*selected_coefficients=*/8);
		EXPECT_TRUE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::CoefficientSelectionPushdown);
		EXPECT_GT(policy.selected_blocks_per_pushdown_workset,
		          fastlens::execution::detail::kAutoMinCoefficientPushdownBlocksPerWorkset);
		EXPECT_NE(policy.reason.find("coefficient_selection_pushdown"), std::string::npos);
	}
	{
		const auto policy = choose_auto_coefficient_selection_policy_from_estimates(/*selected_blocks=*/1528,
		                                                                            /*full_blocks=*/1528,
		                                                                            /*touched_rowgroups=*/6,
		                                                                            /*full_rowgroups=*/6,
		                                                                            /*selected_vectors=*/32,
		                                                                            /*full_vectors=*/32,
		                                                                            /*estimated_pushdown_worksets=*/1,
		                                                                            /*estimated_full_worksets=*/1,
		                                                                            /*selected_coefficients=*/8);
		EXPECT_TRUE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::CoefficientSelectionPushdown);
	}
	{
		const auto svhn_policy =
		    choose_auto_coefficient_selection_policy_from_estimates(/*selected_blocks=*/396,
		                                                            /*full_blocks=*/396,
		                                                            /*touched_rowgroups=*/1,
		                                                            /*full_rowgroups=*/1,
		                                                            /*selected_vectors=*/2,
		                                                            /*full_vectors=*/2,
		                                                            /*estimated_pushdown_worksets=*/1,
		                                                            /*estimated_full_worksets=*/1,
		                                                            /*selected_coefficients=*/8);
		EXPECT_FALSE(svhn_policy.use_pushdown);
		EXPECT_EQ(svhn_policy.reason_code, AutoPipelinePolicyReason::SavingsTooSmall);
		EXPECT_LT(svhn_policy.selected_blocks_per_pushdown_workset,
		          fastlens::execution::detail::kAutoMinCoefficientPushdownBlocksPerWorkset);

		const auto cifar_policy =
		    choose_auto_coefficient_selection_policy_from_estimates(/*selected_blocks=*/576,
		                                                            /*full_blocks=*/576,
		                                                            /*touched_rowgroups=*/3,
		                                                            /*full_rowgroups=*/3,
		                                                            /*selected_vectors=*/5,
		                                                            /*full_vectors=*/5,
		                                                            /*estimated_pushdown_worksets=*/1,
		                                                            /*estimated_full_worksets=*/1,
		                                                            /*selected_coefficients=*/8);
		EXPECT_FALSE(cifar_policy.use_pushdown);
		EXPECT_EQ(cifar_policy.reason_code, AutoPipelinePolicyReason::SavingsTooSmall);
		EXPECT_LT(cifar_policy.selected_blocks_per_pushdown_workset,
		          fastlens::execution::detail::kAutoMinCoefficientPushdownBlocksPerWorkset);
	}
	{
		const auto crop_only_policy = choose_auto_pipeline_policy_from_counts(
		    /*selected_blocks=*/768,
		    /*full_blocks=*/12288,
		    /*touched_rowgroups=*/1,
		    /*full_rowgroups=*/2,
		    /*selected_vectors=*/6,
		    /*full_vectors=*/96);
		EXPECT_TRUE(crop_only_policy.use_pushdown);
		EXPECT_EQ(crop_only_policy.reason_code, AutoPipelinePolicyReason::VerySmallCrop);

		const auto policy = choose_auto_coefficient_selection_policy_from_estimates(/*selected_blocks=*/768,
		                                                                            /*full_blocks=*/12288,
		                                                                            /*touched_rowgroups=*/1,
		                                                                            /*full_rowgroups=*/2,
		                                                                            /*selected_vectors=*/6,
		                                                                            /*full_vectors=*/96,
		                                                                            /*estimated_pushdown_worksets=*/1,
		                                                                            /*estimated_full_worksets=*/1,
		                                                                            /*selected_coefficients=*/8);
		EXPECT_TRUE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::VerySmallCrop);
		EXPECT_NE(policy.reason.find("very_small_crop"), std::string::npos);
		EXPECT_EQ(policy.selected_coefficient_count, 8U);
		EXPECT_EQ(policy.active_physical_coefficient_count, 8U);
	}
	{
		const auto policy = choose_auto_coefficient_selection_policy_from_estimates(/*selected_blocks=*/10000,
		                                                                            /*full_blocks=*/20000,
		                                                                            /*touched_rowgroups=*/2,
		                                                                            /*full_rowgroups=*/10,
		                                                                            /*selected_vectors=*/6,
		                                                                            /*full_vectors=*/10,
		                                                                            /*estimated_pushdown_worksets=*/1,
		                                                                            /*estimated_full_worksets=*/2,
		                                                                            /*selected_coefficients=*/8);
		EXPECT_TRUE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::CropSavesEnoughBlocks);
		EXPECT_NE(policy.reason.find("crop_saves_enough_blocks"), std::string::npos);
	}
	{
		const auto crop_only_policy = choose_auto_pipeline_policy_from_counts(/*selected_blocks=*/14237789,
		                                                                      /*full_blocks=*/14237789,
		                                                                      /*touched_rowgroups=*/5425,
		                                                                      /*full_rowgroups=*/5425,
		                                                                      /*selected_vectors=*/52333,
		                                                                      /*full_vectors=*/71999,
		                                                                      /*decode_batch_rowgroups=*/28);
		EXPECT_FALSE(crop_only_policy.use_pushdown);
		EXPECT_EQ(crop_only_policy.reason_code, AutoPipelinePolicyReason::CropCoversFullWindow);

		const auto policy = choose_auto_coefficient_selection_policy_from_estimates(/*selected_blocks=*/14237789,
		                                                                            /*full_blocks=*/14237789,
		                                                                            /*touched_rowgroups=*/5425,
		                                                                            /*full_rowgroups=*/5425,
		                                                                            /*selected_vectors=*/52333,
		                                                                            /*full_vectors=*/71999,
		                                                                            /*estimated_pushdown_worksets=*/193,
		                                                                            /*estimated_full_worksets=*/193,
		                                                                            /*selected_coefficients=*/8,
		                                                                            /*active_physical_coefficients=*/6);
		EXPECT_TRUE(policy.use_pushdown);
		EXPECT_EQ(policy.reason_code, AutoPipelinePolicyReason::CoefficientSelectionPushdown);
		EXPECT_EQ(policy.selected_coefficient_count, 8U);
		EXPECT_EQ(policy.active_physical_coefficient_count, 6U);
		EXPECT_EQ(policy.estimated_pushdown_decoded_bytes,
		          52333U * fastlanes::gpu::codec::consts::VALUES_PER_VECTOR * 6U * sizeof(int16_t));
		EXPECT_EQ(policy.estimated_full_decoded_bytes,
		          71999U * fastlanes::gpu::codec::consts::VALUES_PER_VECTOR *
		              fastlens::execution::detail::kAutoJpegDctCoefficientCount * sizeof(int16_t));
		EXPECT_EQ(policy.estimated_output_bytes, 14237789U * 8U * sizeof(int16_t));
		EXPECT_NE(policy.reason.find("coefficient_selection_pushdown"), std::string::npos);
		EXPECT_NE(policy.reason.find("active_physical_coefficients=6"), std::string::npos);
	}
}

TEST(JpegDct, AutoPipelineReuseCandidateCountsRepeatedPreviewRowgroups) {
	using fastlens::execution::detail::count_auto_reuse_candidate_rowgroups;
	using fastlens::execution::detail::estimate_auto_reuse_candidate_rowgroups;
	using fastlens::execution::detail::estimate_auto_worksets_for_rowgroups;

	std::set<std::pair<uint32_t, uint32_t>>                seen;
	std::vector<fastlens::jpeg::JpegDctDeviceRowgroupMetadata> first_window {
	    fastlens::jpeg::JpegDctDeviceRowgroupMetadata {0, 7},
	    fastlens::jpeg::JpegDctDeviceRowgroupMetadata {0, 8},
	    fastlens::jpeg::JpegDctDeviceRowgroupMetadata {1, 7},
	};
	std::vector<fastlens::jpeg::JpegDctDeviceRowgroupMetadata> second_window {
	    fastlens::jpeg::JpegDctDeviceRowgroupMetadata {0, 8},
	    fastlens::jpeg::JpegDctDeviceRowgroupMetadata {1, 7},
	    fastlens::jpeg::JpegDctDeviceRowgroupMetadata {1, 9},
	};

	EXPECT_EQ(estimate_auto_reuse_candidate_rowgroups(first_window, seen), 0U);
	EXPECT_TRUE(seen.empty());
	EXPECT_EQ(count_auto_reuse_candidate_rowgroups(first_window, seen), 0U);
	EXPECT_EQ(seen.size(), 3U);
	EXPECT_EQ(estimate_auto_reuse_candidate_rowgroups(second_window, seen), 2U);
	EXPECT_EQ(seen.size(), 3U);
	EXPECT_EQ(count_auto_reuse_candidate_rowgroups(second_window, seen), 2U);
	EXPECT_EQ(seen.size(), 4U);
	EXPECT_EQ(estimate_auto_worksets_for_rowgroups(first_window), 2U);
	EXPECT_EQ(estimate_auto_worksets_for_rowgroups(second_window), 2U);
	EXPECT_EQ(estimate_auto_worksets_for_rowgroups(first_window, /*decode_batch_rowgroups=*/1), 3U);
	EXPECT_EQ(estimate_auto_worksets_for_rowgroups(second_window, /*decode_batch_rowgroups=*/2), 2U);

	std::vector<fastlens::jpeg::JpegDctDeviceRowgroupMetadata> many_shards {
	    fastlens::jpeg::JpegDctDeviceRowgroupMetadata {0, 0},
	    fastlens::jpeg::JpegDctDeviceRowgroupMetadata {1, 0},
	    fastlens::jpeg::JpegDctDeviceRowgroupMetadata {2, 0},
	};
	EXPECT_EQ(estimate_auto_worksets_for_rowgroups(many_shards), 3U);

	std::vector<fastlens::jpeg::JpegDctDeviceRowgroupMetadata> large_single_shard;
	large_single_shard.reserve(65);
	for (uint32_t rowgroup_idx = 0; rowgroup_idx < 65; ++rowgroup_idx) {
		large_single_shard.push_back(fastlens::jpeg::JpegDctDeviceRowgroupMetadata {0, rowgroup_idx});
	}
	EXPECT_EQ(estimate_auto_worksets_for_rowgroups(large_single_shard), 2U);
	EXPECT_EQ(estimate_auto_worksets_for_rowgroups(large_single_shard, /*decode_batch_rowgroups=*/32), 3U);
}

TEST(JpegDct, AutoPipelineExtraPlanMsDoesNotDoubleCountPreparedPlan) {
	using fastlens::execution::detail::external_plan_overhead_ms;

	EXPECT_DOUBLE_EQ(external_plan_overhead_ms(/*measured_plan_ms=*/12.5, /*executed_plan_planning_ms=*/7.0), 5.5);
	EXPECT_DOUBLE_EQ(external_plan_overhead_ms(/*measured_plan_ms=*/7.0, /*executed_plan_planning_ms=*/7.0), 0.0);
	EXPECT_DOUBLE_EQ(external_plan_overhead_ms(/*measured_plan_ms=*/6.5, /*executed_plan_planning_ms=*/7.0), 0.0);
}

TEST(JpegDct, SelectedDecodeChunksExpandToPhysicalVectorsForSparseReads) {
	using fastlens::jpeg::detail::expand_selected_decode_chunks;

	EXPECT_EQ(expand_selected_decode_chunks({0U, 8U}, /*rowgroup_n_vecs=*/12, /*unpack_n_vectors=*/4),
	          (std::vector<uint32_t> {0U, 1U, 2U, 3U, 8U, 9U, 10U, 11U}));
	EXPECT_EQ(expand_selected_decode_chunks({8U}, /*rowgroup_n_vecs=*/10, /*unpack_n_vectors=*/4),
	          (std::vector<uint32_t> {8U, 9U}));
}

TEST(JpegDct, LogicalVectorRemapRetainsSelectedTailBeyondCompactCount) {
	using fastlens::jpeg::detail::build_logical_to_compact_vector_remap;
	const auto missing = std::numeric_limits<uint32_t>::max();
	EXPECT_EQ(build_logical_to_compact_vector_remap(
	              {0U, 1U, 2U, 3U, 5U, 6U}, /*logical_rowgroup_n_vecs=*/9U, /*unpack_n_vectors=*/1U),
	          (std::vector<uint32_t> {0U, 1U, 2U, 3U, missing, 4U, 5U, missing, missing}));
	EXPECT_EQ(build_logical_to_compact_vector_remap({0U, 8U}, /*logical_rowgroup_n_vecs=*/12U, /*unpack_n_vectors=*/4U),
	          (std::vector<uint32_t> {0U, 1U, 2U, 3U, missing, missing, missing, missing, 4U, 5U, 6U, 7U}));
}

TEST(JpegDct, DevicePrefetchPolicyRequiresStructuralOverlap) {
	using fastlens::jpeg::detail::JpegDctDeviceRowgroupPlan;
	using fastlens::jpeg::detail::JpegDctDeviceRowgroupPrefetchConfig;
	using fastlens::jpeg::detail::JpegDctDeviceShardPlan;
	using fastlens::jpeg::detail::JpegDctRuntimePolicyDecision;
	using fastlens::jpeg::detail::plan_jpeg_dct_rowgroup_prefetch_from_hits;

	JpegDctDeviceShardPlan shard;
	shard.shard_id = 7;
	for (uint32_t rowgroup_index = 0; rowgroup_index < 5; ++rowgroup_index) {
		JpegDctDeviceRowgroupPlan rowgroup;
		rowgroup.rowgroup_index          = rowgroup_index;
		rowgroup.runtime_policy.decision = JpegDctRuntimePolicyDecision::kFullRowgroup;
		shard.rowgroups.push_back(std::move(rowgroup));
	}

	JpegDctDeviceRowgroupPrefetchConfig config;
	config.min_decode_batches = 2;

	auto plan = plan_jpeg_dct_rowgroup_prefetch_from_hits(shard, {false, false, false, false, false}, config, 5);
	EXPECT_FALSE(plan.enabled);
	EXPECT_TRUE(plan.rowgroup_indices.empty());
	EXPECT_EQ(plan.use_prefetch_for_position.size(), shard.rowgroups.size());
	EXPECT_EQ(plan.candidate_rowgroup_count, 5U);
	EXPECT_TRUE(plan.disabled_by_small_batch_count);

	plan = plan_jpeg_dct_rowgroup_prefetch_from_hits(shard, {false, false, false, false, false}, config, 4);
	ASSERT_TRUE(plan.enabled);
	EXPECT_EQ(plan.rowgroup_indices, (std::vector<size_t> {0, 1, 2, 3, 4}));
	EXPECT_EQ(plan.use_prefetch_for_position, (std::vector<bool> {true, true, true, true, true}));
	EXPECT_EQ(plan.candidate_rowgroup_count, 5U);
	EXPECT_FALSE(plan.disabled_by_small_batch_count);

	config.enabled = false;
	plan           = plan_jpeg_dct_rowgroup_prefetch_from_hits(shard, {false, false, false, false, false}, config, 4);
	EXPECT_FALSE(plan.enabled);
	EXPECT_TRUE(plan.rowgroup_indices.empty());
	EXPECT_EQ(plan.candidate_rowgroup_count, 5U);
	EXPECT_TRUE(plan.disabled_by_config);
}

TEST(JpegDct, DevicePrefetchPolicySkipsCacheHits) {
	using fastlens::jpeg::detail::JpegDctDeviceRowgroupPlan;
	using fastlens::jpeg::detail::JpegDctDeviceRowgroupPrefetchConfig;
	using fastlens::jpeg::detail::JpegDctDeviceShardPlan;
	using fastlens::jpeg::detail::JpegDctRuntimePolicyDecision;
	using fastlens::jpeg::detail::plan_jpeg_dct_rowgroup_prefetch_from_hits;

	JpegDctDeviceShardPlan shard;
	for (uint32_t rowgroup_index = 10; rowgroup_index < 15; ++rowgroup_index) {
		JpegDctDeviceRowgroupPlan rowgroup;
		rowgroup.rowgroup_index          = rowgroup_index;
		rowgroup.runtime_policy.decision = JpegDctRuntimePolicyDecision::kFullRowgroup;
		shard.rowgroups.push_back(std::move(rowgroup));
	}

	JpegDctDeviceRowgroupPrefetchConfig config;
	config.min_decode_batches = 2;
	const auto plan = plan_jpeg_dct_rowgroup_prefetch_from_hits(shard, {true, false, true, false, false}, config, 2);
	ASSERT_TRUE(plan.enabled);
	EXPECT_EQ(plan.rowgroup_indices, (std::vector<size_t> {11, 13, 14}));
	EXPECT_EQ(plan.use_prefetch_for_position, (std::vector<bool> {false, true, false, true, true}));
	EXPECT_EQ(plan.initial_cache_hit_for_position, (std::vector<bool> {true, false, true, false, false}));
	EXPECT_EQ(plan.initial_cache_hit_rowgroup_count, 2U);
	EXPECT_EQ(plan.candidate_rowgroup_count, 3U);
}

TEST(JpegDct, DevicePrefetchPolicyReportsAllHitShard) {
	using fastlens::jpeg::detail::JpegDctDeviceRowgroupPlan;
	using fastlens::jpeg::detail::JpegDctDeviceRowgroupPrefetchConfig;
	using fastlens::jpeg::detail::JpegDctDeviceShardPlan;
	using fastlens::jpeg::detail::JpegDctRuntimePolicyDecision;
	using fastlens::jpeg::detail::plan_jpeg_dct_rowgroup_prefetch_from_hits;

	JpegDctDeviceShardPlan shard;
	for (uint32_t rowgroup_index = 0; rowgroup_index < 3; ++rowgroup_index) {
		JpegDctDeviceRowgroupPlan rowgroup;
		rowgroup.rowgroup_index          = rowgroup_index;
		rowgroup.runtime_policy.decision = JpegDctRuntimePolicyDecision::kFullRowgroup;
		shard.rowgroups.push_back(std::move(rowgroup));
	}

	const auto plan =
	    plan_jpeg_dct_rowgroup_prefetch_from_hits(shard, {true, true, true}, {}, /*decode_batch_rowgroups=*/2);
	EXPECT_FALSE(plan.enabled);
	EXPECT_TRUE(plan.disabled_by_all_hits);
	EXPECT_EQ(plan.initial_cache_hit_rowgroup_count, 3U);
	EXPECT_EQ(plan.candidate_rowgroup_count, 0U);
	EXPECT_TRUE(plan.rowgroup_indices.empty());
}

TEST(JpegDct, DevicePrefetchPolicyTreatsDisabledCacheAsMisses) {
	using fastlens::jpeg::detail::JpegDctDeviceDecodedRowgroupCache;
	using fastlens::jpeg::detail::JpegDctDeviceRowgroupPlan;
	using fastlens::jpeg::detail::JpegDctDeviceRowgroupPrefetchConfig;
	using fastlens::jpeg::detail::JpegDctDeviceShardPlan;
	using fastlens::jpeg::detail::JpegDctRuntimePolicyDecision;
	using fastlens::jpeg::detail::plan_jpeg_dct_rowgroup_prefetch;

	JpegDctDeviceShardPlan shard;
	shard.shard_id = 3;
	for (uint32_t rowgroup_index = 0; rowgroup_index < 5; ++rowgroup_index) {
		JpegDctDeviceRowgroupPlan rowgroup;
		rowgroup.rowgroup_index          = rowgroup_index;
		rowgroup.runtime_policy.decision = JpegDctRuntimePolicyDecision::kFullRowgroup;
		shard.rowgroups.push_back(std::move(rowgroup));
	}

	JpegDctDeviceDecodedRowgroupCache cache;
	cache.set_capacity(0);

	JpegDctDeviceRowgroupPrefetchConfig config;
	config.min_decode_batches = 2;
	const auto plan = plan_jpeg_dct_rowgroup_prefetch(shard, &cache, config, /*effective_decode_batch_rowgroups=*/2);
	ASSERT_TRUE(plan.enabled);
	EXPECT_EQ(plan.initial_cache_hit_rowgroup_count, 0U);
	EXPECT_EQ(plan.candidate_rowgroup_count, 5U);
	EXPECT_EQ(plan.rowgroup_indices, (std::vector<size_t> {0, 1, 2, 3, 4}));
	EXPECT_EQ(plan.use_prefetch_for_position, (std::vector<bool> {true, true, true, true, true}));
}

TEST(JpegDct, DeviceDecodedCacheReplacementKeepsResidentBytesStable) {
	using fastlens::jpeg::JpegDctDeviceCacheStats;
	using fastlens::jpeg::detail::JpegDctDeviceDecodedRowgroupCache;
	using fastlens::jpeg::detail::JpegDctDeviceDecodedRowgroupCacheEntry;
	using fastlens::jpeg::detail::JpegDctDeviceDecodedRowgroupCacheKey;

	const auto make_entry = [](const size_t bytes, const uint64_t last_access) {
		auto entry         = std::make_unique<JpegDctDeviceDecodedRowgroupCacheEntry>();
		entry->bytes       = bytes;
		entry->last_access = last_access;
		return entry;
	};

	JpegDctDeviceDecodedRowgroupCache cache;
	cache.set_capacity(250);
	JpegDctDeviceCacheStats                    stats;
	const JpegDctDeviceDecodedRowgroupCacheKey key_a {1, 10};
	const JpegDctDeviceDecodedRowgroupCacheKey key_b {1, 11};
	const JpegDctDeviceDecodedRowgroupCacheKey key_c {1, 12};

	cache.insert_ready_entry(key_a, make_entry(100, 1), stats);
	cache.insert_ready_entry(key_b, make_entry(100, 2), stats);
	ASSERT_EQ(cache.resident_bytes(), 200U);
	ASSERT_EQ(cache.resident_rowgroups(), 2U);

	cache.insert_ready_entry(key_a, make_entry(100, 3), stats);
	EXPECT_EQ(cache.resident_bytes(), 200U);
	EXPECT_EQ(cache.resident_rowgroups(), 2U);
	EXPECT_EQ(stats.inserts, 3U);
	EXPECT_EQ(stats.evictions, 0U);

	cache.insert_ready_entry(key_c, make_entry(100, 4), stats);
	EXPECT_EQ(cache.resident_bytes(), 200U);
	EXPECT_EQ(cache.resident_rowgroups(), 2U);
	EXPECT_NE(cache.entries.find(key_a), cache.entries.end());
	EXPECT_EQ(cache.entries.find(key_b), cache.entries.end());
	EXPECT_NE(cache.entries.find(key_c), cache.entries.end());
	EXPECT_EQ(stats.evictions, 1U);
	EXPECT_EQ(stats.peak_resident_bytes, 200U);
	EXPECT_EQ(stats.peak_resident_rowgroups, 2U);
	EXPECT_LE(stats.peak_resident_bytes, cache.capacity_bytes());

	cache.insert_ready_entry({1, 13}, make_entry(251, 5), stats);
	EXPECT_EQ(cache.resident_bytes(), 200U);
	EXPECT_EQ(cache.resident_rowgroups(), 2U);
	EXPECT_EQ(stats.inserts, 4U);
	EXPECT_EQ(stats.evictions, 1U);
}

TEST(JpegDct, DevicePrefetchPolicyIncludesSelectedVectorMisses) {
	using fastlens::jpeg::detail::JpegDctDeviceRowgroupPlan;
	using fastlens::jpeg::detail::JpegDctDeviceRowgroupPrefetchConfig;
	using fastlens::jpeg::detail::JpegDctDeviceShardPlan;
	using fastlens::jpeg::detail::plan_jpeg_dct_rowgroup_prefetch_from_hits;

	JpegDctDeviceShardPlan shard;
	for (uint32_t rowgroup_index = 0; rowgroup_index < 5; ++rowgroup_index) {
		JpegDctDeviceRowgroupPlan rowgroup;
		rowgroup.rowgroup_index = rowgroup_index;
		shard.rowgroups.push_back(std::move(rowgroup));
	}

	JpegDctDeviceRowgroupPrefetchConfig config;
	config.min_decode_batches = 2;
	const auto plan = plan_jpeg_dct_rowgroup_prefetch_from_hits(shard, {false, false, false, false, false}, config, 2);
	EXPECT_TRUE(plan.enabled);
	EXPECT_EQ(plan.rowgroup_indices, (std::vector<size_t> {0U, 1U, 2U, 3U, 4U}));
	EXPECT_EQ(plan.use_prefetch_for_position, (std::vector<bool> {true, true, true, true, true}));
	EXPECT_EQ(plan.candidate_rowgroup_count, 5U);
	EXPECT_EQ(plan.selected_vector_miss_rowgroup_count, 5U);
	EXPECT_FALSE(plan.disabled_by_all_hits);
	EXPECT_FALSE(plan.disabled_by_selected_vector_miss);
}

TEST(JpegDct, DevicePrefetchPolicySkipsRepeatedFullMissAfterDecodeBatch) {
	using fastlens::jpeg::detail::JpegDctDeviceRowgroupPlan;
	using fastlens::jpeg::detail::JpegDctDeviceRowgroupPrefetchConfig;
	using fastlens::jpeg::detail::JpegDctDeviceShardPlan;
	using fastlens::jpeg::detail::JpegDctRuntimePolicyDecision;
	using fastlens::jpeg::detail::plan_jpeg_dct_rowgroup_prefetch_from_hits;

	JpegDctDeviceShardPlan shard;
	for (const uint32_t rowgroup_index : {10U, 11U, 10U, 12U, 10U}) {
		JpegDctDeviceRowgroupPlan rowgroup;
		rowgroup.rowgroup_index          = rowgroup_index;
		rowgroup.full_vector_count       = 1;
		rowgroup.runtime_policy.decision = JpegDctRuntimePolicyDecision::kFullRowgroup;
		shard.rowgroups.push_back(std::move(rowgroup));
	}

	JpegDctDeviceRowgroupPrefetchConfig config;
	config.min_decode_batches = 2;
	auto plan                 = plan_jpeg_dct_rowgroup_prefetch_from_hits(shard,
	                                                                      {false, false, false, false, false},
                                                          config,
                                                          /*effective_decode_batch_rowgroups=*/2,
                                                          /*decoded_cache_capacity_bytes=*/1U << 20U);
	ASSERT_TRUE(plan.enabled);
	EXPECT_EQ(plan.rowgroup_indices, (std::vector<size_t> {10, 11, 12}));
	EXPECT_EQ(plan.use_prefetch_for_position, (std::vector<bool> {true, true, false, true, false}));
	EXPECT_EQ(plan.skipped_repeated_for_position, (std::vector<bool> {false, false, true, false, true}));
	EXPECT_EQ(plan.candidate_rowgroup_count, 5U);
	EXPECT_EQ(plan.skipped_repeated_rowgroup_count, 2U);

	plan = plan_jpeg_dct_rowgroup_prefetch_from_hits(shard,
	                                                 {false, false, false, false, false},
	                                                 config,
	                                                 /*effective_decode_batch_rowgroups=*/2,
	                                                 /*decoded_cache_capacity_bytes=*/1);
	ASSERT_TRUE(plan.enabled);
	EXPECT_EQ(plan.rowgroup_indices, (std::vector<size_t> {10, 11, 10, 12, 10}));
	EXPECT_EQ(plan.use_prefetch_for_position, (std::vector<bool> {true, true, true, true, true}));
	EXPECT_EQ(plan.skipped_repeated_rowgroup_count, 0U);

	plan = plan_jpeg_dct_rowgroup_prefetch_from_hits(shard,
	                                                 {false, false, false, false, false},
	                                                 config,
	                                                 /*effective_decode_batch_rowgroups=*/2,
	                                                 /*decoded_cache_capacity_bytes=*/0);
	ASSERT_TRUE(plan.enabled);
	EXPECT_EQ(plan.rowgroup_indices, (std::vector<size_t> {10, 11, 10, 12, 10}));
	EXPECT_EQ(plan.use_prefetch_for_position, (std::vector<bool> {true, true, true, true, true}));
	EXPECT_EQ(plan.skipped_repeated_rowgroup_count, 0U);
}

TEST(JpegDct, SelectedVectorPlanningCompactsAndRemapsMultiVectorChunks) {
	using fastlens::jpeg::detail::JpegDctDeviceGatherItem;
	using fastlens::jpeg::detail::JpegDctDeviceProjectionItem;
	using fastlens::jpeg::detail::remap_items_to_selected_vectors;
	using fastlens::jpeg::detail::remap_projection_items_to_selected_vectors;
	using fastlens::jpeg::detail::selected_decode_chunks_fit;
	using fastlens::jpeg::detail::selected_decode_vectors;

	const auto     vec_values       = static_cast<uint32_t>(fastlanes::gpu::codec::consts::VALUES_PER_VECTOR);
	const unsigned unpack_n_vectors = 4;
	const std::vector<JpegDctDeviceGatherItem> items {
	    JpegDctDeviceGatherItem {0, 5U * vec_values + 7U, 0},
	    JpegDctDeviceGatherItem {0, 4U * vec_values + 3U, 1},
	    JpegDctDeviceGatherItem {0, 9U * vec_values + 11U, 2},
	    JpegDctDeviceGatherItem {0, 5U * vec_values + 31U, 3},
	};

	const auto selected = selected_decode_vectors(items, /*rowgroup_n_vecs=*/12, unpack_n_vectors);
	ASSERT_EQ(selected.size(), 2U);
	EXPECT_EQ(selected[0], 4U);
	EXPECT_EQ(selected[1], 8U);
	EXPECT_TRUE(selected_decode_chunks_fit(selected, /*rowgroup_n_vecs=*/12, unpack_n_vectors));

	const auto remapped = remap_items_to_selected_vectors(items, selected, unpack_n_vectors);
	ASSERT_EQ(remapped.size(), items.size());
	EXPECT_EQ(remapped[0].row_in_rowgroup, 1U * vec_values + 7U);
	EXPECT_EQ(remapped[1].row_in_rowgroup, 0U * vec_values + 3U);
	EXPECT_EQ(remapped[2].row_in_rowgroup, 5U * vec_values + 11U);
	EXPECT_EQ(remapped[3].row_in_rowgroup, 1U * vec_values + 31U);
	EXPECT_EQ(remapped[2].output_block_index, 2U);

	const std::vector<JpegDctDeviceProjectionItem> projection_items {
	    JpegDctDeviceProjectionItem {0, 5U * vec_values + 7U, 12U, 1U, 2U, 3U, 4U, 1U, 0.25F},
	    JpegDctDeviceProjectionItem {0, 9U * vec_values + 11U, 13U, 5U, 6U, 7U, 8U, 2U, -0.5F},
	};
	const auto remapped_projection =
	    remap_projection_items_to_selected_vectors(projection_items, selected, unpack_n_vectors);
	ASSERT_EQ(remapped_projection.size(), projection_items.size());
	EXPECT_EQ(remapped_projection[0].row_in_rowgroup, 1U * vec_values + 7U);
	EXPECT_EQ(remapped_projection[0].output_block_index, 12U);
	EXPECT_EQ(remapped_projection[0].selected_coefficient_slot, 1U);
	EXPECT_EQ(remapped_projection[0].logical_coefficient_id, 2U);
	EXPECT_EQ(remapped_projection[0].physical_coefficient_column_id, 3U);
	EXPECT_EQ(remapped_projection[0].output_coefficient_id, 4U);
	EXPECT_EQ(remapped_projection[0].output_grid_tensor, 1U);
	EXPECT_FLOAT_EQ(remapped_projection[0].weight, 0.25F);
	EXPECT_EQ(remapped_projection[1].row_in_rowgroup, 5U * vec_values + 11U);
	EXPECT_EQ(remapped_projection[1].output_block_index, 13U);
	EXPECT_FLOAT_EQ(remapped_projection[1].weight, -0.5F);
}

TEST(JpegDct, SelectedVectorPlanningCountsMultiVectorChunks) {
	using fastlens::jpeg::detail::selected_decode_vector_count;

	EXPECT_EQ(selected_decode_vector_count({4U, 8U}, /*rowgroup_n_vecs=*/12, /*unpack_n_vectors_cfg=*/4), 8U);
	EXPECT_EQ(selected_decode_vector_count({0U, 4U}, /*rowgroup_n_vecs=*/6, /*unpack_n_vectors_cfg=*/4), 6U);
	EXPECT_EQ(selected_decode_vector_count({8U}, /*rowgroup_n_vecs=*/10, /*unpack_n_vectors_cfg=*/4), 4U);
}

TEST(JpegDct, SelectedVectorPlanningRejectsTailChunkOverrun) {
	using fastlens::jpeg::detail::JpegDctDeviceGatherItem;
	using fastlens::jpeg::detail::remap_items_to_selected_vectors;
	using fastlens::jpeg::detail::selected_decode_chunks_fit;
	using fastlens::jpeg::detail::selected_decode_vectors;

	const auto     vec_values       = static_cast<uint32_t>(fastlanes::gpu::codec::consts::VALUES_PER_VECTOR);
	const unsigned unpack_n_vectors = 4;
	const std::vector<JpegDctDeviceGatherItem> tail_items {
	    JpegDctDeviceGatherItem {0, 9U * vec_values + 5U, 0},
	};

	const auto selected = selected_decode_vectors(tail_items, /*rowgroup_n_vecs=*/10, unpack_n_vectors);
	ASSERT_EQ(selected.size(), 1U);
	EXPECT_EQ(selected[0], 8U);
	EXPECT_FALSE(selected_decode_chunks_fit(selected, /*rowgroup_n_vecs=*/10, unpack_n_vectors));

	EXPECT_THROW((void)selected_decode_vectors(
	                 {JpegDctDeviceGatherItem {0, 10U * vec_values, 0}}, /*rowgroup_n_vecs=*/10, unpack_n_vectors),
	             std::out_of_range);
	EXPECT_THROW((void)remap_items_to_selected_vectors(tail_items, {}, unpack_n_vectors), std::runtime_error);
}

TEST(JpegDct, ShardedRaggedMissingBlockReturnsAbsentRowRef) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_shards_ragged_absent_" + std::to_string(suffix));
	const auto path0 = dir / "small.jpg";
	const auto path1 = dir / "large.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 8, 8);
	write_test_jpeg(path1, 64, 8);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.component_mode           = fastlens::jpeg::JpegComponentMode::kSingleComponent;
	reader_options.selected_component_index = 0;
	reader_options.validation_mode          = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
	const auto small_table                  = fastlens::jpeg::read_jpeg_dct_file(path0, reader_options);
	const auto large_table                  = fastlens::jpeg::read_jpeg_dct_file(path1, reader_options);
	ASSERT_EQ(small_table.metadata.semantic_components.size(), 1U);
	ASSERT_EQ(large_table.metadata.semantic_components.size(), 1U);
	const auto absent_block_x = large_table.metadata.semantic_components.front().width_in_blocks - 1;
	ASSERT_GE(absent_block_x, small_table.metadata.semantic_components.front().width_in_blocks);

	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 1;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 256;

	const auto output_dir = dir / "out";
	fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	fastlens::jpeg::JpegDctShardDatasetReader reader(output_dir / "manifest.bin");
	const auto                            ref = reader.LocateRow(0, 0, absent_block_x, 0);
	EXPECT_FALSE(ref.present);
	EXPECT_EQ(ref.shard_id, 0U);
	EXPECT_EQ(ref.local_image_index, 0U);
	EXPECT_EQ(ref.semantic_slot_id, 0U);
	EXPECT_EQ(ref.block_x, absent_block_x);
	EXPECT_EQ(ref.block_y, 0U);

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, RectangleRankIntervalsMatchBlockEnumerationForEverySpatialOrder) {
	using fastlens::jpeg::detail::block_order_rank;
	using fastlens::jpeg::detail::block_order_rectangle_rank_intervals;
	const std::array<fastlens::jpeg::JpegDctSpatialOrder, 4> orders {
	    fastlens::jpeg::JpegDctSpatialOrder::kRaster,
	    fastlens::jpeg::JpegDctSpatialOrder::kTiledRaster32,
	    fastlens::jpeg::JpegDctSpatialOrder::kZOrder,
	    fastlens::jpeg::JpegDctSpatialOrder::kTiledZ32,
	};
	struct RectangleCase {
		uint32_t grid_width;
		uint32_t grid_height;
		uint32_t x;
		uint32_t y;
		uint32_t width;
		uint32_t height;
	};
	const std::array<RectangleCase, 8> cases {{
	    {5U, 3U, 0U, 0U, 5U, 3U},
	    {5U, 3U, 1U, 1U, 3U, 1U},
	    {33U, 35U, 0U, 0U, 1U, 35U},
	    {33U, 35U, 30U, 30U, 3U, 5U},
	    {67U, 35U, 17U, 9U, 41U, 23U},
	    {67U, 35U, 31U, 0U, 34U, 35U},
	    {67U, 35U, 66U, 34U, 8U, 8U},
	    {67U, 35U, 67U, 35U, 1U, 1U},
	}};
	for (const auto order : orders) {
		for (const auto& test_case : cases) {
			std::vector<bool> expected(static_cast<size_t>(test_case.grid_width) * test_case.grid_height, false);
			const auto        end_x =
			    std::min<uint64_t>(test_case.grid_width, static_cast<uint64_t>(test_case.x) + test_case.width);
			const auto end_y =
			    std::min<uint64_t>(test_case.grid_height, static_cast<uint64_t>(test_case.y) + test_case.height);
			for (uint32_t y = test_case.y; y < end_y; ++y) {
				for (uint32_t x = test_case.x; x < end_x; ++x) {
					expected.at(block_order_rank(test_case.grid_width, test_case.grid_height, x, y, order)) = true;
				}
			}
			std::vector<bool> actual(expected.size(), false);
			const auto intervals = block_order_rectangle_rank_intervals(test_case.grid_width,
			                                                            test_case.grid_height,
			                                                            test_case.x,
			                                                            test_case.y,
			                                                            test_case.width,
			                                                            test_case.height,
			                                                            order);
			uint64_t previous_end = 0U;
			for (const auto& interval : intervals) {
				EXPECT_LT(interval.begin, interval.end);
				EXPECT_GE(interval.begin, previous_end);
				ASSERT_LE(interval.end, actual.size());
				for (uint64_t rank = interval.begin; rank < interval.end; ++rank) {
					actual[rank] = true;
				}
				previous_end = interval.end;
			}
			EXPECT_EQ(actual, expected);
		}
	}
}

class JpegDctMixedExpressions : public ::testing::Test {
protected:
	struct ExpressionSpec {
		fastlanes::OperatorToken token;
		bool                     force;
	};
	using CoefficientMap = std::unordered_map<uint64_t, fastlens::jpeg::JpegDctCoefficientRow>;

	inline static bool                             has_cuda = false;
	inline static std::filesystem::path            root;
	inline static std::filesystem::path            manifest_path;
	inline static std::vector<CoefficientMap>       cpu_oracle;

	static const std::array<ExpressionSpec, 9>& specs() {
		static const std::array<ExpressionSpec, 9> value {{
		    {fastlanes::OperatorToken::EXP_CONSTANT_I16, false},
		    {fastlanes::OperatorToken::EXP_UNCOMPRESSED_I16, true},
		    {fastlanes::OperatorToken::EXP_FFOR_I16, true},
		    {fastlanes::OperatorToken::EXP_RLE_I16_U16, true},
		    {fastlanes::OperatorToken::EXP_FREQUENCY_I16, true},
		    {fastlanes::OperatorToken::EXP_DICT_I16_FFOR_U08, true},
		    {fastlanes::OperatorToken::EXP_DELTA_I16, true},
		    {fastlanes::OperatorToken::EXP_DICT_I16_U08, false},
		    {fastlanes::OperatorToken::EXP_DICT_I16_U16, false},
		}};
		return value;
	}

	static uint64_t block_key(const uint32_t semantic_slot_id, const uint32_t block_x, const uint32_t block_y) {
		return (static_cast<uint64_t>(semantic_slot_id) << 56U) | (static_cast<uint64_t>(block_y) << 28U) |
		       static_cast<uint64_t>(block_x);
	}

	static void SetUpTestSuite() {
		int device_count = 0;
		has_cuda = cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0;
		if (!has_cuda) {
			return;
		}

		const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
		root = std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_cross_shard_mixed_" + std::to_string(suffix));
		const auto output_dir = root / "out";
		std::filesystem::create_directories(root);
		std::vector<std::filesystem::path> jpeg_paths;
		jpeg_paths.reserve(specs().size());
		for (size_t image = 0; image < specs().size(); ++image) {
			const auto path = root / ("input_" + std::to_string(image) + ".jpg");
			write_test_jpeg(path, 1024, 1024);
			jpeg_paths.push_back(path);
		}

		fastlens::jpeg::JpegDctReaderOptions reader_options;
		reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;
		fastlens::jpeg::JpegDctShardOptions shard_options;
		shard_options.shard_images                  = 1;
		shard_options.rowgroup_vectors              = 24;
		shard_options.rowgroups_per_shard           = 1;
		shard_options.shard_images_specified        = true;
		shard_options.rowgroup_vectors_specified    = true;
		shard_options.rowgroups_per_shard_specified = true;
		shard_options.physical_layout               = fastlens::jpeg::JpegDctPhysicalLayout::kSpatialMajorImageMinor;
		shard_options.physical_layout_specified     = true;
		auto manifest =
		    fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls(jpeg_paths, output_dir, reader_options, shard_options);
		ASSERT_EQ(manifest.version, 1U);
		ASSERT_EQ(manifest.shards.size(), specs().size());
		const auto source_table = fastlens::jpeg::read_jpeg_dct_file(jpeg_paths.front(), reader_options);
		ASSERT_EQ(source_table.row_count, 24U * 1024U);

		for (size_t shard_id = 0; shard_id < specs().size(); ++shard_id) {
			auto& entry = manifest.shards[shard_id];
			ASSERT_EQ(entry.rowgroup_count, 1U);
			const auto fls_path = output_dir / entry.fls_file_name;
			const auto metadata = fastlens::jpeg::detail::read_container_metadata(fls_path);
			rewrite_shard_expression(source_table,
			                         fls_path,
			                         static_cast<uint32_t>(shard_id),
			                         manifest.rowgroup_vectors,
			                         specs()[shard_id].token,
			                         specs()[shard_id].force);
			fastlens::jpeg::detail::append_partition_container(fls_path, manifest, entry, metadata, {});
			const auto tokens = read_first_rowgroup_root_tokens(fls_path);
			ASSERT_EQ(tokens.size(), 64U);
			for (const auto token : tokens) {
				EXPECT_TRUE(fastlanes::gpu::expression::is_supported_token(token)) << fastlanes::token_to_string(token);
				if (specs()[shard_id].force) {
					EXPECT_EQ(token, specs()[shard_id].token);
				} else if (specs()[shard_id].token == fastlanes::OperatorToken::EXP_CONSTANT_I16) {
					EXPECT_TRUE(token == fastlanes::OperatorToken::EXP_CONSTANT_I08 ||
					            token == fastlanes::OperatorToken::EXP_CONSTANT_I16)
					    << fastlanes::token_to_string(token);
				}
			}
			if (specs()[shard_id].token == fastlanes::OperatorToken::EXP_DICT_I16_U08 ||
			    specs()[shard_id].token == fastlanes::OperatorToken::EXP_DICT_I16_U16) {
				std::ostringstream actual_tokens;
				for (const auto token : tokens) {
					actual_tokens << fastlanes::token_to_string(token) << ' ';
				}
				EXPECT_GT(std::count(tokens.begin(), tokens.end(), specs()[shard_id].token), 0U)
				    << "shard=" << shard_id << " expected=" << fastlanes::token_to_string(specs()[shard_id].token)
				    << " actual=" << actual_tokens.str();
			}
		}
		manifest_path = output_dir / "manifest.bin";
		fastlens::jpeg::write_jpeg_dct_shard_manifest(manifest, manifest_path);

		fastlens::jpeg::JpegDctShardDatasetReader reader(manifest_path);
		cpu_oracle.clear();
		cpu_oracle.resize(specs().size());
		for (uint32_t image_id = 0; image_id < specs().size(); ++image_id) {
			const auto materialized = reader.MaterializeImageDct(image_id);
			auto&      image_oracle = cpu_oracle[image_id];
			image_oracle.reserve(materialized.blocks.size());
			for (const auto& block : materialized.blocks) {
				image_oracle.emplace(block_key(block.semantic_slot_id, block.block_x, block.block_y),
				                     block.coefficients);
			}
		}
	}

	static void TearDownTestSuite() {
		cpu_oracle.clear();
		if (!root.empty()) {
			std::filesystem::remove_all(root);
		}
		root.clear();
		manifest_path.clear();
	}

	void SetUp() override {
		if (!has_cuda) {
			GTEST_SKIP() << "CUDA device is not available";
		}
	}

	static std::vector<fastlens::jpeg::JpegDctImageCropRequest> full_requests() {
		const std::array<uint32_t, 9> order {8U, 6U, 0U, 4U, 1U, 7U, 5U, 2U, 3U};
		std::vector<fastlens::jpeg::JpegDctImageCropRequest> requests;
		requests.reserve(order.size());
		for (const auto image_id : order) {
			requests.push_back({image_id, {}});
		}
		return requests;
	}

	static std::vector<fastlens::jpeg::JpegDctImageCropRequest> selected_requests() {
		auto requests = full_requests();
		for (size_t request_index = 0; request_index < requests.size(); ++request_index) {
			requests[request_index].source_crop = {static_cast<uint32_t>((request_index % 2U) * 256U),
			                                       static_cast<uint32_t>((request_index % 3U) * 128U),
			                                       512U,
			                                       512U};
		}
		return requests;
	}

	static fastlens::jpeg::JpegDctDeviceBatchOptions no_cache_options() {
		fastlens::jpeg::JpegDctDeviceBatchOptions options;
		options.cache_capacity_bytes     = 0;
		options.decode_batch_rowgroups   = 64;
		options.enable_rowgroup_prefetch = false;
		return options;
	}

	static void expect_batch_matches_cpu(const fastlens::jpeg::JpegDctDeviceBatch&                   batch,
	                                     const std::vector<fastlens::jpeg::JpegDctImageCropRequest>& requests) {
		ASSERT_EQ(batch.image_layouts().size(), requests.size());
		ASSERT_EQ(batch.coefficients_per_block(), 64U);
		std::vector<int16_t> host(batch.coefficient_count());
		ASSERT_EQ(
		    cudaMemcpy(host.data(), batch.device_coefficients(), batch.coefficient_bytes(), cudaMemcpyDeviceToHost),
		          cudaSuccess);
		for (size_t request_index = 0; request_index < requests.size(); ++request_index) {
			const auto& layout = batch.image_layouts()[request_index];
			ASSERT_EQ(layout.global_image_index, requests[request_index].global_image_index);
			for (size_t local_block = 0; local_block < layout.block_count; ++local_block) {
				const size_t output_block = layout.block_offset + local_block;
				ASSERT_LT(output_block, batch.block_metadata().size());
				const auto& metadata = batch.block_metadata()[output_block];
				ASSERT_EQ(metadata.request_index, request_index);
				ASSERT_EQ(metadata.global_image_index, requests[request_index].global_image_index);
				const auto expected = cpu_oracle[metadata.global_image_index].find(
				    block_key(metadata.semantic_slot_id, metadata.block_x, metadata.block_y));
				ASSERT_NE(expected, cpu_oracle[metadata.global_image_index].end());
				for (size_t coefficient = 0; coefficient < 64U; ++coefficient) {
					ASSERT_EQ(host[output_block * 64U + coefficient], expected->second[coefficient])
					    << "request=" << request_index << " block=" << local_block << " coefficient=" << coefficient;
				}
			}
		}
	}
};

TEST_F(JpegDctMixedExpressions, CrossShardDecode) {
	fastlens::jpeg::JpegDctShardDatasetReader reader(manifest_path);
	const auto requests = full_requests();
	auto       batch    = reader.ReadDeviceDctBatch(requests, no_cache_options());
	expect_batch_matches_cpu(batch, requests);
	// The expanded block-major path decodes each partition independently.
	const auto stats = batch.execution_stats();
	EXPECT_EQ(stats.rowgroup_count, specs().size());
	EXPECT_EQ(stats.workset_count, specs().size());
	EXPECT_EQ(stats.decode_kernel_launch_count, specs().size());
	EXPECT_EQ(stats.internal_sync_count, specs().size());
}

TEST_F(JpegDctMixedExpressions, SelectedVectors) {
	fastlens::jpeg::JpegDctShardDatasetReader reader(manifest_path);
	const auto requests = selected_requests();
	auto       batch    = reader.ReadDeviceDctBatch(requests, no_cache_options());
	expect_batch_matches_cpu(batch, requests);
	const auto stats = batch.execution_stats();
	EXPECT_EQ(stats.runtime_policy_selected_rowgroups, specs().size());
	EXPECT_EQ(stats.runtime_policy_full_rowgroups, 0U);
	EXPECT_LT(stats.selected_vector_count, stats.full_vector_count);
	EXPECT_GT(stats.actual_saved_vector_count, 0U);
	EXPECT_EQ(stats.workset_count, specs().size());
	EXPECT_EQ(stats.decode_kernel_launch_count, specs().size());
	EXPECT_EQ(stats.internal_sync_count, specs().size());
}

TEST_F(JpegDctMixedExpressions, CacheReuse) {
	fastlens::jpeg::JpegDctShardDatasetReader reader(manifest_path);
	auto cache_options                 = no_cache_options();
	cache_options.cache_capacity_bytes = 64U * 1024U * 1024U;
	const std::vector<fastlens::jpeg::JpegDctImageCropRequest> warm_requests {
	    {0U, {}}, {2U, {}}, {4U, {}}, {7U, {}}, {8U, {}}};
	auto warm_batch       = reader.ReadDeviceDctBatch(warm_requests, cache_options);
	const auto warm_cache = warm_batch.cache_stats();
	const auto warm_stats = warm_batch.execution_stats();
	EXPECT_EQ(warm_cache.hits, 0U);
	EXPECT_EQ(warm_cache.misses, warm_requests.size());
	EXPECT_EQ(warm_stats.workset_count, warm_requests.size());
	EXPECT_EQ(warm_stats.decode_kernel_launch_count, warm_requests.size());

	const auto requests = full_requests();
	auto mixed_batch = reader.ReadDeviceDctBatch(requests, cache_options);
	expect_batch_matches_cpu(mixed_batch, requests);
	const auto mixed_cache = mixed_batch.cache_stats();
	const auto mixed_stats = mixed_batch.execution_stats();
	EXPECT_EQ(mixed_cache.hits, warm_requests.size());
	EXPECT_EQ(mixed_cache.misses, specs().size() - warm_requests.size());
	EXPECT_EQ(mixed_stats.workset_count, mixed_cache.misses);
	EXPECT_EQ(mixed_stats.decode_kernel_launch_count, mixed_cache.misses);
	EXPECT_GT(mixed_stats.cached_gather_kernel_launch_count, 0U);
	EXPECT_EQ(mixed_stats.internal_sync_count, mixed_cache.misses);

	auto hot_batch = reader.ReadDeviceDctBatch(requests, cache_options);
	expect_batch_matches_cpu(hot_batch, requests);
	const auto hot_cache = hot_batch.cache_stats();
	const auto hot_stats = hot_batch.execution_stats();
	EXPECT_EQ(hot_cache.hits, specs().size());
	EXPECT_EQ(hot_cache.misses, 0U);
	EXPECT_EQ(hot_stats.workset_count, 0U);
	EXPECT_EQ(hot_stats.decode_kernel_launch_count, 0U);
	EXPECT_EQ(hot_stats.cached_gather_kernel_launch_count, 1U);
	EXPECT_EQ(hot_stats.internal_sync_count, 1U);
}

TEST(JpegDct, PublicShardPresetAppliesWithoutCliExpansion) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir = std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_shards_preset_" + std::to_string(suffix));
	const auto path = dir / "input.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.validation_mode = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;

	fastlens::jpeg::JpegDctShardOptions throughput_options;
	throughput_options.preset      = fastlens::jpeg::JpegDctShardPreset::kThroughput;
	const auto throughput_manifest = fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls(
	    {path}, dir / "throughput", reader_options, throughput_options);
	EXPECT_EQ(throughput_manifest.rowgroup_vectors, 256U);

	fastlens::jpeg::JpegDctShardOptions crop_options;
	crop_options.preset = fastlens::jpeg::JpegDctShardPreset::kCropLatency;
	const auto crop_manifest =
	    fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path}, dir / "crop", reader_options, crop_options);
	EXPECT_EQ(crop_manifest.rowgroup_vectors, 64U);

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, ShardedWriterSplitsByRowgroupLimit) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto dir =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_shards_rowgroups_" + std::to_string(suffix));
	const auto path0 = dir / "wide0.jpg";
	const auto path1 = dir / "wide1.jpg";
	std::filesystem::create_directories(dir);
	write_test_jpeg(path0, 4800, 8);
	write_test_jpeg(path1, 4800, 8);

	fastlens::jpeg::JpegDctReaderOptions reader_options;
	reader_options.component_mode           = fastlens::jpeg::JpegComponentMode::kSingleComponent;
	reader_options.selected_component_index = 0;
	reader_options.validation_mode          = fastlens::jpeg::JpegDatasetValidationMode::kRaggedBlockMajor;

	fastlens::jpeg::JpegDctShardOptions shard_options;
	shard_options.shard_images        = 2;
	shard_options.rowgroup_vectors    = 1;
	shard_options.rowgroups_per_shard = 1;

	const auto output_dir = dir / "out";
	const auto manifest =
	    fastlens::jpeg::compress_jpeg_dct_dataset_to_sharded_fls({path0, path1}, output_dir, reader_options, shard_options);

	ASSERT_EQ(manifest.shards.size(), 2U);
	EXPECT_EQ(manifest.shards[0].first_global_image_index, 0U);
	EXPECT_EQ(manifest.shards[1].first_global_image_index, 1U);
	EXPECT_EQ(manifest.shards[0].image_count, 1U);
	EXPECT_EQ(manifest.shards[1].image_count, 1U);
	EXPECT_LE(manifest.shards[0].rowgroup_count, 1U);
	EXPECT_LE(manifest.shards[1].rowgroup_count, 1U);

	std::filesystem::remove_all(dir);
}

TEST(JpegDct, MalformedInputThrows) {
	const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto path =
	    std::filesystem::temp_directory_path() / ("fastlens_jpeg_dct_malformed_" + std::to_string(suffix) + ".jpg");
	{
		std::ofstream out(path, std::ios::binary);
		out << "not a valid jpeg";
	}

	EXPECT_THROW(fastlens::jpeg::read_jpeg_dct_file(path), std::runtime_error);

	std::filesystem::remove(path);
}

} // namespace
