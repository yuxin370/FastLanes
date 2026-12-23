#ifndef FASTLENS_JPEG_DCT_PLAN_TYPES_HPP
#define FASTLENS_JPEG_DCT_PLAN_TYPES_HPP

#include "fastlens/jpeg_dct_device.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace fastlanes::gpu::format {
class FlsReader;
class SparseVectorReadPlan;
} // namespace fastlanes::gpu::format

namespace fastlens::jpeg::detail {

struct JpegDctStagedRowgroupRead;

inline constexpr size_t kJpegDctCoefficientCount = 64;

enum class JpegDctRuntimePolicyDecision {
	kSelectedVectors,
	kFullRowgroup,
};

enum class JpegDctRuntimePolicyReason {
	kCropSavesEnoughVectors,
	kTailChunkWouldOverrun,
	kSelectedCoversMostVectors,
	kSavingsTooSmall,
	kForcedFullRowgroup,
	kForcedSelectedVectors,
};

enum class JpegDctReadStrategy {
	kRunIntervalExact,
	kRunIntervalBounded,
	kBitmapExact,
	kFullRowgroup,
};

struct JpegDctRuntimePolicyResult {
	JpegDctRuntimePolicyDecision decision = JpegDctRuntimePolicyDecision::kSelectedVectors;
	JpegDctRuntimePolicyReason   reason   = JpegDctRuntimePolicyReason::kCropSavesEnoughVectors;
};

enum class JpegDctCoefficientSelectionKind {
	kAll,
	kPrefix,
	kList,
};

struct JpegDctCoefficientSelectionShape {
	JpegDctCoefficientSelectionKind kind  = JpegDctCoefficientSelectionKind::kAll;
	size_t                          count = kJpegDctCoefficientCount;

	[[nodiscard]] bool is_contiguous_prefix() const noexcept {
		return kind == JpegDctCoefficientSelectionKind::kAll || kind == JpegDctCoefficientSelectionKind::kPrefix;
	}
};

struct JpegDctDeviceGatherItem {
	uint32_t rowgroup_index     = 0;
	uint32_t row_in_rowgroup    = 0;
	uint64_t output_block_index = 0;
};

struct JpegDctDeviceProjectionItem {
	uint32_t rowgroup_index                 = 0;
	uint32_t row_in_rowgroup                = 0;
	uint64_t output_block_index             = 0;
	uint16_t selected_coefficient_slot      = 0;
	uint8_t  logical_coefficient_id         = 0;
	uint8_t  physical_coefficient_column_id = 0;
	uint8_t  output_coefficient_id          = 0;
	uint8_t  output_grid_tensor             = 0;
	float    weight                         = 1.0F;
};

struct JpegDctDeviceFixedTransformItem {
	uint32_t rowgroup_index        = 0;
	uint32_t row_in_rowgroup       = 0;
	uint64_t output_block_index    = 0;
	uint32_t image_index           = 0;
	uint16_t local_block_x         = 0;
	uint16_t local_block_y         = 0;
	uint16_t output_block_x        = 0;
	uint16_t output_block_y        = 0;
	uint8_t  component             = 0;
	bool     zigzag_columns        = false;
	bool     horizontal_flip       = false;
	uint16_t x_factor              = 2;
	uint16_t y_factor              = 2;
	uint8_t  x_subblock            = 0;
	uint8_t  y_subblock            = 0;
	bool     x_upsample            = false;
	bool     y_upsample            = false;
	uint16_t x_up_factor           = 1;
	uint16_t y_up_factor           = 1;
	uint16_t x_down_factor         = 1;
	uint16_t y_down_factor         = 1;
	uint32_t quant_table_index     = 0;
	uint32_t x_weight_matrix_index = 0;
	uint32_t y_weight_matrix_index = 0;
};

// Compact output-driven descriptors are shared values: the CPU planner fills
// them and CUDA execution uploads the exact same definition.
struct JpegDctDevicePlanlessComponentDescriptor {
	uint32_t semantic_slot_id     = 0U;
	uint32_t block_major_coordinate_lookup_index = std::numeric_limits<uint32_t>::max();
	uint32_t component_row_offset = 0;
	uint32_t width_in_blocks      = 0;
	uint32_t height_in_blocks     = 0;
	int32_t  crop_x               = 0;
	int32_t  crop_y               = 0;
	uint32_t crop_width           = 0;
	uint32_t crop_height          = 0;
	uint16_t x_up_factor          = 1;
	uint16_t y_up_factor          = 1;
	uint16_t x_down_factor        = 1;
	uint16_t y_down_factor        = 1;
	uint32_t x_phase_matrix_base  = std::numeric_limits<uint32_t>::max();
	uint32_t y_phase_matrix_base  = std::numeric_limits<uint32_t>::max();
	uint32_t quant_table_index    = 0;
	uint8_t  present              = 0;
};

struct JpegDctDevicePlanlessImageDescriptor {
	uint32_t                                                request_index         = 0;
	uint32_t                                                shard_id              = 0;
	uint32_t                                                local_image_index     = 0;
	uint32_t                                                binding_base          = 0;
	uint32_t                                                row_start_in_rowgroup = 0;
	uint32_t                                                vector_remap_base     = std::numeric_limits<uint32_t>::max();
	uint32_t                                                vector_binding_base   = std::numeric_limits<uint32_t>::max();
	uint32_t                                                vector_binding_count  = 0;
	uint8_t                                                 zigzag_columns        = 0;
	uint8_t                                                 spatial_order         = 0;
	uint8_t                                                 horizontal_flip       = 0;
	uint8_t                                                 reserved              = 0;
	std::array<JpegDctDevicePlanlessComponentDescriptor, 3> components {};
};

// The image-local vector plan names physical rowgroup sources, while the
// execution workset resolves them to its transient coefficient-binding table.
// Keeping this relation at vector granularity avoids materializing any source
// block or source-to-output transform item on the host.
struct JpegDctDevicePlanlessVectorSource {
	uint32_t shard_id       = std::numeric_limits<uint32_t>::max();
	uint32_t rowgroup_index = std::numeric_limits<uint32_t>::max();
};

struct JpegDctDeviceImageMajorPlanlessPlan {
	struct Workset {
		size_t              rowgroups = 0;
		std::vector<size_t> images;
	};
	std::vector<Workset> worksets;
	std::vector<JpegDctDevicePlanlessImageDescriptor> images;
	std::vector<JpegDctDevicePlanlessVectorSource>    vector_sources;
};

struct JpegDctDeviceBlockMajorGroupBinding {
	uint32_t shard_id              = 0U;
	uint32_t semantic_slot_id      = 0U;
	uint32_t block_x               = 0U;
	uint32_t block_y               = 0U;
	uint32_t rowgroup_index        = 0U;
	uint32_t row_start_in_rowgroup = 0U;
	uint32_t rank_cell_index       = 0U;
	uint32_t coefficient_binding_base = std::numeric_limits<uint32_t>::max();
	uint32_t vector_remap_base        = std::numeric_limits<uint32_t>::max();
};

struct JpegDctDeviceBlockMajorRankCell {
	uint32_t image_count             = 0U;
	uint32_t payload_offset          = 0U;
	uint32_t payload_size            = 0U;
	uint16_t present_count           = 0U;
	uint16_t rank_checkpoint_images  = 0U;
	uint8_t  encoding                = 0U;
};

inline constexpr uint32_t kInvalidJpegDctBlockMajorGroupIndex = std::numeric_limits<uint32_t>::max();

// One plan-lifetime, directly addressed coordinate plane. Coordinates stay
// absolute in component block space; origin trims leading crop holes while
// the shared index vector keeps image descriptors compact.
struct JpegDctDeviceBlockMajorCoordinateGroupLookup {
	uint32_t shard_id              = 0U;
	uint32_t semantic_slot_id      = 0U;
	uint32_t origin_x              = 0U;
	uint32_t origin_y              = 0U;
	uint32_t width                 = 0U;
	uint32_t height                = 0U;
	uint32_t stride                = 0U;
	uint64_t group_index_base      = 0U;
	uint32_t populated_group_count = 0U;
};

struct JpegDctDeviceBlockMajorPlanlessPlan {
	std::vector<JpegDctDevicePlanlessImageDescriptor>    images;
	std::vector<JpegDctDeviceBlockMajorGroupBinding>    groups;
	std::vector<JpegDctDeviceBlockMajorCoordinateGroupLookup> coordinate_group_lookups;
	std::vector<uint32_t>                                coordinate_group_indices;
	std::vector<JpegDctDeviceBlockMajorRankCell>        rank_cells;
	std::vector<uint8_t>                                rank_payload;
	std::filesystem::path                               active_output_schedule_directory;
	uint64_t                                            canonical_plan_digest = 0U;
	bool                                                active_output_schedule_sidecar_enabled = false;
};

// One rowgroup belongs to exactly one bounded execution workset.  These
// bindings are transient execution-planning input; they are not source-block
// transform items and never expand coefficient contributions.
struct JpegDctDeviceBlockMajorRowgroupWorkset {
	uint32_t shard_id       = 0U;
	uint32_t rowgroup_index = 0U;
	uint32_t workset_index  = 0U;
};

struct JpegDctDeviceActiveOutputGroup {
	uint64_t block_begin;
	uint32_t block_count;
	uint32_t image_begin;
	uint32_t image_count;     // Zero denotes a direct slice of absolute output indices.
	uint64_t task_begin = 0U; // Logical task prefix within this workset.
};

// Output ownership is stored workset-major.  Offsets has workset_count + 1
// entries and indexes active_output_blocks.  Each active entry is one logical
// output block that must run in that workset; source contributions remain
// implicit in the compact group/rank descriptors and are resolved by CUDA.
struct JpegDctDeviceBlockMajorActiveOutputSchedule {
	std::vector<uint64_t> offsets;
	std::vector<uint32_t> active_output_blocks;
	// Shared crop/resize geometry stores one image's spatial indices per workset.
	// CUDA repeats each slice in request order with the logical image stride.
	uint32_t repeated_image_count = 1U;
	// Mixed geometries share component-local templates without expanding every
	// image's output indices. Empty groups retain the direct/whole-batch layout.
	std::vector<JpegDctDeviceActiveOutputGroup> groups;
	std::vector<uint64_t>                       group_offsets;
	std::vector<uint32_t>                       image_indices;
	// A loaded compressed sidecar keeps its mmap alive through the current
	// execution window. The process cache retains at most the current/next two
	// mappings under a byte cap; the expanded uint32 upload vector remains the
	// only device-facing representation.
	std::shared_ptr<const void> sidecar_mapping;
	uint64_t              logical_output_block_count = 0U;
	uint64_t              source_contribution_count  = 0U;
	uint64_t              source_contribution_visit_count = 0U;
	uint64_t              output_workset_ownership_count = 0U;
	uint64_t              temporary_bytes_peak       = 0U;
	uint64_t              sidecar_bytes               = 0U;
	uint64_t              sidecar_mapped_bytes        = 0U;
	uint64_t              sidecar_interval_count      = 0U;
	bool                  sidecar_hit                 = false;
	bool                  sidecar_rejected            = false;
	bool                  sidecar_persisted           = false;
	double                sidecar_load_ms             = 0.0;
	double                sidecar_validation_ms       = 0.0;
	double                sidecar_materialize_ms      = 0.0;
	double                sidecar_persist_ms          = 0.0;
	double                group_workset_build_ms      = 0.0;
	double                active_output_count_ms      = 0.0;
	double                active_output_prefix_ms     = 0.0;
	double                active_output_fill_ms       = 0.0;
	double                total_build_ms              = 0.0;
};

// Build and validate the plan-lifetime coordinate-to-group index after the
// final group order is frozen. Existing lookup storage is replaced.
void build_block_major_coordinate_group_lookup(JpegDctDeviceBlockMajorPlanlessPlan& plan);

[[nodiscard]] uint32_t find_block_major_coordinate_group_lookup(
    const JpegDctDeviceBlockMajorPlanlessPlan& plan,
    uint32_t                                   shard_id,
    uint32_t                                   semantic_slot_id);

[[nodiscard]] JpegDctDeviceBlockMajorActiveOutputSchedule
build_block_major_active_output_schedule(const JpegDctDeviceBlockMajorPlanlessPlan&                 plan,
                                         const std::vector<JpegDctDeviceBlockMajorRowgroupWorkset>& rowgroup_worksets,
                                         const JpegDctGridTransformSpec&                            transform,
                                         bool allow_repeated_images = true);

struct JpegDctOutputReadyPoint {
	uint64_t task_end;
	size_t   output_batch;
};

// A down2 output may read source blocks from several decode worksets. Keep
// those source values until the final owner, then perform the two FP32 passes
// once; summing separately resized partials changes integer rounding.
struct JpegDctSplitDown2Block {
	uint32_t slot         = std::numeric_limits<uint32_t>::max();
	uint32_t last_workset = std::numeric_limits<uint32_t>::max();
};

struct JpegDctSplitDown2Plan {
	std::vector<JpegDctSplitDown2Block> blocks;
	size_t                              source_value_count = 0U;
};

[[nodiscard]] JpegDctSplitDown2Plan build_split_down2_plan(const JpegDctDeviceBlockMajorActiveOutputSchedule& schedule,
                                                           const JpegDctDeviceBlockMajorPlanlessPlan&         plan,
                                                           const JpegDctGridTransformSpec& transform);

// Run-length encoded work prefixes; task order is unchanged. A source-owned
// tile can produce several output blocks while an ordinary task produces one.
struct JpegDctTransformWorkRun {
	uint64_t task_end;
	uint64_t output_end;
	uint32_t outputs_per_task;
};

[[nodiscard]] std::vector<std::vector<JpegDctTransformWorkRun>>
build_transform_work_runs(const JpegDctDeviceBlockMajorActiveOutputSchedule& schedule,
                          const JpegDctDeviceBlockMajorPlanlessPlan&         plan,
                          const JpegDctGridTransformSpec&                    transform,
                          bool                                               source_tiles);

// Returns {task count, output count}, respecting both dependency and work limits.
[[nodiscard]] std::pair<uint64_t, uint64_t> plan_transform_launch(const std::vector<JpegDctTransformWorkRun>& runs,
                                                                  uint64_t task_begin,
                                                                  uint64_t task_limit,
                                                                  uint64_t output_budget);

[[nodiscard]] std::vector<std::vector<JpegDctOutputReadyPoint>>
build_output_batch_completion_schedule(const JpegDctDeviceBlockMajorActiveOutputSchedule&       schedule,
                                       uint64_t                                                 blocks_per_image,
                                       const std::vector<JpegDctDevicePlanlessImageDescriptor>& images,
                                       size_t                                                   batch_images);

// Convert complete integer-upsample tiles to one source-owned task each.
// Returns false without changing the schedule for other geometries.
bool compact_integer_upsample_schedule(JpegDctDeviceBlockMajorActiveOutputSchedule& schedule,
                                       const JpegDctDeviceBlockMajorPlanlessPlan&   plan,
                                       const JpegDctGridTransformSpec&              transform);

struct JpegDctDeviceRowgroupPlan {
	uint32_t                                          rowgroup_index  = 0;
	uint32_t                                          source_shard_id = std::numeric_limits<uint32_t>::max();
	uint64_t                                          source_payload_crc64 = 0U;
	const std::filesystem::path*                      source_fls_path = nullptr;
	std::vector<JpegDctDeviceGatherItem>              items;
	std::vector<JpegDctDeviceProjectionItem>          projection_items;
	std::vector<JpegDctDeviceFixedTransformItem>      fixed_transform_items;
	std::vector<uint32_t>                             selected_vectors;
	std::vector<JpegDctDeviceGatherItem>              selected_gather_items;
	std::vector<JpegDctDeviceProjectionItem>          selected_projection_items;
	std::vector<JpegDctDeviceFixedTransformItem>      selected_fixed_transform_items;
	std::vector<JpegDctDevicePlanlessImageDescriptor> planless_images;
	bool                                              image_major_planless = false;
	std::shared_ptr<const JpegDctDeviceBlockMajorPlanlessPlan> block_major_planless;
	size_t                                            selected_vector_count = 0;
	size_t                                            full_vector_count     = 0;
	bool                                              selected_chunks_fit   = true;
	bool                                              has_vector_plan       = false;
	bool                                              sparse_storage_read   = false;
	bool                                              automatic_sparse_storage_candidate = false;
	JpegDctRuntimePolicyResult                        runtime_policy {};
	JpegDctReadStrategy                               read_strategy = JpegDctReadStrategy::kFullRowgroup;
	std::shared_ptr<fastlanes::gpu::format::FlsReader>          prepared_reader;
	std::shared_ptr<const fastlanes::gpu::format::SparseVectorReadPlan> compiled_sparse_read_plan;
	std::shared_ptr<JpegDctStagedRowgroupRead>        staged_read;
	size_t                                            estimated_workset_resident_bytes = 0U;
};

struct JpegDctDeviceShardPlan {
	uint32_t                               shard_id              = 0;
	const std::filesystem::path*           fls_path              = nullptr;
	bool                                   mixed_physical_shards = false;
	std::shared_ptr<const JpegDctDeviceImageMajorPlanlessPlan> image_major_planless_owner;
	std::vector<JpegDctDeviceRowgroupPlan> rowgroups;
};

struct JpegDctDeviceRowgroupPrefetchConfig {
	bool   enabled            = true;
	size_t depth              = kDefaultJpegDctDeviceRowgroupPrefetchDepth;
	size_t workers            = kDefaultJpegDctDeviceRowgroupPrefetchWorkers;
	size_t min_decode_batches = kDefaultJpegDctDeviceRowgroupPrefetchMinDecodeBatches;
};

struct JpegDctDeviceScratch;
struct JpegDctDeviceDecodedRowgroupCache;

struct JpegDctDeviceBatchPlan {
	JpegDctDeviceLayout                                  layout = JpegDctDeviceLayout::kImageMajorComponentBlockCoeff;
	std::shared_ptr<std::vector<JpegDctDeviceShardPlan>> shards =
	    std::make_shared<std::vector<JpegDctDeviceShardPlan>>();
	std::shared_ptr<const std::vector<std::filesystem::path>> static_metadata_prewarm_paths;
	std::shared_ptr<std::vector<uint32_t>>  fixed_transform_item_order    = std::make_shared<std::vector<uint32_t>>();
	std::shared_ptr<std::vector<uint32_t>>  fixed_transform_group_offsets = std::make_shared<std::vector<uint32_t>>();
	std::vector<JpegDctDeviceImageLayout>   image_layouts;
	std::vector<JpegDctDeviceBlockMetadata> block_metadata;
	std::vector<JpegDctDeviceRowgroupMetadata> rowgroups;
	JpegDctDeviceDecodedRowgroupCache*         cache                                  = nullptr;
	bool                                       cache_enabled                          = false;
	bool                                       compact_v3_storage                     = false;
	JpegDctDeviceScratch*                      scratch                                = nullptr;
	bool                                       unify_rowgroups_across_shards          = false;
	size_t                                     planned_selected_vector_count          = 0;
	size_t                                     estimated_selected_vector_count        = 0;
	size_t                                     full_vector_count                      = 0;
	size_t                                     planned_saved_vector_count             = 0;
	size_t                                     estimated_saved_vector_count           = 0;
	size_t                                     fixed_transform_component_count        = 0;
	size_t                                     fixed_transform_source_block_count     = 0;
	size_t                                     fixed_transform_output_block_count     = 0;
	bool                                       uses_planless_fixed_transform          = false;
	size_t                                     host_expanded_transform_items_created  = 0;
	size_t                                     host_output_block_source_lists_created = 0;
	size_t                                     host_global_transform_sort_items       = 0;
	size_t                                     planless_axis_program_count            = 0;
	size_t                                     planless_axis_phase_matrix_count       = 0;
	size_t                                     planless_axis_program_capacity_contract_count = 0;
	bool                                       planless_axis_program_capacity_contract_complete = false;
	size_t                                     compact_plan_bytes                     = 0;
	size_t                                     compact_plan_peak_bytes                = 0;
	size_t                                     canonical_template_hit_count           = 0;
	size_t                                     canonical_template_miss_count          = 0;
	size_t                                     canonical_template_sidecar_bytes       = 0;
	uint64_t                                   canonical_template_audit_digest        = 0U;
	double                                     canonical_template_load_ms             = 0.0;
	double                                     canonical_template_validation_ms       = 0.0;
	size_t                                     duplicate_physical_read_count          = 0;
	size_t                                     rowgroup_revisit_count                 = 0;
	size_t                                     vector_run_revisit_count               = 0;
	size_t                                     physical_read_order_inversions         = 0;
	size_t                                     coordinate_group_lookup_count          = 0;
	size_t                                     coordinate_group_index_entries         = 0;
	size_t                                     coordinate_group_index_populated       = 0;
	size_t                                     coordinate_group_index_holes           = 0;
	size_t                                     coordinate_group_index_bytes           = 0;
	double                                     coordinate_group_index_density         = 0.0;
	size_t                                     compiled_access_profile_hits           = 0;
	size_t                                     compiled_access_profile_misses         = 0;
	std::vector<uint8_t>                       selected_coefficients;
	std::vector<uint16_t>                      fixed_quant_tables;
	std::vector<float>                         fixed_resize_weight_matrices;
	JpegDctGridTransformSpec                   grid_transform;
	JpegDctCoefficientSelectionShape           coefficient_selection_shape {};
	size_t                                     coefficients_per_block = kJpegDctCoefficientCount;
	JpegDctYcbcrDctGridShape                   ycbcr_dct_grid_shape {};
	double                                     planned_selected_vector_ratio      = 0.0;
	double                                     estimated_selected_vector_ratio    = 0.0;
	double                                     planning_ms                        = 0.0;
	// Phase-separated planning telemetry.  Counts are per prepared batch;
	// current/peak values are snapshots of the reader-owned caches.
	double                                     plan_device_batch_ms               = 0.0;
	double                                     compile_io_plan_ms                 = 0.0;
	double                                     reader_lookup_ms                   = 0.0;
	double                                     descriptor_open_ms                 = 0.0;
	double                                     schema_plan_build_ms               = 0.0;
	double                                     static_metadata_wait_ms            = 0.0;
	size_t                                     reader_cache_hit_count             = 0U;
	size_t                                     reader_cache_miss_count            = 0U;
	size_t                                     reader_cache_eviction_count        = 0U;
	size_t                                     static_metadata_cache_hit_count    = 0U;
	size_t                                     static_metadata_cache_miss_count   = 0U;
	size_t                                     descriptor_map_count               = 0U;
	size_t                                     static_metadata_wait_count         = 0U;
	double                                     parallel_reader_resolve_ms         = 0.0;
	size_t                                     parallel_reader_resolve_workers    = 0U;
	double                                     dynamic_image_planning_ms          = 0.0;
	double                                     crop_geometry_planning_ms          = 0.0;
	double                                     crop_interval_planning_ms          = 0.0;
	double                                     axis_program_planning_ms           = 0.0;
	double                                     rowgroup_binding_planning_ms       = 0.0;
	double                                     plan_finalize_ms                   = 0.0;
	size_t                                     active_reader_count                = 0U;
	size_t                                     active_reader_peak_count           = 0U;
	size_t                                     static_metadata_count              = 0U;
	size_t                                     static_metadata_peak_count         = 0U;
	size_t                                     static_metadata_bytes              = 0U;
	size_t                                     static_metadata_peak_bytes         = 0U;
	size_t                                     planning_unique_shard_count        = 0U;
	size_t                                     planning_rowgroup_binding_count    = 0U;
	bool                                       static_metadata_prewarm_performed  = false;
	double                                     static_metadata_prewarm_ms         = 0.0;
	size_t                                     static_metadata_prewarm_shards     = 0U;
	size_t                                     static_metadata_prewarm_workers    = 0U;
	size_t                                     sparse_recipe_reader_hit_count     = 0U;
	size_t                                     sparse_recipe_reader_miss_count    = 0U;
	size_t                                     sparse_recipe_rowgroup_hit_count   = 0U;
	size_t                                     sparse_recipe_rowgroup_miss_count  = 0U;
	size_t                                     sparse_recipe_sidecar_bytes        = 0U;
	size_t                                     sparse_recipe_record_count         = 0U;
	size_t                                     sparse_recipe_source_metadata_bytes = 0U;
	size_t                                     sparse_recipe_source_metadata_pread_count = 0U;
	double                                     sparse_descriptor_open_ms          = 0.0;
	double                                     sparse_source_validation_ms        = 0.0;
	double                                     sparse_access_index_build_ms       = 0.0;
	double                                     sparse_recipe_load_ms              = 0.0;
	double                                     sparse_recipe_validation_ms        = 0.0;
	double                                     sparse_recipe_lookup_ms            = 0.0;
	double                                     sparse_recipe_rehydrate_ms         = 0.0;
	double                                     sparse_recipe_rehydrate_service_ms = 0.0;
	size_t                                     sparse_recipe_rehydrate_workers    = 0U;
	double                                     sparse_endpoint_resolution_ms      = 0.0;
	double                                     sparse_range_gather_ms             = 0.0;
	double                                     sparse_range_sort_exact_coalesce_ms = 0.0;
	double                                     sparse_bounded_coalesce_ms          = 0.0;
	uint32_t                                   bounded_read_amplification_ppm      = 1'000'000U;
	uint32_t                                   bounded_read_local_amplification_ppm = 0U;
	size_t                                     bounded_read_max_run_bytes          = 0U;
	bool                                       bounded_io_uring_enabled             = false;
	uint32_t                                   bounded_io_uring_queue_depth         = 0U;
	size_t                                     bounded_exact_storage_bytes         = 0U;
	size_t                                     bounded_physical_storage_bytes      = 0U;
	size_t                                     bounded_merged_gap_bytes            = 0U;
	size_t                                     bounded_exact_extent_count          = 0U;
	size_t                                     bounded_physical_run_count          = 0U;
	size_t                                     bounded_selected_gap_count          = 0U;
	size_t                                     bounded_max_run_rejected_gap_count  = 0U;
	size_t                                     bounded_budget_rejected_gap_count   = 0U;
	size_t                                     plan_cache_hits                    = 0;
	size_t                                     plan_cache_misses                  = 0;
	size_t                                     plan_cache_evictions               = 0;
	bool                                       exact_batch_plan_cache_enabled     = false;
	double                                     resize_weight_build_ms             = 0.0;
	size_t                                     dct_resize_weight_cache_hits       = 0;
	size_t                                     dct_resize_weight_cache_misses     = 0;
	size_t                                     dct_conversion_matrix_cache_hits   = 0;
	size_t                                     dct_conversion_matrix_cache_misses = 0;
	size_t                                     decode_batch_rowgroups             = kDefaultJpegDctDecodeBatchRowgroups;
	size_t                                     decode_workset_capacity_bytes      =
	    kDefaultJpegDctDeviceDecodeWorksetCapacityBytes;
	size_t                                     estimated_max_decode_workset_bytes   = 0U;
	size_t                                     estimated_oversized_decode_rowgroups = 0U;
	JpegDctDeviceRowgroupPrefetchConfig        rowgroup_prefetch {};
	JpegDctSchedulingPolicy                    scheduling_policy           = JpegDctSchedulingPolicy::kFullyOverlapped;
	size_t                                     transform_blocks_per_launch = 0;
	size_t                                     transform_ctas_per_launch   = 0;
	bool                                       use_low_priority_streams    = false;
	bool                                       async_planless_completion   = false;
	size_t                                                output_batch_images         = 0U;
	std::shared_ptr<JpegDctDeviceTransformSubmissionGate> transform_submission_gate;
	JpegDctBlockMajorDoubleBufferPolicy        block_major_double_buffer_policy =
	    JpegDctBlockMajorDoubleBufferPolicy::kAutomatic;
	size_t automatic_sparse_storage_candidate_rowgroup_count = 0U;
	size_t automatic_sparse_storage_selected_rowgroup_count  = 0U;
	size_t automatic_sparse_storage_rejected_rowgroup_count  = 0U;
	size_t automatic_sparse_storage_early_rejected_rowgroup_count = 0U;
	size_t automatic_sparse_storage_full_bytes               = 0U;
	size_t automatic_sparse_storage_candidate_bytes          = 0U;
	size_t automatic_sparse_storage_candidate_pread_count    = 0U;
	size_t automatic_sparse_storage_optimistic_bytes         = 0U;
	size_t automatic_sparse_storage_optimistic_pread_count   = 0U;
	double automatic_sparse_storage_full_estimated_ns        = 0.0;
	double automatic_sparse_storage_candidate_estimated_ns   = 0.0;
	double adaptive_run_interval_estimated_ns                 = 0.0;
	double adaptive_bitmap_estimated_ns                       = 0.0;
	double adaptive_full_rowgroup_estimated_ns                = 0.0;
	size_t adaptive_selected_memory_fit_rowgroup_count        = 0U;
	size_t adaptive_full_memory_fit_rowgroup_count            = 0U;
	size_t run_interval_exact_rowgroup_count                  = 0U;
	size_t run_interval_bounded_rowgroup_count                = 0U;
	size_t bitmap_exact_rowgroup_count                        = 0U;
	size_t full_rowgroup_strategy_count                       = 0U;
	bool                                       host_io_staged             = false;
	double                                     host_io_staging_ms         = 0.0;
	double                                     compact_read_group_planning_ms = 0.0;
	size_t                                     host_io_staged_rowgroups   = 0U;
	// Compact-v3 host staging runs before ordered CUDA submission. Preserve
	// its batch-read and pinned-arena evidence on the prepared plan so Execute
	// can report the same counters without repeating the physical read.
	size_t compact_batch_buffer_acquire_count           = 0U;
	size_t compact_batch_buffer_growth_count            = 0U;
	size_t compact_batch_buffer_reuse_count             = 0U;
	size_t compact_batch_buffer_requested_bytes         = 0U;
	size_t compact_batch_buffer_capacity_bytes          = 0U;
	size_t compact_batch_buffer_high_water_bytes        = 0U;
	size_t compact_batch_buffer_pageable_fallback_count = 0U;
	size_t compact_batch_read_group_count               = 0U;
	size_t compact_batch_read_worker_count              = 0U;
	bool   compact_batch_pool_prewarm_performed          = false;
	size_t compact_batch_pool_prewarmed_slots            = 0U;
	size_t compact_batch_pool_prewarmed_bytes            = 0U;
	size_t compact_batch_pool_largest_size_class_bytes   = 0U;
	bool   compact_batch_pool_capacity_contract_complete = false;
	size_t compact_batch_pool_capacity_contract_images   = 0U;
	size_t compact_batch_pool_capacity_contract_groups   = 0U;
	size_t compact_batch_pool_capacity_contract_batches  = 0U;
	size_t compact_batch_pool_capacity_contract_bytes    = 0U;
};

} // namespace fastlens::jpeg::detail

#endif // FASTLENS_JPEG_DCT_PLAN_TYPES_HPP
