// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// src/encoder/encoder.cpp
// ────────────────────────────────────────────────────────
#include "fls/encoder/encoder.hpp"
#include "../file/file_writer.hpp"
#include "fls/common/alias.hpp"                   // for up, n_t
#include "fls/connection.hpp"                     // for Connection
#include "fls/cor/lyt/buf.hpp"                    // for Buf
#include "fls/expression/expression_executor.hpp" // for ExprExecutor
#include "fls/expression/interpreter.hpp"         // for Interpreter
#include "fls/expression/physical_expression.hpp" // for PhysicalExpr
#include "fls/file/file_footer.hpp"
#include "fls/file/file_header.hpp"
#include "fls/flatbuffers/flatbuffers.hpp"
#include "fls/footer/rowgroup_descriptor_generated.h"
#include "fls/footer/table_descriptor_generated.h"
#include "fls/info.hpp"
#include "fls/io/file.hpp" // for File
#include "fls/std/filesystem.hpp"
#include "fls/std/vector.hpp"     // for vector
#include "fls/table/rowgroup.hpp" // for Rowgroup
#include "fls/table/table.hpp"
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory> // for unique_ptr
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

namespace fastlanes {

namespace {

// Start each reusable output slot at one segment's initial capacity. Append
// grows it to fit the largest rowgroup assigned to that worker.
constexpr n_t initial_payload_capacity = 64 * 1024;

struct RowgroupPayload {
	const Table&      table;
	TableDescriptorT& descriptor;

	void encode(n_t rowgroup_idx, Buf& buf) const {
		auto&       rowgroup_descriptor = descriptor.m_rowgroup_descriptors[rowgroup_idx];
		const auto& rowgroup            = *table.m_rowgroups[rowgroup_idx];

		vector<uint8_t> helper_buffer(sizeof(entry_point_t) * rowgroup_descriptor->m_n_vec);
		// write each column
		for (auto& column_descriptor : rowgroup_descriptor->m_column_descriptors) {

			// interpret
			InterpreterState state;
			auto             physical_expr_up =
			    Interpreter::Encoding::Interpret(*column_descriptor, rowgroup.internal_rowgroup, state);

			// execute the expression for each vector
			for (n_t vec_idx {0}; vec_idx < rowgroup_descriptor->m_n_vec; ++vec_idx) {
				physical_expr_up->PointTo(vec_idx);
				ExprExecutor::execute(*physical_expr_up, vec_idx);
			}

			physical_expr_up->Finalize();
			physical_expr_up->Flush(buf, *column_descriptor, helper_buffer.data());
		}
	}
};

void append_rowgroup(File& output, const Buf& payload, RowgroupDescriptorT& descriptor, n_t& offset) {
	output.Append(payload);
	descriptor.m_size   = payload.Size();
	descriptor.m_offset = offset;
	offset += descriptor.m_size;
}

// Each worker owns one payload slot. Its next rowgroup can start after the
// coordinator has appended the previous one. Only the coordinator writes offsets.
void encode_ordered(const RowgroupPayload& rowgroups, File& file, n_t workers, n_t& offset) {
	const auto& table      = rowgroups.table;
	auto&       descriptor = rowgroups.descriptor;
	struct Slot {
		Buf  payload {initial_payload_capacity};
		bool ready = false;
	};
	vector<Slot>            slots(workers);
	std::mutex              mutex;
	std::condition_variable cv;
	std::exception_ptr      error;
	auto                    cancel = [&] {
        std::lock_guard lock(mutex);
        if (!error) {
            error = std::current_exception();
        }
        cv.notify_all();
	};
	auto run = [&](n_t lane) {
		auto& slot = slots[lane];
		try {
			for (n_t i = lane; i < table.get_n_rowgroups(); i += workers) {
				std::unique_lock lock(mutex);
				cv.wait(lock, [&] { return error || !slot.ready; });
				if (error) {
					return;
				}
				lock.unlock();
				rowgroups.encode(i, slot.payload);
				lock.lock();
				slot.ready = true;
				cv.notify_all();
			}
		} catch (...) { cancel(); }
	};

	vector<std::thread> threads;
	threads.reserve(workers);
	try {
		for (n_t lane = 0; lane < workers; ++lane) {
			threads.emplace_back(run, lane);
		}
		auto next_slot = slots.begin();
		for (n_t i = 0; i < table.get_n_rowgroups(); ++i) {
			auto& slot = *next_slot;
			if (++next_slot == slots.end())
				next_slot = slots.begin();
			std::unique_lock lock(mutex);
			cv.wait(lock, [&] { return error || slot.ready; });
			if (error) {
				break;
			}
			lock.unlock();
			append_rowgroup(file, slot.payload, *descriptor.m_rowgroup_descriptors[i], offset);
			slot.payload.Reset();
			lock.lock();
			slot.ready = false;
			cv.notify_all();
		}
	} catch (...) { cancel(); }
	for (auto& thread : threads) {
		thread.join();
	}
	if (error) {
		std::rethrow_exception(error);
	}
}

} // namespace

void Encoder::encode(const Connection& connection, const path& file_path) {
	encode(connection, file_path, 1);
}

void Encoder::encode(const Connection& connection, const path& file_path, n_t worker_count) {
	if (worker_count == 0) {
		throw std::invalid_argument("worker_count must be positive");
	}
	File output(file_path);
	encode(connection, output, worker_count);
	output.CloseOutput();
}

void Encoder::encode(const Connection& connection, File& output, n_t worker_count) {
	const auto& table          = *connection.m_table;
	auto&       descriptor     = *connection.m_table_descriptor;
	const auto  rowgroup_count = table.get_n_rowgroups();
	const auto  workers        = std::min(worker_count, rowgroup_count);
	n_t         offset         = sizeof(FileHeader);

	const RowgroupPayload rowgroups {table, descriptor};
	if (workers > 1) {
		encode_ordered(rowgroups, output, workers, offset);
	} else if (rowgroup_count != 0) {
		Buf payload(initial_payload_capacity);
		for (n_t i = 0; i < rowgroup_count; ++i) {
			auto& group = *descriptor.m_rowgroup_descriptors[i];
			rowgroups.encode(i, payload);
			append_rowgroup(output, payload, group, offset);
			payload.Reset();
		}
	}
	descriptor.m_table_binary_size = offset;
}

void Encoder::write_file(Connection& connection, const path& file_path, n_t worker_count) {
	// Keep the exclusively created handles through the last write. Reserve
	// rollback storage before opening anything so registration cannot allocate.
	vector<path> created;
	created.reserve(3);
	const auto create = [&](File& file) {
		auto name = file.m_path;
		file.open_output("wbx");
		created.push_back(std::move(name));
	};
	try {
		auto& table_descriptor = *connection.m_table_descriptor;
		File  output(file_path);
		create(output);
		const auto inlined = connection.is_footer_inlined();
		file_writer::append_header(output, inlined);
		encode(connection, output, worker_count);
		if (connection.m_config->enable_verbose) {
			auto name = file_path;
			name += ".json";
			File json(name);
			create(json);
			file_writer::append_json(json, table_descriptor);
			json.CloseOutput();
		}
		n_t descriptor_size;
		if (inlined) {
			descriptor_size = file_writer::append_descriptor(output, table_descriptor);
		} else {
			File descriptor(file_path.parent_path() / FlatBuffers::FOOTER_NAME);
			create(descriptor);
			descriptor_size = file_writer::append_descriptor(descriptor, table_descriptor);
			descriptor.CloseOutput();
		}
		const FileFooter footer {table_descriptor.m_table_binary_size, descriptor_size, Info::get_magic_bytes()};
		file_writer::append_footer(output, footer);
		output.CloseOutput();
	} catch (...) {
		// Encoding appends operands and offsets even when the write is incomplete.
		connection.m_table_descriptor.reset();
		std::error_code ec;
		for (const auto& output : created) {
			fs::remove(output, ec);
		}
		throw;
	}
}
} // namespace fastlanes
