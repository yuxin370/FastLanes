// Bounded inline-footer FLS table inside a partition container.
#pragma once
#include <array>
#include <cstring>
#include <flatbuffers/verifier.h>
#include <fls/file/file_footer.hpp>
#include <fls/file/file_header.hpp>
#include <fls/info.hpp>
#include <fls/io/file.hpp>
#include <fls/reader/rowgroup_reader.hpp>
#include <stdexcept>

class FileTable {
public:
	FileTable(const fastlanes::path& path, uint64_t base, uint64_t length, fastlanes::Connection& c)
	    : file(path)
	    , source_path(path)
	    , connection(c)
	    , descriptor(load(base, length)) {
	}

	size_t rowgroup_count() const {
		return descriptor->m_rowgroup_descriptors()->size();
	}

	auto get_rowgroup_reader(size_t id) {
		const auto* groups = descriptor->m_rowgroup_descriptors();
		if (id >= groups->size())
			throw std::out_of_range("rowgroup");
		return std::make_unique<fastlanes::RowgroupReader>(
		    source_path, *groups->Get(static_cast<flatbuffers::uoffset_t>(id)), connection);
	}

private:
	fastlanes::File                  file;
	fastlanes::path                  source_path;
	fastlanes::Connection&           connection;
	fastlanes::TableDescriptorHandle descriptor;

	fastlanes::TableDescriptorHandle load(uint64_t base, uint64_t length) {
		using namespace fastlanes;
		const auto file_size = file.Size();
		if (base > file_size || length > file_size - base)
			throw std::runtime_error("FLS section bounds");
		FileHeader header {};
		FileFooter footer {};
		if (length < sizeof(header) + sizeof(footer))
			throw std::runtime_error("short FLS");
		file.ReadRange(&header, base, sizeof(header));
		if (const auto status = header.Validate(); !status.success)
			throw std::runtime_error(std::string(Status::message_for(status.code)));
		file.ReadRange(&footer, base + length - sizeof(footer), sizeof(footer));
		auto at = footer.table_descriptor_offset;
		auto n  = footer.table_descriptor_size;
		if (!header.settings.inline_footer || footer.magic_bytes != Info::get_magic_bytes() || at < sizeof(header) ||
		    at > length - sizeof(footer) || n != length - sizeof(footer) - at)
			throw std::runtime_error("invalid inline descriptor");
		std::vector<uint8_t> bytes(n);
		file.ReadRange(bytes.data(), base + at, n);
		flatbuffers::Verifier verifier(bytes.data(), bytes.size());
		if (!VerifyTableDescriptorBuffer(verifier))
			throw std::runtime_error("bad table descriptor");

		// Rebase only the rowgroup file offsets in our private, verified FlatBuffer.
		// Column offsets are rowgroup-relative. Both layouts run this exact loop.
		using Tables = flatbuffers::Vector<flatbuffers::Offset<flatbuffers::Table>>;
		auto* table  = flatbuffers::GetMutableRoot<flatbuffers::Table>(bytes.data());
		auto* groups = table->GetPointer<Tables*>(TableDescriptor::VT_M_ROWGROUP_DESCRIPTORS);
		if (!groups)
			throw std::runtime_error("missing rowgroups");
		for (size_t i = 0; i < groups->size(); ++i) {
			auto* rg   = groups->GetMutableObject(static_cast<flatbuffers::uoffset_t>(i));
			auto  off  = rg->GetField<uint64_t>(RowgroupDescriptor::VT_M_OFFSET, 0);
			auto  size = rg->GetField<uint64_t>(RowgroupDescriptor::VT_M_SIZE, 0);
			if (off < sizeof(header) || off > at || size > at - off ||
			    !rg->SetField<uint64_t>(RowgroupDescriptor::VT_M_OFFSET, base + off))
				throw std::runtime_error("invalid rowgroup range");
		}
		return TableDescriptorHandle::FromBytes(std::move(bytes), false);
	}
};
