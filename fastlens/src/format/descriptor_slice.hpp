#ifndef FASTLENS_FORMAT_DESCRIPTOR_SLICE_HPP
#define FASTLENS_FORMAT_DESCRIPTOR_SLICE_HPP

#include "fls/footer/table_descriptor.hpp"
#include "fls/io/file.hpp"

namespace fastlens::format {

// The bundled core names its borrowed-file factory FromFileSlice.
template <typename Handle = fastlanes::TableDescriptorHandle>
Handle descriptor_slice(fastlanes::File& file, fastlanes::n_t offset, fastlanes::n_t size, bool verify = true) {
	if constexpr (requires { Handle::FromSourceSlice(file, offset, size, verify); }) {
		return Handle::FromSourceSlice(file, offset, size, verify);
	} else {
		return Handle::FromFileSlice(file, offset, size, verify);
	}
}

} // namespace fastlens::format

#endif // FASTLENS_FORMAT_DESCRIPTOR_SLICE_HPP
