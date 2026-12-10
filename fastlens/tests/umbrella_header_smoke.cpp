#include <fastlens/fastlens.hpp>

#include <type_traits>

// The umbrella exposes the move-only Direct-DCT batch API.
#if FASTLENS_WITH_JPEG_DCT
static_assert(std::is_move_constructible_v<fastlens::jpeg::DirectDctBatch>);
#endif
