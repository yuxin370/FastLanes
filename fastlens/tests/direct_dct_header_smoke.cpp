#include <fastlens/direct_dct.hpp>

#if FASTLENS_WITH_JPEG_DCT
static_assert(sizeof(fastlens::jpeg::DirectDctBatch) > 0);
#endif
