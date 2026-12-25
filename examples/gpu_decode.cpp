#include <fls/gpu/decode.hpp>
#include <fls/gpu/reader.hpp>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <iostream>
#include <stdexcept>

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int main() {
    namespace gpu = fastlanes::gpu;
    gpu::Reader reader("signal.fls");
    auto table = reader.decompress();
    size_t n = 0;
    for (size_t i = 0; i < table.rowgroup_count(); ++i) {
        auto values = table.rowgroup(i).column(0).values<int16_t>();
        for (int16_t value : values) {
            if (value != static_cast<int>(n % 601) - 300) return 1;
            ++n;
        }
    }
    if (n != 2048) return 2;

    // A second, in-memory request exercises the asynchronous physical API.
    gpu::execution::Rowgroup group;
    group.n_vecs = 1;
    group.n_values = group.n_tuples = 1024;
    group.columns.resize(2);
    for (auto& column : group.columns)
        column.token = fastlanes::OperatorToken::EXP_CONSTANT_I16;
    group.columns[0].host = gpu::codec::host::CONSTANTColumn<int16_t>{1024, 17};
    group.columns[1].host = gpu::codec::host::CONSTANTColumn<int16_t>{1024, -33};
    gpu::resolve_dependencies(group);
    const uint8_t selected[] = {1};
    gpu::DecodeContext context;
    const gpu::RowgroupRequest requests[]{{group, 0, selected}};
    auto batch = context.decode_async(requests);
    if (batch.i16().size() != 1 || batch.i16()[0].index != 1) return 3;
    int16_t sample = 0;
    check(cudaMemcpyAsync(&sample, batch.i16()[0].data, sizeof(sample),
                          cudaMemcpyDeviceToHost, batch.stream()));
    check(cudaStreamSynchronize(batch.stream()));
    batch.release_after_wait();
    std::cout << "GPU rows " << n << ", async sample " << sample << '\n';
    return sample == -33 ? 0 : 4;
}
