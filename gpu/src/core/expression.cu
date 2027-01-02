// ────────────────────────────────────────────────────────
// |                      FastLanes                       |
// ────────────────────────────────────────────────────────
// gpu/src/core/expression.cu
// ────────────────────────────────────────────────────────
#include "core/expression.cuh"
#include <stdexcept>

namespace fastlanes::gpu::expression {

std::vector<Expression> assemble(fastlanes::gpu::execution::Rowgroup& rowgroup) {
	std::vector<Expression> out;
	out.reserve(rowgroup.columns.size());
	for (auto& col : rowgroup.columns) {
		if (!is_supported_token(col.token)) {
			throw std::runtime_error("unsupported operator token in expression assembly");
		}
		out.push_back(Expression {&col});
	}
	return out;
}

} // namespace fastlanes::gpu::expression
