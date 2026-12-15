// Copyright © 2026 Apple Inc.

#include "MLXMetalPreamble.h"

#include <cstring>

// Defined in Cmlx's mlx-generated sources, which mlx-swift builds in its JIT mode: the
// binary that links MLX links them too.
namespace mlx::core::metal {
const char* utils();
const char* unary_ops();
const char* binary_ops();
const char* ternary_ops();
const char* reduce_utils();
const char* reduce();
const char* conv();
const char* steel_conv();
const char* gemm();
const char* quantized_utils();
const char* quantized();
} // namespace mlx::core::metal

extern "C" const char* mlx_metal_utils_preamble(void) {
  return mlx::core::metal::utils();
}

extern "C" const char* mlx_metal_source(const char* name) {
  using namespace mlx::core::metal;
  struct Source {
    const char* name;
    const char* (*get)();
  };
  static const Source sources[] = {
      {"utils", utils},
      {"unary_ops", unary_ops},
      {"binary_ops", binary_ops},
      {"ternary_ops", ternary_ops},
      {"reduce_utils", reduce_utils},
      {"reduce", reduce},
      {"conv", conv},
      {"steel_conv", steel_conv},
      {"gemm", gemm},
      {"quantized_utils", quantized_utils},
      {"quantized", quantized},
  };
  for (const auto& source : sources) {
    if (std::strcmp(source.name, name) == 0) {
      return source.get();
    }
  }
  return nullptr;
}
