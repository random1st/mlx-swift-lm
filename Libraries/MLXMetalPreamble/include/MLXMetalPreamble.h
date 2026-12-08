#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/// mlx's Metal preamble (`metal::utils()`), which every kernel it compiles at runtime
/// starts with.
const char* mlx_metal_utils_preamble(void);

/// One of the Metal sources mlx compiles its runtime kernels from, by the name of its
/// generator in mlx-generated (`reduce`, `steel_conv`, `unary_ops`, ...), or NULL.
const char* mlx_metal_source(const char* name);

#ifdef __cplusplus
}
#endif
