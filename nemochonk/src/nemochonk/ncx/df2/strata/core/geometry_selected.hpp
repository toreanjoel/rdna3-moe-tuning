// ncx/df2/strata/core/geometry_selected.hpp - the shape the Qwen4 engine's DFlash2 kernels (src/kernels/cuda/dflash2.cu) are compiled for when NemoChonk
// uses them: hidden 3072, 2 K/V heads x 8 query heads. Only the drafter's kernels see this file; the other fields just pass geometry_checks.hpp.
#pragma once
namespace strata::core {
inline constexpr const char* kGeometryName = "nemochonk_dflash2";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.n_embd = 3072;
    g.n_layers = 40;
    g.n_head = 16;
    g.n_head_kv = 2;
    return g;
}();
}  // namespace strata::core
