// Declares the `brainsort_no_simd` cfg so `--cfg brainsort_no_simd` (the twin
// of the C++ BRAINSORT_NO_SIMD) does not trip the unexpected-cfg lint, and
// `brainsort_small_stop_block`, which shrinks the stop budget to 64 units so
// that Miri's small inputs are stopped inside their passes too.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(brainsort_no_simd)");
    println!("cargo::rustc-check-cfg=cfg(brainsort_small_stop_block)");
    println!("cargo::rerun-if-changed=build.rs");
}
