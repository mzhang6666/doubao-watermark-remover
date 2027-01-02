//! Linker tweaks for the Windows exe.
//!
//! The prebuilt ONNX Runtime that `ort` downloads for Windows is the DirectML build: it imports DirectML.dll, which
//! only exists on Windows 10 1903+ (in an older version than it wants). The tool only uses the CPU provider, so the
//! import is made a delay-load one: the exe starts without the DLL and nothing ever loads it.

fn main() {
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg=/DELAYLOAD:DirectML.dll");
        println!("cargo:rustc-link-lib=delayimp");
    }
}
