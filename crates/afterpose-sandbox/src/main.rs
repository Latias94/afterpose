#![forbid(unsafe_code)]

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    afterpose_sandbox::run()
}
#[cfg(target_arch = "wasm32")]
fn main() {}
