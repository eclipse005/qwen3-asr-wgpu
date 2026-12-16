//! Usage: pack_w8a8 <original-model-directory> <new-output-directory>
use anyhow::{ensure, Result};
use std::path::Path;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    ensure!(
        args.len() == 3,
        "usage: pack_w8a8 <original-model-directory> <new-output-directory>"
    );
    let dest = Path::new(&args[2]);
    qwen3_asr_wgpu::quant::pack_checkpoint(Path::new(&args[1]), dest)?;
    println!(
        "wrote {} (decoder W8A8; original acoustic tower and tied vocabulary)",
        dest.display()
    );
    Ok(())
}
