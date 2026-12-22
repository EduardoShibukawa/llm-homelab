// Só macOS (Metal): fora dele o crate compila vazio. Ver a fase C0 de
// docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md.
#![cfg(target_os = "macos")]
pub mod caps;
pub mod metal;
pub mod nocopy;
pub mod pipeline;
pub mod recorder;

pub use caps::{DeviceCaps, DeviceFamily, PreferredKvDtype};
pub use metal::{DispatchShape, MetalContext, Pipeline};
pub use nocopy::{BufferHandle, MACOS_PAGE_SIZE, NoCopyRegion, page_size};
pub use pipeline::{ConstValue, PipelineCache, PipelineKey};
pub use recorder::{Recorder, RecorderStats, SharedEvent};

pub fn scaffold_ready() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scaffold_smoke() {
        assert!(scaffold_ready());
    }

    #[test]
    fn page_size_is_16kib() {
        assert_eq!(page_size(), 16_384);
    }
}
