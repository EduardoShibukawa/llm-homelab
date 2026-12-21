//! Hardware capabilities detected once at backend open time (OCP foundation).
//!
//! Layer: `backend` — the only crate that knows *which* device is present.
//! Everything downstream (`gpu`, `server`) branches on [`DeviceCaps`] data
//! instead of `cfg!`/env-var checks, so adding an `AppleM4`/`AppleM5`/`Cuda`
//! backend is a data change, not a control-flow change in the hot path.
//!
//! Rules:
//! - Detection happens exactly once, in [`crate::MetalContext::new`]; the
//!   result is immutable for the lifetime of the process.
//! - Zero environment variables and zero per-call branching in the hot path:
//!   kernels read the cached [`DeviceCaps`] from the context.
//! - Pure data: no Metal/objc2 types here, so the module is unit-testable
//!   without a GPU.

/// Silicon family the engine is running on.
///
/// Drives kernel selection and tuning knobs downstream; new backends add a
/// variant here plus a `backend/src/<target>.rs` context (spec §6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceFamily {
    AppleM3,
    AppleM4,
    AppleM5,
    AppleOther,
    Cuda,
    Cpu,
}

/// KV-cache dtype the device prefers for the fused attention path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreferredKvDtype {
    Bf16,
    Int8,
}

/// Immutable snapshot of the device's capabilities, probed once at open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCaps {
    pub family: DeviceFamily,
    pub device_name: String,
    pub has_unified_memory: bool,
    pub has_tensor_units: bool,
    pub page_size_bytes: usize,
    pub max_buffer_length: usize,
    pub recommended_working_set_bytes: u64,
    pub simd_width: usize,
    pub preferred_kv_dtype: PreferredKvDtype,
}

impl DeviceFamily {
    /// Map a Metal `device.name` (e.g. `"Apple M3 Max"`) to a family.
    ///
    /// Case-insensitive substring match on the generation token, newest
    /// generation first; anything else is [`DeviceFamily::AppleOther`].
    pub fn from_metal_device_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("m5") {
            Self::AppleM5
        } else if lower.contains("m4") {
            Self::AppleM4
        } else if lower.contains("m3") {
            Self::AppleM3
        } else {
            Self::AppleOther
        }
    }

    /// Whether this family has dedicated tensor-unit acceleration
    /// (Apple M4+ tensor ops, CUDA tensor cores). M3 and earlier do not.
    pub fn has_tensor_units(self) -> bool {
        matches!(self, Self::AppleM4 | Self::AppleM5 | Self::Cuda)
    }
}

impl DeviceCaps {
    /// Build the capability snapshot from values probed once at open time.
    ///
    /// `device_name` is the raw Metal `device.name`; family and tensor-unit
    /// flag are derived from it. `simd_width`/`preferred_kv_dtype` are the
    /// engine-wide defaults (Apple AMX/SIMD group width; bf16 KV).
    pub fn from_metal_info(
        device_name: impl Into<String>,
        has_unified_memory: bool,
        max_buffer_length: usize,
        recommended_working_set_bytes: u64,
        page_size_bytes: usize,
    ) -> Self {
        let device_name = device_name.into();
        let family = DeviceFamily::from_metal_device_name(&device_name);
        Self {
            family,
            device_name,
            has_unified_memory,
            has_tensor_units: family.has_tensor_units(),
            page_size_bytes,
            max_buffer_length,
            recommended_working_set_bytes,
            simd_width: 32,
            preferred_kv_dtype: PreferredKvDtype::Bf16,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_family_parses_apple_silicon_names() {
        assert_eq!(
            DeviceFamily::from_metal_device_name("Apple M3 Max"),
            DeviceFamily::AppleM3
        );
        assert_eq!(
            DeviceFamily::from_metal_device_name("apple m4 pro"),
            DeviceFamily::AppleM4
        );
        assert_eq!(
            DeviceFamily::from_metal_device_name("Apple M5 Max"),
            DeviceFamily::AppleM5
        );
        assert_eq!(
            DeviceFamily::from_metal_device_name("Apple M2 Ultra"),
            DeviceFamily::AppleOther
        );
    }

    #[test]
    fn tensor_units_flag_matches_architecture() {
        assert!(DeviceFamily::AppleM4.has_tensor_units());
        assert!(DeviceFamily::AppleM5.has_tensor_units());
        assert!(DeviceFamily::Cuda.has_tensor_units());
        assert!(!DeviceFamily::AppleM3.has_tensor_units());
        assert!(!DeviceFamily::AppleOther.has_tensor_units());
        assert!(!DeviceFamily::Cpu.has_tensor_units());
    }

    #[test]
    fn from_metal_info_sets_defaults() {
        let caps = DeviceCaps::from_metal_info(
            "Apple M3 Max",
            true,
            274_877_906_944,
            245_677_906_944,
            16_384,
        );
        assert_eq!(caps.family, DeviceFamily::AppleM3);
        assert_eq!(caps.device_name, "Apple M3 Max");
        assert!(caps.has_unified_memory);
        assert!(!caps.has_tensor_units);
        assert_eq!(caps.page_size_bytes, 16_384);
        assert_eq!(caps.max_buffer_length, 274_877_906_944);
        assert_eq!(caps.recommended_working_set_bytes, 245_677_906_944);
        assert_eq!(caps.simd_width, 32);
        assert_eq!(caps.preferred_kv_dtype, PreferredKvDtype::Bf16);
    }
}
