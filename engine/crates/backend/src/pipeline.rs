//! Pipeline cache: one `MTLComputePipelineState` per (function, constants).
//!
//! Compiling MSL is expensive (tens of milliseconds), so each source is
//! compiled into a single `MTLLibrary` once per process and every kernel is
//! cached. Function constants are part of the cache key because they change
//! the compiled code; after warm-up the engine only pays a hash-map lookup.

use std::collections::HashMap;
use std::sync::Mutex;

use anyhow::{Result, anyhow};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLComputePipelineState, MTLDataType, MTLDevice, MTLFunction, MTLFunctionConstantValues,
    MTLLibrary,
};

use crate::MetalContext;

// The MTLDataType constants are C globals in the Metal framework; they are not
// exported as statics by objc2-metal, so they are declared here (read-only).
extern "C" {
    static MTLDataTypeUInt: MTLDataType;
    static MTLDataTypeInt: MTLDataType;
    static MTLDataTypeBool: MTLDataType;
}

/// A function-constant value usable in a cache key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConstValue {
    U32(u32),
    I32(i32),
    Bool(bool),
}

impl ConstValue {
    fn data_type(self) -> MTLDataType {
        unsafe {
            match self {
                ConstValue::U32(_) => MTLDataTypeUInt,
                ConstValue::I32(_) => MTLDataTypeInt,
                ConstValue::Bool(_) => MTLDataTypeBool,
            }
        }
    }

    fn apply(self, values: &MTLFunctionConstantValues, name: &str) {
        let name = NSString::from_str(name);
        let data_type = self.data_type();
        unsafe {
            match self {
                ConstValue::U32(value) => values.setConstantValue_type_withName(
                    std::ptr::NonNull::from(&value).cast(),
                    data_type,
                    &name,
                ),
                ConstValue::I32(value) => values.setConstantValue_type_withName(
                    std::ptr::NonNull::from(&value).cast(),
                    data_type,
                    &name,
                ),
                ConstValue::Bool(value) => {
                    let value = value as u8;
                    values.setConstantValue_type_withName(
                        std::ptr::NonNull::from(&value).cast(),
                        data_type,
                        &name,
                    )
                }
            }
        }
    }
}

/// Cache key: kernel name plus the function constants that specialize it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub name: String,
    pub constants: Vec<(String, ConstValue)>,
}

impl PipelineKey {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            constants: Vec::new(),
        }
    }

    pub fn with(mut self, name: impl Into<String>, value: ConstValue) -> Self {
        self.constants.push((name.into(), value));
        self
    }
}

#[derive(Debug, Clone)]
pub struct Pipeline {
    pub state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub max_threads: usize,
}

pub struct PipelineCache {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    entries: Mutex<HashMap<PipelineKey, Pipeline>>,
    lookups: Mutex<usize>,
    compiled: Mutex<usize>,
}

impl PipelineCache {
    /// Compile `source` once and start with an empty cache.
    pub fn new(ctx: &MetalContext, source: &str) -> Result<Self> {
        let library = ctx.compile_library(source)?;
        Ok(Self {
            device: ctx.device.clone(),
            library,
            entries: Mutex::new(HashMap::new()),
            lookups: Mutex::new(0),
            compiled: Mutex::new(0),
        })
    }

    pub fn library(&self) -> &ProtocolObject<dyn MTLLibrary> {
        &self.library
    }

    /// Look up (or compile) the pipeline for `key`.
    pub fn get(&self, key: &PipelineKey) -> Result<Pipeline> {
        *self.lock_lookups() += 1;
        if let Some(pipeline) = self.lock_entries().get(key) {
            return Ok(pipeline.clone());
        }
        let pipeline = self.compile(key)?;
        self.lock_entries()
            .entry(key.clone())
            .or_insert(pipeline.clone());
        *self.lock_compiled() += 1;
        Ok(pipeline)
    }

    /// How many pipelines were compiled so far (one per distinct key).
    pub fn compiled_count(&self) -> usize {
        *self.lock_compiled()
    }

    fn compile(&self, key: &PipelineKey) -> Result<Pipeline> {
        let name = NSString::from_str(&key.name);
        let function = if key.constants.is_empty() {
            self.library.newFunctionWithName(&name)
        } else {
            let values = MTLFunctionConstantValues::new();
            for (constant, value) in &key.constants {
                value.apply(&values, constant);
            }
            self.library
                .newFunctionWithName_constantValues_error(&name, &values)
                .map_err(|error| anyhow!("constants for {}: {error}", key.name))?
        }
        .ok_or_else(|| anyhow!("kernel not found: {}", key.name))?;
        let state = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|error: Retained<NSError>| anyhow!("pipeline {}: {error}", key.name))?;
        let max_threads = state.maxTotalThreadsPerThreadgroup();
        Ok(Pipeline { state, max_threads })
    }

    fn lock_entries(&self) -> std::sync::MutexGuard<'_, HashMap<PipelineKey, Pipeline>> {
        self.entries
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn lock_compiled(&self) -> std::sync::MutexGuard<'_, usize> {
        self.compiled
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn lock_lookups(&self) -> std::sync::MutexGuard<'_, usize> {
        self.lookups
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_differ_by_constants() {
        let plain = PipelineKey::new("k");
        let specialized = PipelineKey::new("k").with("BLOCK", ConstValue::U32(16));
        assert_ne!(plain, specialized);
        assert_eq!(
            PipelineKey::new("k").with("BLOCK", ConstValue::U32(16)),
            specialized
        );
    }
}