//! Activation arena: bump allocator over `StorageModeShared` buffers.
//!
//! One command buffer per decode step must not allocate: activations come from
//! here, and `reset()` rewinds every cursor for the next step without
//! releasing the GPU memory. Buffers are shared so the CPU can read results
//! back (tests) without a blit.

use anyhow::{Result, anyhow};
#[cfg(test)]
use backend::MetalContext;
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

/// Alignment of every allocation inside the arena (Metal-friendly).
pub const ARENA_ALIGNMENT: usize = 256;
const FIRST_POOL_BYTES: usize = 64 << 20;
const MAX_POOL_BYTES: usize = 512 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementType {
    F32,
    BF16,
    U32,
}

impl ElementType {
    pub fn size(self) -> usize {
        match self {
            ElementType::F32 | ElementType::U32 => 4,
            ElementType::BF16 => 2,
        }
    }
}

/// A slice of an arena buffer: `[offset, offset + len_bytes)`.
#[derive(Debug, Clone)]
pub struct BufView {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: usize,
    len_bytes: usize,
    elements: usize,
    element_size: usize,
}

impl BufView {
    /// View sobre um tensor do pack (sem cópia), para os wrappers que recebem
    /// `BufView`.
    pub fn from_tensor(tensor: &crate::pack::GpuTensor) -> Self {
        let pointer = tensor.buffer() as *const ProtocolObject<dyn MTLBuffer> as *mut _;
        // O tensor mantém o buffer vivo; a view segura a própria referência.
        // SAFETY: invariants upheld by caller; see surrounding context.
        let buffer = unsafe { Retained::retain(pointer) }.expect("buffer do tensor vivo");
        Self {
            buffer,
            offset: tensor.offset,
            len_bytes: tensor.byte_len(),
            elements: tensor.elements(),
            element_size: tensor.element_size(),
        }
    }

    pub fn buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buffer
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub fn elements(&self) -> usize {
        self.elements
    }

    /// Rebind the view to a later position of the same element type.
    pub fn rebind(&mut self, offset: usize, elements: usize, element_size: usize) {
        self.offset = offset;
        self.elements = elements;
        self.element_size = element_size;
        self.len_bytes = elements * element_size;
    }

    fn contents(&self) -> *mut std::ffi::c_void {
        // Shared storage, and the arena keeps the buffer alive.
        self.buffer.contents().as_ptr()
    }

    pub fn as_f32(&self) -> &[f32] {
        assert_eq!(
            self.element_size,
            4,
            "as_f32 needs an f32 view (got {} B elements)",
            self.element_size
        );
        let data = self.contents() as *const f32;
        // SAFETY: pointer/len come from a live buffer mapping validated at allocation/load time.
        unsafe { std::slice::from_raw_parts(data.add(self.offset / 4), self.elements) }
    }

    pub fn as_f32_mut(&mut self) -> &mut [f32] {
        assert_eq!(
            self.element_size,
            4,
            "as_f32_mut needs an f32 view (got {} B elements)",
            self.element_size
        );
        let data = self.contents() as *mut f32;
        // SAFETY: pointer/len come from a live buffer mapping validated at allocation/load time.
        unsafe { std::slice::from_raw_parts_mut(data.add(self.offset / 4), self.elements) }
    }

    pub fn as_u32(&self) -> &[u32] {
        assert_eq!(self.element_size, 4, "as_u32 needs a u32 view");
        let data = self.contents() as *const u32;
        // SAFETY: pointer/len come from a live buffer mapping validated at allocation/load time.
        unsafe { std::slice::from_raw_parts(data.add(self.offset / 4), self.elements) }
    }

    pub fn as_u16(&self) -> &[u16] {
        assert_eq!(self.element_size, 2, "as_u16 needs a bf16 view");
        let data = self.contents() as *const u16;
        // SAFETY: pointer/len come from a live buffer mapping validated at allocation/load time.
        unsafe { std::slice::from_raw_parts(data.add(self.offset / 2), self.elements) }
    }

    pub fn as_bytes(&self) -> &[u8] {
        let data = self.contents() as *const u8;
        // SAFETY: pointer/len come from a live buffer mapping validated at allocation/load time.
        unsafe { std::slice::from_raw_parts(data.add(self.offset), self.len_bytes) }
    }

    /// Byte length actually used by the elements (arena padding excluded).
    pub fn element_len_bytes(&self) -> usize {
        self.elements * self.element_size
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        let data = self.contents() as *mut u8;
        // SAFETY: pointer/len come from a live buffer mapping validated at allocation/load time.
        unsafe { std::slice::from_raw_parts_mut(data.add(self.offset), self.len_bytes) }
    }

    pub fn fill_f32(&mut self, values: &[f32]) {
        assert_eq!(
            values.len(),
            self.elements,
            "fill length {} does not match {} elements",
            values.len(),
            self.elements
        );
        self.as_f32_mut().copy_from_slice(values);
    }

    /// Grava valores f32 numa view bf16, arredondando para o par mais próximo.
    pub fn fill_bf16(&mut self, values: &[f32]) {
        assert_eq!(
            values.len(),
            self.elements,
            "fill length {} does not match {} elements",
            values.len(),
            self.elements
        );
        assert_eq!(self.element_size, 2, "fill_bf16 needs a bf16 view");
        let data = self.contents() as *mut u16;
        // SAFETY: pointer/len come from a live buffer mapping validated at allocation/load time.
        let out = unsafe { std::slice::from_raw_parts_mut(data.add(self.offset / 2), self.elements) };
        for (slot, value) in out.iter_mut().zip(values) {
            *slot = crate::harness::bf16_bits(*value);
        }
    }
}

struct Pool {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    used: usize,
}

pub struct Arena {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    pools: Vec<Pool>,
    current: usize,
    bytes_reserved: usize,
    bytes_high_water: usize,
    allocations: usize,
}

impl Arena {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Self {
        Self {
            device: device.retain(),
            pools: Vec::new(),
            current: 0,
            bytes_reserved: 0,
            bytes_high_water: 0,
            allocations: 0,
        }
    }

    /// Reserve `elements` of `element_type` and return a typed view.
    pub fn alloc(&mut self, elements: usize, element_type: ElementType) -> Result<BufView> {
        let element_size = element_type.size();
        let len_bytes = elements
            .checked_mul(element_size)
            .ok_or_else(|| anyhow!("arena request of {elements} elements overflows"))?;
        let aligned = len_bytes.next_multiple_of(ARENA_ALIGNMENT);
        self.ensure_capacity(aligned)?;
        let pool = &mut self.pools[self.current];
        let offset = pool.used;
        pool.used += aligned;
        self.allocations += 1;
        let used = offset + aligned;
        if used > self.bytes_high_water {
            self.bytes_high_water = used;
        }
        Ok(BufView {
            buffer: pool.buffer.clone(),
            offset,
            len_bytes,
            elements,
            element_size,
        })
    }

    pub fn alloc_f32(&mut self, elements: usize) -> Result<BufView> {
        self.alloc(elements, ElementType::F32)
    }

    pub fn alloc_bf16(&mut self, elements: usize) -> Result<BufView> {
        self.alloc(elements, ElementType::BF16)
    }

    /// Rewind all cursors; the GPU memory stays mapped.
    pub fn reset(&mut self) {
        for pool in &mut self.pools {
            pool.used = 0;
        }
        self.current = 0;
    }

    pub fn bytes_reserved(&self) -> usize {
        self.bytes_reserved
    }

    pub fn bytes_used(&self) -> usize {
        self.pools.iter().map(|pool| pool.used).sum()
    }

    pub fn high_water_bytes(&self) -> usize {
        self.bytes_high_water
    }

    pub fn pool_count(&self) -> usize {
        self.pools.len()
    }

    fn ensure_capacity(&mut self, aligned: usize) -> Result<()> {
        if self.current < self.pools.len()
            && self.pools[self.current].used + aligned <= self.pools[self.current].buffer.length()
        {
            return Ok(());
        }
        // Crescimento de 1,5×, não 2× (V18).  Com 2× o pool reservava o dobro
        // do necessário: o workspace do prefill em 1024 linhas usa 297 MiB e
        // reservava 960 MiB.  Pedido grande em relação ao próximo pool (os
        // buffers de saída do prefill têm 33 MiB) recebe um pool do tamanho
        // exato, em vez de arredondar para o próximo passo.
        let next_len = if self.pools.is_empty() {
            FIRST_POOL_BYTES
        } else {
            let last = self.pools[self.pools.len() - 1].buffer.length();
            let grown = (last + last / 2).min(MAX_POOL_BYTES);
            if aligned > grown / 2 { aligned } else { grown }
        };
        let wanted = aligned.max(next_len);
        let limit = self.device.maxBufferLength();
        if limit < wanted {
            return Err(anyhow!(
                "arena: buffer of {wanted} bytes exceeds maxBufferLength {limit}"
            ));
        }
        let buffer = self
            .device
            .newBufferWithLength_options(wanted, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| anyhow!("arena: newBufferWithLength({wanted}) failed"))?;
        self.bytes_reserved += wanted;
        self.pools.push(Pool { buffer, used: 0 });
        self.current = self.pools.len() - 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_and_views_round_trip() {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        let device = ctx.device.clone();
        let mut arena = Arena::new(&device);
        let mut a = arena.alloc_f32(1024).expect("alloc a");
        assert_eq!(a.offset(), 0);
        assert_eq!(a.len_bytes(), 4096);
        a.fill_f32(&vec![1.5f32; 1024]);
        assert_eq!(a.as_f32()[0], 1.5f32);
        let b = arena.alloc_f32(1024).expect("alloc b");
        assert_eq!(b.offset(), 4096);
        let mut tiny = arena.alloc_f32(3).expect("alloc tiny");
        assert_eq!(tiny.offset(), 8192);
        assert_eq!(tiny.len_bytes(), 12);
        tiny.fill_f32(&[7.0, 8.0, 9.0]);
        assert_eq!(tiny.as_f32(), &[7.0, 8.0, 9.0]);
        // the first view is untouched by later allocations
        assert_eq!(a.as_f32()[1023], 1.5);
        arena.reset();
        let c = arena.alloc_f32(1024).expect("alloc after reset");
        assert_eq!(c.offset(), 0);
        assert_eq!(arena.bytes_used(), 4096);
    }

    #[test]
    fn bf16_views_read_packed_pairs() {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        let device = ctx.device.clone();
        let mut arena = Arena::new(&device);
        let mut view = arena.alloc_bf16(4).expect("alloc bf16");
        assert_eq!(view.element_len_bytes(), 8);
        view.as_bytes_mut()
            .clone_from_slice(&[0x00, 0x3F, 0x80, 0x3F, 0x00, 0x40, 0x00, 0x40]);
        assert_eq!(view.as_u16(), &[0x3F00, 0x3F80, 0x4000, 0x4000]);
        // the pack stores pairs: element 2i in the low half, element 2i+1 in the high half
        assert_eq!(crate::harness::bf16_bits(1.5), 0x3FC0);
        assert_eq!(view.as_u16()[2], 0x4000);
    }
}