//! Contexto CUDA: device, stream padrão e compilação NVRTC no processo.
//!
//! Espelha o desenho do Metal (`backend::MetalContext` compila MSL em tempo de
//! execução com `newLibraryWithSource`): a fonte `.cu` entra no binário com
//! `include_str!` e o NVRTC gera PTX para a arquitetura do device aberto.

use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};

/// Dados do device que entram no relatório de validação.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub compute_capability: (i32, i32),
    pub total_mem_bytes: usize,
}

/// Device aberto, com a stream padrão onde os testes lançam e sincronizam.
pub struct CudaBackend {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    info: DeviceInfo,
}

impl CudaBackend {
    /// Abre o device `ordinal`. Falha (não pula) quando não há GPU NVIDIA:
    /// com a feature `cuda` ligada, rodar sem GPU é erro de ambiente. Sem a
    /// `libcuda` no sistema o próprio cudarc entra em pânico com o nome da
    /// biblioteca que procurou.
    pub fn open(ordinal: usize) -> Result<Self> {
        let count = CudaContext::device_count()
            .context("libcuda não carregou: sem driver NVIDIA neste host")?;
        if count <= 0 {
            bail!("nenhuma GPU NVIDIA visível (device_count = {count})");
        }
        let ctx = CudaContext::new(ordinal)
            .with_context(|| format!("abrindo o device CUDA {ordinal}"))?;
        let info = DeviceInfo {
            ordinal,
            name: ctx.name().context("nome do device")?,
            compute_capability: ctx.compute_capability().context("compute capability")?,
            total_mem_bytes: ctx.total_mem().context("memória do device")?,
        };
        let stream = ctx.default_stream();
        Ok(Self { ctx, stream, info })
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Compila `source` para este device e carrega o módulo.
    pub fn compile(&self, name: &str, source: &str) -> Result<Arc<CudaModule>> {
        let ptx = compile_ptx(arch_for(self.info.compute_capability)?, name, source)?;
        self.ctx
            .load_module(ptx)
            .with_context(|| format!("carregando o módulo {name}"))
    }

    /// Carrega uma função de um módulo já compilado.
    pub fn function(&self, module: &Arc<CudaModule>, name: &str) -> Result<CudaFunction> {
        module
            .load_function(name)
            .with_context(|| format!("função {name} não está no módulo"))
    }

    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize().context("sincronizando a stream")
    }
}

/// Compila `source` com as regras numéricas do engine. Só precisa da
/// `libnvrtc`, não de GPU: o teste `nvrtc_compile` usa isto para checar a
/// sintaxe dos kernels em qualquer máquina com o NVRTC.
pub fn compile_ptx(arch: &'static str, name: &str, source: &str) -> Result<Ptx> {
    let options = CompileOptions {
        // `fp contract(off)` do Metal: nada de fundir mul+add sem `fmaf`.
        fmad: Some(false),
        use_fast_math: Some(false),
        ftz: Some(false),
        prec_div: Some(true),
        prec_sqrt: Some(true),
        arch: Some(arch),
        name: Some(name.to_string()),
        ..Default::default()
    };
    compile_ptx_with_opts(source, options)
        .map_err(|error| anyhow::anyhow!("NVRTC falhou em {name} ({arch}): {error:?}"))
}

/// `--gpu-architecture` do NVRTC para a compute capability do device.
///
/// A lista cobre as GPUs que o fluxo do Colab pode entregar (T4 = 7.5,
/// A100 = 8.0, L4 = 8.9, H100 = 9.0) e as de mesa mais comuns.
pub fn arch_for(capability: (i32, i32)) -> Result<&'static str> {
    Ok(match capability {
        (7, 0) => "compute_70",
        (7, 5) => "compute_75",
        (8, 0) => "compute_80",
        (8, 6) => "compute_86",
        (8, 7) => "compute_87",
        (8, 9) => "compute_89",
        (9, 0) => "compute_90",
        (10, 0) => "compute_100",
        (12, 0) => "compute_120",
        (major, minor) => bail!("compute capability {major}.{minor} sem arch mapeada"),
    })
}
