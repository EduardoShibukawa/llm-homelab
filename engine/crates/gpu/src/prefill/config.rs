//! Estratégias de configuração do prefill em lote (chunk, pipe, lane, path)
//! e o chunk efetivo do processo.

use super::*;

/// IDXm: chunk efetivo do prefill. Ordem: `LLMH_PREFILL_CHUNK` (aceito em
/// `MIN_BATCH_ROWS..=4096`), depois [`IDXR_PREFILL_CHUNK`] (padrão desde a
/// IDXr2) e, com `LLMH_IDXR_CHUNK=0`, [`PREFILL_CHUNK`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillPipeStrategy {
    On,
    Off,
}

impl PrefillPipeStrategy {
    pub fn from_env() -> Self {
        if crate::config::idxp_prefill_pipe_default() {
            Self::On
        } else {
            Self::Off
        }
    }
    pub fn enabled(self) -> bool {
        matches!(self, Self::On)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillChunkStrategy {
    Fixed(usize),
    /// Escolhe entre rungs (`max`, `max / 2`, …, `>= ADAPTIVE_CHUNK_FLOOR`) por
    /// pressão de memória. `max` é o teto e também é o valor usado no sizing de
    /// workspace (ver [`PrefillChunkStrategy::max_rows`]).
    MemoryAdaptive {
        max: usize,
    },
}

/// Piso dos rungs do chunk adaptativo: abaixo disso o custo fixo por chunk
/// (lançamento de command buffer, pesos, scratch) domina o tempo.
pub const ADAPTIVE_CHUNK_FLOOR: usize = 1024;

impl PrefillChunkStrategy {
    /// Ordem: `LLMH_PREFILL_CHUNK` explícito (chunk fixo, compat exata), depois
    /// `LLMH_PREFILL_CHUNK_ADAPTIVE=1` (chunk adaptativo por pressão de
    /// memória, teto em [`prefill_chunk`]) e, por último, o chunk fixo atual.
    pub fn from_env() -> Self {
        if crate::config::prefill_chunk_env().is_some() {
            Self::Fixed(prefill_chunk())
        } else if std::env::var("LLMH_PREFILL_CHUNK_ADAPTIVE")
            .ok()
            .as_deref()
            .map(str::trim)
            == Some("1")
        {
            Self::MemoryAdaptive {
                max: prefill_chunk(),
            }
        } else {
            Self::Fixed(prefill_chunk())
        }
    }

    /// Maior chunk permitido por esta estratégia: o valor do [`Self::Fixed`],
    /// ou o teto do adaptativo. É o número que dimensiona workspace, scratch do
    /// indexer e a janela de cauda — nunca o pick do momento.
    pub fn max_rows(&self) -> usize {
        match *self {
            Self::Fixed(n) => n,
            Self::MemoryAdaptive { max } => max,
        }
    }

    /// Chunk do próximo passo ignorando memória: só `remaining`/`capacity`.
    pub fn pick(&self, remaining: usize, capacity: usize) -> usize {
        let cap = remaining.min(capacity);
        let mut rows = self.max_rows().min(remaining).min(capacity);
        if remaining > capacity && remaining - rows < MIN_BATCH_ROWS {
            rows = remaining - MIN_BATCH_ROWS;
        }
        rows.min(cap)
    }

    /// Chunk do próximo passo com o dispositivo no laço.
    ///
    /// Em [`Self::Fixed`] é idêntico a [`Self::pick`] (o comportamento atual);
    /// em [`Self::MemoryAdaptive`] reduz o rung quando `allocated` se aproxima
    /// de `recommended`.
    pub fn pick_with_headroom(
        &self,
        remaining: usize,
        capacity: usize,
        allocated: u64,
        recommended: u64,
    ) -> usize {
        match *self {
            Self::Fixed(_) => self.pick(remaining, capacity),
            Self::MemoryAdaptive { max } => {
                adaptive_chunk_for_pressure(max, remaining, capacity, allocated, recommended)
            }
        }
    }
}

/// Chunk do prefill sob pressão de memória (puro, testável sem GPU).
///
/// Bands de pressão sobre `recommended` (o orçamento que o OS sugere para o
/// working set): `pressure < 0.80` mantém o `max`; `0.80 <= pressure < 0.90`
/// cai para `max / 2` (só se ainda houver `>= ADAPTIVE_CHUNK_FLOOR`); a partir
/// de `0.90` — que também cobre a linha de admissão a 0.97 de `recommended` —
/// vai ao piso de [`ADAPTIVE_CHUNK_FLOOR`]. `recommended == 0` significa "sem
/// limite declarado" e mantém o `max`. Depois aplica o mesmo ajuste de cauda de
/// [`PrefillChunkStrategy::pick`] (nunca deixar 1..`MIN_BATCH_ROWS` linhas
/// sobrando) e o clamp por `min(remaining, capacity)`.
pub fn adaptive_chunk_for_pressure(
    max: usize,
    remaining: usize,
    capacity: usize,
    allocated: u64,
    recommended: u64,
) -> usize {
    let pressure = if recommended == 0 {
        0.0
    } else {
        allocated as f64 / recommended as f64
    };
    let rung = if pressure < 0.80 {
        max
    } else if pressure < 0.90 && max / 2 >= ADAPTIVE_CHUNK_FLOOR {
        max / 2
    } else {
        ADAPTIVE_CHUNK_FLOOR.min(max)
    };
    let cap = remaining.min(capacity);
    let mut rows = rung.min(remaining).min(capacity);
    if remaining > capacity && remaining - rows < MIN_BATCH_ROWS {
        rows = remaining - MIN_BATCH_ROWS;
    }
    rows.min(cap)
}

/// Lane de ativações do MoE no prefill batched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeLaneStrategy {
    Bf16,
    F32,
}

impl MoeLaneStrategy {
    pub fn from_env() -> Self {
        // Toggle A/B explícito: LLMH_PREFILL_MOE_LANE=bf16|f32 (vence o legado).
        if let Ok(v) = std::env::var("LLMH_PREFILL_MOE_LANE") {
            return match v.trim().to_ascii_lowercase().as_str() {
                "f32" | "0" | "off" => Self::F32,
                _ => Self::Bf16,
            };
        }
        if crate::config::env_bool_default_on("LLMH_IDXR_MOE_BF16") {
            Self::Bf16
        } else {
            Self::F32
        }
    }
    pub fn uses_bf16(self) -> bool {
        matches!(self, Self::Bf16)
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }
}

/// Caminho de prefill (A/B): token-a-token (legado) vs batched (V12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillPathStrategy {
    TokenByToken,
    Batched,
}

impl PrefillPathStrategy {
    pub fn from_env() -> Self {
        match std::env::var("LLMH_PREFILL_PATH").as_deref().map(str::trim) {
            Ok("token") | Ok("token_by_token") | Ok("0") => Self::TokenByToken,
            Ok("batched") | Ok("batch") | Ok("1") => Self::Batched,
            _ => Self::Batched, // default: batched (menor TTFT); 0/token força legado
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TokenByToken => "token",
            Self::Batched => "batched",
        }
    }
}

/// Config injetável da slice de prefill (sem env no hot path).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillConfig {
    pub chunk: PrefillChunkStrategy,
    pub pipe: PrefillPipeStrategy,
    pub gdn_scan: idxr::GdnScanStrategy,
    pub moe: MoeLaneStrategy,
    pub path: PrefillPathStrategy,
}

impl PrefillConfig {
    pub fn from_env() -> Self {
        Self {
            chunk: PrefillChunkStrategy::from_env(),
            pipe: PrefillPipeStrategy::from_env(),
            gdn_scan: idxr::GdnScanStrategy::from_env(),
            moe: MoeLaneStrategy::from_env(),
            path: PrefillPathStrategy::from_env(),
        }
    }
}

#[cfg(test)]
mod strategy_tests {
    use super::*;
    #[test]
    fn chunk_strategy_fixed_respects_capacity_and_tail() {
        let s = PrefillChunkStrategy::Fixed(1024);
        assert_eq!(s.pick(500, 2048), 500);
        assert_eq!(s.pick(1200, 2048), 1024);
        // when remaining exceeds capacity, avoid tiny tail
        assert_eq!(s.pick(1152, 1024), 1024); // fits in cap
        assert_eq!(s.pick(1152, 900), 900); // capped
    }

    // ---- chunk adaptativo por pressão de memória (Slice 1 / item 1.1) ----

    const REC: u64 = 24 * 1024 * 1024 * 1024; // 24 GiB de "recommended"
    /// `allocated` que dá ~`pct`% de pressão sobre [`REC`]. Arredonda para o
    /// inteiro mais próximo para não depender de truncamento de divisão.
    fn at(pct: u64) -> u64 {
        (REC * pct + 50) / 100
    }

    #[test]
    fn adaptive_chunk_uses_max_under_low_pressure() {
        // pressure < 0.80 => max, respeitando remaining/capacity.
        assert_eq!(
            adaptive_chunk_for_pressure(2048, 8000, 2048, at(50), REC),
            2048
        );
        // prompt que cabe inteiro: devolve o restante.
        assert_eq!(
            adaptive_chunk_for_pressure(2048, 500, 2048, at(50), REC),
            500
        );
        // capacity menor que o rung: clamp por capacity.
        assert_eq!(
            adaptive_chunk_for_pressure(2048, 8000, 1024, at(79), REC),
            1024
        );
    }

    #[test]
    fn adaptive_chunk_steps_down_under_pressure() {
        // 0.85 => max / 2; 0.95 => piso.
        assert_eq!(
            adaptive_chunk_for_pressure(4096, 8000, 4096, at(85), REC),
            2048
        );
        assert_eq!(
            adaptive_chunk_for_pressure(4096, 8000, 4096, at(95), REC),
            1024
        );
        // Cada banda, com margem (0.79 mantém o max; 0.81..0.89 cai um rung).
        assert_eq!(
            adaptive_chunk_for_pressure(4096, 8000, 4096, at(79), REC),
            4096
        );
        assert_eq!(
            adaptive_chunk_for_pressure(4096, 8000, 4096, at(81), REC),
            2048
        );
        assert_eq!(
            adaptive_chunk_for_pressure(4096, 8000, 4096, at(89), REC),
            2048
        );
        assert_eq!(
            adaptive_chunk_for_pressure(4096, 8000, 4096, at(91), REC),
            1024
        );
        // max/2 abaixo do piso não abre rung intermediário: fica no max.
        assert_eq!(
            adaptive_chunk_for_pressure(1024, 8000, 1024, at(85), REC),
            1024
        );
    }

    #[test]
    fn adaptive_chunk_respects_capacity_and_tail() {
        // remaining > capacity: nunca deixa cauda de 1..MIN_BATCH_ROWS-1.
        for (remaining, capacity) in [(1100usize, 1024usize), (2100, 2048), (1130, 1024)] {
            let rows = adaptive_chunk_for_pressure(2048, remaining, capacity, at(50), REC);
            assert!(rows <= capacity, "rows {rows} > capacity {capacity}");
            let tail = remaining - rows;
            assert!(
                tail == 0 || tail >= MIN_BATCH_ROWS,
                "cauda inválida: remaining={remaining} rows={rows} tail={tail}"
            );
        }
    }

    #[test]
    fn adaptive_chunk_no_limit_when_recommended_zero() {
        assert_eq!(adaptive_chunk_for_pressure(2048, 8000, 2048, 0, 0), 2048);
        assert_eq!(
            adaptive_chunk_for_pressure(2048, 8000, 2048, 1u64 << 40, 0),
            2048
        );
    }

    #[test]
    fn max_rows_and_pick_agree_for_fixed() {
        let fixed = PrefillChunkStrategy::Fixed(2048);
        assert_eq!(fixed.max_rows(), 2048);
        for (remaining, capacity) in [
            (8000usize, 2048usize),
            (1100, 1024),
            (500, 2048),
            (8000, 900),
        ] {
            // Fixed ignora memória: idêntico ao pick de hoje.
            assert_eq!(
                fixed.pick_with_headroom(remaining, capacity, 0, REC),
                fixed.pick(remaining, capacity)
            );
        }
        // MemoryAdaptive cai para o teto no pick sem memória.
        let adaptive = PrefillChunkStrategy::MemoryAdaptive { max: 2048 };
        assert_eq!(adaptive.max_rows(), 2048);
        assert_eq!(adaptive.pick(1200, 2048), 1200);
        assert_eq!(adaptive.pick(500, 2048), 500);
        assert_eq!(adaptive.pick(1152, 1024), 1024);
        assert_eq!(adaptive.pick(1152, 900), 900);
    }
    #[test]
    fn pipe_strategy_toggle() {
        assert!(PrefillPipeStrategy::On.enabled());
        assert!(!PrefillPipeStrategy::Off.enabled());
    }
}

pub fn prefill_chunk() -> usize {
    static CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        crate::config::prefill_chunk_env()
            .filter(|&rows| (MIN_BATCH_ROWS..=4096).contains(&rows))
            .or_else(idxr::chunk_override)
            .unwrap_or(PREFILL_CHUNK)
    })
}
