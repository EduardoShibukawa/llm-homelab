/**
 * config.ts — client-safe re-export of the engine config parser plus the
 * read-only flag catalogue (Portuguese explanations + optimization heuristic)
 * used by the Config tab.
 */
export * from "../server/config";

export type FlagBadge = "otimizado" | "padrão" | "ajustar";

export interface FlagMeta {
  key: string;
  desc: string;
}

/** Flags shown in the Config tab, in display order. */
export const FLAG_META: FlagMeta[] = [
  {
    key: "LLMH_BACKEND",
    desc: "Backend de inferência usado pelo engine (ex.: metal na GPU Apple).",
  },
  {
    key: "LLMH_QSA_INDEXER",
    desc: "Indexador QSA: acelera attention em contexto longo mantendo um índice de blocos.",
  },
  {
    key: "LLMH_PREFIX_CACHE",
    desc: "Cache de prefixo em memória: reaproveita o prefill de prompts repetidos (sessões de agente).",
  },
  {
    key: "LLMH_PREFIX_CACHE_MAX_MB",
    desc: "Tamanho máximo do cache de prefixo em MB. Abaixo de ~6 GB o cache enche e causa re-prefill (cliff).",
  },
  {
    key: "LLMH_PREFIX_DISK_DIR",
    desc: "Diretório do tier frio em SSD: blocos de prefixo que saíram da RAM são gravados em disco.",
  },
  {
    key: "LLMH_PREFIX_DISK_MAX_MB",
    desc: "Tamanho máximo do tier em disco (MB). 0 desativa o cold tier.",
  },
  {
    key: "LLMH_BATCH_DECODE",
    desc: "Decode em batch: permite várias sessões concorrentes no mesmo processo (governado por telemetria).",
  },
  {
    key: "LLMH_VERIFY_GDN_FUSE",
    desc: "Fusão do kernel de verificação GDN: reduz passagens separadas na verificação de draft.",
  },
  {
    key: "LLMH_MTP_DEPTH",
    desc: "Profundidade do MTP (multi-token prediction): quantos tokens-draft por passo especulativo. 0 desativa.",
  },
  {
    key: "LLMH_MTP_ADAPTIVE",
    desc: "MTP adaptativo: ajusta a profundidade do draft conforme a taxa de aceite em vez de valor fixo.",
  },
  {
    key: "LLMH_LOOKUP_DRAFT",
    desc: "Draft por lookup no prompt: gera candidatos copiando trechos do contexto (barato, sem modelo draft).",
  },
  {
    key: "LLMH_PREFILL_PATH",
    desc: "Caminho alternativo de prefill (kernel/pipeline otimizado) usado quando definido.",
  },
  {
    key: "LLMH_KV_DTYPE",
    desc: "Tipo do cache KV (ex.: f16, q8_0): quantizar economiza memória e permite contextos maiores.",
  },
];

function numValue(v: string | undefined): number | null {
  if (v === undefined) return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

/**
 * Simple front-end heuristic: otimizado = flag ativa em valor recomendado;
 * padrão = valor default/neutro; ajustar = desligado ou abaixo do recomendado.
 */
export function classifyFlag(key: string, value: string | undefined): FlagBadge {
  if (value === undefined) return "padrão";
  switch (key) {
    case "LLMH_BACKEND":
      return value === "metal" ? "otimizado" : "padrão";
    case "LLMH_QSA_INDEXER": {
      const n = numValue(value);
      if (n !== null && n <= 0) return "ajustar";
      return value === "0" || value === "false" ? "ajustar" : "otimizado";
    }
    case "LLMH_PREFIX_CACHE":
      return value === "1" || value === "true" ? "otimizado" : "ajustar";
    case "LLMH_PREFIX_CACHE_MAX_MB": {
      const n = numValue(value);
      if (n === null) return "padrão";
      return n >= 6144 ? "otimizado" : "ajustar";
    }
    case "LLMH_PREFIX_DISK_DIR":
      return value !== "" ? "otimizado" : "padrão";
    case "LLMH_PREFIX_DISK_MAX_MB": {
      const n = numValue(value);
      if (n === null) return "padrão";
      return n > 0 ? "otimizado" : "padrão";
    }
    case "LLMH_BATCH_DECODE":
      return value === "1" || value === "true" ? "otimizado" : "padrão";
    case "LLMH_VERIFY_GDN_FUSE":
      return value === "1" || value === "true" ? "otimizado" : "padrão";
    case "LLMH_MTP_DEPTH": {
      const n = numValue(value);
      if (n === null) return "padrão";
      if (n <= 0) return "ajustar";
      return n >= 2 ? "otimizado" : "padrão";
    }
    case "LLMH_MTP_ADAPTIVE":
      return value === "1" || value === "true" ? "otimizado" : "padrão";
    case "LLMH_LOOKUP_DRAFT":
      return value === "1" || value === "true" ? "otimizado" : "padrão";
    case "LLMH_PREFILL_PATH":
      return value !== "" ? "otimizado" : "padrão";
    case "LLMH_KV_DTYPE":
      return value.startsWith("q") ? "otimizado" : "padrão";
    default:
      return "padrão";
  }
}
