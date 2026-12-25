// botdev-port — fiel C++20/Objective-C++/Metal port of botdev-metal.
// M0–M2: CLI, CRC32C, rolling hash, SSD prefix cache (CSEA v2 + CREA).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>

#include "cache/crc32c.hpp"
#include "cache/rolling_hash.hpp"
#include "cache/ssd_cache.hpp"
#include "engine/metal_ops.hpp"
#include "engine/qwen4_engine.hpp"
#include "mem/gpu.hpp"
#include "mem/prefault.hpp"
#include "server/server.hpp"
#include "model/config.hpp"
#include "model/safetensors.hpp"
#include "tokenizer/tokenizer.hpp"
#include "util/json.hpp"
#include "vision/vision.hpp"

using namespace botdev;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      ++g_failures;                                                          \
    }                                                                        \
  } while (0)

void print_help() {
  std::puts(
      "botdev-port 0.12.0-port (fiel a botdev-metal v0.12.0)\n"
      "Uso:\n"
      "  botdev-port --version\n"
      "  botdev-port --self-test\n"
      "  botdev-port hash <token>...\n"
      "  botdev-port cache <dir> info\n"
      "  botdev-port cache <dir> verify\n"
      "  botdev-port cache <dir> put <token>...\n"
      "  botdev-port cache <dir> get <offset>\n"
      "  botdev-port model <dir> info\n"
      "  botdev-port model <dir> tensor <name>\n"
      "  botdev-port tokenizer <dir> encode <texto>\n"
      "  botdev-port tokenizer <dir> decode <id>...\n"
      "  botdev-port gpu <dir> info\n"
      "  botdev-port qwen4 <dir> generate [--prompt <texto>] [--raw-tokens a,b,c]\n"
      "      [--max-tokens N] [--logits-out <file>] [--top-logits N] [--ctx-size N] [--metal]\n"
      "      [--spec --mtp-depth N] [--mtp-draft] [--kv-quant tq4] [--image <path>]\n"
      "  botdev-port serve --model <dir> [--host 127.0.0.1] [--port 8099]\n"
      "      [--ctx-size 65536] [--max-concurrent 64] [--batch-slots 4] [--no-metal]\n"
      "      [--prefix-cache-dir <dir>] [--kv-quant tq4]\n"
      "      [--dspark | --no-dspark] [--dflash2 <dir>] [--no-vision]\n");
}

uint32_t get_u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t get_u64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
  return v;
}

bool read_index_header(const std::string& dir, CseaHeader* out) {
  FILE* fp = std::fopen(kv_index_path(dir).c_str(), "rb");
  if (!fp) return false;
  uint8_t raw[kCseaHeaderBytes];
  const bool ok = std::fread(raw, kCseaHeaderBytes, 1, fp) == 1;
  std::fclose(fp);
  if (!ok) return false;
  out->magic = get_u32(raw);
  out->version = get_u32(raw + 4);
  out->generation = get_u64(raw + 8);
  out->capacity = get_u64(raw + 16);
  out->used = get_u64(raw + 24);
  out->index_count = get_u64(raw + 32);
  out->hash_count = get_u64(raw + 40);
  return true;
}

int cmd_hash(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "hash: precisa de tokens\n");
    return 2;
  }
  std::vector<uint32_t> toks;
  for (int i = 2; i < argc; ++i) toks.push_back(static_cast<uint32_t>(std::strtoul(argv[i], nullptr, 10)));
  if (toks.size() < kLookupWindowTokens) {
    std::fprintf(stderr, "hash: precisa de >= %zu tokens (dados %zu)\n", kLookupWindowTokens,
                 toks.size());
    return 2;
  }
  for (size_t i = 0; i + kLookupWindowTokens <= toks.size(); ++i)
    std::printf("window[%zu] = 0x%016llx\n", i,
                static_cast<unsigned long long>(rolling_hash64(toks.data() + i)));
  return 0;
}

int cmd_model(int argc, char** argv) {
  if (argc < 4) {
    print_help();
    return 2;
  }
  const std::string dir = argv[2];
  const std::string sub = argv[3];
  Qwen4Config cfg;
  std::string err;
  if (!cfg.load(dir, &err)) {
    std::fprintf(stderr, "config: %s\n", err.c_str());
    return 1;
  }
  if (sub == "info") {
    std::printf("arch=%s type=%s\n", cfg.architectures.c_str(), cfg.model_type.c_str());
    std::printf("hidden=%lld layers=%lld heads=%lld kv=%lld head_dim=%lld vocab=%lld\n",
                (long long)cfg.hidden_size, (long long)cfg.num_hidden_layers,
                (long long)cfg.num_attention_heads, (long long)cfg.num_key_value_heads,
                (long long)cfg.head_dim, (long long)cfg.vocab_size);
    std::printf("moe: experts=%lld topk=%lld inter=%lld shared=%lld\n",
                (long long)cfg.num_experts, (long long)cfg.num_experts_per_tok,
                (long long)cfg.moe_intermediate_size, (long long)cfg.shared_expert_intermediate_size);
    std::printf("mHC: hc_count=%lld lowrank=%lld ple=%lld ngram=%lld/%lld\n",
                (long long)cfg.hc_count, (long long)cfg.hc_lowrank,
                (long long)cfg.ple_embed_dim, (long long)cfg.ngram_size,
                (long long)cfg.ngram_vocab_size_base);
    std::printf("rope: theta=%.1f partial=%.3f mrope=[", cfg.rope_theta, cfg.partial_rotary_factor);
    for (size_t i = 0; i < cfg.mrope_section.size(); ++i)
      std::printf("%s%lld", i ? "," : "", (long long)cfg.mrope_section[i]);
    std::printf("] rms_eps=%.1e max_pos=%lld\n", cfg.rms_norm_eps,
                (long long)cfg.max_position_embeddings);
    std::printf("mtp_layers=%lld hybrid=%d full_attn_interval=%lld indexer=%lldx%lld budget=%lld\n",
                (long long)cfg.mtp_num_hidden_layers, cfg.mtp_hybrid ? 1 : 0,
                (long long)cfg.full_attention_interval, (long long)cfg.indexer_n_heads,
                (long long)cfg.indexer_head_dim, (long long)cfg.indexer_budget);
    std::printf("eos=[");
    for (size_t i = 0; i < cfg.eos_token_id.size(); ++i)
      std::printf("%s%lld", i ? "," : "", (long long)cfg.eos_token_id[i]);
    std::printf("] layer_types=%zu vision=%d\n", cfg.layer_types.size(), cfg.has_vision ? 1 : 0);

    const std::string idx_path = dir + "/model.safetensors.index.json";
    Json idx;
    if (!Json::parse_file(idx_path, &idx, &err)) {
      std::fprintf(stderr, "index: %s\n", err.c_str());
      return 1;
    }
    const Json* wm = idx.get("weight_map");
    if (!wm || !wm->is_object()) {
      std::fprintf(stderr, "index: sem weight_map\n");
      return 1;
    }
    std::printf("shards:\n");
    std::map<std::string, size_t> shard_counts;
    for (const auto& [name, shard] : wm->as_object()) {
      if (shard.is_string()) shard_counts[shard.as_string()]++;
    }
    size_t total_tensors = 0;
    for (const auto& [file, count] : shard_counts) {
      const std::string path = dir + "/" + file;
      SafetensorsFile sf;
      if (!sf.open(path, &err)) {
        std::fprintf(stderr, "shard %s: %s\n", file.c_str(), err.c_str());
        return 1;
      }
      std::printf("  %-38s tensors=%zu mapped=%zu MB\n", file.c_str(), sf.tensors().size(),
                  sf.file_size() / (1024 * 1024));
      total_tensors += sf.tensors().size();
    }
    std::printf("total: %zu tensores, %zu shards\n", total_tensors, shard_counts.size());
    return 0;
  }
  if (sub == "tensor") {
    if (argc < 5) {
      std::fprintf(stderr, "model tensor: precisa do nome\n");
      return 2;
    }
    const std::string name = argv[4];
    Json idx;
    if (!Json::parse_file(dir + "/model.safetensors.index.json", &idx, &err)) {
      std::fprintf(stderr, "index: %s\n", err.c_str());
      return 1;
    }
    const Json* shard = idx.get_path({"weight_map"});
    const Json* file_v = shard ? shard->get(name) : nullptr;
    if (!file_v || !file_v->is_string()) {
      std::fprintf(stderr, "tensor nao encontrado: %s\n", name.c_str());
      return 1;
    }
    SafetensorsFile sf;
    if (!sf.open(dir + "/" + file_v->as_string(), &err)) {
      std::fprintf(stderr, "shard: %s\n", err.c_str());
      return 1;
    }
    const Tensor* t = sf.find(name);
    if (!t) {
      std::fprintf(stderr, "tensor ausente no shard: %s\n", name.c_str());
      return 1;
    }
    std::printf("name=%s shard=%s dtype=%s shape=[", name.c_str(), file_v->as_string().c_str(),
                t->dtype.c_str());
    for (size_t i = 0; i < t->shape.size(); ++i)
      std::printf("%s%llu", i ? "," : "", static_cast<unsigned long long>(t->shape[i]));
    std::printf("] bytes=%llu data_offset=%llu\n",
                static_cast<unsigned long long>(sf.tensor_bytes(*t)),
                static_cast<unsigned long long>(sf.data_offset() + t->begin));
    return 0;
  }
  print_help();
  return 2;
}

// Loads every safetensors shard, runs the pre-fault pass, wraps each shard in a
// no-copy MTLBuffer and commits an MTLResidencySet (M1).
int cmd_gpu(int argc, char** argv) {
  if (argc < 4 || std::string(argv[3]) != "info") {
    print_help();
    return 2;
  }
  const std::string dir = argv[2];
  MetalContext metal;
  if (!metal.ok()) {
    std::fprintf(stderr, "gpu: Metal device indisponivel\n");
    return 1;
  }
  Json idx;
  std::string err;
  if (!Json::parse_file(dir + "/model.safetensors.index.json", &idx, &err)) {
    std::fprintf(stderr, "index: %s\n", err.c_str());
    return 1;
  }
  const Json* wm = idx.get("weight_map");
  if (!wm || !wm->is_object()) {
    std::fprintf(stderr, "index: sem weight_map\n");
    return 1;
  }
  std::map<std::string, bool> shard_files;
  for (const auto& [name, shard] : wm->as_object()) {
    if (shard.is_string()) shard_files[shard.as_string()] = true;
  }
  std::vector<SafetensorsFile> files;
  std::vector<WeightShardView> views;
  for (const auto& [file, unused] : shard_files) {
    (void)unused;
    SafetensorsFile sf;
    if (!sf.open(dir + "/" + file, &err)) {
      std::fprintf(stderr, "shard %s: %s\n", file.c_str(), err.c_str());
      return 1;
    }
    views.push_back({sf.base(), sf.map_length()});
    files.push_back(std::move(sf));
  }
  const PrefaultStats pf = prefault_shards(views);
  std::printf("prefault: ran=%d total=%.2fGiB cold=%.2fGiB shards=%zu threads=%zu %.2fs\n",
              pf.ran ? 1 : 0, static_cast<double>(pf.total_bytes) / 1073741824.0,
              static_cast<double>(pf.estimated_cold) / 1073741824.0, pf.cold_shards,
              pf.threads, pf.seconds);

  const bool want_res = metal.begin_residency(files.size());
  std::printf("device=%s residency=%d\n", metal.device_name().c_str(),
              metal.residency_supported() ? 1 : 0);
  std::vector<GpuBuffer> buffers;
  size_t failures = 0;
  uint64_t total_mapped = 0;
  for (size_t i = 0; i < files.size(); ++i) {
    GpuBuffer b;
    if (!metal.new_buffer_no_copy(const_cast<uint8_t*>(files[i].base()), files[i].map_length(),
                                  &b)) {
      ++failures;
      continue;
    }
    total_mapped += b.length;
    if (want_res) metal.add_residency(b);
    buffers.push_back(b);
  }
  const bool committed = want_res && metal.commit_residency(true);
  std::printf("buffers=%zu no_copy=%zu mapped=%.2fGiB residency_committed=%d failures=%zu\n",
              buffers.size(), buffers.size(), static_cast<double>(total_mapped) / 1073741824.0,
              committed ? 1 : 0, failures);
  for (GpuBuffer& b : buffers) metal.release(&b);
  return failures == 0 ? 0 : 1;
}

int cmd_tokenizer(int argc, char** argv) {
  if (argc < 4) {
    print_help();
    return 2;
  }
  const std::string dir = argv[2];
  const std::string sub = argv[3];
  Tokenizer tok;
  std::string err;
  if (!tok.load(dir, &err)) {
    std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
    return 1;
  }
  if (sub == "info") {
    std::printf("vocab=%zu eos=%u pad=%u\n", tok.vocab_size(), tok.eos_id(), tok.pad_id());
    return 0;
  }
  if (sub == "encode") {
    if (argc < 5) {
      std::fprintf(stderr, "tokenizer encode: precisa de texto\n");
      return 2;
    }
    std::string text = argv[4];
    for (int i = 5; i < argc; ++i) {
      text += ' ';
      text += argv[i];
    }
    const auto ids = tok.encode(text);
    for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%u", i ? " " : "", ids[i]);
    std::printf("\n");
    return 0;
  }
  if (sub == "batch") {
    // One input per line ("\n" escapes not interpreted): prints ids per line.
    char* line = nullptr;
    size_t cap = 0;
    ssize_t len = 0;
    while ((len = getline(&line, &cap, stdin)) >= 0) {
      while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
      const auto ids = tok.encode(std::string(line, static_cast<size_t>(len)));
      for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%u", i ? " " : "", ids[i]);
      std::printf("\n");
    }
    std::free(line);
    return 0;
  }
  if (sub == "decode") {
    std::vector<uint32_t> ids;
    for (int i = 4; i < argc; ++i) ids.push_back(static_cast<uint32_t>(std::strtoul(argv[i], nullptr, 10)));
    const std::string text = tok.decode(ids);
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::printf("\n");
    return 0;
  }
  print_help();
  return 2;
}

int cmd_cache(int argc, char** argv) {
  if (argc < 4) {
    print_help();
    return 2;
  }
  const std::string dir = argv[2];
  const std::string sub = argv[3];
  CseaHeader hdr{};
  const bool have_index = read_index_header(dir, &hdr);
  const uint64_t cap = have_index ? hdr.capacity : (1ULL << 30);
  const uint64_t gen = have_index ? hdr.generation : 0;

  if (sub == "info") {
    if (!have_index) {
      std::printf("sem index em %s\n", dir.c_str());
      return 1;
    }
    std::printf("magic=%s version=%u generation=%llu cap=%.2f GiB used=%.2f GiB index=%llu hash=%llu\n",
                hdr.magic == kCseaMagic ? "CSEA" : "????", hdr.version,
                static_cast<unsigned long long>(hdr.generation),
                static_cast<double>(hdr.capacity) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(hdr.used) / (1024.0 * 1024.0 * 1024.0),
                static_cast<unsigned long long>(hdr.index_count),
                static_cast<unsigned long long>(hdr.hash_count));
    return 0;
  }

  SsdCache cache;
  if (!cache.open(dir, cap, gen)) {
    std::fprintf(stderr, "falha a abrir cache em %s\n", dir.c_str());
    return 1;
  }

  if (sub == "verify") {
    int ok = 0, bad = 0;
    for (const auto& r : cache.records()) {
      Entry e;
      if (cache.get(r.offset, &e))
        ++ok;
      else {
        ++bad;
        std::fprintf(stderr, "entrada invalida @ offset=%llu tokens=%u\n",
                     static_cast<unsigned long long>(r.offset), r.token_count);
      }
    }
    std::printf("verify: %d ok, %d bad, %zu registos\n", ok, bad, cache.records().size());
    return bad ? 1 : 0;
  }

  if (sub == "put") {
    if (argc < 5) {
      std::fprintf(stderr, "cache put: precisa de tokens\n");
      return 2;
    }
    Entry e;
    for (int i = 4; i < argc; ++i) e.tokens.push_back(static_cast<uint32_t>(std::strtoul(argv[i], nullptr, 10)));
    e.field2 = 0;
    e.flags = 0;
    e.f_u64 = {0x1111111111111111ULL, 0x2222222222222222ULL};
    e.f_u16_a = {1, 2, 3};
    e.f_u16_b = {4, 5};
    e.f_u8_a = {6, 7};
    e.f_u8_b = {8};
    e.f_u8_c = {9, 10, 11};
    e.field_b = 0x1234;
    e.f_u16_c = {12, 13};
    e.f_u16_d = {14};
    uint64_t off = 0;
    if (!cache.put(e, &off)) {
      std::fprintf(stderr, "put falhou\n");
      return 1;
    }
    std::printf("put ok: offset=%llu size=%zu alloc=%u\n", static_cast<unsigned long long>(off),
                entry_size(e), entry_alloc(entry_size(e)));
    return 0;
  }

  if (sub == "get") {
    if (argc < 5) {
      std::fprintf(stderr, "cache get: precisa de offset\n");
      return 2;
    }
    const uint64_t off = std::strtoull(argv[4], nullptr, 10);
    Entry e;
    if (!cache.get(off, &e)) {
      std::fprintf(stderr, "get falhou (offset=%llu)\n", static_cast<unsigned long long>(off));
      return 1;
    }
    std::printf("tokens=%zu field2=%u flags=%u u64=%zu u16=%zu/%zu u8=%zu/%zu/%zu u16=%zu/%zu\n",
                e.tokens.size(), e.field2, e.flags, e.f_u64.size(), e.f_u16_a.size(),
                e.f_u16_b.size(), e.f_u8_a.size(), e.f_u8_b.size(), e.f_u8_c.size(),
                e.f_u16_c.size(), e.f_u16_d.size());
    return 0;
  }

  print_help();
  return 2;
}

int cmd_serve(int argc, char** argv) {
  ServerConfig cfg;
  if (const char* nd = std::getenv("BOTDEV_NO_DSPARK"); nd && std::atoi(nd) != 0)
    cfg.dspark = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "serve" || a == "--serve") continue;
    if (a == "--model" && i + 1 < argc) {
      cfg.model_dir = argv[++i];
    } else if (a == "--host" && i + 1 < argc) {
      cfg.host = argv[++i];
    } else if (a == "--port" && i + 1 < argc) {
      cfg.port = std::atoi(argv[++i]);
    } else if ((a == "--ctx-size" || a == "--max-ctx") && i + 1 < argc) {
      cfg.ctx_size = std::atoi(argv[++i]);
    } else if (a == "--max-concurrent" && i + 1 < argc) {
      cfg.max_concurrent = std::atoi(argv[++i]);
    } else if (a == "--batch-slots" && i + 1 < argc) {
      cfg.batch_slots = std::atoi(argv[++i]);
    } else if (a == "--prefix-cache-dir" && i + 1 < argc) {
      cfg.prefix_cache_dir = argv[++i];
    } else if (a == "--kv-quant" && i + 1 < argc) {
      cfg.kv_quant = argv[++i];
    } else if (a == "--dspark") {
      cfg.dspark = true;
    } else if (a == "--no-dspark") {
      cfg.dspark = false;
    } else if (a == "--dflash2" && i + 1 < argc) {
      cfg.dflash2_dir = argv[++i];
    } else if (a == "--no-vision") {
      cfg.enable_vision = false;
    } else if (a == "--no-metal") {
      cfg.use_metal = false;
    } else if (a == "--model-name" && i + 1 < argc) {
      cfg.model_name = argv[++i];
    } else if (a == "--help" || a == "-h") {
      print_help();
      return 0;
    } else {
      std::fprintf(stderr, "serve: opcao desconhecida %s\n", a.c_str());
      return 2;
    }
  }
  if (cfg.model_dir.empty()) {
    std::fprintf(stderr, "serve: precisa de --model <dir>\n");
    return 2;
  }
  std::string err;
  const int rc = serve(cfg, &err);
  if (rc != 0) std::fprintf(stderr, "serve: %s\n", err.c_str());
  return rc;
}

int cmd_qwen4(int argc, char** argv) {
  if (argc < 4) {
    print_help();
    return 2;
  }
  const std::string dir = argv[2];
  const std::string sub = argv[3];
  if (sub != "generate") {
    print_help();
    return 2;
  }
  std::string prompt;
  bool have_prompt = false;
  std::string raw_tokens;
  int max_tokens = 16;
  std::string logits_out;
  int top_logits = 0;
  bool use_metal = false;
  int ctx_size = 4096;
  bool mtp_draft = false;
  bool spec = false;
  int mtp_depth = 2;
  std::string kv_quant;
  std::string image_path;
  for (int i = 4; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--metal") {
      use_metal = true;
    } else if (a == "--prompt" && i + 1 < argc) {
      prompt = argv[++i];
      have_prompt = true;
    } else if (a == "--raw-tokens" && i + 1 < argc) {
      raw_tokens = argv[++i];
    } else if (a == "--max-tokens" && i + 1 < argc) {
      max_tokens = std::atoi(argv[++i]);
    } else if (a == "--logits-out" && i + 1 < argc) {
      logits_out = argv[++i];
    } else if (a == "--top-logits" && i + 1 < argc) {
      top_logits = std::atoi(argv[++i]);
    } else if ((a == "--ctx-size" || a == "--max-ctx") && i + 1 < argc) {
      ctx_size = std::atoi(argv[++i]);
    } else if (a == "--mtp-draft") {
      mtp_draft = true;
    } else if (a == "--spec") {
      spec = true;
    } else if (a == "--mtp-depth" && i + 1 < argc) {
      mtp_depth = std::atoi(argv[++i]);
    } else if (a == "--kv-quant" && i + 1 < argc) {
      kv_quant = argv[++i];
    } else if (a == "--image" && i + 1 < argc) {
      image_path = argv[++i];
    } else {
      std::fprintf(stderr, "qwen4 generate: opcao invalida %s\n", a.c_str());
      return 2;
    }
  }
  Tokenizer tok;
  std::string err;
  if (!tok.load(dir, &err)) {
    std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
    return 1;
  }
  std::vector<uint32_t> ids;
  if (!raw_tokens.empty()) {
    size_t start = 0;
    while (start <= raw_tokens.size()) {
      size_t comma = raw_tokens.find(',', start);
      const std::string piece = raw_tokens.substr(
          start, comma == std::string::npos ? std::string::npos : comma - start);
      if (!piece.empty()) ids.push_back(static_cast<uint32_t>(std::strtoul(piece.c_str(), nullptr, 10)));
      if (comma == std::string::npos) break;
      start = comma + 1;
    }
  } else if (have_prompt) {
    ids = tok.encode(prompt);
  } else {
    std::fprintf(stderr, "qwen4 generate: precisa de --prompt ou --raw-tokens\n");
    return 2;
  }
  if (ids.empty()) {
    std::fprintf(stderr, "qwen4 generate: prompt vazio\n");
    return 2;
  }
  Qwen4Engine eng;
  if (!eng.load(dir, &err)) {
    std::fprintf(stderr, "qwen4: %s\n", err.c_str());
    return 1;
  }
  eng.set_ctx(ctx_size);
  if (!kv_quant.empty()) eng.set_kv_quant(kv_quant);
  if (use_metal && !eng.set_metal(true, &err)) {
    std::fprintf(stderr, "metal: %s\n", err.c_str());
    return 1;
  }
  eng.set_mtp_cache(mtp_draft);
  if (spec) {
    if (!use_metal || eng.config().mtp_num_hidden_layers <= 0) {
      std::fprintf(stderr, "spec: precisa de --metal e pesos MTP\n");
      return 1;
    }
    eng.set_spec_depth(mtp_depth);
    auto s0 = std::chrono::steady_clock::now();
    if (!eng.spec_prefill(ids)) {
      std::fprintf(stderr, "spec: prefill falhou\n");
      return 1;
    }
    auto s1 = std::chrono::steady_clock::now();
    std::vector<uint32_t> gen;
    const int spec_max = max_tokens;
    while (static_cast<int>(gen.size()) < spec_max) {
      auto toks = eng.spec_step(mtp_depth);
      if (toks.empty()) break;
      for (uint32_t t : toks) {
        if (static_cast<int>(gen.size()) >= spec_max) break;
        gen.push_back(t);
      }
    }
    auto s2 = std::chrono::steady_clock::now();
    double pms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    double dms = std::chrono::duration<double, std::milli>(s2 - s1).count();
    std::printf("prompt_ids:");
    for (uint32_t id : ids) std::printf(" %u", id);
    std::printf("\ngen_ids:");
    for (uint32_t id : gen) std::printf(" %u", id);
    std::printf("\ntext: %s\n", tok.decode(gen).c_str());
    std::fprintf(stderr, "timings: prefill=%.1f ms (%.1f tok/s) decode=%.1f ms (%.1f tok/s)\n",
                 pms, (double)ids.size() / (pms / 1000.0), dms,
                 (double)gen.size() / (dms / 1000.0));
    return 0;
  }
  int pos = 0;
  std::vector<float> prefill_logits;
  const std::vector<float>* logits = nullptr;
  auto t0 = std::chrono::steady_clock::now();
  if (!image_path.empty()) {
    if (!use_metal) {
      std::fprintf(stderr, "image: precisa de --metal\n");
      return 1;
    }
    if (!eng.config().has_vision) {
      std::fprintf(stderr, "image: modelo sem vision_config\n");
      return 1;
    }
    VisionEncoder venc;
    venc.configure(dir, eng.config().vision);
    VisionEncoded ve;
    if (!venc.encode_file(image_path, &ve, &err)) {
      std::fprintf(stderr, "vision: %s\n", err.c_str());
      return 1;
    }
    const Qwen4Config& cfg = eng.config();
    const uint32_t vs_id = static_cast<uint32_t>(cfg.vision_start_token_id);
    const uint32_t ve_id = static_cast<uint32_t>(cfg.vision_end_token_id);
    const uint32_t img_id = static_cast<uint32_t>(cfg.image_token_id);
    std::vector<uint32_t> mm_toks;
    std::vector<std::array<int, 3>> pos3d;
    std::vector<const float*> ovr;
    int cur = 0;
    auto add_text = [&](const std::string& s) {
      for (uint32_t tk : tok.encode(s)) {
        mm_toks.push_back(tk);
        pos3d.push_back({cur, cur, cur});
        ovr.push_back(nullptr);
        ++cur;
      }
    };
    add_text("<|im_start|>user\n");
    mm_toks.push_back(vs_id); pos3d.push_back({cur, cur, cur}); ovr.push_back(nullptr); ++cur;
    for (int r = 0; r < ve.merged_h; ++r) {
      for (int c = 0; c < ve.merged_w; ++c) {
        const size_t idx_in_img = static_cast<size_t>(r * ve.merged_w + c);
        mm_toks.push_back(img_id);
        pos3d.push_back({cur, cur + r, cur + c});
        ovr.push_back(&ve.embeds[idx_in_img * static_cast<size_t>(cfg.hidden_size)]);
      }
    }
    cur += std::max(ve.merged_h, ve.merged_w);
    mm_toks.push_back(ve_id); pos3d.push_back({cur, cur, cur}); ovr.push_back(nullptr); ++cur;
    add_text(prompt);
    add_text("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    eng.set_rope_delta(cur - static_cast<int>(mm_toks.size()));
    prefill_logits = eng.forward_multimodal(mm_toks, pos3d, ovr, 0);
    if (prefill_logits.empty()) {
      std::fprintf(stderr, "qwen4: prefill multimodal falhou\n");
      return 1;
    }
    logits = &prefill_logits;
    pos = static_cast<int>(mm_toks.size());
    ids = mm_toks;
  } else if (use_metal) {
    while (pos < static_cast<int>(ids.size())) {
      const int T = std::min(8, static_cast<int>(ids.size()) - pos);
      const bool is_last = (pos + T >= static_cast<int>(ids.size()));
      std::vector<uint32_t> chunk(ids.begin() + pos, ids.begin() + pos + T);
      auto res = eng.forward_tokens(chunk, pos, false, is_last);
      if (is_last) {
        if (res[T - 1].empty()) {
          std::fprintf(stderr, "qwen4: prefill falhou em pos %d\n", pos);
          return 1;
        }
        prefill_logits = std::move(res[T - 1]);
        logits = &prefill_logits;
      }
      pos += T;
    }
  } else {
    for (uint32_t id : ids) logits = &eng.forward_token(id, pos++);
  }
  auto t1 = std::chrono::steady_clock::now();
  double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  auto dump_logits = [&]() {
    if (logits_out.empty() || !logits) return;
    FILE* fp = std::fopen(logits_out.c_str(), "wb");
    if (fp) {
      std::fwrite(logits->data(), sizeof(float), logits->size(), fp);
      std::fclose(fp);
      std::fprintf(stderr, "logits: %zu floats -> %s\n", logits->size(), logits_out.c_str());
    }
  };
  auto print_top = [&]() {
    if (top_logits <= 0 || !logits) return;
    std::vector<int> idx(logits->size());
    std::iota(idx.begin(), idx.end(), 0);
    const int k = std::min<int>(top_logits, static_cast<int>(idx.size()));
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return (*logits)[a] > (*logits)[b]; });
    for (int j = 0; j < k; ++j)
      std::fprintf(stderr, "top[%d] id=%d logit=%.4f\n", j, idx[j], (*logits)[idx[j]]);
  };
  print_top();
  dump_logits();
  std::vector<uint32_t> gen;
  auto t2 = std::chrono::steady_clock::now();
  int mtp_hits = 0, mtp_total = 0;
  uint32_t mtp_prev_draft = 0;
  bool have_prev_draft = false;
  for (int step = 0; step < max_tokens; ++step) {
    uint32_t best = 0;
    for (size_t j = 1; j < logits->size(); ++j)
      if ((*logits)[j] > (*logits)[best]) best = static_cast<uint32_t>(j);
    if (mtp_draft && have_prev_draft) {
      mtp_total++;
      if (mtp_prev_draft == best) mtp_hits++;
    }
    gen.push_back(best);
    if (step + 1 < max_tokens && pos < ctx_size) {
      logits = &eng.forward_token(best, pos++);
      if (mtp_draft && eng.config().mtp_num_hidden_layers > 0) {
        auto dl = eng.mtp_forward();
        if (!dl.empty()) {
          uint32_t db = 0;
          for (size_t j = 1; j < dl.size(); ++j)
            if (dl[j] > dl[db]) db = static_cast<uint32_t>(j);
          mtp_prev_draft = db;
          have_prev_draft = true;
        }
      }
    }
  }
  auto t3 = std::chrono::steady_clock::now();
  double decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
  std::printf("prompt_ids:");
  for (uint32_t id : ids) std::printf(" %u", id);
  std::printf("\ngen_ids:");
  for (uint32_t id : gen) std::printf(" %u", id);
  std::printf("\ntext: %s\n", tok.decode(gen).c_str());
  if (mtp_draft) std::fprintf(stderr, "mtp draft accuracy: %d/%d\n", mtp_hits, mtp_total);
  std::fprintf(stderr, "timings: prefill=%.1f ms (%.1f tok/s) decode=%.1f ms (%.1f tok/s)\n",
               prefill_ms, (double)ids.size() / (prefill_ms / 1000.0),
               decode_ms, (double)gen.size() / (decode_ms / 1000.0));
  return 0;
}

void run_self_test() {
  // --- CRC32C ---
  CHECK(crc32c("", 0) == 0u);
  CHECK(crc32c("123456789", 9) == 0xE3069283u);
  {
    const char* a = "1234";
    const char* b = "56789";
    CHECK(crc32c_update(crc32c(a, 4), b, 5) == 0xE3069283u);
  }

  // --- Rolling hash: golden value for tokens 0..63 (from sub_1000124f0) ---
  {
    std::array<uint32_t, 64> t{};
    for (uint32_t i = 0; i < 64; ++i) t[i] = i;
    const uint64_t h = rolling_hash64(t.data());
    std::printf("golden rolling_hash64(0..63) = 0x%016llx\n",
                static_cast<unsigned long long>(h));
    CHECK(h == 0x71b7ecddd3e33197ULL);
    // Deterministic change check: a single token change changes the hash.
    t[37] ^= 1;
    CHECK(rolling_hash64(t.data()) != h);
  }

  // --- JSON ---
  {
    Json j;
    std::string jerr;
    CHECK(Json::parse("{\"a\":1,\"b\":[true,null,\"x\\n\"],\"c\":{\"d\":2.5}}", &j, &jerr));
    CHECK(j.get_path({"a"}) && j.get_path({"a"})->as_int() == 1);
    CHECK(j.get_path({"b"}) && j.get_path({"b"})->is_array() && j.get_path({"b"})->as_array().size() == 3);
    CHECK(j.get_path({"b"})->as_array()[1].is_null());
    CHECK(j.get_path({"b"})->as_array()[2].as_string() == "x\n");
    CHECK(j.get_path({"c", "d"}) && j.get_path({"c", "d"})->as_double() == 2.5);
    CHECK(!Json::parse("{bad", &j, &jerr));
  }

  // --- Safetensors zero-copy loader (synthetic shard) ---
  {
    char tmpl2[] = "/tmp/botdev-port-st-XXXXXX";
    char* d2 = mkdtemp(tmpl2);
    CHECK(d2 != nullptr);
    if (d2) {
      const std::string path = std::string(d2) + "/toy.safetensors";
      const std::string header = "{\"t\":{\"dtype\":\"U32\",\"shape\":[3],\"data_offsets\":[0,12]}}";
      std::vector<uint8_t> bytes;
      uint64_t hlen = header.size();
      for (int i = 0; i < 8; ++i) bytes.push_back(static_cast<uint8_t>(hlen >> (8 * i)));
      bytes.insert(bytes.end(), header.begin(), header.end());
      const uint32_t vals[3] = {7, 8, 9};
      const auto* p = reinterpret_cast<const uint8_t*>(vals);
      bytes.insert(bytes.end(), p, p + sizeof(vals));
      FILE* fp = std::fopen(path.c_str(), "wb");
      CHECK(fp != nullptr);
      if (fp) {
        CHECK(std::fwrite(bytes.data(), bytes.size(), 1, fp) == 1);
        std::fclose(fp);
      }
      SafetensorsFile sf;
      std::string serr;
      CHECK(sf.open(path, &serr));
      const Tensor* t = sf.find("t");
      CHECK(t != nullptr);
      if (t) {
        CHECK(t->dtype == "U32");
        CHECK(t->shape.size() == 1 && t->shape[0] == 3);
        CHECK(sf.tensor_bytes(*t) == 12);
        CHECK(sf.tensor_data(*t) != nullptr);
        if (sf.tensor_data(*t)) {
          uint32_t first = 0;
          std::memcpy(&first, sf.tensor_data(*t), 4);
          CHECK(first == 7);
        }
      }
      ::unlink(path.c_str());
      ::rmdir(d2);
    }
  }

  // --- Cache roundtrip ---
  char tmpl[] = "/tmp/botdev-port-test-XXXXXX";
  char* dir = mkdtemp(tmpl);
  CHECK(dir != nullptr);
  if (dir) {
    const std::string sdir = dir;
    const uint64_t cap = 1ULL << 20;
    const uint64_t gen = 42;

    Entry e;
    for (uint32_t i = 1; i <= 200; ++i) e.tokens.push_back(i * 3);
    e.field2 = 7;
    e.flags = 1;
    e.f_u64 = {0x1111111111111111ULL, 0x2222222222222222ULL, 0x3333333333333333ULL};
    e.f_u16_a = {1, 2, 3, 4};
    e.f_u16_b = {5, 6};
    e.f_u8_a = {7, 8, 9};
    e.f_u8_b = {10};
    e.f_u8_c = {11, 12};
    e.field_b = 0xCAFE;
    e.f_u16_c = {13, 14, 15};
    e.f_u16_d = {16};
    CHECK(entry_size(e) == kCreaHeaderBytes + 3 * 8 + 200 * 4 + 4 * 2 + 2 * 2 + 3 + 1 + 2 + 3 * 2 + 1 * 2);

    SsdCache c;
    CHECK(c.open(sdir, cap, gen));
    uint64_t off = 0;
    CHECK(c.put(e, &off));
    CHECK(off == 0);
    Entry got;
    CHECK(c.get(off, &got));
    CHECK(got.tokens == e.tokens);
    CHECK(got.field2 == e.field2);
    CHECK(got.flags == e.flags);
    CHECK(got.f_u64 == e.f_u64);
    CHECK(got.f_u16_a == e.f_u16_a);
    CHECK(got.f_u16_b == e.f_u16_b);
    CHECK(got.f_u8_a == e.f_u8_a);
    CHECK(got.f_u8_b == e.f_u8_b);
    CHECK(got.f_u8_c == e.f_u8_c);
    CHECK(got.field_b == e.field_b);
    CHECK(got.f_u16_c == e.f_u16_c);
    CHECK(got.f_u16_d == e.f_u16_d);

    // Second put goes to the next 16 KiB block.
    uint64_t off2 = 0;
    CHECK(c.put(e, &off2));
    CHECK(off2 == entry_alloc(entry_size(e)));

    // Prefix lookup: 60 shared tokens, different tail.
    std::vector<uint32_t> q(e.tokens.begin(), e.tokens.begin() + 60);
    for (int i = 0; i < 10; ++i) q.push_back(9000 + i);
    SsdCache::LookupHit hit;
    CHECK(c.find_best_prefix(q, 7, 1, &hit));
    CHECK(hit.prefix_tokens == 60);

    // Reopen from disk.
    c.close();
    SsdCache c2;
    CHECK(c2.open(sdir, cap, gen));
    CHECK(c2.records().size() == 2);
    Entry got2;
    CHECK(c2.get(off, &got2));
    CHECK(got2.tokens == e.tokens);

    // Corrupt one body byte -> CRC must fail.
    {
      const std::string store = kv_store_path(sdir);
      const int fd = ::open(store.c_str(), O_RDWR);
      CHECK(fd >= 0);
      if (fd >= 0) {
        uint8_t b = 0;
        CHECK(::pread(fd, &b, 1, static_cast<off_t>(off + kCreaHeaderBytes)) == 1);
        b ^= 0x01;
        CHECK(::pwrite(fd, &b, 1, static_cast<off_t>(off + kCreaHeaderBytes)) == 1);
        ::close(fd);
      }
      Entry bad;
      CHECK(!c2.get(off, &bad));
      std::fflush(stderr);  // expected CRC mismatch log
    }

    // Wrong generation does not load the records.
    SsdCache c3;
    CHECK(c3.open(sdir, cap, gen + 1));
    CHECK(c3.records().empty());

    ::unlink(kv_store_path(sdir).c_str());
    ::unlink(kv_index_path(sdir).c_str());
    ::rmdir(sdir.c_str());
  }

  // --- Metal TQ4-H32 KV cache kernel parity test ---
  {
    MetalOps ops;
    std::string merr;
    CHECK(ops.init({}, &merr));
    if (ops.ok()) {
      constexpr int n_heads = 16;
      constexpr int n_kv = 2;
      constexpr int head_dim = 256;
      constexpr int rotary_dims = 64;
      constexpr int seq = 64;
      const int kv_dim = n_kv * head_dim;
      const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
      uint64_t rng = 0x123456789ABCDEF0ULL;
      auto next_f = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const int32_t v = static_cast<int32_t>(rng >> 40) - (1 << 23);
        return static_cast<float>(v) / static_cast<float>(1 << 23);
      };
      std::vector<float> qg(n_heads * head_dim * 2);
      std::vector<float> qnorm(head_dim), knorm(head_dim);
      std::vector<float> kraw(seq * kv_dim), vraw(seq * kv_dim), mask(seq);
      for (float& x : qg) x = next_f() * 1.5f;
      for (float& x : qnorm) x = 0.8f + 0.4f * next_f();
      for (float& x : knorm) x = 0.8f + 0.4f * next_f();
      for (float& x : kraw) x = next_f() * 1.5f;
      for (float& x : vraw) x = next_f() * 1.5f;
      for (int t = 0; t < seq; ++t) mask[t] = ((t % 2) == 0) ? 1.0f : 0.0f;

      void* b_qg = ops.new_buffer(qg.size() * sizeof(float));
      void* b_qnorm = ops.new_buffer(qnorm.size() * sizeof(float));
      void* b_knorm = ops.new_buffer(knorm.size() * sizeof(float));
      void* b_q = ops.new_buffer(n_heads * head_dim * sizeof(float));
      void* b_gate = ops.new_buffer(n_heads * head_dim * sizeof(float));
      void* b_kraw = ops.new_buffer(kv_dim * sizeof(float));
      void* b_vraw = ops.new_buffer(kv_dim * sizeof(float));
      void* b_mask = ops.new_buffer(seq * sizeof(float));
      void* b_sc = ops.new_buffer(n_heads * seq * sizeof(float));
      void* b_k_f32 = ops.new_buffer(seq * kv_dim * sizeof(float));
      void* b_v_f32 = ops.new_buffer(seq * kv_dim * sizeof(float));
      const size_t tq4_bytes = static_cast<size_t>(seq) * (kv_dim / 32) * 20;
      void* b_k_tq4 = ops.new_buffer(tq4_bytes);
      void* b_v_tq4 = ops.new_buffer(tq4_bytes);
      void* b_o_f32 = ops.new_buffer(n_heads * head_dim * sizeof(float));
      void* b_o_tq4 = ops.new_buffer(n_heads * head_dim * sizeof(float));
      void* b_om_f32 = ops.new_buffer(n_heads * head_dim * sizeof(float));
      void* b_om_tq4 = ops.new_buffer(n_heads * head_dim * sizeof(float));

      ops.write_buffer(b_qg, qg.data(), 0, qg.size() * sizeof(float));
      ops.write_buffer(b_qnorm, qnorm.data(), 0, qnorm.size() * sizeof(float));
      ops.write_buffer(b_knorm, knorm.data(), 0, knorm.size() * sizeof(float));
      ops.write_buffer(b_mask, mask.data(), 0, mask.size() * sizeof(float));

      for (int t = 0; t < seq; ++t) {
        ops.write_buffer(b_kraw, kraw.data() + t * kv_dim, 0, kv_dim * sizeof(float));
        ops.write_buffer(b_vraw, vraw.data() + t * kv_dim, 0, kv_dim * sizeof(float));
        CHECK(ops.begin());
        CHECK(ops.enc_attn_k_prep(b_kraw, b_vraw, b_knorm, n_kv, head_dim, rotary_dims, t,
                                  10000000.0, 1e-6f, b_k_f32, b_v_f32));
        CHECK(ops.enc_attn_k_prep_tq4(b_kraw, b_vraw, b_knorm, n_kv, head_dim, rotary_dims, t,
                                      10000000.0, 1e-6f, b_k_tq4, b_v_tq4));
        CHECK(ops.end());
      }
      CHECK(ops.begin());
      CHECK(ops.enc_attn_q_prep(b_qg, b_qnorm, n_heads, head_dim, rotary_dims, seq - 1,
                                10000000.0, 1e-6f, b_q, b_gate));
      CHECK(ops.enc_attn_decode(b_q, b_gate, b_k_f32, b_v_f32, n_heads, n_kv, head_dim, seq,
                                attn_scale, b_sc, seq, b_o_f32));
      CHECK(ops.enc_attn_decode_tq4(b_q, b_gate, b_k_tq4, b_v_tq4, n_heads, n_kv, head_dim, seq,
                                    attn_scale, b_sc, seq, b_o_tq4));
      CHECK(ops.enc_attn_decode_masked(b_q, b_gate, b_k_f32, b_v_f32, n_heads, n_kv, head_dim, seq,
                                       attn_scale, b_sc, seq, b_om_f32, b_mask));
      CHECK(ops.enc_attn_decode_masked_tq4(b_q, b_gate, b_k_tq4, b_v_tq4, n_heads, n_kv, head_dim,
                                           seq, attn_scale, b_sc, seq, b_om_tq4, b_mask));
      CHECK(ops.end());

      std::vector<float> o_f32(n_heads * head_dim), o_tq4(n_heads * head_dim);
      std::vector<float> om_f32(n_heads * head_dim), om_tq4(n_heads * head_dim);
      ops.read_buffer(b_o_f32, o_f32.data(), 0, o_f32.size() * sizeof(float));
      ops.read_buffer(b_o_tq4, o_tq4.data(), 0, o_tq4.size() * sizeof(float));
      ops.read_buffer(b_om_f32, om_f32.data(), 0, om_f32.size() * sizeof(float));
      ops.read_buffer(b_om_tq4, om_tq4.data(), 0, om_tq4.size() * sizeof(float));

      auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
          if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return -1.0;
          dot += (double)a[i] * (double)b[i];
          na += (double)a[i] * (double)a[i];
          nb += (double)b[i] * (double)b[i];
        }
        return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : -1.0;
      };
      const double dense_cos = cos_sim(o_f32, o_tq4);
      const double masked_cos = cos_sim(om_f32, om_tq4);
      std::printf("tq4-h32 gpu parity: dense_cos=%.6f masked_cos=%.6f (6.4x vs f32, 3.2x vs bf16)\n",
                  dense_cos, masked_cos);
      CHECK(dense_cos > 0.995);
      CHECK(masked_cos > 0.995);

      // QSA histogram top-k + compact sparse attention parity (f32 vs tq4-h32).
      const int n_blocks = seq / 4;
      const int k_sel = 8;
      std::vector<float> scores(n_blocks);
      for (int b = 0; b < n_blocks; ++b) scores[b] = next_f() * 5.0f;
      void* b_scores = ops.new_buffer(n_blocks * sizeof(float));
      void* b_idx = ops.new_buffer((k_sel * 4 + 16) * sizeof(int));
      void* b_cnt = ops.new_buffer(16);
      void* b_os_f32 = ops.new_buffer(n_heads * head_dim * sizeof(float));
      void* b_os_tq4 = ops.new_buffer(n_heads * head_dim * sizeof(float));
      ops.write_buffer(b_scores, scores.data(), 0, scores.size() * sizeof(float));
      CHECK(ops.begin());
      CHECK(ops.enc_qsa_select_list(b_scores, b_idx, b_cnt, n_blocks, k_sel, seq - 1));
      CHECK(ops.enc_attn_decode_sparse(b_q, b_gate, b_k_f32, b_v_f32, n_heads, n_kv, head_dim,
                                       attn_scale, b_sc, seq, b_os_f32, b_idx, b_cnt));
      CHECK(ops.enc_attn_decode_sparse_tq4(b_q, b_gate, b_k_tq4, b_v_tq4, n_heads, n_kv, head_dim,
                                           attn_scale, b_sc, seq, b_os_tq4, b_idx, b_cnt));
      CHECK(ops.end());
      int sel_cnt = 0;
      ops.read_buffer(b_cnt, &sel_cnt, 0, sizeof(int));
      std::vector<float> os_f32(n_heads * head_dim), os_tq4(n_heads * head_dim);
      ops.read_buffer(b_os_f32, os_f32.data(), 0, os_f32.size() * sizeof(float));
      ops.read_buffer(b_os_tq4, os_tq4.data(), 0, os_tq4.size() * sizeof(float));
      const double sparse_cos = cos_sim(os_f32, os_tq4);
      std::printf("qsa sparse parity: selected=%d/%d sparse_cos=%.6f\n", sel_cnt, k_sel * 4,
                  sparse_cos);
      CHECK(sel_cnt == k_sel * 4);
      CHECK(sparse_cos > 0.995);

      // 3D interleaved mRoPE GPU check: (pt, pt, pt) must match 1D (mrope=0).
      void* b_q_1d = ops.new_buffer(n_heads * head_dim * sizeof(float));
      void* b_q_3d = ops.new_buffer(n_heads * head_dim * sizeof(float));
      void* b_q_asym = ops.new_buffer(n_heads * head_dim * sizeof(float));
      CHECK(ops.begin());
      CHECK(ops.enc_attn_q_prep(b_qg, b_qnorm, n_heads, head_dim, rotary_dims, 17, 10000000.0,
                                1e-6f, b_q_1d, b_gate, 17, 17, 0));
      CHECK(ops.enc_attn_q_prep(b_qg, b_qnorm, n_heads, head_dim, rotary_dims, 17, 10000000.0,
                                1e-6f, b_q_3d, b_gate, 17, 17, 1));
      CHECK(ops.enc_attn_q_prep(b_qg, b_qnorm, n_heads, head_dim, rotary_dims, 17, 10000000.0,
                                1e-6f, b_q_asym, b_gate, 23, 31, 1));
      CHECK(ops.end());
      std::vector<float> q1d(n_heads * head_dim), q3d(n_heads * head_dim), qa(n_heads * head_dim);
      ops.read_buffer(b_q_1d, q1d.data(), 0, q1d.size() * sizeof(float));
      ops.read_buffer(b_q_3d, q3d.data(), 0, q3d.size() * sizeof(float));
      ops.read_buffer(b_q_asym, qa.data(), 0, qa.size() * sizeof(float));
      const double mrope_eq_cos = cos_sim(q1d, q3d);
      const double mrope_asym_cos = cos_sim(q1d, qa);
      CHECK(mrope_eq_cos > 0.999999);
      CHECK(mrope_asym_cos < 0.999999);
      std::printf("mrope 3d parity: eq_cos=%.6f asym_cos=%.6f\n", mrope_eq_cos, mrope_asym_cos);

      for (void* b : {b_qg, b_qnorm, b_knorm, b_q, b_gate, b_kraw, b_vraw, b_mask, b_sc,
                      b_k_f32, b_v_f32, b_k_tq4, b_v_tq4, b_o_f32, b_o_tq4, b_om_f32, b_om_tq4,
                      b_scores, b_idx, b_cnt, b_os_f32, b_os_tq4, b_q_1d, b_q_3d, b_q_asym}) {
        ops.free_buffer(b);
      }
    } else {
      std::fprintf(stderr, "MetalOps init failed: %s\n", merr.c_str());
    }
  }

  // --- Vision preprocessing & 2D axial RoPE unit tests ---
  {
    int rh = 0, rw = 0;
    CHECK(smart_resize(224, 224, 32, 65536, 1048576, &rh, &rw));
    CHECK(rh % 32 == 0 && rw % 32 == 0 && rh * rw >= 65536 && rh * rw <= 1048576);
    std::vector<uint8_t> b64;
    CHECK(decode_base64("SGVsbG8=", &b64));
    CHECK(std::string(b64.begin(), b64.end()) == "Hello");
    std::vector<float> rcos, rsin;
    compute_axial_rope_2d(4, 4, 72, 10000.0f, &rcos, &rsin);
    for (int d = 0; d < 72; ++d) {
      CHECK(std::fabs(rcos[d] - 1.0f) < 1e-6f && std::fabs(rsin[d]) < 1e-6f);
    }
    std::vector<float> vec(72);
    for (int i = 0; i < 72; ++i) vec[i] = std::sin(i * 0.13f);
    double n0 = 0, n1 = 0;
    for (float v : vec) n0 += v * v;
    const size_t base = static_cast<size_t>(2 * 4 + 3) * 72;
    apply_axial_rope_vec(vec.data(), rcos.data() + base, rsin.data() + base, 72);
    for (float v : vec) n1 += v * v;
    CHECK(std::fabs(n0 - n1) < 1e-4);
  }

  if (g_failures) {
    std::fprintf(stderr, "--self-test: %d falhas\n", g_failures);
    std::exit(1);
  }
  std::printf("--self-test: OK\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc <= 1) {
    print_help();
    return 0;
  }
  const std::string cmd = argv[1];
  if (cmd == "--version" || cmd == "-v") {
    std::puts("botdev-port 0.12.0-port");
    return 0;
  }
  if (cmd == "--help" || cmd == "-h") {
    print_help();
    return 0;
  }
  if (cmd == "--self-test") {
    run_self_test();
    return 0;
  }
  if (cmd == "hash") return cmd_hash(argc, argv);
  if (cmd == "cache") return cmd_cache(argc, argv);
  if (cmd == "model") return cmd_model(argc, argv);
  if (cmd == "tokenizer") return cmd_tokenizer(argc, argv);
  if (cmd == "gpu") return cmd_gpu(argc, argv);
  if (cmd == "qwen4") return cmd_qwen4(argc, argv);
  if (cmd == "serve" || cmd == "--serve") return cmd_serve(argc, argv);
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--serve") return cmd_serve(argc, argv);
  }
  print_help();
  return 2;
}
