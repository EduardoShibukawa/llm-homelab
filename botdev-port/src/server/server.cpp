// Minimal HTTP/1.1 + SSE server for the Qwen4 engine: /health, /v1/models,
// /v1/chat/completions, /v1/completions, /v1/messages, /v1/messages/count_tokens.
#include "server/server.hpp"

#include <algorithm>
#include <array>
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <random>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "cache/ssd_cache.hpp"
#include "engine/qwen4_engine.hpp"
#include "mem/gpu.hpp"
#include "model/config.hpp"
#include "tokenizer/tokenizer.hpp"
#include "util/json.hpp"
#include "vision/vision.hpp"

namespace botdev {
namespace {

struct GenJob;

struct ServerState {
  ServerConfig cfg;
  Qwen4Engine engine;
  Tokenizer tok;
  SsdCache cache;
  bool cache_open = false;
  std::mutex mu;
  std::atomic<int> active{0};
  std::atomic<int> queued{0};
  std::atomic<uint64_t> next_id{1};
  std::string device;
  VisionEncoder vision;
  std::mutex vision_mu;
  // Continuous batch scheduler (used when the GPU pool is available).
  bool batched = false;
  std::deque<std::shared_ptr<GenJob>> waiting;
  std::vector<std::shared_ptr<GenJob>> active_jobs;
  std::mutex qmu;
  std::condition_variable qcv;
  std::thread sched;
  bool sched_stop = false;
};

using Clock = std::chrono::steady_clock;

bool send_all(int fd, const char* data, size_t len) {
  while (len > 0) {
    const ssize_t n = ::send(fd, data, len, 0);
    if (n <= 0) return false;
    data += n;
    len -= static_cast<size_t>(n);
  }
  return true;
}

std::string json_escape(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out += "\"";
  return out;
}

void send_http(int fd, int status, const char* reason, const std::string& content_type,
               const std::string& body) {
  std::string head = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
  head += "Content-Type: " + content_type + "\r\n";
  head += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  head += "Connection: close\r\n\r\n";
  send_all(fd, head.data(), head.size());
  if (!body.empty()) send_all(fd, body.data(), body.size());
}

void send_sse_headers(int fd) {
  std::string head =
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: text/event-stream\r\n"
      "Cache-Control: no-cache\r\n"
      "Connection: close\r\n\r\n";
  send_all(fd, head.data(), head.size());
}

void send_sse(int fd, const std::string& payload) {
  const std::string line = "data: " + payload + "\n\n";
  send_all(fd, line.data(), line.size());
}

std::string msg_text(const Json& m) {
  const Json* c = m.get("content");
  if (!c) return "";
  if (c->is_string()) return c->as_string();
  if (c->is_array()) {
    std::string out;
    for (const Json& p : c->as_array()) {
      if (p.is_string()) {
        out += p.as_string();
      } else if (p.is_object()) {
        const Json* t = p.get("type");
        const Json* txt = p.get("text");
        if (txt && txt->is_string()) {
          if (!t || !t->is_string() || t->as_string() == "text" || t->as_string() == "input_text")
            out += txt->as_string();
        }
      }
    }
    return out;
  }
  return "";
}

bool get_bool_field(const Json& obj, const char* key, bool fallback) {
  const Json* v = obj.get(key);
  return (v && v->is_bool()) ? v->as_bool() : fallback;
}

// Builds the Qwen chat prompt: optional system block, messages (tool results use
// <tool_response>), then the assistant header plus the thinking block.
std::string build_chat_prompt(const Json& body, bool* thinking_out) {
  bool thinking = true;
  if (const Json* re = body.get("reasoning_effort"); re && re->is_string()) {
    if (re->as_string() == "none" || re->as_string() == "off") thinking = false;
  }
  if (body.has("enable_thinking")) thinking = get_bool_field(body, "enable_thinking", thinking);
  if (body.has("thinking")) thinking = get_bool_field(body, "thinking", thinking);
  if (const Json* ctk = body.get("chat_template_kwargs"); ctk && ctk->is_object()) {
    if (ctk->has("enable_thinking")) thinking = get_bool_field(*ctk, "enable_thinking", thinking);
    if (ctk->has("thinking")) thinking = get_bool_field(*ctk, "thinking", thinking);
  }
  *thinking_out = thinking;

  std::string out;
  std::string system;
  const Json* msgs = body.get("messages");
  if (msgs && msgs->is_array()) {
    for (const Json& m : msgs->as_array()) {
      if (!m.is_object()) continue;
      const Json* role = m.get("role");
      if (role && role->is_string() && role->as_string() == "system") {
        const std::string t = msg_text(m);
        if (!t.empty()) {
          if (!system.empty()) system += "\n";
          system += t;
        }
      }
    }
    if (!system.empty()) out += "<|im_start|>system\n" + system + "<|im_end|>\n";
    for (const Json& m : msgs->as_array()) {
      if (!m.is_object()) continue;
      const Json* role = m.get("role");
      if (!role || !role->is_string()) continue;
      const std::string r = role->as_string();
      if (r == "system") continue;
      const std::string text = msg_text(m);
      if (r == "tool" || r == "function") {
        out += "<|im_start|>user\n<tool_response>\n" + text + "\n</tool_response><|im_end|>\n";
      } else {
        out += "<|im_start|>" + r + "\n" + text + "<|im_end|>\n";
      }
    }
  }
  out += "<|im_start|>assistant\n";
  out += thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
  return out;
}

struct GenParams {
  int max_tokens = 256;
  double temperature = 0.0;
  double top_p = 1.0;
  int top_k = 0;
  bool thinking = true;
  uint64_t seed = 0;
};

struct GenResult {
  std::string content;
  std::string reasoning;
  int prompt_tokens = 0;
  int completion_tokens = 0;
  int cached_tokens = 0;
  int reasoning_tokens = 0;
  bool stopped = false;  // true: stop token, false: length
  double prompt_ms = 0.0;
  double predicted_ms = 0.0;
};

// Callback: (is_reasoning, delta text).
using DeltaFn = std::function<void(bool, const std::string&)>;

std::string tok_decode_join(const Tokenizer& tok, const std::vector<uint32_t>& ids);

uint32_t sample_token(const std::vector<float>& lg, const GenParams& p, std::mt19937_64& rng) {
  const size_t vocab = lg.size();
  if (p.temperature <= 0.0) {
    uint32_t best = 0;
    for (size_t j = 1; j < vocab; ++j)
      if (lg[j] > lg[best]) best = static_cast<uint32_t>(j);
    return best;
  }
  std::vector<std::pair<float, uint32_t>> cand;
  cand.reserve(vocab);
  for (size_t j = 0; j < vocab; ++j) cand.emplace_back(lg[j], static_cast<uint32_t>(j));
  const int k = (p.top_k > 0 && p.top_k < static_cast<int>(vocab)) ? p.top_k
                                                                    : static_cast<int>(vocab);
  std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
  cand.resize(k);
  const float mx = cand[0].first;
  double sum = 0.0;
  std::vector<double> probs(k);
  for (int i = 0; i < k; ++i) {
    probs[i] = std::exp((cand[i].first - mx) / p.temperature);
    sum += probs[i];
  }
  double cum = 0.0;
  double limit = 0.0;
  int keep = k;
  if (p.top_p > 0.0 && p.top_p < 1.0) {
    for (int i = 0; i < k; ++i) {
      cum += probs[i] / sum;
      if (cum >= p.top_p) {
        keep = i + 1;
        break;
      }
    }
  }
  double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
  double acc = 0.0;
  uint32_t next = cand[0].second;
  for (int i = 0; i < keep; ++i) {
    acc += probs[i] / sum;
    limit = acc;
    next = cand[i].second;
    if (r <= limit) break;
  }
  return next;
}

GenResult run_generate_single(ServerState& st, const std::vector<uint32_t>& prompt_ids,
                              GenParams p, const DeltaFn& on_delta) {
  GenResult res;
  res.prompt_tokens = static_cast<int>(prompt_ids.size());
  std::unique_lock<std::mutex> lock(st.mu);
  st.queued.fetch_sub(1);
  st.active.fetch_add(1);
  st.engine.reset();

  const auto t0 = Clock::now();
  std::vector<float> prefill_logits;
  const std::vector<float>* logits = nullptr;
  {
    size_t p = 0;
    while (p < prompt_ids.size()) {
      const int T = static_cast<int>(std::min<size_t>(4, prompt_ids.size() - p));
      std::vector<uint32_t> chunk(prompt_ids.begin() + p, prompt_ids.begin() + p + T);
      auto res = st.engine.forward_tokens(chunk, static_cast<int>(p), false);
      if (res[T - 1].empty()) break;
      prefill_logits = std::move(res[T - 1]);
      p += static_cast<size_t>(T);
    }
    if (!prefill_logits.empty()) logits = &prefill_logits;
  }
  const auto t1 = Clock::now();
  res.prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  if (!logits) {
    st.active.fetch_sub(1);
    return res;
  }
  std::mt19937_64 rng(p.seed ? p.seed
                             : static_cast<uint64_t>(
                                   std::chrono::high_resolution_clock::now()
                                       .time_since_epoch()
                                       .count()));
  std::vector<uint32_t> gen;
  std::vector<uint32_t> reason_ids, content_ids;
  std::string prev_reason, prev_content;
  bool in_think = p.thinking;
  bool finished_stop = false;
  int reasoning_tokens = 0;
  int pos = static_cast<int>(prompt_ids.size());
  uint32_t next = 0;
  const int room = st.cfg.ctx_size - pos;
  if (room < 1) {
    p.max_tokens = 1;
  } else if (p.max_tokens > room) {
    p.max_tokens = room;
  }

  for (int step = 0; step < p.max_tokens; ++step) {
    next = sample_token(*logits, p, rng);
    if (next == 248046 || next == 248044) {
      finished_stop = true;
      break;
    }
    gen.push_back(next);
    bool close_think = false;
    if (in_think && next == 248069) {
      in_think = false;
      close_think = true;
    } else if (in_think) {
      reason_ids.push_back(next);
      ++reasoning_tokens;
    } else {
      content_ids.push_back(next);
    }
    if (!close_think || !content_ids.empty() || !reason_ids.empty()) {
      const std::string full_r = tok_decode_join(st.tok, reason_ids);
      const std::string full_c = tok_decode_join(st.tok, content_ids);
      if (full_r.size() > prev_reason.size() && full_r.compare(0, prev_reason.size(), prev_reason) == 0) {
        const std::string delta = full_r.substr(prev_reason.size());
        prev_reason = full_r;
        if (on_delta) on_delta(true, delta);
      }
      if (full_c.size() > prev_content.size() &&
          full_c.compare(0, prev_content.size(), prev_content) == 0) {
        const std::string delta = full_c.substr(prev_content.size());
        prev_content = full_c;
        if (on_delta) on_delta(false, delta);
      }
    }
    if (step + 1 < p.max_tokens && pos < st.cfg.ctx_size) {
      logits = &st.engine.forward_token(next, pos++);
    }
  }
  const auto t2 = Clock::now();
  res.predicted_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  res.content = prev_content;
  res.reasoning = prev_reason;
  res.completion_tokens = static_cast<int>(gen.size());
  res.reasoning_tokens = reasoning_tokens;
  res.stopped = finished_stop;
  st.active.fetch_sub(1);
  return res;
}

struct MultimodalPrompt {
  bool has_images = false;
  std::vector<uint32_t> tokens;
  std::vector<std::array<int, 3>> pos3d;
  std::vector<std::vector<float>> image_embeds;  // owned storage per image
  struct EmbedRef {
    size_t token_idx;
    size_t img_idx;
    size_t tok_in_img;
  };
  std::vector<EmbedRef> embed_refs;
  int rope_delta = 0;

  std::vector<const float*> make_overrides(int out_dim) const {
    std::vector<const float*> ov(tokens.size(), nullptr);
    for (const auto& r : embed_refs) {
      ov[r.token_idx] = &image_embeds[r.img_idx][r.tok_in_img * static_cast<size_t>(out_dim)];
    }
    return ov;
  }
};

struct PromptPart {
  bool is_image = false;
  std::string text;
  std::string image_url;
};

void append_text_part(std::vector<PromptPart>& parts, const std::string& t) {
  if (t.empty()) return;
  if (!parts.empty() && !parts.back().is_image) parts.back().text += t;
  else parts.push_back({false, t, ""});
}

void append_msg_parts(const Json& msg, std::vector<PromptPart>& parts) {
  const Json* c = msg.get("content");
  if (!c) return;
  if (c->is_string()) {
    append_text_part(parts, c->as_string());
    return;
  }
  if (!c->is_array()) return;
  for (const Json& item : c->as_array()) {
    if (!item.is_object()) continue;
    const Json* ty = item.get("type");
    const std::string ts = (ty && ty->is_string()) ? ty->as_string() : "";
    if (ts == "text") {
      const Json* tv = item.get("text");
      if (tv && tv->is_string()) append_text_part(parts, tv->as_string());
    } else if (ts == "image_url") {
      const Json* iv = item.get("image_url");
      if (iv && iv->is_object()) {
        const Json* u = iv->get("url");
        if (u && u->is_string()) parts.push_back({true, "", u->as_string()});
      } else if (iv && iv->is_string()) {
        parts.push_back({true, "", iv->as_string()});
      }
    } else if (ts == "image") {
      const Json* src = item.get("source");
      if (src && src->is_object()) {
        const Json* sty = src->get("type");
        const Json* data = src->get("data");
        const Json* mt = src->get("media_type");
        if (sty && sty->is_string() && sty->as_string() == "base64" && data && data->is_string()) {
          const std::string media = (mt && mt->is_string()) ? mt->as_string() : "image/png";
          parts.push_back({true, "", "data:" + media + ";base64," + data->as_string()});
        }
      }
    }
  }
}

bool build_multimodal_prompt(ServerState& st, const std::vector<PromptPart>& parts,
                             MultimodalPrompt* out, std::string* error) {
  *out = MultimodalPrompt{};
  const Qwen4Config& cfg = st.engine.config();
  const uint32_t vs_id = static_cast<uint32_t>(cfg.vision_start_token_id);
  const uint32_t ve_id = static_cast<uint32_t>(cfg.vision_end_token_id);
  const uint32_t img_id = static_cast<uint32_t>(cfg.image_token_id);
  int cur = 0;
  for (const PromptPart& p : parts) {
    if (!p.is_image) {
      const auto toks = st.tok.encode(p.text);
      for (uint32_t tk : toks) {
        out->tokens.push_back(tk);
        out->pos3d.push_back({cur, cur, cur});
        ++cur;
      }
    } else {
      if (!st.cfg.enable_vision || !cfg.has_vision) {
        if (error) *error = "Vision is disabled or unsupported for this model";
        return false;
      }
      VisionEncoded enc;
      {
        std::lock_guard<std::mutex> lk(st.vision_mu);
        if (!st.vision.encode_url(p.image_url, &enc, error)) return false;
      }
      out->has_images = true;
      const size_t img_idx = out->image_embeds.size();
      out->image_embeds.push_back(std::move(enc.embeds));
      out->tokens.push_back(vs_id);
      out->pos3d.push_back({cur, cur, cur});
      ++cur;
      for (int r = 0; r < enc.merged_h; ++r) {
        for (int c = 0; c < enc.merged_w; ++c) {
          const size_t tidx = out->tokens.size();
          const size_t in_img = static_cast<size_t>(r * enc.merged_w + c);
          out->tokens.push_back(img_id);
          out->pos3d.push_back({cur, cur + r, cur + c});
          out->embed_refs.push_back({tidx, img_idx, in_img});
        }
      }
      cur += std::max(enc.merged_h, enc.merged_w);
      out->tokens.push_back(ve_id);
      out->pos3d.push_back({cur, cur, cur});
      ++cur;
    }
  }
  out->rope_delta = cur - static_cast<int>(out->tokens.size());
  return true;
}

struct GenJob {
  GenParams p;
  std::vector<uint32_t> prompt_ids;
  bool is_multimodal = false;
  std::vector<std::array<int, 3>> pos3d;
  std::vector<const float*> embed_overrides;
  std::shared_ptr<MultimodalPrompt> mm_owner;
  int rope_delta = 0;
  GenResult res;
  // Scheduler-owned state.
  int slot = -1;
  size_t prompt_pos = 0;
  int cached_tokens = 0;
  bool prefilling = true;
  int pos = 0;
  int max_tokens = 1;
  bool need_sample = false;
  uint32_t next_token = 0;
  bool in_think = true;
  bool finished_stop = false;
  int reasoning_tokens = 0;
  std::vector<float> logits;
  std::vector<uint32_t> gen, reason_ids, content_ids;
  std::string prev_reason, prev_content;
  std::mt19937_64 rng;
  Clock::time_point t_admit, t_prefill;
  // Request-thread observable state.
  std::mutex mu;
  std::condition_variable cv;
  struct Delta {
    bool reasoning;
    std::string text;
  };
  std::vector<Delta> deltas;
  bool done = false;
};

void job_push_delta(GenJob& j, bool reasoning, const std::string& text) {
  if (text.empty()) return;
  std::lock_guard<std::mutex> lk(j.mu);
  j.deltas.push_back({reasoning, text});
  j.cv.notify_all();
}

void job_finish(ServerState& st, GenJob& j) {
  {
    std::lock_guard<std::mutex> lk(j.mu);
    j.res.content = j.prev_content;
    j.res.reasoning = j.prev_reason;
    j.res.completion_tokens = static_cast<int>(j.gen.size());
    j.res.reasoning_tokens = j.reasoning_tokens;
    j.res.cached_tokens = j.cached_tokens;
    j.res.stopped = j.finished_stop;
    j.res.predicted_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - j.t_prefill).count();
    j.done = true;
    j.cv.notify_all();
  }
  st.active.fetch_sub(1);
}

bool job_emit_token(ServerState& st, GenJob& j, uint32_t next) {
  if (next == 248046 || next == 248044) {
    j.finished_stop = true;
    return true;
  }
  j.gen.push_back(next);
  bool close_think = false;
  if (j.in_think && next == 248069) {
    j.in_think = false;
    close_think = true;
  } else if (j.in_think) {
    j.reason_ids.push_back(next);
    ++j.reasoning_tokens;
  } else {
    j.content_ids.push_back(next);
  }
  if (!close_think || !j.content_ids.empty() || !j.reason_ids.empty()) {
    const std::string full_r = tok_decode_join(st.tok, j.reason_ids);
    const std::string full_c = tok_decode_join(st.tok, j.content_ids);
    if (full_r.size() > j.prev_reason.size() &&
        full_r.compare(0, j.prev_reason.size(), j.prev_reason) == 0) {
      const std::string delta = full_r.substr(j.prev_reason.size());
      j.prev_reason = full_r;
      job_push_delta(j, true, delta);
    }
    if (full_c.size() > j.prev_content.size() &&
        full_c.compare(0, j.prev_content.size(), j.prev_content) == 0) {
      const std::string delta = full_c.substr(j.prev_content.size());
      j.prev_content = full_c;
      job_push_delta(j, false, delta);
    }
  }
  j.next_token = next;
  j.need_sample = false;
  return static_cast<int>(j.gen.size()) >= j.max_tokens;
}

// Samples the next token from j.logits and emits deltas. Returns true when the
// job has finished (stop token or max_tokens reached).
bool job_sample(ServerState& st, GenJob& j) {
  const uint32_t next = sample_token(j.logits, j.p, j.rng);
  return job_emit_token(st, j, next);
}

// Scheduler thread: admits waiting requests into the slot pool, prefills prompts
// in 4-token chunks and runs one batched decode step per loop.
void scheduler_loop(ServerState* st) {
  Qwen4Engine& eng = st->engine;
  auto drop = [&](const std::shared_ptr<GenJob>& j) {
    st->active_jobs.erase(std::remove(st->active_jobs.begin(), st->active_jobs.end(), j),
                          st->active_jobs.end());
  };
  for (;;) {
    if (MetalContext::thermal_state() >= 2) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      continue;
    }
    std::shared_ptr<GenJob> prefill_job;
    std::vector<std::shared_ptr<GenJob>> work;
    {
      std::unique_lock<std::mutex> lk(st->qmu);
      const int nslots = eng.batch_slots();
      const int sctx = eng.slot_context();
      while (!st->waiting.empty()) {
        std::vector<bool> used(static_cast<size_t>(nslots > 0 ? nslots : 1), false);
        for (auto& j : st->active_jobs)
          if (j->slot >= 0 && j->slot < nslots) used[static_cast<size_t>(j->slot)] = true;
        int free_slot = -1;
        for (int s = 0; s < nslots; ++s)
          if (!used[static_cast<size_t>(s)]) {
            free_slot = s;
            break;
          }
        if (free_slot < 0) break;
        auto job = st->waiting.front();
        st->waiting.pop_front();
        st->queued.fetch_sub(1);
        st->active.fetch_add(1);
        job->slot = free_slot;
        job->t_admit = Clock::now();
        job->t_prefill = job->t_admit;
        eng.slot_reset(free_slot);
        eng.set_slot_rope_delta(free_slot, job->rope_delta);
        if (!job->is_multimodal && st->cfg.dspark && eng.has_mtp() && st->active_jobs.empty() &&
            job->p.temperature == 0.0) {
          eng.set_mtp_track_slot(free_slot);
        } else if (!st->active_jobs.empty() || job->is_multimodal) {
          eng.set_mtp_track_slot(-1);
        }
        job->in_think = job->p.thinking;
        job->rng.seed(job->p.seed
                          ? job->p.seed
                          : static_cast<uint64_t>(std::chrono::high_resolution_clock::now()
                                                      .time_since_epoch()
                                                      .count()));
        const int L = static_cast<int>(job->prompt_ids.size());
        int room = sctx - L;
        int max_tok = job->p.max_tokens;
        if (room < 1) {
          room = 1;
          max_tok = 1;
        }
        if (max_tok > room) max_tok = room;
        job->max_tokens = max_tok;
        job->res.prompt_tokens = L;
        // SSD prefix cache: longest-prefix hydration (skip for multimodal jobs).
        if (st->cache_open && !job->is_multimodal && !job->prompt_ids.empty()) {
          SsdCache::LookupHit hit;
          if (st->cache.find_best_prefix(job->prompt_ids, 0, 0, &hit) &&
              hit.prefix_tokens > 0 &&
              hit.prefix_tokens <= job->prompt_ids.size() &&
              hit.prefix_tokens <= static_cast<uint32_t>(sctx)) {
            Entry ce;
            if (st->cache.get(hit.offset, &ce)) {
              const int ipos = eng.import_slot_state(free_slot, ce.f_u8_a);
              if (ipos > 0 && static_cast<size_t>(ipos) <= job->prompt_ids.size()) {
                job->prompt_pos = static_cast<size_t>(ipos);
                job->pos = ipos;
                job->cached_tokens = ipos;
                job->res.cached_tokens = ipos;
                if (static_cast<size_t>(ipos) == job->prompt_ids.size() && !ce.f_u8_b.empty()) {
                  job->logits.resize(ce.f_u8_b.size() / sizeof(float));
                  std::memcpy(job->logits.data(), ce.f_u8_b.data(), ce.f_u8_b.size());
                  job->prefilling = false;
                  job->need_sample = true;
                  job->t_prefill = Clock::now();
                  job->res.prompt_ms =
                      std::chrono::duration<double, std::milli>(job->t_prefill - job->t_admit)
                          .count();
                }
              }
            }
          }
        }
        st->active_jobs.push_back(job);
      }
      for (auto& j : st->active_jobs) {
        if (j->prefilling) {
          prefill_job = j;
          break;
        }
      }
      for (auto& j : st->active_jobs) {
        if (!j->prefilling && j->need_sample) work.push_back(j);
      }
      if (st->active_jobs.empty() && st->waiting.empty()) {
        if (st->sched_stop) break;
        st->qcv.wait_for(lk, std::chrono::seconds(30));
        if (st->active_jobs.empty() && st->waiting.empty()) {
          // Idle release: drop cached KV/state and vision weights to free GPU/RAM.
          eng.reset();
          eng.release_idle_slots();
          std::lock_guard<std::mutex> vlk(st->vision_mu);
          st->vision.release();
        }
        continue;
      }
    }
    // (a) one prefill chunk (up to 8 tokens) for the first job still prefilling.
    if (prefill_job) {
      const size_t take = std::min<size_t>(8, prefill_job->prompt_ids.size() - prefill_job->prompt_pos);
      std::vector<uint32_t> chunk(prefill_job->prompt_ids.begin() + prefill_job->prompt_pos,
                                  prefill_job->prompt_ids.begin() + prefill_job->prompt_pos + take);
      const bool is_last_chunk =
          (prefill_job->prompt_pos + take >= prefill_job->prompt_ids.size());
      bool pf_ok = false;
      std::vector<float> lg;
      if (prefill_job->is_multimodal) {
        std::vector<std::array<int, 3>> cp(
            prefill_job->pos3d.begin() + prefill_job->prompt_pos,
            prefill_job->pos3d.begin() + prefill_job->prompt_pos + take);
        std::vector<const float*> ce(
            prefill_job->embed_overrides.begin() + prefill_job->prompt_pos,
            prefill_job->embed_overrides.begin() + prefill_job->prompt_pos + take);
        lg = eng.slot_prefill_multimodal(prefill_job->slot, chunk, cp, ce, is_last_chunk, &pf_ok);
      } else {
        lg = eng.slot_prefill(prefill_job->slot, chunk, is_last_chunk, &pf_ok);
      }
      if (!pf_ok || (is_last_chunk && lg.empty())) {
        job_finish(*st, *prefill_job);
        drop(prefill_job);
      } else {
        prefill_job->prompt_pos += take;
        if (is_last_chunk) {
          prefill_job->prefilling = false;
          prefill_job->logits = std::move(lg);
          prefill_job->need_sample = true;
          prefill_job->pos = static_cast<int>(prefill_job->prompt_ids.size());
          prefill_job->t_prefill = Clock::now();
          prefill_job->res.prompt_ms =
              std::chrono::duration<double, std::milli>(prefill_job->t_prefill - prefill_job->t_admit)
                  .count();
          if (st->cache_open && !prefill_job->is_multimodal) {
            SsdCache::LookupHit hit;
            const bool exists = st->cache.find_best_prefix(prefill_job->prompt_ids, 0, 0, &hit) &&
                                hit.prefix_tokens == hit.token_count &&
                                hit.prefix_tokens == (uint32_t)prefill_job->prompt_ids.size();
            if (!exists) {
              Entry ce;
              ce.tokens = prefill_job->prompt_ids;
              ce.field2 = 0;
              ce.flags = 0;
              auto state = eng.export_slot_state(prefill_job->slot);
              ce.f_u8_a.assign(state.begin(), state.end());
              const auto& lgvec = prefill_job->logits;
              ce.f_u8_b.assign(
                  reinterpret_cast<const uint8_t*>(lgvec.data()),
                  reinterpret_cast<const uint8_t*>(lgvec.data()) + lgvec.size() * sizeof(float));
              st->cache.put(ce);
            }
          }
        }
      }
    }
    // (b) speculative MTP step for single greedy job (--dspark), or batched decode step.
    if (!work.empty()) {
      if (work.size() == 1 && st->active_jobs.size() == 1 && st->cfg.dspark && eng.has_mtp() &&
          work[0]->p.temperature == 0.0 && work[0]->pos < 4096 &&
          work[0]->max_tokens - static_cast<int>(work[0]->gen.size()) >= 2 &&
          work[0]->slot == eng.mtp_tracked_slot()) {
        auto j = work[0];
        std::vector<float> next_lg;
        auto committed = eng.slot_spec_step(j->slot, j->logits, 2, next_lg);
        if (!committed.empty() && !next_lg.empty()) {
          bool fin = false;
          for (uint32_t tk : committed) {
            if (job_emit_token(*st, *j, tk)) {
              fin = true;
              break;
            }
          }
          if (fin) {
            job_finish(*st, *j);
            drop(j);
          } else {
            j->logits = std::move(next_lg);
            j->need_sample = true;
            j->pos = eng.slot_position(j->slot);
          }
          continue;
        }
      }
      std::vector<int> slots;
      std::vector<uint32_t> toks;
      std::vector<std::shared_ptr<GenJob>> steppers;
      for (auto& j : work) {
        bool fin = job_sample(*st, *j);
        if (fin) {
          job_finish(*st, *j);
          drop(j);
          continue;
        }
        slots.push_back(j->slot);
        toks.push_back(j->next_token);
        steppers.push_back(j);
      }
      for (size_t off = 0; off < slots.size(); off += 8) {
        const size_t n = std::min<size_t>(8, slots.size() - off);
        std::vector<int> ms(slots.begin() + off, slots.begin() + off + n);
        std::vector<uint32_t> mt(toks.begin() + off, toks.begin() + off + n);
        auto res = eng.slot_step(ms, mt);
        for (size_t i = 0; i < n; ++i) {
          auto& j = steppers[off + i];
          if (i >= res.size() || res[i].empty()) {
            j->res.stopped = false;
            j->res.prompt_tokens = static_cast<int>(j->prompt_ids.size());
            job_finish(*st, *j);
            drop(j);
            continue;
          }
          j->logits = std::move(res[i]);
          j->need_sample = true;
          j->pos += 1;
        }
      }
    }
  }
}

GenResult run_generate_batched(ServerState& st, const std::vector<uint32_t>& prompt_ids,
                               GenParams p, const DeltaFn& on_delta) {
  auto job = std::make_shared<GenJob>();
  job->p = p;
  job->prompt_ids = prompt_ids;
  job->res.prompt_tokens = static_cast<int>(prompt_ids.size());
  {
    std::lock_guard<std::mutex> lk(st.qmu);
    st.waiting.push_back(job);
    st.qcv.notify_all();
  }
  for (;;) {
    std::vector<GenJob::Delta> deltas;
    bool done = false;
    {
      std::unique_lock<std::mutex> lk(job->mu);
      job->cv.wait(lk, [&] { return job->done || !job->deltas.empty(); });
      deltas.swap(job->deltas);
      done = job->done;
    }
    for (auto& d : deltas)
      if (on_delta) on_delta(d.reasoning, d.text);
    if (done) break;
  }
  return job->res;
}

GenResult run_generate_multimodal(ServerState& st, std::shared_ptr<MultimodalPrompt> mm,
                                  GenParams p, const DeltaFn& on_delta) {
  auto job = std::make_shared<GenJob>();
  job->p = p;
  job->prompt_ids = mm->tokens;
  job->is_multimodal = true;
  job->pos3d = mm->pos3d;
  job->embed_overrides = mm->make_overrides(st.engine.config().hidden_size);
  job->mm_owner = mm;
  job->rope_delta = mm->rope_delta;
  job->res.prompt_tokens = static_cast<int>(mm->tokens.size());
  {
    std::lock_guard<std::mutex> lk(st.qmu);
    st.waiting.push_back(job);
    st.qcv.notify_all();
  }
  for (;;) {
    std::vector<GenJob::Delta> deltas;
    bool done = false;
    {
      std::unique_lock<std::mutex> lk(job->mu);
      job->cv.wait(lk, [&] { return job->done || !job->deltas.empty(); });
      deltas.swap(job->deltas);
      done = job->done;
    }
    for (auto& d : deltas)
      if (on_delta) on_delta(d.reasoning, d.text);
    if (done) break;
  }
  return job->res;
}

GenResult run_generate(ServerState& st, const std::vector<uint32_t>& prompt_ids, GenParams p,
                       const DeltaFn& on_delta) {
  if (st.batched) return run_generate_batched(st, prompt_ids, p, on_delta);
  return run_generate_single(st, prompt_ids, p, on_delta);
}

std::string tok_decode_join(const Tokenizer& tok, const std::vector<uint32_t>& ids) {
  if (ids.empty()) return "";
  return tok.decode(ids, true);
}

std::string usage_json(const GenResult& r) {
  std::string s = "{\"prompt_tokens\":" + std::to_string(r.prompt_tokens) +
                  ",\"completion_tokens\":" + std::to_string(r.completion_tokens) +
                  ",\"total_tokens\":" + std::to_string(r.prompt_tokens + r.completion_tokens) +
                  ",\"completion_tokens_details\":{\"reasoning_tokens\":" +
                  std::to_string(r.reasoning_tokens) +
                  "},\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(r.cached_tokens) + "}}";
  return s;
}

std::string timings_json(const GenResult& r) {
  const double pps = r.prompt_ms > 0 ? r.prompt_tokens / r.prompt_ms * 1000.0 : 0.0;
  const double dps = r.predicted_ms > 0 ? r.completion_tokens / r.predicted_ms * 1000.0 : 0.0;
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "{\"prompt_ms\":%.3f,\"predicted_ms\":%.3f,\"prompt_per_second\":%.2f,"
                "\"predicted_per_second\":%.2f}",
                r.prompt_ms, r.predicted_ms, pps, dps);
  return buf;
}

uint64_t now_sec() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

struct HttpRequest {
  std::string method, path, body;
};

bool read_request(int fd, HttpRequest* req) {
  std::string buf;
  char tmp[4096];
  size_t header_end = std::string::npos;
  while (header_end == std::string::npos) {
    const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) return false;
    buf.append(tmp, static_cast<size_t>(n));
    header_end = buf.find("\r\n\r\n");
    if (buf.size() > (1 << 20)) return false;
  }
  const std::string head = buf.substr(0, header_end);
  size_t pos = 0;
  const size_t line_end = head.find("\r\n");
  const std::string first = head.substr(0, line_end);
  const size_t sp1 = first.find(' ');
  const size_t sp2 = first.find(' ', sp1 == std::string::npos ? 0 : sp1 + 1);
  if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
  req->method = first.substr(0, sp1);
  req->path = first.substr(sp1 + 1, sp2 - sp1 - 1);
  const size_t q = req->path.find('?');
  if (q != std::string::npos) req->path = req->path.substr(0, q);

  size_t content_length = 0;
  pos = line_end + 2;
  while (pos < head.size()) {
    const size_t eol = head.find("\r\n", pos);
    const std::string line = head.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
    const size_t colon = line.find(':');
    if (colon != std::string::npos) {
      std::string key = line.substr(0, colon);
      std::transform(key.begin(), key.end(), key.begin(),
                     [](unsigned char c) { return std::tolower(c); });
      if (key == "content-length") content_length = std::strtoull(line.c_str() + colon + 1, nullptr, 10);
    }
    if (eol == std::string::npos) break;
    pos = eol + 2;
  }
  if (content_length > (64u << 20)) return false;
  req->body = buf.substr(header_end + 4);
  while (req->body.size() < content_length) {
    const ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), content_length - req->body.size()), 0);
    if (n <= 0) break;
    req->body.append(tmp, static_cast<size_t>(n));
  }
  return true;
}

std::string json_error(const std::string& msg) {
  return "{\"error\":{\"message\":" + json_escape(msg) + ",\"type\":\"invalid_request_error\"}}";
}

void handle_chat_completions(int fd, ServerState& st, const HttpRequest& req) {
  Json body;
  std::string jerr;
  if (!Json::parse(req.body, &body, &jerr) || !body.is_object()) {
    send_http(fd, 400, "Bad Request", "application/json", json_error("invalid JSON: " + jerr));
    return;
  }
  bool thinking = true;
  if (const Json* re = body.get("reasoning_effort"); re && re->is_string()) {
    if (re->as_string() == "none" || re->as_string() == "off") thinking = false;
  }
  if (body.has("enable_thinking")) thinking = get_bool_field(body, "enable_thinking", thinking);
  if (body.has("thinking")) thinking = get_bool_field(body, "thinking", thinking);
  if (const Json* ct = body.get("chat_template_kwargs"); ct && ct->is_object()) {
    if (ct->has("enable_thinking")) thinking = get_bool_field(*ct, "enable_thinking", thinking);
    if (ct->has("thinking")) thinking = get_bool_field(*ct, "thinking", thinking);
  }
  std::vector<PromptPart> parts;
  const Json* msgs = body.get("messages");
  if (msgs && msgs->is_array()) {
    std::vector<PromptPart> sys_parts;
    for (const Json& m : msgs->as_array()) {
      if (!m.is_object()) continue;
      const Json* role = m.get("role");
      if (role && role->is_string() && role->as_string() == "system") {
        append_msg_parts(m, sys_parts);
      }
    }
    if (!sys_parts.empty()) {
      append_text_part(parts, "<|im_start|>system\n");
      for (const auto& sp : sys_parts) parts.push_back(sp);
      append_text_part(parts, "<|im_end|>\n");
    }
    for (const Json& m : msgs->as_array()) {
      if (!m.is_object()) continue;
      const Json* role = m.get("role");
      if (!role || !role->is_string()) continue;
      const std::string r = role->as_string();
      if (r == "system") continue;
      if (r == "tool" || r == "function") {
        append_text_part(parts, "<|im_start|>user\n<tool_response>\n");
        append_msg_parts(m, parts);
        append_text_part(parts, "\n</tool_response><|im_end|>\n");
      } else {
        append_text_part(parts, "<|im_start|>" + r + "\n");
        append_msg_parts(m, parts);
        append_text_part(parts, "<|im_end|>\n");
      }
    }
  }
  append_text_part(parts, "<|im_start|>assistant\n");
  append_text_part(parts, thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
  bool has_img = false;
  for (const auto& pt : parts) if (pt.is_image) has_img = true;
  std::shared_ptr<MultimodalPrompt> mm;
  std::vector<uint32_t> ids;
  if (has_img) {
    mm = std::make_shared<MultimodalPrompt>();
    std::string verr;
    if (!build_multimodal_prompt(st, parts, mm.get(), &verr)) {
      send_http(fd, 400, "Bad Request", "application/json", json_error(verr));
      return;
    }
    ids = mm->tokens;
  } else {
    const std::string prompt = build_chat_prompt(body, &thinking);
    ids = st.tok.encode(prompt);
  }
  if (ids.empty()) {
    send_http(fd, 400, "Bad Request", "application/json", json_error("empty prompt"));
    return;
  }
  if (static_cast<int>(ids.size()) > (st.batched ? st.engine.slot_context() : st.cfg.ctx_size)) {
    send_http(fd, 400, "Bad Request", "application/json",
              json_error("prompt longer than ctx-size"));
    return;
  }
  GenParams p;
  p.thinking = thinking;
  if (const Json* v = body.get("max_tokens"); v && v->is_number())
    p.max_tokens = static_cast<int>(v->as_int(256));
  else if (const Json* v2 = body.get("max_completion_tokens"); v2 && v2->is_number())
    p.max_tokens = static_cast<int>(v2->as_int(256));
  if (p.max_tokens <= 0) p.max_tokens = 256;
  if (const Json* v = body.get("temperature"); v && v->is_number()) p.temperature = v->as_double(0.0);
  if (const Json* v = body.get("top_p"); v && v->is_number()) p.top_p = v->as_double(1.0);
  if (const Json* v = body.get("top_k"); v && v->is_number()) p.top_k = static_cast<int>(v->as_int(0));
  if (const Json* v = body.get("seed"); v && v->is_number()) p.seed = v->as_u64(0);
  bool stream = get_bool_field(body, "stream", false);
  bool include_usage = false;
  if (const Json* so = body.get("stream_options"); so && so->is_object())
    include_usage = get_bool_field(*so, "include_usage", false);
  std::string model = st.cfg.model_name;
  if (const Json* mv = body.get("model"); mv && mv->is_string()) model = mv->as_string();
  const uint64_t id_num = st.next_id.fetch_add(1);
  const uint64_t created = now_sec();
  const std::string id = "chatcmpl-" + std::to_string(id_num);

  st.queued.fetch_add(1);
  if (stream) {
    send_sse_headers(fd);
    std::string first_chunk = "{\"id\":" + json_escape(id) +
                              ",\"object\":\"chat.completion.chunk\",\"created\":" +
                              std::to_string(created) + ",\"model\":" + json_escape(model) +
                              ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},"
                              "\"finish_reason\":null}]}";
    send_sse(fd, first_chunk);
    DeltaFn on_delta = [&](bool is_reason, const std::string& delta) {
      if (delta.empty()) return;
      const char* key = is_reason ? "reasoning_content" : "content";
      const std::string chunk = "{\"id\":" + json_escape(id) +
                                ",\"object\":\"chat.completion.chunk\",\"created\":" +
                                std::to_string(created) + ",\"model\":" + json_escape(model) +
                                ",\"choices\":[{\"index\":0,\"delta\":{\"" + key + "\":" +
                                json_escape(delta) + "},\"finish_reason\":null}]}";
      send_sse(fd, chunk);
    };
    const GenResult r = has_img ? run_generate_multimodal(st, mm, p, on_delta)
                                : run_generate(st, ids, p, on_delta);
    const std::string reason = r.stopped ? "stop" : "length";
    const std::string fin = "{\"id\":" + json_escape(id) +
                            ",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created) + ",\"model\":" + json_escape(model) +
                            ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" +
                            reason + "\"}]}";
    send_sse(fd, fin);
    if (include_usage) {
      const std::string usage = "{\"id\":" + json_escape(id) +
                                ",\"object\":\"chat.completion.chunk\",\"created\":" +
                                std::to_string(created) + ",\"model\":" + json_escape(model) +
                                ",\"choices\":[],\"usage\":" + usage_json(r) +
                                ",\"timings\":" + timings_json(r) + "}";
      send_sse(fd, usage);
    }
    send_sse(fd, "[DONE]");
  } else {
    const GenResult r = has_img ? run_generate_multimodal(st, mm, p, nullptr)
                                : run_generate(st, ids, p, nullptr);
    const std::string reason = r.stopped ? "stop" : "length";
    std::string msg = "{\"role\":\"assistant\",\"content\":" + json_escape(r.content);
    if (!r.reasoning.empty())
      msg += ",\"reasoning_content\":" + json_escape(r.reasoning);
    msg += "}";
    const std::string out = "{\"id\":" + json_escape(id) +
                            ",\"object\":\"chat.completion\",\"created\":" +
                            std::to_string(created) + ",\"model\":" + json_escape(model) +
                            ",\"choices\":[{\"index\":0,\"message\":" + msg +
                            ",\"finish_reason\":\"" + reason + "\"}],\"usage\":" +
                            usage_json(r) + ",\"timings\":" + timings_json(r) + "}";
    send_http(fd, 200, "OK", "application/json", out);
  }
}

void handle_completions(int fd, ServerState& st, const HttpRequest& req) {
  Json body;
  std::string jerr;
  if (!Json::parse(req.body, &body, &jerr) || !body.is_object()) {
    send_http(fd, 400, "Bad Request", "application/json", json_error("invalid JSON: " + jerr));
    return;
  }
  std::string prompt;
  const Json* pv = body.get("prompt");
  if (pv && pv->is_string()) prompt = pv->as_string();
  else if (pv && pv->is_array() && !pv->as_array().empty() && pv->as_array()[0].is_string())
    prompt = pv->as_array()[0].as_string();
  const std::vector<uint32_t> ids = st.tok.encode(prompt);
  if (ids.empty()) {
    send_http(fd, 400, "Bad Request", "application/json", json_error("empty prompt"));
    return;
  }
  if (static_cast<int>(ids.size()) > (st.batched ? st.engine.slot_context() : st.cfg.ctx_size)) {
    send_http(fd, 400, "Bad Request", "application/json", json_error("prompt longer than ctx-size"));
    return;
  }
  GenParams p;
  p.thinking = false;
  p.max_tokens = 256;
  if (const Json* v = body.get("max_tokens"); v && v->is_number())
    p.max_tokens = static_cast<int>(v->as_int(256));
  if (const Json* v = body.get("temperature"); v && v->is_number()) p.temperature = v->as_double(0.0);
  if (const Json* v = body.get("top_p"); v && v->is_number()) p.top_p = v->as_double(1.0);
  if (const Json* v = body.get("top_k"); v && v->is_number()) p.top_k = static_cast<int>(v->as_int(0));
  if (const Json* v = body.get("seed"); v && v->is_number()) p.seed = v->as_u64(0);
  bool stream = get_bool_field(body, "stream", false);
  bool include_usage = false;
  if (const Json* so = body.get("stream_options"); so && so->is_object())
    include_usage = get_bool_field(*so, "include_usage", false);
  std::string model = st.cfg.model_name;
  if (const Json* mv = body.get("model"); mv && mv->is_string()) model = mv->as_string();
  const uint64_t id_num = st.next_id.fetch_add(1);
  const uint64_t created = now_sec();
  const std::string id = "cmpl-" + std::to_string(id_num);
  st.queued.fetch_add(1);
  if (stream) {
    send_sse_headers(fd);
    DeltaFn on_delta = [&](bool, const std::string& delta) {
      if (delta.empty()) return;
      const std::string chunk = "{\"id\":" + json_escape(id) +
                                ",\"object\":\"text_completion\",\"created\":" +
                                std::to_string(created) + ",\"model\":" + json_escape(model) +
                                ",\"choices\":[{\"index\":0,\"text\":" + json_escape(delta) +
                                ",\"finish_reason\":null}]}";
      send_sse(fd, chunk);
    };
    const GenResult r = run_generate(st, ids, p, on_delta);
    const std::string fin = "{\"id\":" + json_escape(id) +
                            ",\"object\":\"text_completion\",\"created\":" +
                            std::to_string(created) + ",\"model\":" + json_escape(model) +
                            ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" +
                            (r.stopped ? "stop" : "length") + "\"}]}";
    send_sse(fd, fin);
    if (include_usage) {
      const std::string usage = "{\"id\":" + json_escape(id) +
                                ",\"object\":\"text_completion\",\"created\":" +
                                std::to_string(created) + ",\"model\":" + json_escape(model) +
                                ",\"choices\":[],\"usage\":" + usage_json(r) +
                                ",\"timings\":" + timings_json(r) + "}";
      send_sse(fd, usage);
    }
    send_sse(fd, "[DONE]");
  } else {
    const GenResult r = run_generate(st, ids, p, nullptr);
    const std::string out = "{\"id\":" + json_escape(id) +
                            ",\"object\":\"text_completion\",\"created\":" +
                            std::to_string(created) + ",\"model\":" + json_escape(model) +
                            ",\"choices\":[{\"index\":0,\"text\":" + json_escape(r.content) +
                            ",\"finish_reason\":\"" + (r.stopped ? "stop" : "length") +
                            "\"}],\"usage\":" + usage_json(r) + ",\"timings\":" +
                            timings_json(r) + "}";
    send_http(fd, 200, "OK", "application/json", out);
  }
}

void handle_messages(int fd, ServerState& st, const HttpRequest& req) {
  Json body;
  std::string jerr;
  if (!Json::parse(req.body, &body, &jerr) || !body.is_object()) {
    send_http(fd, 400, "Bad Request", "application/json",
              "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":" +
                  json_escape("invalid JSON: " + jerr) + "}}");
    return;
  }
  // Anthropic messages -> Qwen chat prompt (supports base64 image blocks)
  std::vector<PromptPart> parts;
  if (const Json* sys = body.get("system"); sys && sys->is_string() && !sys->as_string().empty())
    append_text_part(parts, "<|im_start|>system\n" + sys->as_string() + "<|im_end|>\n");
  bool thinking = true;
  if (const Json* th = body.get("thinking"); th && th->is_object()) {
    const Json* tt = th->get("type");
    if (tt && tt->is_string() && tt->as_string() == "disabled") thinking = false;
  }
  if (const Json* msgs = body.get("messages"); msgs && msgs->is_array()) {
    for (const Json& m : msgs->as_array()) {
      if (!m.is_object()) continue;
      const Json* role = m.get("role");
      const std::string r = (role && role->is_string()) ? role->as_string() : "user";
      append_text_part(parts, "<|im_start|>" + r + "\n");
      append_msg_parts(m, parts);
      append_text_part(parts, "<|im_end|>\n");
    }
  }
  append_text_part(parts, "<|im_start|>assistant\n");
  append_text_part(parts, thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
  bool has_img = false;
  for (const auto& pt : parts) if (pt.is_image) has_img = true;
  std::shared_ptr<MultimodalPrompt> mm;
  std::vector<uint32_t> ids;
  if (has_img) {
    mm = std::make_shared<MultimodalPrompt>();
    std::string verr;
    if (!build_multimodal_prompt(st, parts, mm.get(), &verr)) {
      send_http(fd, 400, "Bad Request", "application/json",
                "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":" +
                    json_escape(verr) + "}}");
      return;
    }
    ids = mm->tokens;
  } else {
    std::string flat;
    for (const auto& pt : parts) flat += pt.text;
    ids = st.tok.encode(flat);
  }
  if (ids.empty() || static_cast<int>(ids.size()) > (st.batched ? st.engine.slot_context() : st.cfg.ctx_size)) {
    send_http(fd, 400, "Bad Request", "application/json",
              "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"bad prompt\"}}");
    return;
  }
  GenParams p;
  p.thinking = thinking;
  p.max_tokens = 256;
  if (const Json* v = body.get("max_tokens"); v && v->is_number())
    p.max_tokens = static_cast<int>(v->as_int(256));
  if (const Json* v = body.get("temperature"); v && v->is_number()) p.temperature = v->as_double(0.0);
  std::string model = st.cfg.model_name;
  if (const Json* mv = body.get("model"); mv && mv->is_string()) model = mv->as_string();
  bool stream = get_bool_field(body, "stream", false);
  const uint64_t msg_num = st.next_id.fetch_add(1);
  st.queued.fetch_add(1);
  if (stream) {
    send_sse_headers(fd);
    // Anthropic SSE: message_start, content_block_delta...
    const std::string start =
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_" +
        std::to_string(msg_num) +
        "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":" + json_escape(model) +
        ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
        std::to_string(ids.size()) + ",\"output_tokens\":0}}}\n\n";
    send_all(fd, start.data(), start.size());
    const std::string cbs =
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,"
        "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
    send_all(fd, cbs.data(), cbs.size());
    DeltaFn on_delta = [&](bool is_reason, const std::string& delta) {
      if (delta.empty()) return;
      (void)is_reason;
      const std::string ev =
          "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,"
          "\"delta\":{\"type\":\"text_delta\",\"text\":" + json_escape(delta) + "}}\n\n";
      send_all(fd, ev.data(), ev.size());
    };
    const GenResult r = has_img ? run_generate_multimodal(st, mm, p, on_delta)
                                : run_generate(st, ids, p, on_delta);
    const std::string stop = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{"
                             "\"stop_reason\":\"" +
                             std::string(r.stopped ? "end_turn" : "max_tokens") +
                             "\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":" +
                             std::to_string(r.completion_tokens) + "}}\n\n";
    send_all(fd, stop.data(), stop.size());
    send_all(fd, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n", 46);
  } else {
    const GenResult r = has_img ? run_generate_multimodal(st, mm, p, nullptr)
                                : run_generate(st, ids, p, nullptr);
    std::string content = "{\"type\":\"text\",\"text\":" + json_escape(r.content) + "}";
    const std::string out =
        "{\"id\":\"msg_" + std::to_string(msg_num) +
        "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":" + json_escape(model) +
        ",\"content\":[" + content + "],\"stop_reason\":\"" +
        (r.stopped ? "end_turn" : "max_tokens") +
        "\",\"stop_sequence\":null,\"usage\":{\"input_tokens\":" + std::to_string(r.prompt_tokens) +
        ",\"output_tokens\":" + std::to_string(r.completion_tokens) + "}}";
    send_http(fd, 200, "OK", "application/json", out);
  }
}

void handle_client(int fd, ServerState* st) {
  HttpRequest req;
  if (!read_request(fd, &req)) {
    ::close(fd);
    return;
  }
  if (req.method == "GET" && req.path == "/health") {
    const std::string out =
        "{\"status\":\"ok\",\"engine\":" + json_escape(st->cfg.engine_name) +
        ",\"model\":" + json_escape(st->cfg.model_name) + ",\"device\":" +
        json_escape(st->device) + ",\"max_ctx\":" + std::to_string(st->cfg.ctx_size) +
        ",\"max_batch_slots\":" +
        std::to_string(st->batched ? st->engine.batch_slots() : st->cfg.max_concurrent) +
        ",\"kv_quant\":" + json_escape(st->engine.kv_quant().empty() && st->cfg.ctx_size > 65536
                                           ? "tq4-h32"
                                           : (st->engine.kv_quant().empty() ? "f32"
                                                                            : st->engine.kv_quant())) +
        ",\"dspark\":" + (st->cfg.dspark && st->engine.has_mtp() ? "true" : "false") +
        ",\"vision\":" + (st->cfg.enable_vision && st->engine.config().has_vision ? "true" : "false") +
        ",\"active_streams\":" + std::to_string(st->active.load()) +
        ",\"queued_requests\":" + std::to_string(st->queued.load() > 0 ? st->queued.load() - 0 : 0) +
        "}";
    send_http(fd, 200, "OK", "application/json", out);
  } else if (req.method == "GET" && req.path == "/v1/models") {
    const std::string out = "{\"object\":\"list\",\"data\":[{\"id\":" +
                            json_escape(st->cfg.model_name) +
                            ",\"object\":\"model\",\"created\":" + std::to_string(now_sec()) +
                            ",\"owned_by\":\"local\"}]}";
    send_http(fd, 200, "OK", "application/json", out);
  } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
    handle_chat_completions(fd, *st, req);
  } else if (req.method == "POST" && req.path == "/v1/completions") {
    handle_completions(fd, *st, req);
  } else if (req.method == "POST" && req.path == "/v1/messages") {
    handle_messages(fd, *st, req);
  } else if (req.method == "POST" && req.path == "/v1/messages/count_tokens") {
    Json body;
    std::string jerr;
    size_t count = 0;
    if (Json::parse(req.body, &body, &jerr) && body.is_object()) {
      std::string text;
      if (const Json* sys = body.get("system"); sys && sys->is_string()) text += sys->as_string();
      if (const Json* msgs = body.get("messages"); msgs && msgs->is_array())
        for (const Json& m : msgs->as_array()) text += msg_text(m);
      count = st->tok.encode(text).size();
    }
    send_http(fd, 200, "OK", "application/json",
              "{\"input_tokens\":" + std::to_string(count) + "}");
  } else {
    send_http(fd, 404, "Not Found", "application/json",
              json_error("unknown endpoint: " + req.method + " " + req.path));
  }
  ::close(fd);
}

}  // namespace

int serve(const ServerConfig& cfg, std::string* error) {
  ServerState st;
  st.cfg = cfg;
  std::string err;
  if (!st.tok.load(cfg.model_dir, &err)) {
    if (error) *error = "tokenizer: " + err;
    return 1;
  }
  if (!st.engine.load(cfg.model_dir, &err)) {
    if (error) *error = "engine: " + err;
    return 1;
  }
  st.engine.set_ctx(cfg.ctx_size);
  if (cfg.use_metal) {
    st.engine.set_pool_slots(std::max(cfg.batch_slots, cfg.max_concurrent));
    if (!cfg.kv_quant.empty()) st.engine.set_kv_quant(cfg.kv_quant);
    if (!st.engine.set_metal(true, &err)) {
      if (error) *error = "metal: " + err;
      return 1;
    }
  }
  st.batched = st.engine.batch_slots() > 0;
  if (cfg.enable_vision && st.engine.config().has_vision) {
    st.vision.configure(cfg.model_dir, st.engine.config().vision);
  }
  if (!cfg.dflash2_dir.empty()) {
    std::fprintf(stderr,
                 "[botdev-port] --dflash2 %s noted (external DFlash2 drafter not loaded; using native MTP=%d)\n",
                 cfg.dflash2_dir.c_str(), (cfg.dspark && st.engine.has_mtp()) ? 1 : 0);
  }
  if (!cfg.prefix_cache_dir.empty()) {
    uint64_t cap = 1ULL << 30;
    uint64_t gen = 0;
    const std::string ipath = cfg.prefix_cache_dir + "/botdev_kv_index.bin";
    FILE* fp = std::fopen(ipath.c_str(), "rb");
    if (fp) {
      uint8_t raw[0x30];
      if (std::fread(raw, 0x30, 1, fp) == 1) {
        auto gu32 = [&](size_t o) {
          return (uint32_t)raw[o] | ((uint32_t)raw[o + 1] << 8) | ((uint32_t)raw[o + 2] << 16) |
                 ((uint32_t)raw[o + 3] << 24);
        };
        auto gu64 = [&](size_t o) {
          uint64_t v = 0;
          for (int i = 0; i < 8; i++) v |= (uint64_t)raw[o + i] << (8 * i);
          return v;
        };
        if (gu32(0) == kCseaMagic && gu32(4) == kCseaVersion) {
          gen = gu64(8);
          uint64_t c = gu64(16);
          if (c > 0) cap = c;
        }
      }
      std::fclose(fp);
    }
    if (st.cache.open(cfg.prefix_cache_dir, cap, gen)) st.cache_open = true;
  }
  {
    MetalContext mc;
    st.device = mc.ok() ? mc.device_name() : "cpu";
  }
  st.tok.encode("hello");  // warm tokenizer structures
  // Warm up the kernels with one tiny forward so the first request has no compile cost.
  st.engine.forward_token(st.tok.encode("hello")[0], 0);
  st.engine.reset();
  if (st.batched) {
    // Warm the pool path (slot state + batch kernels) too.
    st.engine.slot_prefill(0, {st.tok.encode("hello")[0]});
    st.engine.slot_reset(0);
    st.sched = std::thread([&st]() { scheduler_loop(&st); });
  }

  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    if (error) *error = "socket() failed";
    return 1;
  }
  int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
  if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
    if (error) *error = "invalid host: " + cfg.host;
    ::close(fd);
    return 1;
  }
  if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    if (error) *error = "bind failed on " + cfg.host + ":" + std::to_string(cfg.port);
    ::close(fd);
    return 2;
  }
  if (::listen(fd, 64) != 0) {
    if (error) *error = "listen failed";
    ::close(fd);
    return 1;
  }
  std::fprintf(stderr,
               "[botdev-port] serving %s on http://%s:%d (ctx=%d, metal=%d, batch_slots=%d, slot_ctx=%d)\n",
               cfg.model_dir.c_str(), cfg.host.c_str(), cfg.port, cfg.ctx_size,
               cfg.use_metal ? 1 : 0, st.batched ? st.engine.batch_slots() : 1,
               st.batched ? st.engine.slot_context() : cfg.ctx_size);
  std::fflush(stderr);
  for (;;) {
    sockaddr_in client{};
    socklen_t clen = sizeof(client);
    const int cfd = ::accept(fd, reinterpret_cast<sockaddr*>(&client), &clen);
    if (cfd < 0) continue;
    std::thread([cfd, &st]() { handle_client(cfd, &st); }).detach();
  }
  ::close(fd);
  return 0;
}

}  // namespace botdev
