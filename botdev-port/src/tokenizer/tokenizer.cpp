// Clean-room byte-level BPE tokenizer (GPT-2/Qwen style) for tokenizer.json.
#include "tokenizer/tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "util/json.hpp"
#include "util/unicode_ranges.hpp"

namespace botdev {

namespace {

bool in_ranges(uint32_t cp, const uni::Range* r, size_t n) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if (cp < r[mid].lo)
      hi = mid;
    else if (cp > r[mid].hi)
      lo = mid + 1;
    else
      return true;
  }
  return false;
}

bool is_letter(uint32_t cp) { return in_ranges(cp, uni::kLetter, uni::kLetterCount); }
bool is_mark(uint32_t cp) { return in_ranges(cp, uni::kMark, uni::kMarkCount); }
bool is_number(uint32_t cp) { return in_ranges(cp, uni::kNumber, uni::kNumberCount); }
bool is_space(uint32_t cp) { return in_ranges(cp, uni::kSpace, uni::kSpaceCount); }
bool is_letter_or_mark(uint32_t cp) { return is_letter(cp) || is_mark(cp); }

// Decodes UTF-8 into codepoints and records the byte offset of each codepoint.
void utf8_decode(const std::string& s, std::vector<uint32_t>* cps, std::vector<size_t>* offs) {
  cps->clear();
  offs->clear();
  const auto* p = reinterpret_cast<const uint8_t*>(s.data());
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    offs->push_back(i);
    uint32_t b0 = p[i];
    uint32_t cp = b0;
    size_t len = 1;
    if (b0 >= 0xF0 && i + 3 < n) {
      cp = ((b0 & 0x07) << 18) | ((p[i + 1] & 0x3F) << 12) | ((p[i + 2] & 0x3F) << 6) |
           (p[i + 3] & 0x3F);
      len = 4;
    } else if (b0 >= 0xE0 && i + 2 < n) {
      cp = ((b0 & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
      len = 3;
    } else if (b0 >= 0xC0 && i + 1 < n) {
      cp = ((b0 & 0x1F) << 6) | (p[i + 1] & 0x3F);
      len = 2;
    } else if (b0 >= 0x80) {
      cp = 0xFFFD;
      len = 1;
    }
    cps->push_back(cp);
    i += len;
  }
  offs->push_back(n);
}

void utf8_append(std::string* out, uint32_t cp) {
  if (cp < 0x80) {
    out->push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

// GPT-2 bytes_to_unicode tables.
struct ByteTables {
  std::string byte_to_str[256];          // UTF-8 of the GPT-2 char for a byte
  std::unordered_map<uint32_t, uint8_t> cp_to_byte;

  ByteTables() {
    std::vector<int> bs;
    for (int c = '!'; c <= '~'; ++c) bs.push_back(c);
    for (int c = 0xA1; c <= 0xAC; ++c) bs.push_back(c);
    for (int c = 0xAE; c <= 0xFF; ++c) bs.push_back(c);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
        bs.push_back(b);
        cs.push_back(256 + n);
        ++n;
      }
    }
    for (size_t i = 0; i < bs.size(); ++i) {
      byte_to_str[bs[i]].clear();
      utf8_append(&byte_to_str[bs[i]], static_cast<uint32_t>(cs[i]));
      cp_to_byte[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
    }
  }
};

const ByteTables& byte_tables() {
  static const ByteTables t;
  return t;
}

bool is_apostrophe_contraction(const std::vector<uint32_t>& cps, size_t i, size_t* match_cps) {
  if (cps[i] != '\'') return false;
  if (i + 1 >= cps.size()) return false;
  auto lower = [](uint32_t c) -> uint32_t {
    return (c >= 'A' && c <= 'Z') ? c + 32 : c;
  };
  const uint32_t c1 = lower(cps[i + 1]);
  if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
    *match_cps = 2;
    return true;
  }
  if (i + 2 < cps.size()) {
    const uint32_t c2 = lower(cps[i + 2]);
    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
      *match_cps = 3;
      return true;
    }
  }
  return false;
}

}  // namespace

bool Tokenizer::load(const std::string& model_dir, std::string* error) {
  vocab_.clear();
  id_to_token_.clear();
  ranks_.clear();
  added_.clear();
  added_by_id_.clear();
  added_by_content_.clear();

  Json root;
  std::string err;
  if (!Json::parse_file(model_dir + "/tokenizer.json", &root, &err)) {
    if (error) *error = "tokenizer.json: " + err;
    return false;
  }
  const Json* model = root.get("model");
  const Json* vocab = model ? model->get("vocab") : nullptr;
  const Json* merges = model ? model->get("merges") : nullptr;
  if (!vocab || !vocab->is_object()) {
    if (error) *error = "Missing model.vocab";
    return false;
  }
  vocab_.reserve(vocab->as_object().size() * 2);
  id_to_token_.reserve(vocab->as_object().size() * 2);
  for (const auto& [tok, id] : vocab->as_object()) {
    const uint32_t v = static_cast<uint32_t>(id.as_u64());
    vocab_.emplace(tok, v);
    id_to_token_.emplace(v, tok);
  }
  if (merges && merges->is_array()) {
    ranks_.reserve(merges->as_array().size() * 2);
    uint32_t rank = 0;
    for (const Json& m : merges->as_array()) {
      std::string a, b;
      if (m.is_array() && m.as_array().size() == 2 && m.as_array()[0].is_string() &&
          m.as_array()[1].is_string()) {
        a = m.as_array()[0].as_string();
        b = m.as_array()[1].as_string();
      } else if (m.is_string()) {
        const std::string& s = m.as_string();
        const size_t sp = s.find(' ');
        if (sp == std::string::npos) continue;
        a = s.substr(0, sp);
        b = s.substr(sp + 1);
      } else {
        continue;
      }
      ranks_.emplace(a + '\0' + b, rank++);
    }
  }

  // added/special tokens
  const Json* added = root.get("added_tokens");
  if (added && added->is_array()) {
    for (const Json& a : added->as_array()) {
      if (!a.is_object()) continue;
      const Json* content = a.get("content");
      const Json* id = a.get("id");
      const Json* special = a.get("special");
      if (!content || !content->is_string() || !id) continue;
      Added t;
      t.content = content->as_string();
      t.id = static_cast<uint32_t>(id->as_u64());
      t.special = special ? special->as_bool() : false;
      added_.push_back(t);
      added_by_id_[t.id] = t;
      added_by_content_[t.content] = t.id;
    }
    std::stable_sort(added_.begin(), added_.end(), [](const Added& x, const Added& y) {
      return x.content.size() > y.content.size();
    });
  }

  // eos/pad from tokenizer_config.json (optional)
  Json cfg;
  if (Json::parse_file(model_dir + "/tokenizer_config.json", &cfg, &err)) {
    auto resolve = [&](const char* key) -> uint32_t {
      const Json* v = cfg.get(key);
      if (!v || !v->is_string()) return UINT32_MAX;
      auto it = added_by_content_.find(v->as_string());
      if (it != added_by_content_.end()) return it->second;
      return UINT32_MAX;
    };
    eos_id_ = resolve("eos_token");
    pad_id_ = resolve("pad_token");
  }
  return true;
}

bool Tokenizer::is_special(uint32_t id) const {
  auto it = added_by_id_.find(id);
  return it != added_by_id_.end() && it->second.special;
}

const std::string& Tokenizer::token_text(uint32_t id) const {
  static const std::string kEmpty;
  auto a = added_by_id_.find(id);
  if (a != added_by_id_.end()) return a->second.content;
  auto it = id_to_token_.find(id);
  if (it != id_to_token_.end()) return it->second;
  return kEmpty;
}

uint32_t Tokenizer::find_token(const std::string& content) const {
  auto it = added_by_content_.find(content);
  return it == added_by_content_.end() ? UINT32_MAX : it->second;
}

std::vector<std::string> Tokenizer::pretokenize(const std::string& text,
                                                const std::vector<size_t>& offs) const {
  // Regex (from tokenizer.json pre_tokenizer):
  // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
  //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  std::vector<uint32_t> cps;
  std::vector<size_t> dummy;
  utf8_decode(text, &cps, &dummy);
  const size_t n = cps.size();
  std::vector<std::string> out;
  size_t i = 0;
  while (i < n) {
    size_t end = i;
    size_t m = 0;
    // 1. contractions
    if (is_apostrophe_contraction(cps, i, &m)) {
      end = i + m;
    }
    // 2. optional prefix + letters/marks
    if (end == i) {
      if (is_letter_or_mark(cps[i])) {
        size_t j = i;
        while (j < n && is_letter_or_mark(cps[j])) ++j;
        end = j;
      } else if (cps[i] != '\r' && cps[i] != '\n' && !is_letter(cps[i]) && !is_number(cps[i]) &&
                 i + 1 < n && is_letter_or_mark(cps[i + 1])) {
        size_t j = i + 1;
        while (j < n && is_letter_or_mark(cps[j])) ++j;
        end = j;
      }
    }
    // 3. single number
    if (end == i && is_number(cps[i])) end = i + 1;
    // 4. optional space + punctuation run + newlines
    if (end == i) {
      auto is_punct = [](uint32_t c) {
        return !is_space(c) && !is_letter(c) && !is_mark(c) && !is_number(c);
      };
      size_t j = i;
      bool ok = false;
      if (is_punct(cps[i])) {
        ok = true;
      } else if (cps[i] == ' ' && i + 1 < n && is_punct(cps[i + 1])) {
        j = i + 1;
        ok = true;
      }
      if (ok) {
        while (j < n && is_punct(cps[j])) ++j;
        while (j < n && (cps[j] == '\r' || cps[j] == '\n')) ++j;
        end = j;
      }
    }
    // 5. whitespace* then newline(s)
    if (end == i && is_space(cps[i])) {
      size_t j = i;
      while (j < n && is_space(cps[j])) ++j;
      size_t last_nl = SIZE_MAX;
      for (size_t k = i; k < j; ++k) {
        if (cps[k] == '\r' || cps[k] == '\n') last_nl = k;
      }
      if (last_nl != SIZE_MAX) end = last_nl + 1;
    }
    // 6. whitespace run not followed by non-space
    if (end == i && is_space(cps[i])) {
      size_t j = i;
      while (j < n && is_space(cps[j])) ++j;
      if (j == n) {
        end = j;
      } else if (j - i >= 2) {
        end = j - 1;
      }
    }
    // 7. whitespace run
    if (end == i && is_space(cps[i])) {
      size_t j = i;
      while (j < n && is_space(cps[j])) ++j;
      end = j;
    }
    if (end == i) end = i + 1;  // safety net
    out.emplace_back(text.data() + offs[i], offs[end] - offs[i]);
    i = end;
  }
  return out;
}

void Tokenizer::bpe(const std::string& word, std::vector<uint32_t>* out) const {
  const ByteTables& tbl = byte_tables();
  // Byte-level encodes the word and splits into GPT-2 characters (one codepoint each).
  std::vector<std::string> symbols;
  {
    std::string encoded;
    encoded.reserve(word.size() * 2);
    for (unsigned char b : word) encoded += tbl.byte_to_str[b];
    std::vector<uint32_t> ecps;
    std::vector<size_t> dummy;
    utf8_decode(encoded, &ecps, &dummy);
    for (uint32_t cp : ecps) {
      std::string s;
      utf8_append(&s, cp);
      symbols.push_back(std::move(s));
    }
  }
  if (symbols.empty()) return;

  // Greedy BPE: always merge the adjacent pair with the lowest rank.
  while (symbols.size() >= 2) {
    uint32_t best_rank = UINT32_MAX;
    int best_pos = -1;
    for (size_t i = 0; i + 1 < symbols.size(); ++i) {
      auto it = ranks_.find(symbols[i] + '\0' + symbols[i + 1]);
      if (it != ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_pos = static_cast<int>(i);
      }
    }
    if (best_pos < 0) break;
    const std::string left = symbols[best_pos];
    const std::string right = symbols[best_pos + 1];
    std::vector<std::string> merged;
    merged.reserve(symbols.size());
    for (size_t i = 0; i < symbols.size();) {
      if (i + 1 < symbols.size() && symbols[i] == left && symbols[i + 1] == right) {
        merged.push_back(left + right);
        i += 2;
      } else {
        merged.push_back(symbols[i]);
        ++i;
      }
    }
    symbols.swap(merged);
  }

  for (const std::string& s : symbols) {
    auto it = vocab_.find(s);
    if (it != vocab_.end()) out->push_back(it->second);
  }
}

std::vector<uint32_t> Tokenizer::encode(const std::string& text, bool add_bos) const {
  (void)add_bos;
  std::vector<uint32_t> out;
  auto encode_chunk = [&](const std::string& chunk) {
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    utf8_decode(chunk, &cps, &offs);
    for (const std::string& piece : pretokenize(chunk, offs)) bpe(piece, &out);
  };
  size_t pos = 0;
  while (pos < text.size()) {
    // Find the earliest special/added token at or after pos.
    size_t best_at = std::string::npos;
    const Added* best = nullptr;
    for (const Added& a : added_) {
      if (a.content.empty()) continue;
      const size_t at = text.find(a.content, pos);
      if (at == std::string::npos) continue;
      if (best_at == std::string::npos || at < best_at ||
          (at == best_at && a.content.size() > best->content.size())) {
        best_at = at;
        best = &a;
      }
    }
    if (!best) {
      encode_chunk(text.substr(pos));
      break;
    }
    if (best_at > pos) encode_chunk(text.substr(pos, best_at - pos));
    out.push_back(best->id);
    pos = best_at + best->content.size();
  }
  return out;
}

std::string Tokenizer::decode(const std::vector<uint32_t>& ids, bool skip_special) const {
  const ByteTables& tbl = byte_tables();
  std::string out;
  for (uint32_t id : ids) {
    auto a = added_by_id_.find(id);
    if (a != added_by_id_.end()) {
      if (!(skip_special && a->second.special)) out += a->second.content;
      continue;
    }
    auto it = id_to_token_.find(id);
    if (it == id_to_token_.end()) continue;
    // Convert byte-level encoded token string back to raw bytes.
    std::vector<uint32_t> cps;
    std::vector<size_t> dummy;
    utf8_decode(it->second, &cps, &dummy);
    for (uint32_t cp : cps) {
      auto bit = tbl.cp_to_byte.find(cp);
      if (bit != tbl.cp_to_byte.end())
        out.push_back(static_cast<char>(bit->second));
      else
        utf8_append(&out, cp);
    }
  }
  return out;
}

}  // namespace botdev
