// Turns a tokenizer.json into the compiled form of format.h.
//
// The rule for this file: accept only what the encoder does exactly as the reference, and refuse
// everything else with an error. Wrong ids would give bad embeddings without any warning.
#include <algorithm>
#include <exception>
#include <initializer_list>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "format.h"
#include "json.h"
#include "tokenizer.h"
#include "unicode.h"

namespace vai {
namespace {

[[noreturn]] void Unsupported(const std::string& what) {
  throw std::runtime_error("tokenizer.json is not supported: " + what);
}

void Require(bool ok, const char* what) {
  if (!ok) Unsupported(what);
}

bool True(const Json& v) { return v.type == Json::kBool && v.number != 0; }

uint32_t Id(const Json& v, const char* what) {
  Require(v.type == Json::kNumber && v.number >= 0 && v.number <= kMaxVocab, what);
  return static_cast<uint32_t>(v.number);
}

// ---- The trie

class TrieBuilder {
 public:
  // The keys must be sorted and different.
  std::vector<TrieUnit> Build(const std::vector<std::pair<std::string, uint32_t>>& keys) {
    Grow();
    Take(0);
    units_[0].label_value = 0xFF;
    if (!keys.empty()) Children(keys, 0, keys.size(), 0, 0);
    return std::move(units_);
  }

 private:
  using Keys = std::vector<std::pair<std::string, uint32_t>>;
  static constexpr uint32_t kBlock = 256, kOpenBlocks = 16;
  static constexpr uint32_t kNone = 0xFFFFFFFF;

  // Places the children of a node: keys[begin, end) share their first `depth` bytes.
  void Children(const Keys& keys, size_t begin, size_t end, size_t depth, uint32_t node) {
    if (keys[begin].first.size() == depth) {
      units_[node].label_value |= (keys[begin].second + 1) << 8;
      if (++begin == end) return;
    }
    if (depth > 4000) Unsupported("a token of more than 4000 bytes");  // this function is recursive
    std::vector<std::pair<unsigned char, size_t>> labels;  // label, first key
    for (size_t i = begin; i < end; i++) {
      const unsigned char c = static_cast<unsigned char>(keys[i].first[depth]);
      if (labels.empty() || labels.back().first != c) labels.emplace_back(c, i);
    }
    const uint32_t base = FindBase(labels);
    base_used_[base] = true;
    units_[node].base = base;
    for (const auto& l : labels) {
      Take(base ^ l.first);
      units_[base ^ l.first].label_value = l.first;
    }
    for (size_t i = 0; i < labels.size(); i++)
      Children(keys, labels[i].second, i + 1 < labels.size() ? labels[i + 1].second : end, depth + 1,
               base ^ labels[i].first);
  }

  // Two nodes never share a base, so the label alone tells whose child a unit is.
  uint32_t FindBase(const std::vector<std::pair<unsigned char, size_t>>& labels) {
    for (uint32_t unit = first_free_; unit != kNone; unit = next_[unit]) {
      const uint32_t base = unit ^ labels[0].first;
      if (base_used_[base]) continue;
      if (std::all_of(labels.begin(), labels.end(), [&](const auto& l) { return !used_[base ^ l.first]; }))
        return base;
    }
    const uint32_t base = static_cast<uint32_t>(units_.size());
    Grow();
    return base;
  }

  // Adds a block of free units. Only the last blocks stay in the free list, to keep the search short.
  void Grow() {
    const uint32_t begin = static_cast<uint32_t>(units_.size()), end = begin + kBlock;
    units_.resize(end, TrieUnit{kNoChildren, 0xFF});
    used_.resize(end), base_used_.resize(end), next_.resize(end), previous_.resize(end);
    for (uint32_t unit = begin; unit < end; unit++) {
      previous_[unit] = last_free_;
      next_[unit] = kNone;
      (last_free_ == kNone ? first_free_ : next_[last_free_]) = unit;
      last_free_ = unit;
    }
    while (first_free_ + kBlock * kOpenBlocks < end) {
      first_free_ = next_[first_free_];
      previous_[first_free_] = kNone;
    }
  }

  void Take(uint32_t unit) {
    used_[unit] = true;
    const uint32_t p = previous_[unit], n = next_[unit];
    (p == kNone ? first_free_ : next_[p]) = n;
    (n == kNone ? last_free_ : previous_[n]) = p;
  }

  std::vector<TrieUnit> units_;
  std::vector<bool> used_, base_used_;
  std::vector<uint32_t> next_, previous_;  // list of the free units
  uint32_t first_free_ = kNone, last_free_ = kNone;
};

// ---- The parts of tokenizer.json

struct Tables {
  Config config;
  std::string map_trie, map_text;
  std::vector<TrieUnit> trie;
  std::vector<double> scores;
  std::vector<Merge> merges;
  bool spaces_replaced = false;  // the last normalizer turns ' ' into U+2581
};

std::string DecodeBase64(const std::string& in) {
  std::string out;
  uint32_t bits = 0;
  int count = 0;
  for (char c : in) {
    if (c == '=') break;
    const int v = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 :
                  c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1;
    Require(v >= 0, "precompiled_charsmap is not base64");
    bits = bits << 6 | static_cast<uint32_t>(v);
    if ((count += 6) >= 8) out.push_back(static_cast<char>(bits >> (count -= 8) & 255));
  }
  return out;
}

void ReadNormalizer(const Json& n, Tables* t) {
  std::vector<NormOp>& ops = t->config.norm_ops;
  NormOp op;
  if (n.type == Json::kNull) return;
  Require(!t->spaces_replaced, "a normalizer after the one that replaces spaces");
  if (t->config.model == Config::kBpe && n["type"].Is("Replace") && n["pattern"]["String"].Is(" ") && n["content"].Is("\xE2\x96\x81")) {
    t->spaces_replaced = true;  // Metaspace does the same later
    return;
  } else if (n["type"].Is("Sequence")) {
    for (const Json& part : n["normalizers"].items) ReadNormalizer(part, t);
    return;
  } else if (n["type"].Is("Precompiled")) {
    Require(t->map_trie.empty(), "two Precompiled normalizers");
    const std::string data = DecodeBase64(n["precompiled_charsmap"].string);
    uint32_t trie_size = 0;
    if (data.size() >= 4) std::memcpy(&trie_size, data.data(), 4);
    Require(trie_size >= 4 && trie_size <= data.size() - 4, "bad precompiled_charsmap");
    t->map_trie = data.substr(4, trie_size);
    t->map_text = data.substr(4 + trie_size);
    op.type = kPrecompiled;
  } else if (n["type"].Is("Strip")) {
    op.type = kStrip;
    op.flags = True(n["strip_left"]) * kStripLeft | True(n["strip_right"]) * kStripRight;
  } else if (n["type"].Is("BertNormalizer")) {
    const bool lowercase = True(n["lowercase"]);
    const Json& strip = n["strip_accents"];
    op.type = kBert;
    op.flags = True(n["clean_text"]) * kBertClean | True(n["handle_chinese_chars"]) * kBertCjk |
               (strip.type == Json::kNull ? lowercase : True(strip)) * kBertStripAccents | lowercase * kBertLowercase;
  } else if (n["type"].Is("Replace")) {
    const Json &regex = n["pattern"]["Regex"], &from = n["pattern"]["String"], &to = n["content"];
    if (regex.Is(" {2,}") && to.Is(" ")) {
      op.type = kCollapseSpaces;
    } else if (regex.Is("\\s+") && to.Is(" ")) {
      op.type = kCollapseWhitespace;
    } else {
      Require(from.string.size() == 1 && std::strchr("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", from.string[0]),
              "a Replace normalizer other than ' {2,}', '\\s+' or one ASCII punctuation character");
      const size_t c = static_cast<size_t>(from.string[0]);
      // Replacements in a row become one step if no result contains a character that is replaced later.
      bool merge = !ops.empty() && ops.back().type == kReplaceChars && ops.back().replace[c].empty();
      for (size_t i = 0; merge && i < 128; i++)
        merge = ops.back().replace[i].find(from.string) == std::string::npos;
      if (!merge) {
        op.type = kReplaceChars;
        op.replace.resize(128);
        ops.push_back(op);
      }
      Require(!to.string.empty(), "a Replace normalizer that deletes");
      ops.back().replace[c] = to.string;
      return;
    }
  } else {
    Unsupported("normalizer " + n["type"].string);
  }
  ops.push_back(op);
}

void ReadPreTokenizer(const Json& p, Config* c) {
  const Json* metaspace = &p;
  if (p["type"].Is("Sequence")) {
    const std::vector<Json>& parts = p["pretokenizers"].items;
    Require(parts.size() == 1 || (parts.size() == 2 && parts[0]["type"].Is("WhitespaceSplit")), "pre_tokenizer sequence");
    c->split_whitespace = parts.size() == 2;
    metaspace = &parts.back();
  }
  const Json& m = *metaspace;
  if (c->model == Config::kWordPiece) return Require(p["type"].Is("BertPreTokenizer"), "WordPiece without BertPreTokenizer");
  Require(m["type"].Is("Metaspace") && m["replacement"].Is("\xE2\x96\x81"), "a model without a U+2581 Metaspace");
  const Json &old = m["add_prefix_space"], &scheme = m["prepend_scheme"];
  c->prepend_metaspace = !(scheme.Is("never") || (old.type == Json::kBool && !True(old)));
  Require(!scheme.Is("first"), "prepend_scheme first");
  c->split_metaspace = m["split"].type == Json::kNull || True(m["split"]);
  Require(c->model != Config::kBpe || (c->split_metaspace && !c->split_whitespace), "BPE with this pre_tokenizer");
  Require(!c->split_whitespace || (c->prepend_metaspace && c->split_metaspace), "WhitespaceSplit with this Metaspace");
}

using Vocab = std::unordered_map<std::string, uint32_t>;

// The merges and the bytes that stand in for unknown characters.
void ReadBpe(const Json& m, const Vocab& vocab, Tables* t) {
  const auto empty = [&](const char* key) { return m[key].type == Json::kNull || (m[key].type == Json::kString && m[key].string.empty()); };
  Require(m["dropout"].type == Json::kNull, "BPE with dropout");
  Require(empty("continuing_subword_prefix") && empty("end_of_word_suffix"), "BPE with a prefix or suffix");
  Require(!True(m["ignore_merges"]), "ignore_merges");
  // With a token for every byte there are no unknown characters.
  Require(True(m["byte_fallback"]), "BPE without byte_fallback");
  for (int b = 0; b < 256; b++)
    Require(vocab.count(ByteToken(b)) || (b < 128 && vocab.count(std::string(1, static_cast<char>(b)))), "BPE without a token for every byte");

  const std::vector<Json>& items = m["merges"].items;
  Require(!items.empty() && items.size() <= kMaxVocab, "number of merges");
  size_t size = 2;
  while (size < items.size() + items.size() / 2) size *= 2;
  t->merges.assign(size, Merge{0, 0, 0, kNoMerge});
  const auto id = [&](const std::string& token) {
    const auto it = vocab.find(token);
    Require(it != vocab.end(), "a merge with an unknown token");
    return it->second;
  };
  for (size_t rank = 0; rank < items.size(); rank++) {
    std::string left, right;
    if (items[rank].type == Json::kArray) {
      Require(items[rank].items.size() == 2, "a merge");
      left = items[rank].items[0].string, right = items[rank].items[1].string;
    } else {  // old files: "left right"
      const std::string& pair = items[rank].string;
      const size_t space = pair.find(' ');
      Require(space != std::string::npos && pair.find(' ', space + 1) == std::string::npos, "a merge");
      left = pair.substr(0, space), right = pair.substr(space + 1);
    }
    const Merge merge{id(left), id(right), static_cast<uint32_t>(rank), id(left + right)};
    Require(!MergeView{t->merges.data(), size}.Find(merge.left, merge.right), "a merge that is there twice");
    size_t at = MergeView::Place(merge.left, merge.right, size);
    while (t->merges[at].result != kNoMerge) at = (at + 1) & (size - 1);
    t->merges[at] = merge;
  }
}

Vocab ReadModel(const Json& m, Tables* t) {
  Config& c = t->config;
  Vocab vocab;
  const std::vector<Json>& items = m["vocab"].items;
  Require(!items.empty() && items.size() <= kMaxVocab, "vocabulary size");
  vocab.reserve(items.size());
  if (m["vocab"].type == Json::kArray) {
    c.model = Config::kUnigram;
    Require(m["type"].type == Json::kNull || m["type"].Is("Unigram"), "model type");
    Require(!True(m["byte_fallback"]), "byte_fallback");
    c.vocab_size = static_cast<uint32_t>(items.size());
    c.unk_id = Id(m["unk_id"], "Unigram without unk_id");
    for (const Json& entry : items) {
      Require(entry.items.size() == 2 && entry.items[1].type == Json::kNumber, "a vocabulary entry");
      vocab[entry.items[0].string] = static_cast<uint32_t>(t->scores.size());
      t->scores.push_back(entry.items[1].number);
    }
    c.min_score = *std::min_element(t->scores.begin(), t->scores.end());
    Require(c.min_score <= 0, "positive scores");  // then no run of unknown characters beats a real token
  } else {
    // Old files have no model type.
    const bool bpe = m["type"].Is("BPE");
    Require(bpe || m["type"].Is("WordPiece") || (m["type"].type == Json::kNull && m["merges"].type == Json::kNull), "model type");
    c.model = bpe ? Config::kBpe : Config::kWordPiece;
    for (size_t i = 0; i < items.size(); i += 2) {
      const uint32_t id = Id(items[i + 1], "a vocabulary id");
      vocab[items[i].string] = id;
      c.vocab_size = std::max(c.vocab_size, id + 1);
    }
    if (bpe) {
      ReadBpe(m, vocab, t);
    } else {
      c.subword_prefix = m["continuing_subword_prefix"].string;
      Require(!c.subword_prefix.empty(), "WordPiece without a subword prefix");
      c.max_word_chars = Id(m["max_input_chars_per_word"], "max_input_chars_per_word");
    }
    const auto unk = vocab.find(m["unk_token"].string);
    Require(unk != vocab.end(), "the unk_token is not in the vocabulary");
    c.unk_id = unk->second;
  }
  Require(c.unk_id < c.vocab_size, "unk_id");
  Require(vocab.count("") == 0, "an empty token");
  return vocab;
}

void ReadAddedTokens(const Json& tokens, const Vocab& vocab, Config* c) {
  for (const Json& j : tokens.items) {
    AddedToken t;
    t.text = j["content"].string;
    t.id = Id(j["id"], "an added token id");
    t.lstrip = True(j["lstrip"]), t.rstrip = True(j["rstrip"]), t.normalized = True(j["normalized"]);
    Require(!t.text.empty() && !True(j["single_word"]), "an added token that is empty or single_word");
    // The reference ignores a wrong id in the file. Do not guess: refuse.
    const auto known = vocab.find(t.text);
    Require(known == vocab.end() ? t.id >= vocab.size() : t.id == known->second, "an added token with a wrong id");
    c->added.push_back(t);
  }
}

std::vector<TemplateItem> ReadTemplate(const Json& items, const Json& specials) {
  std::vector<TemplateItem> out;
  for (const Json& item : items.items) {
    TemplateItem t;
    const Json &special = item["SpecialToken"], &text = item["Sequence"];
    if (special.type == Json::kObject) {
      t.type_id = Id(special["type_id"], "type_id");
      for (const Json& id : specials[special["id"].string.c_str()]["ids"].items) {
        t.id = Id(id, "a special token id");
        out.push_back(t);
      }
    } else {
      Require(text["id"].Is("A") || text["id"].Is("B"), "post_processor template");
      t.kind = text["id"].Is("A") ? TemplateItem::kTextA : TemplateItem::kTextB;
      t.type_id = Id(text["type_id"], "type_id");
      out.push_back(t);
    }
  }
  return out;
}

void ReadPostProcessor(const Json& p, Config* c) {
  TemplateItem a, b;
  a.kind = TemplateItem::kTextA, b.kind = TemplateItem::kTextB, b.type_id = 1;
  c->single = {a}, c->pair = {a, b};
  if (p.type == Json::kNull) return;
  Require(p["type"].Is("TemplateProcessing"), "post_processor type");
  c->single = ReadTemplate(p["single"], p["special_tokens"]);
  c->pair = ReadTemplate(p["pair"], p["special_tokens"]);
}

// Processing in chunks cuts before a space between two letters. This is only exact if normalization
// leaves the letters alone, and if no token has a space inside when words are not split.
bool ChunkingIsExact(const Tables& t, const Vocab& vocab) {
  if (!t.config.split_metaspace && t.config.model == Config::kUnigram)
    for (const auto& entry : vocab)
      if (entry.first.find("\xE2\x96\x81", 1) != std::string::npos) return false;
  CharsMap map;
  const std::vector<uint32_t> units = [&] {
    std::vector<uint32_t> v(t.map_trie.size() / 4);
    if (!v.empty()) std::memcpy(v.data(), t.map_trie.data(), v.size() * 4);
    return v;
  }();
  map.units = units.data(), map.units_size = units.size();
  map.text = t.map_text.data(), map.text_size = t.map_text.size();
  const Unicode unicode;
  std::string text;
  size_t length;
  for (uint32_t c = 0; c < 0x110000; c++) {
    if (!(unicode.Props(c) & kLetter)) continue;
    text.clear();
    AppendUtf8(c, &text);
    if (map.Find(text.data(), text.data() + text.size(), &length)) return false;
  }
  return true;
}

struct ConfigWriter {
  std::string out;
  void Field(uint32_t& v) { out.append(reinterpret_cast<const char*>(&v), sizeof v); }
  void Field(double& v) { out.append(reinterpret_cast<const char*>(&v), sizeof v); }
  void Field(std::string& s) { Count(s), out += s; }
  template <class T>
  void Count(T& container) {
    uint32_t n = static_cast<uint32_t>(container.size());
    Field(n);
  }
};

std::string Write(Tables* t) {
  ConfigWriter config;
  VisitConfig(config, t->config);
  const std::pair<const void*, size_t> sections[kSections] = {
      {config.out.data(), config.out.size()},
      {t->map_trie.data(), t->map_trie.size()},
      {t->map_text.data(), t->map_text.size()},
      {t->trie.data(), t->trie.size() * sizeof(TrieUnit)},
      t->config.model == Config::kBpe ? std::make_pair(static_cast<const void*>(t->merges.data()), t->merges.size() * sizeof(Merge))
                                      : std::make_pair(static_cast<const void*>(t->scores.data()), t->scores.size() * sizeof(double))};
  Header h;
  std::memset(&h, 0, sizeof h);
  std::memcpy(h.magic, kMagic, sizeof kMagic);
  std::string out(sizeof h, '\0');
  for (int i = 0; i < kSections; i++) {
    h.sections[i].offset = out.size(), h.sections[i].size = sections[i].second;
    if (sections[i].second) out.append(static_cast<const char*>(sections[i].first), sections[i].second);
    out.resize((out.size() + 7) / 8 * 8);
  }
  h.size = out.size();
  h.checksum = Checksum(out.data() + sizeof h, out.size() - sizeof h);
  std::memcpy(&out[0], &h, sizeof h);
  return out;
}

}  // namespace

bool Tokenizer::Compile(const char* json, size_t size, std::string* compiled, std::string* error) try {
  Tables t;
  Vocab vocab;
  {
    Json root;
    if (!ParseJson(json, size, &root, error)) return false;
    vocab = ReadModel(root["model"], &t);
    ReadNormalizer(root["normalizer"], &t);
    ReadPreTokenizer(root["pre_tokenizer"], &t.config);
    ReadAddedTokens(root["added_tokens"], vocab, &t.config);
    ReadPostProcessor(root["post_processor"], &t.config);
    for (const AddedToken& a : t.config.added) Require(!t.spaces_replaced || !a.normalized, "a normalized added token after replaced spaces");
  }
  t.config.chunked = ChunkingIsExact(t, vocab);
  std::vector<std::pair<std::string, uint32_t>> keys(vocab.begin(), vocab.end());
  std::sort(keys.begin(), keys.end());
  t.trie = TrieBuilder().Build(keys);
  *compiled = Write(&t);
  return true;
} catch (const std::exception& e) {
  if (error) *error = std::string("tokenizer: ") + e.what();
  return false;
}

}  // namespace vai
