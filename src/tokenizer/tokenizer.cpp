#include "tokenizer.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <exception>

#include "format.h"
#include "unicode.h"

// Long texts are processed in parts of about this many bytes, so that a token limit also limits the
// work. The tests also run with 1, which must not change any result.
#ifndef VAI_TOKENIZER_CHUNK
#define VAI_TOKENIZER_CHUNK 4096
#endif

namespace vai {
namespace {

constexpr char kMetaspace[] = "\xE2\x96\x81";  // U+2581
constexpr size_t kMetaspaceSize = 3;
constexpr double kUnkPenalty = 10.0;
constexpr size_t kMaxTextSize = size_t{1} << 30;
constexpr size_t kNoLimit = ~size_t{0};

bool StartsWithMetaspace(const char* p, const char* end) {
  return end - p >= 3 && std::memcmp(p, kMetaspace, kMetaspaceSize) == 0;
}

// Reads the config section, see VisitConfig.
struct ConfigReader {
  const char *p, *end;
  bool ok = true;

  void Raw(void* to, size_t n) {
    if (static_cast<size_t>(end - p) < n) ok = false;
    if (!ok) return;
    std::memcpy(to, p, n);
    p += n;
  }
  void Field(uint32_t& v) { Raw(&v, sizeof v); }
  void Field(double& v) { Raw(&v, sizeof v); }
  void Field(std::string& s) {
    Count(s);
    if (!s.empty()) Raw(&s[0], s.size());
  }
  template <class T>
  void Count(T& container) {
    uint32_t n = 0;
    Field(n);
    if (n > static_cast<size_t>(end - p)) ok = false;
    container.resize(ok ? n : 0);
  }
};

bool Fail(std::string* error, const std::string& message) {
  if (error) *error = "tokenizer: " + message;
  return false;
}

}  // namespace

struct Tokenizer::Impl {
  Config config;
  TrieView trie;
  const double* scores = nullptr;
  MergeView merges;
  int64_t byte_ids[256];              // BPE: the tokens for single bytes, -1 if there is none
  CharsMap map;
  Unicode unicode;
  bool unmapped_ascii[128] = {};      // printable ASCII that the character map leaves alone
  uint32_t subword_root = 0;          // trie node after the "##" prefix, 0 if there is none
  std::string added_first_bytes[2];   // first bytes of the added tokens; index: AddedToken::normalized
  size_t added_max_id = 0;

  std::vector<uint64_t> owned;        // compiled data made from JSON
  void* mapping = MAP_FAILED;
  size_t mapping_size = 0;

  ~Impl() {
    if (mapping != MAP_FAILED) munmap(mapping, mapping_size);
  }
  bool Open(const char* data, size_t size, std::string* error);
  bool Encode(const char* text, size_t size, size_t limit, std::vector<int64_t>* ids) const;
};

bool Tokenizer::Impl::Open(const char* data, size_t size, std::string* error) {
  Header h;
  if (size < sizeof h) return Fail(error, "the compiled file is too short");
  std::memcpy(&h, data, sizeof h);
  if (std::memcmp(h.magic, kMagic, sizeof kMagic) != 0)
    return Fail(error, "the compiled file has another version; compile tokenizer.json again");
  if (reinterpret_cast<uintptr_t>(data) % 8 != 0) return Fail(error, "the compiled data is not 8-byte aligned");
  if (h.size != size || h.checksum != Checksum(data + sizeof h, size - sizeof h))
    return Fail(error, "the compiled file is damaged");
  for (const auto& s : h.sections)
    if (s.offset % 8 != 0 || s.offset > size || s.size > size - s.offset)
      return Fail(error, "the compiled file has a bad section");

  const auto& cs = h.sections[kConfigSection];
  ConfigReader reader{data + cs.offset, data + cs.offset + cs.size};
  VisitConfig(reader, config);
  trie.units = reinterpret_cast<const TrieUnit*>(data + h.sections[kTrieSection].offset);
  trie.size = h.sections[kTrieSection].size / sizeof(TrieUnit);
  scores = reinterpret_cast<const double*>(data + h.sections[kModelSection].offset);
  map.units = reinterpret_cast<const uint32_t*>(data + h.sections[kMapTrieSection].offset);
  map.units_size = h.sections[kMapTrieSection].size / sizeof(uint32_t);
  map.text = data + h.sections[kMapTextSection].offset;
  map.text_size = h.sections[kMapTextSection].size;

  bool ok = reader.ok && trie.size > 0 && config.unk_id < config.vocab_size && config.model <= Config::kBpe;
  if (config.model == Config::kUnigram)
    ok = ok && h.sections[kModelSection].size / sizeof(double) >= config.vocab_size;
  if (config.model == Config::kBpe) {
    merges.table = reinterpret_cast<const Merge*>(data + h.sections[kModelSection].offset);
    merges.size = h.sections[kModelSection].size / sizeof(Merge);
    ok = ok && merges.size > 0 && (merges.size & (merges.size - 1)) == 0;
  }
  ok = ok && ValidUtf8Prefix(map.text, map.text_size) == map.text_size;
  for (const NormOp& op : config.norm_ops) ok = ok && (op.type != kReplaceChars || op.replace.size() == 128);
  for (const AddedToken& t : config.added) ok = ok && !t.text.empty();
  if (!ok) return Fail(error, "the compiled file has bad content");

  for (int c = ' '; c < 127; c++) {
    const char ch = static_cast<char>(c);
    size_t length;
    unmapped_ascii[c] = map.Find(&ch, &ch + 1, &length) == nullptr;
  }
  for (const AddedToken& t : config.added) {
    std::string& first = added_first_bytes[t.normalized ? 1 : 0];
    if (first.find(t.text[0]) == std::string::npos) first.push_back(t.text[0]);
  }
  for (int b = 0; config.model == Config::kBpe && b < 256; b++) {
    uint32_t node = 0;
    bool found = true;
    for (char c : ByteToken(b)) found = found && trie.Step(&node, static_cast<unsigned char>(c));
    byte_ids[b] = found ? trie.Value(node) : -1;
  }
  if (!config.subword_prefix.empty()) {
    uint32_t node = 0;
    bool found = true;
    for (char c : config.subword_prefix) found = found && trie.Step(&node, static_cast<unsigned char>(c));
    subword_root = found ? node : 0;
  }
  return true;
}

namespace {

// The work of encoding one text. Lives on the stack of the call.
//
// The steps are those of the reference: cut out the added tokens, normalize what is between them,
// split it into words, look up the words. A "segment" is the text between two added tokens. A long
// segment goes through the steps in chunks, cut before a single space between two letters, where no
// step looks across the cut.
template <class Impl>
class Encoder {
 public:
  Encoder(const Impl& impl, size_t limit, std::vector<int64_t>* ids)
      : impl_(impl), config_(impl.config), unicode_(impl.unicode), limit_(limit), ids_(ids) {}

  void Run(const char* text, size_t size) {
    const char *p = text, *end = text + size, *cut = text;
    bool first = true;
    while (p < end && !Full()) {
      // Search again only behind the last cut: the search may go through the whole text.
      if (p >= cut) cut = config_.chunked ? FindCut(p, end) : end;
      const Match m = FindAdded(p, cut, end, 0);
      Segment(p, m.token ? m.begin : cut, first, m.token || cut == end);
      first = m.token != nullptr;
      if (m.token) ids_->push_back(m.token->id);
      p = m.token ? m.end : cut;
    }
    if (Full()) ids_->resize(limit_);
  }

 private:
  struct Match {
    const AddedToken* token;
    const char *begin, *end;
  };
  // Best way to cut the text up to one position: its last token and total score.
  struct Node {
    double score;
    uint32_t id, length;  // length 0: not reached
  };

  // BPE: a piece of the word, in a list; and two neighbours that can be joined.
  static constexpr uint32_t kNoPart = 0xFFFFFFFF;
  struct Part {
    uint32_t id, previous, next;
    bool gone;
  };
  struct Join {
    uint32_t rank, at, result;
    bool operator<(const Join& other) const { return rank != other.rank ? rank > other.rank : at > other.at; }
  };

  bool Full() const { return ids_->size() >= limit_; }

  uint16_t PropsAt(const char* p) const { return unicode_.Props(DecodeUtf8(&p)); }

  const char* FindCut(const char* p, const char* end) const {
    const char* begin = p;
    if (end - p <= 2 * VAI_TOKENIZER_CHUNK) return end;
    for (p += VAI_TOKENIZER_CHUNK; (p = static_cast<const char*>(std::memchr(p, ' ', end - p))); ++p) {
      const char* before = p - 1;
      while (before > begin && (*before & 0xC0) == 0x80) --before;
      if (p + 1 < end && (PropsAt(before) & PropsAt(p + 1) & kLetter)) return p;
    }
    return end;
  }

  // The first added token that starts in [p, until). At one position the longest wins.
  Match FindAdded(const char* p, const char* until, const char* end, uint32_t normalized) const {
    const std::string& first = impl_.added_first_bytes[normalized];
    if (first.empty()) return {nullptr, end, end};
    for (const char* at = p; at < until; ++at) {
      if (first.size() == 1) {
        at = static_cast<const char*>(std::memchr(at, first[0], until - at));
        if (!at) break;
      } else if (first.find(*at) == std::string::npos) {
        continue;
      }
      const AddedToken* best = nullptr;
      for (const AddedToken& t : config_.added)
        if (t.normalized == normalized && t.text.size() <= static_cast<size_t>(end - at) &&
            std::memcmp(at, t.text.data(), t.text.size()) == 0 && (!best || t.text.size() > best->text.size()))
          best = &t;
      if (!best) continue;
      Match m{best, at, at + best->text.size()};
      if (best->lstrip) m.begin = SkipSpaceBackward(p, m.begin);
      if (best->rstrip) m.end = SkipSpace(m.end, end);
      return m;
    }
    return {nullptr, end, end};
  }

  const char* SkipSpace(const char* p, const char* end) const {
    while (p < end) {
      const char* next = p;
      if (!(unicode_.Props(DecodeUtf8(&next)) & kSpace)) break;
      p = next;
    }
    return p;
  }

  const char* SkipSpaceBackward(const char* begin, const char* p) const {
    while (p > begin) {
      const char* before = p - 1;
      while (before > begin && (*before & 0xC0) == 0x80) --before;
      if (!(PropsAt(before) & kSpace)) break;
      p = before;
    }
    return p;
  }

  void Segment(const char* p, const char* end, bool first, bool last) {
    if (p == end) return;
    Normalize(p, end, first, last);
    if (impl_.added_first_bytes[1].empty()) return Words(text_.data(), text_.data() + text_.size(), first);
    const char *q = text_.data(), *text_end = q + text_.size();
    while (q < text_end && !Full()) {
      const Match m = FindAdded(q, text_end, text_end, 1);
      Words(q, m.begin, first);
      if (m.token) ids_->push_back(m.token->id);
      first = m.token != nullptr;
      q = m.end;
    }
  }

  // ---- Normalization: from [p, end) to text_. first and last: the chunk starts or ends the segment.

  void Normalize(const char* p, const char* end, bool first, bool last) {
    if (first) breaker_ = GraphemeBreaker();
    text_.assign(p, end);
    for (const NormOp& op : config_.norm_ops) {
      p = text_.data(), end = p + text_.size();
      out_.clear();
      switch (op.type) {
        case kPrecompiled: MapCharacters(p, end); break;
        case kCollapseSpaces:
          for (; p < end; ++p)
            if (*p != ' ' || out_.empty() || out_.back() != ' ') out_.push_back(*p);
          break;
        case kCollapseWhitespace:
          while (p < end) {
            const char* next = SkipSpace(p, end);
            if (next > p) out_.push_back(' ');
            for (p = next; p < end && !(PropsAt(p) & kSpace);) CopyChar(&p);
          }
          break;
        case kReplaceChars:
          for (; p < end; ++p) {
            const unsigned char c = static_cast<unsigned char>(*p);
            if (c < 128 && !op.replace[c].empty()) out_ += op.replace[c];
            else out_.push_back(*p);
          }
          break;
        case kStrip:
          if (first && (op.flags & kStripLeft)) p = SkipSpace(p, end);
          if (last && (op.flags & kStripRight)) end = SkipSpaceBackward(p, end);
          out_.assign(p, end);
          break;
        case kBert: Bert(p, end, op.flags); break;
      }
      text_.swap(out_);
    }
  }

  void CopyChar(const char** p) {
    do out_.push_back(*(*p)++);
    while ((**p & 0xC0) == 0x80);  // text_ ends with a zero
  }

  // The SentencePiece character map, as the reference applies it: a grapheme cluster shorter than 6
  // bytes is looked up as a whole, and if that fails, each character.
  void MapCharacters(const char* p, const char* end) {
    const CharsMap& map = impl_.map;
    bool in_breaker = false;    // breaker_ has seen the character at p
    bool skipped_ascii = false;  // breaker_ has not seen the characters just before p
    while (p < end) {
      // Two ASCII characters in a row, except CR LF, never share a cluster.
      const unsigned char c = static_cast<unsigned char>(*p);
      if (c < 128 && impl_.unmapped_ascii[c] && (p + 1 == end || !(p[1] & 0x80))) {
        out_.push_back(*p++);
        skipped_ascii = true, in_breaker = false;
        continue;
      }
      if (skipped_ascii) breaker_.Next(kAny);
      skipped_ascii = false;
      const char* next = p;
      const uint16_t props = unicode_.Props(DecodeUtf8(&next));
      if (!in_breaker) breaker_.Next(props);
      const char *char_end = next, *cluster_end = next;
      in_breaker = false;
      while (cluster_end < end) {
        next = cluster_end;
        if ((in_breaker = breaker_.Next(unicode_.Props(DecodeUtf8(&next))))) break;
        cluster_end = next;
      }
      size_t n;
      const char* mapped = cluster_end - p < 6 ? map.Find(p, cluster_end, &n) : nullptr;
      if (mapped) {
        out_.append(mapped, n);
      } else if (char_end == cluster_end) {
        out_.append(p, cluster_end);
      } else {
        for (const char* q = p; q < cluster_end; q = next) {
          next = q;
          DecodeUtf8(&next);
          if ((mapped = map.Find(q, next, &n))) out_.append(mapped, n);
          else out_.append(q, next);
        }
      }
      p = cluster_end;
    }
  }

  void Bert(const char* p, const char* end, uint32_t flags) {
    bool ascii = true;
    while (p < end) {
      const unsigned char b = static_cast<unsigned char>(*p);
      if (b >= ' ' && b < 127) {
        out_.push_back(*p++);
        continue;
      }
      const char* begin = p;
      const uint32_t c = DecodeUtf8(&p);
      const uint16_t props = unicode_.Props(c);
      if ((flags & kBertClean) && (props & kBertDrop)) continue;
      if ((flags & kBertClean) && (props & kSpace)) {
        out_.push_back(' ');
      } else if ((flags & kBertCjk) && IsCjk(c)) {
        out_.push_back(' ');
        out_.append(begin, p);
        out_.push_back(' ');
      } else {
        out_.append(begin, p);
      }
      ascii = ascii && c < 128;
    }
    if ((flags & kBertStripAccents) && !ascii) {
      text_.swap(out_);
      unicode_.StripAccents(text_, &out_);
    }
    if (flags & kBertLowercase) {
      text_.swap(out_);
      unicode_.Lowercase(text_, &out_);
    }
  }

  static bool IsCjk(uint32_t c) {  // the list of the original BERT code
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF) ||
           (c >= 0x2A700 && c <= 0x2B81F) || (c >= 0x2B920 && c <= 0x2CEAF) || (c >= 0xF900 && c <= 0xFAFF) ||
           (c >= 0x2F800 && c <= 0x2FA1F);
  }

  // ---- Words: split normalized text and look up each word.

  void Words(const char* p, const char* end, bool first) {
    if (p == end) return;
    if (config_.model == Config::kWordPiece) return BertWords(p, end);
    out_.clear();
    if (config_.split_whitespace) {
      while ((p = SkipSpace(p, end)) < end) {
        if (!StartsWithMetaspace(p, end)) out_ += kMetaspace;
        while (p < end && !(PropsAt(p) & kSpace)) CopyChar(&p);
      }
    } else {
      if (first && config_.prepend_metaspace && *p != ' ' && !StartsWithMetaspace(p, end)) out_ += kMetaspace;
      for (; p < end; ++p) {
        if (*p == ' ') out_ += kMetaspace;
        else out_.push_back(*p);
      }
    }
    if (!config_.split_metaspace) {
      if (first) score_ = 0, after_unk_ = false;
      return Unigram(out_.data(), out_.size());
    }
    const char* text_end = out_.data() + out_.size();
    for (p = out_.data(); p < text_end && !Full(); p = end) {
      end = p + 1;
      while (end < text_end && !StartsWithMetaspace(end, text_end)) ++end;
      if (config_.model == Config::kBpe) {
        Bpe(p, end);
        continue;
      }
      score_ = 0, after_unk_ = false;
      Unigram(p, end - p);
    }
  }

  // The most probable cut of [p, p + size) into vocabulary tokens. score_ and after_unk_ carry over
  // when a word comes in several parts.
  void Unigram(const char* p, size_t size) {
    size_t base = 0;     // everything before it is final
    size_t reached = 0;  // the largest end of a token so far
    nodes_.assign(1, Node{score_, 0, 0});
    auto offer = [&](size_t from, size_t to, double score, uint32_t id) {
      const size_t needed = to - base + 1;
      if (needed > nodes_.capacity()) {
        // At most one node per byte. When large, take all at once: growing would hold two copies.
        const size_t all = size - base + 1;
        nodes_.reserve(needed > (1u << 20) ? all : std::min(2 * needed, all));
      }
      if (needed > nodes_.size()) nodes_.resize(needed, Node{0, 0, 0});
      Node& node = nodes_[to - base];
      if (node.length == 0 || score > node.score) node = Node{score, id, static_cast<uint32_t>(to - from)};
      reached = std::max(reached, to);
    };
    for (size_t at = 0; at < size;) {
      // No token crosses this position, so the best path goes through it.
      if (reached == at) {
        EmitPath(at - base);
        base = at;
        if (Full()) return;
      }
      const double score = nodes_[at - base].score;
      const unsigned char lead = static_cast<unsigned char>(p[at]);
      const size_t char_end = std::min(size, at + (lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4));
      bool char_known = false;
      uint32_t node = 0;
      for (size_t to = at; to < size && impl_.trie.Step(&node, static_cast<unsigned char>(p[to]));) {
        ++to;
        const int64_t id = impl_.trie.Value(node);
        if (id < 0 || id >= config_.vocab_size) continue;
        offer(at, to, impl_.scores[id] + score, static_cast<uint32_t>(id));
        char_known = char_known || to == char_end;
      }
      if (!char_known) offer(at, char_end, config_.min_score - kUnkPenalty + score, config_.unk_id);
      at = char_end;
    }
    EmitPath(size - base);
  }

  // Writes the tokens of the best path to nodes_[end] and makes that the new nodes_[0].
  void EmitPath(size_t end) {
    path_.clear();
    for (size_t at = end; at > 0; at -= nodes_[at].length) path_.push_back(nodes_[at].id);
    for (size_t i = path_.size(); i-- > 0;) {
      const bool unk = path_[i] == config_.unk_id;
      if (!unk || !after_unk_) ids_->push_back(path_[i]);  // unknown characters in a row are one token
      after_unk_ = unk;
    }
    score_ = nodes_[end].score;
    nodes_.assign(1, Node{score_, 0, 0});
  }

  // Starts with one token per character, or per byte if the character is not in the vocabulary, and joins
  // neighbours: always the pair with the lowest rank, the leftmost first.
  void Bpe(const char* p, const char* end) {
    parts_.clear();
    while (p < end) {
      const char* next = p;
      DecodeUtf8(&next);
      uint32_t node = 0;
      bool found = true;
      for (const char* q = p; q < next; ++q) found = found && impl_.trie.Step(&node, static_cast<unsigned char>(*q));
      const int64_t id = found ? impl_.trie.Value(node) : -1;
      if (id >= 0) AddPart(id);
      else
        for (; p < next; ++p) AddPart(impl_.byte_ids[static_cast<unsigned char>(*p)]);
      p = next;
    }
    joins_.clear();
    for (size_t i = 0; i + 1 < parts_.size(); i++) Offer(static_cast<uint32_t>(i), static_cast<uint32_t>(i + 1));
    while (!joins_.empty()) {
      const Join join = joins_.front();
      std::pop_heap(joins_.begin(), joins_.end());
      joins_.pop_back();
      Part& left = parts_[join.at];
      if (left.gone || left.next == kNoPart) continue;
      // The pair may have changed since. The reference compares only the result, so we do too.
      const Merge* merge = impl_.merges.Find(left.id, parts_[left.next].id);
      if (!merge || merge->result != join.result) continue;
      Part& right = parts_[left.next];
      left.id = join.result;
      right.gone = true;
      left.next = right.next;
      if (left.next != kNoPart) parts_[left.next].previous = join.at;
      if (left.previous != kNoPart) Offer(left.previous, join.at);
      if (left.next != kNoPart) Offer(join.at, left.next);
    }
    for (const Part& part : parts_)
      if (!part.gone) ids_->push_back(part.id);
  }

  void AddPart(int64_t id) {
    const uint32_t at = static_cast<uint32_t>(parts_.size());
    if (at) parts_.back().next = at;
    parts_.push_back(Part{id < 0 ? config_.unk_id : static_cast<uint32_t>(id), at ? at - 1 : kNoPart, kNoPart, false});
  }

  void Offer(uint32_t left, uint32_t right) {
    const Merge* merge = impl_.merges.Find(parts_[left].id, parts_[right].id);
    if (!merge) return;
    joins_.push_back(Join{merge->rank, left, merge->result});
    std::push_heap(joins_.begin(), joins_.end());
  }

  void BertWords(const char* p, const char* end) {
    while (p < end && !Full()) {
      const char* next = p;
      uint16_t props = unicode_.Props(DecodeUtf8(&next));
      if (!(props & (kSpace | kBertPunct))) {
        while (next < end && !(PropsAt(next) & (kSpace | kBertPunct))) DecodeUtf8(&next);
      }
      if (!(props & kSpace)) WordPiece(p, next);
      p = next;
    }
  }

  // Takes the longest token each time. If that fails somewhere, the whole word is unknown.
  void WordPiece(const char* p, const char* end) {
    const size_t before = ids_->size();
    size_t chars = 0;
    for (const char* q = p; q < end; ++q) chars += (*q & 0xC0) != 0x80;
    bool known = chars <= config_.max_word_chars;
    for (uint32_t root = 0; known && p < end; root = impl_.subword_root) {
      const char* token_end = nullptr;
      int64_t token = 0;
      uint32_t node = root;
      for (const char* q = p; q < end && impl_.trie.Step(&node, static_cast<unsigned char>(*q));) {
        ++q;
        const int64_t id = impl_.trie.Value(node);
        if (id >= 0) token = id, token_end = q;
      }
      known = token_end && (before == ids_->size() || impl_.subword_root != 0);
      if (known) ids_->push_back(token), p = token_end;
    }
    if (!known) {
      ids_->resize(before);
      ids_->push_back(config_.unk_id);
    }
  }

  const Impl& impl_;
  const Config& config_;
  const Unicode& unicode_;
  const size_t limit_;
  std::vector<int64_t>* ids_;

  std::string text_, out_;  // current text, and the result of the current step
  GraphemeBreaker breaker_;
  std::vector<Node> nodes_;
  std::vector<uint32_t> path_;
  std::vector<Part> parts_;
  std::vector<Join> joins_;
  double score_ = 0;
  bool after_unk_ = false;
};

}  // namespace

bool Tokenizer::Impl::Encode(const char* text, size_t size, size_t limit, std::vector<int64_t>* ids) const {
  ids->clear();
  if (size > kMaxTextSize) return false;
  std::string repaired;
  if (ValidUtf8Prefix(text, size) != size) {
    ReplaceInvalidUtf8(text, size, &repaired);
    text = repaired.data(), size = repaired.size();
  }
  Encoder<Impl>(*this, limit, ids).Run(text, size);
  return true;
}

Tokenizer::Tokenizer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Tokenizer::~Tokenizer() = default;

std::unique_ptr<Tokenizer> Tokenizer::FromMemory(const void* data, size_t size, std::string* error) try {
  const char* p = static_cast<const char*>(data);
  std::unique_ptr<Impl> impl(new Impl);
  if (size < sizeof kMagic || std::memcmp(p, kMagic, 6) != 0) {  // without the version
    std::string compiled;
    if (!Compile(p, size, &compiled, error)) return nullptr;
    size = compiled.size();
    impl->owned.resize(size / 8 + 1);
    std::memcpy(impl->owned.data(), compiled.data(), size);
    p = reinterpret_cast<const char*>(impl->owned.data());
  }
  if (!impl->Open(p, size, error)) return nullptr;
  return std::unique_ptr<Tokenizer>(new Tokenizer(std::move(impl)));
} catch (const std::exception& e) {
  Fail(error, e.what());
  return nullptr;
}

std::unique_ptr<Tokenizer> Tokenizer::Load(const std::string& path, std::string* error) {
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  struct stat st;
  void* mapping = MAP_FAILED;
  if (fd >= 0 && fstat(fd, &st) == 0 && st.st_size > 0)
    mapping = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
  if (fd >= 0) close(fd);
  if (mapping == MAP_FAILED) {
    Fail(error, "cannot read " + path);
    return nullptr;
  }
  const size_t size = static_cast<size_t>(st.st_size);
  std::unique_ptr<Tokenizer> t = FromMemory(mapping, size, error);
  if (t && t->impl_->owned.empty())
    t->impl_->mapping = mapping, t->impl_->mapping_size = size;
  else
    munmap(mapping, size);
  return t;
}

bool Tokenizer::Encode(const char* text, size_t size, size_t max_tokens, bool add_special, Encoding* out,
                       std::string* error) const {
  return EncodePair(text, size, nullptr, 0, max_tokens, add_special, out, error);
}

bool Tokenizer::EncodePair(const char* a, size_t a_size, const char* b, size_t b_size, size_t max_tokens,
                           bool add_special, Encoding* out, std::string* error) const try {
  out->ids.clear();
  out->type_ids.clear();
  const std::vector<TemplateItem>& items = b ? impl_->config.pair : impl_->config.single;
  size_t special = 0;
  for (const TemplateItem& item : items) special += add_special && item.kind == TemplateItem::kSpecial;
  if (max_tokens != 0 && max_tokens < special) return Fail(error, "max_tokens has no room for the special tokens");
  const size_t limit = max_tokens ? max_tokens - special : kNoLimit;

  std::vector<int64_t> ids[2];
  if (!impl_->Encode(a, a_size, limit, &ids[0]) || (b && !impl_->Encode(b, b_size, limit, &ids[1])))
    return Fail(error, "the text is longer than 1 GB");
  size_t n1 = ids[0].size(), n2 = ids[1].size();
  if (b && n1 + n2 > limit) {
    // Cut the longer text, then both to one half. The second half of an odd limit goes to the longer text,
    // so if both hit the limit, their full lengths matter.
    if (n1 == limit && n2 == limit && limit % 2 == 1) {
      impl_->Encode(a, a_size, kNoLimit, &ids[0]);
      impl_->Encode(b, b_size, kNoLimit, &ids[1]);
      n1 = ids[0].size(), n2 = ids[1].size();
    }
    const bool swap = n1 > n2;
    const size_t half = limit / 2;
    size_t shorter = std::min(n1, n2);
    if (shorter > half) shorter = half;
    n1 = swap ? limit - shorter : shorter;
    n2 = swap ? shorter : limit - shorter;
  }
  const size_t used[2] = {n1, n2};
  for (const TemplateItem& item : items) {
    if (item.kind == TemplateItem::kSpecial) {
      if (add_special) out->ids.push_back(item.id);
    } else {
      const std::vector<int64_t>& text = ids[item.kind == TemplateItem::kTextB];
      out->ids.insert(out->ids.end(), text.begin(), text.begin() + used[item.kind == TemplateItem::kTextB]);
    }
    out->type_ids.resize(out->ids.size(), item.type_id);
  }
  return true;
} catch (const std::exception& e) {
  return Fail(error, e.what());
}

size_t Tokenizer::vocab_size() const { return impl_->config.vocab_size; }
int64_t Tokenizer::unk_id() const { return impl_->config.unk_id; }

int64_t Tokenizer::TokenId(const std::string& token) const {
  for (const AddedToken& t : impl_->config.added)
    if (t.text == token) return t.id;
  uint32_t node = 0;
  for (char c : token)
    if (!impl_->trie.Step(&node, static_cast<unsigned char>(c))) return -1;
  return impl_->trie.Value(node);
}

}  // namespace vai
