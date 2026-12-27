// The compiled tokenizer: what compile.cpp writes and tokenizer.cpp reads. Internal.
//
// File: Header, then the sections, each at a multiple of 8 bytes, little-endian. Everything read from
// the file is checked against its bounds when it is used, so a damaged file cannot crash the process.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace vai {

constexpr char kMagic[8] = {'V', 'A', 'I', 'T', 'O', 'K', '0', '1'};  // change it with the format

enum SectionId { kConfigSection, kMapTrieSection, kMapTextSection, kTrieSection, kModelSection, kSections };

// The last section belongs to the model: the scores of Unigram, or the merges of BPE.
struct Header {
  char magic[8];
  uint64_t size;      // of the whole file
  uint64_t checksum;  // of everything after the header
  struct { uint64_t offset, size; } sections[kSections];
};

// Detects damage, not manipulation.
inline uint64_t Checksum(const char* data, size_t size) {
  uint64_t h = size, word;
  for (; size >= 8; data += 8, size -= 8) {
    std::memcpy(&word, data, 8);
    h = (h ^ word) * 0x9E3779B97F4A7C15u;
    h ^= h >> 32;
  }
  for (; size > 0; data++, size--) h = (h ^ static_cast<unsigned char>(*data)) * 0x9E3779B97F4A7C15u;
  return h ^ h >> 32;
}

// Vocabulary: a double-array trie over the bytes of the tokens. The child for byte b of the unit u is
// units[u.base ^ b], if its label is b. Unused units have the label 0xFF, which is never in UTF-8.
struct TrieUnit {
  uint32_t base;         // kNoChildren if there are none
  uint32_t label_value;  // label in the low 8 bits, token id + 1 above; 0: no token ends here
};
constexpr uint32_t kNoChildren = 0xFFFFFFFF;
constexpr uint32_t kMaxVocab = (1u << 24) - 2;

struct TrieView {
  const TrieUnit* units = nullptr;
  size_t size = 0;

  // Moves *node (0 is the root) to its child for the byte. False if there is none.
  bool Step(uint32_t* node, unsigned char byte) const {
    size_t next = units[*node].base ^ byte;
    if (next >= size || (units[next].label_value & 0xFF) != byte) return false;
    *node = static_cast<uint32_t>(next);
    return true;
  }
  // The token that ends at this node, or -1.
  int64_t Value(uint32_t node) const { return static_cast<int64_t>(units[node].label_value >> 8) - 1; }
};

// BPE: the token that stands for one byte of a character that is not in the vocabulary.
inline std::string ByteToken(int byte) {
  const char* hex = "0123456789ABCDEF";
  return std::string("<0x") + hex[byte >> 4 & 15] + hex[byte & 15] + ">";
}

// BPE: a hash table of the merges, with a power of two as size and at least one empty place.
struct Merge {
  uint32_t left, right;  // token ids
  uint32_t rank;         // lower is merged first
  uint32_t result;       // kNoMerge: an empty place
};
constexpr uint32_t kNoMerge = 0xFFFFFFFF;

struct MergeView {
  const Merge* table = nullptr;
  size_t size = 0;

  static size_t Place(uint32_t left, uint32_t right, size_t size) {
    return static_cast<size_t>(((static_cast<uint64_t>(left) << 32 | right) * 0x9E3779B97F4A7C15u) >> 32) & (size - 1);
  }
  const Merge* Find(uint32_t left, uint32_t right) const {
    size_t at = Place(left, right, size);
    for (size_t i = 0; i < size && table[at].result != kNoMerge; i++, at = (at + 1) & (size - 1))
      if (table[at].left == left && table[at].right == right) return &table[at];
    return nullptr;
  }
};

enum NormOpType : uint32_t {
  kPrecompiled,         // SentencePiece character map
  kCollapseSpaces,      // two or more ' ' become one
  kCollapseWhitespace,  // any run of whitespace becomes one ' '
  kReplaceChars,        // single ASCII punctuation characters become a string
  kStrip,               // whitespace at the start (kStripLeft) and the end (kStripRight)
  kBert,                // flags below
};
enum : uint32_t { kStripLeft = 1, kStripRight = 2 };
enum : uint32_t { kBertClean = 1, kBertCjk = 2, kBertStripAccents = 4, kBertLowercase = 8 };

struct NormOp {
  uint32_t type = 0, flags = 0;
  std::vector<std::string> replace;  // kReplaceChars: 128 strings, empty for no change
};

struct AddedToken {
  std::string text;
  uint32_t id = 0, lstrip = 0, rstrip = 0, normalized = 0;
};

struct TemplateItem {
  enum : uint32_t { kSpecial, kTextA, kTextB };
  uint32_t kind = 0, id = 0, type_id = 0;
};

struct Config {
  enum : uint32_t { kUnigram, kWordPiece, kBpe };
  uint32_t model = 0, vocab_size = 0, unk_id = 0;
  double min_score = 0;              // Unigram
  std::string subword_prefix;        // WordPiece
  uint32_t max_word_chars = 0;       // WordPiece
  uint32_t split_whitespace = 0;     // words end at whitespace
  uint32_t split_metaspace = 0;      // words start at each U+2581
  uint32_t prepend_metaspace = 0;
  uint32_t chunked = 0;              // long texts may be processed in parts, see tokenizer.cpp
  std::vector<NormOp> norm_ops;
  std::vector<AddedToken> added;
  std::vector<TemplateItem> single, pair;
};

// One description of the config section for reading and writing. Io has Field(uint32_t&),
// Field(double&), Field(std::string&) and Count(vector&).
template <class Io>
void VisitConfig(Io& io, Config& c) {
  io.Field(c.model), io.Field(c.vocab_size), io.Field(c.unk_id), io.Field(c.min_score);
  io.Field(c.subword_prefix), io.Field(c.max_word_chars);
  io.Field(c.split_whitespace), io.Field(c.split_metaspace), io.Field(c.prepend_metaspace);
  io.Field(c.chunked);
  io.Count(c.norm_ops);
  for (NormOp& op : c.norm_ops) {
    io.Field(op.type), io.Field(op.flags);
    io.Count(op.replace);
    for (std::string& s : op.replace) io.Field(s);
  }
  io.Count(c.added);
  for (AddedToken& t : c.added)
    io.Field(t.text), io.Field(t.id), io.Field(t.lstrip), io.Field(t.rstrip), io.Field(t.normalized);
  for (auto* items : {&c.single, &c.pair}) {
    io.Count(*items);
    for (TemplateItem& t : *items) io.Field(t.kind), io.Field(t.id), io.Field(t.type_id);
  }
}

// The SentencePiece character map: a trie with 32-bit units (Darts), and zero-terminated strings.
struct CharsMap {
  const uint32_t* units = nullptr;
  size_t units_size = 0;
  const char* text = nullptr;
  size_t text_size = 0;

  // The replacement for the SHORTEST prefix of [p, end) in the map, or null. SentencePiece itself
  // takes the longest; the ids of the Hugging Face package need the shortest.
  const char* Find(const char* p, const char* end, size_t* length) const {
    if (units_size == 0) return nullptr;
    size_t pos = Offset(units[0]);
    for (; p < end && *p != '\0'; ++p) {
      const uint32_t byte = static_cast<unsigned char>(*p);
      pos ^= byte;
      if (pos >= units_size || (units[pos] & 0x800000FFu) != byte) return nullptr;
      const uint32_t unit = units[pos];
      pos ^= Offset(unit);
      if (unit >> 8 & 1) {
        const size_t start = pos < units_size ? units[pos] & 0x7FFFFFFFu : text_size;
        // A valid map never points outside the text or into the middle of a character.
        if (start >= text_size || (text[start] & 0xC0) == 0x80) return *length = 0, "";
        const void* zero = std::memchr(text + start, 0, text_size - start);
        *length = zero ? static_cast<size_t>(static_cast<const char*>(zero) - (text + start)) : text_size - start;
        return text + start;
      }
    }
    return nullptr;
  }
  static size_t Offset(uint32_t unit) { return static_cast<size_t>(unit >> 10) << ((unit & 512) >> 6); }
};

}  // namespace vai
