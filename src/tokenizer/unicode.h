// UTF-8 and Unicode character properties for the tokenizer.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vai {

// Grapheme cluster classes of UAX #29. The order must match gen_unicode_tables.py.
enum GraphemeClass : uint8_t {
  kAny, kCR, kLF, kControl, kExtend, kZWJ, kRegional, kPrepend, kSpacingMark,
  kL, kV, kT, kLV, kLVT, kPictographic, kInCBConsonant
};

// Property bits above the 4-bit grapheme class.
enum : uint16_t {
  kGraphemeMask = 15,
  kInCBLinker = 1 << 4,
  kInCBExtend = 1 << 5,
  kSpace = 1 << 6,
  kBertDrop = 1 << 7,         // removed by the BERT normalizer
  kBertPunct = 1 << 8,        // a word of its own for BERT
  kMarkNonspacing = 1 << 9,   // removed when BERT strips accents
  kMapped = 1 << 10,          // has a lowercase form, a decomposition or a combining class
  kLetter = 1 << 11,          // letter or digit that normalization leaves as a letter or digit
};

class Unicode {
 public:
  Unicode();
  // c must be below 0x110000.
  uint16_t Props(uint32_t c) const { return pages_[page_index_[c >> 8] + (c & 255)]; }

  // Unicode NFD followed by removal of nonspacing marks, for text without invalid UTF-8.
  void StripAccents(const std::string& in, std::string* out) const;
  void Lowercase(const std::string& in, std::string* out) const;

 private:
  std::vector<uint32_t> page_index_;
  std::vector<uint16_t> pages_;
};

// Finds grapheme cluster boundaries, one character at a time.
class GraphemeBreaker {
 public:
  // True if there is a boundary between the previous character and one with these properties.
  bool Next(uint16_t props);

 private:
  uint8_t before_ = kControl;       // a break before the first character
  bool odd_regional_ = false;       // odd number of regional indicators so far in this run
  uint8_t emoji_ = 0;               // 1: pictographic Extend*, 2: the same followed by ZWJ
  bool consonant_ = false;          // InCB consonant followed by linkers and extends only
  bool linker_ = false;             // a linker since the last other character
};

// Reads one character of valid UTF-8 and moves *p behind it.
inline uint32_t DecodeUtf8(const char** p) {
  const unsigned char* s = reinterpret_cast<const unsigned char*>(*p);
  if (s[0] < 0x80) return *p += 1, s[0];
  if (s[0] < 0xE0) return *p += 2, (s[0] & 31u) << 6 | (s[1] & 63u);
  if (s[0] < 0xF0) return *p += 3, (s[0] & 15u) << 12 | (s[1] & 63u) << 6 | (s[2] & 63u);
  return *p += 4, (s[0] & 7u) << 18 | (s[1] & 63u) << 12 | (s[2] & 63u) << 6 | (s[3] & 63u);
}

void AppendUtf8(uint32_t c, std::string* out);

// Length of the valid UTF-8 at the start of the text.
size_t ValidUtf8Prefix(const char* text, size_t size);

// Copies the text, with U+FFFD for each invalid part (the same rule as Python's errors="replace").
void ReplaceInvalidUtf8(const char* text, size_t size, std::string* out);

}  // namespace vai
