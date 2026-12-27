#include "unicode.h"

#include <algorithm>
#include <cstring>
#include <iterator>

namespace vai {
namespace {

struct PropRange { uint32_t first, last; uint16_t value; };
struct LowerPair { uint32_t from, to; };
struct Decomposition { uint32_t from; uint32_t to[4]; };

#include "unicode_tables.inc"

constexpr uint32_t kHangulFirst = 0xAC00, kHangulLast = 0xD7A3;

// The entry of a table sorted by its first field that may hold c, or null.
template <class T, size_t N>
const T* Find(const T (&table)[N], uint32_t T::*key, uint32_t c) {
  const T* it = std::upper_bound(std::begin(table), std::end(table), c,
                                 [key](uint32_t x, const T& row) { return x < row.*key; });
  return it == std::begin(table) ? nullptr : it - 1;
}

uint32_t CombiningClass(uint32_t c) {
  const PropRange* r = Find(kCombiningClass, &PropRange::first, c);
  return r && c <= r->last ? r->value : 0;
}

// Length of the valid character at p, or minus the number of bytes to replace by one U+FFFD.
int CheckChar(const unsigned char* p, const unsigned char* end) {
  unsigned char c = p[0];
  if (c < 0x80) return 1;
  int length = c >= 0xC2 && c < 0xE0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0;
  if (length == 0) return -1;
  // The second byte has a smaller range after some first bytes: no overlong forms, no surrogates.
  unsigned char low = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80;
  unsigned char high = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
  for (int i = 1; i < length; i++) {
    if (p + i == end || p[i] < low || p[i] > high) return -i;
    low = 0x80, high = 0xBF;
  }
  return length;
}

}  // namespace

Unicode::Unicode() : page_index_(0x1100), pages_(256) {  // page 0 of pages_ has no properties
  uint16_t page[256];
  const PropRange* range = std::begin(kPropRanges);
  for (uint32_t start = 0; start < 0x110000; start += 256) {
    std::memset(page, 0, sizeof page);
    for (; range != std::end(kPropRanges) && range->first < start + 256; ++range) {
      for (uint32_t c = std::max(range->first, start); c <= range->last && c < start + 256; c++)
        page[c - start] = range->value;
      if (range->last >= start + 256) break;
    }
    for (uint32_t c = std::max(start, kHangulFirst); c <= kHangulLast && c < start + 256; c++)
      page[c - start] = static_cast<uint16_t>(((c - kHangulFirst) % 28 ? kLVT : kLV) | kMapped | kLetter);
    // Neighbouring pages are often the same.
    size_t last = pages_.size() - 256;
    if (std::memcmp(page, &pages_[0], sizeof page) == 0) {
      page_index_[start >> 8] = 0;
    } else {
      if (std::memcmp(page, &pages_[last], sizeof page) != 0) {
        last = pages_.size();
        pages_.insert(pages_.end(), page, page + 256);
      }
      page_index_[start >> 8] = static_cast<uint32_t>(last);
    }
  }
}

void Unicode::StripAccents(const std::string& in, std::string* out) const {
  out->clear();
  std::vector<std::pair<uint32_t, uint32_t>> marks;  // (combining class, character), to be sorted
  auto flush = [&] {
    std::stable_sort(marks.begin(), marks.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& m : marks) AppendUtf8(m.second, out);
    marks.clear();
  };
  auto add = [&](uint32_t c) {
    uint16_t props = Props(c);
    uint32_t cc = props & kMapped ? CombiningClass(c) : 0;
    if (cc == 0 && !marks.empty()) flush();
    if (props & kMarkNonspacing) return;
    if (cc == 0)
      AppendUtf8(c, out);
    else
      marks.emplace_back(cc, c);
  };
  const char *p = in.data(), *end = p + in.size();
  while (p < end) {
    if (static_cast<unsigned char>(*p) < 0x80) {
      if (!marks.empty()) flush();
      out->push_back(*p++);
      continue;
    }
    uint32_t c = DecodeUtf8(&p);
    if (c >= kHangulFirst && c <= kHangulLast) {
      uint32_t s = c - kHangulFirst;
      add(0x1100 + s / 588);
      add(0x1161 + s % 588 / 28);
      if (s % 28) add(0x11A7 + s % 28);
      continue;
    }
    const Decomposition* d = Props(c) & kMapped ? Find(kNfd, &Decomposition::from, c) : nullptr;
    if (d && d->from == c) {
      for (uint32_t part : d->to)
        if (part) add(part);
    } else {
      add(c);
    }
  }
  flush();
}

void Unicode::Lowercase(const std::string& in, std::string* out) const {
  out->clear();
  const char *p = in.data(), *end = p + in.size();
  while (p < end) {
    unsigned char b = static_cast<unsigned char>(*p);
    if (b < 0x80) {
      out->push_back(static_cast<char>(b >= 'A' && b <= 'Z' ? b + 32 : b));
      p++;
      continue;
    }
    uint32_t c = DecodeUtf8(&p);
    const LowerPair* l = Props(c) & kMapped ? Find(kLower, &LowerPair::from, c) : nullptr;
    AppendUtf8(l && l->from == c ? l->to : c, out);
    if (c == 0x130) AppendUtf8(0x307, out);  // the only character with a two-character lowercase
  }
}

bool GraphemeBreaker::Next(uint16_t props) {
  const uint8_t before = before_, after = props & kGraphemeMask;
  bool join;
  if (before == kCR && after == kLF) join = true;                                         // GB3
  else if (before == kControl || before == kCR || before == kLF) join = false;            // GB4
  else if (after == kControl || after == kCR || after == kLF) join = false;               // GB5
  else if (before == kL && (after == kL || after == kV || after == kLV || after == kLVT)) join = true;
  else if ((before == kLV || before == kV) && (after == kV || after == kT)) join = true;  // GB7
  else if ((before == kLVT || before == kT) && after == kT) join = true;                  // GB8
  else if (after == kExtend || after == kZWJ || after == kSpacingMark) join = true;       // GB9, GB9a
  else if (before == kPrepend) join = true;                                               // GB9b
  else if (after == kInCBConsonant) join = consonant_ && linker_;                         // GB9c
  else if (after == kPictographic) join = emoji_ == 2;                                    // GB11
  else if (after == kRegional) join = odd_regional_;                                      // GB12, GB13
  else join = false;

  odd_regional_ = after == kRegional && !odd_regional_;
  emoji_ = after == kPictographic ? 1 : after == kExtend && emoji_ == 1 ? 1 : after == kZWJ && emoji_ == 1 ? 2 : 0;
  if (props & kInCBLinker) {
    linker_ = true;
  } else if (!(props & kInCBExtend)) {
    linker_ = false;
    consonant_ = after == kInCBConsonant;
  }
  before_ = after;
  return !join;
}

void AppendUtf8(uint32_t c, std::string* out) {
  char b[4];
  size_t n = 0;
  if (c < 0x80) {
    b[n++] = static_cast<char>(c);
  } else {
    if (c < 0x800) {
      b[n++] = static_cast<char>(0xC0 | c >> 6);
    } else {
      if (c < 0x10000) {
        b[n++] = static_cast<char>(0xE0 | c >> 12);
      } else {
        b[n++] = static_cast<char>(0xF0 | c >> 18);
        b[n++] = static_cast<char>(0x80 | (c >> 12 & 63));
      }
      b[n++] = static_cast<char>(0x80 | (c >> 6 & 63));
    }
    b[n++] = static_cast<char>(0x80 | (c & 63));
  }
  out->append(b, n);
}

size_t ValidUtf8Prefix(const char* text, size_t size) {
  const unsigned char* begin = reinterpret_cast<const unsigned char*>(text);
  const unsigned char *p = begin, *end = begin + size;
  while (p < end) {
    uint64_t word;
    if (end - p >= 8 && (std::memcpy(&word, p, 8), (word & 0x8080808080808080u) == 0)) {
      p += 8;
      continue;
    }
    int n = CheckChar(p, end);
    if (n < 0) break;
    p += n;
  }
  return static_cast<size_t>(p - begin);
}

void ReplaceInvalidUtf8(const char* text, size_t size, std::string* out) {
  out->clear();
  while (size > 0) {
    size_t good = ValidUtf8Prefix(text, size);
    out->append(text, good);
    if (good == size) break;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(text) + good;
    size_t bad = static_cast<size_t>(-CheckChar(p, p + (size - good)));
    out->append("\xEF\xBF\xBD");
    text += good + bad;
    size -= good + bad;
  }
}

}  // namespace vai
