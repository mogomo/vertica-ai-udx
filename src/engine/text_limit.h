// The size of texts.
#pragma once

#include <algorithm>
#include <cstddef>

namespace vai {

// Longer texts are cut to this many bytes, before a whole character. It limits the memory of the tokenizer.
constexpr size_t kMaxTextBytes = 64000;

inline size_t LimitText(const char* text, size_t size) {
  if (size <= kMaxTextBytes) return size;
  size = kMaxTextBytes;
  // Not inside a character. At most 3 steps back: more continuation bytes are not UTF-8 anyway.
  for (int i = 0; i < 3 && (static_cast<unsigned char>(text[size]) & 0xC0) == 0x80; i++) size--;
  return size;
}

// True for a text without anything but spaces, tabs and line ends.
inline bool IsBlank(const char* text, size_t size) {
  return std::all_of(text, text + size, [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); });
}

}  // namespace vai
