// A hash that is the same on every machine and in every version: folds and random picks depend on it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace vai {

inline uint64_t Mix(uint64_t h) {  // the last step of splitmix64
  h = (h ^ h >> 30) * 0xBF58476D1CE4E5B9u;
  h = (h ^ h >> 27) * 0x94D049BB133111EBu;
  return h ^ h >> 31;
}

inline uint64_t Hash(const void* data, size_t size, uint64_t seed) {
  const char* p = static_cast<const char*>(data);
  uint64_t h = Mix(seed + 0x9E3779B97F4A7C15u) ^ size;
  for (; size > 0;) {
    uint64_t word = 0;
    const size_t part = size < 8 ? size : 8;
    std::memcpy(&word, p, part);
    h = Mix(h ^ word) + 0x9E3779B97F4A7C15u;
    p += part;
    size -= part;
  }
  return Mix(h);
}

}  // namespace vai
