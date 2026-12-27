#include "loading.h"

#include <fstream>
#include <malloc.h>
#include <stdexcept>

namespace vai {
namespace {

// The memory that programs can still get without swapping, or -1 if the system does not say.
long AvailableMb() {
  std::ifstream in("/proc/meminfo");
  std::string key, rest;
  long kb = 0;
  while (in >> key >> kb && std::getline(in, rest))
    if (key == "MemAvailable:") return kb / 1024;
  return -1;
}

}  // namespace

std::unique_ptr<const Tokenizer> LoadTokenizer(const std::string& path) {
  std::string error;
  auto tokenizer = Tokenizer::Load(path, &error);
  if (!tokenizer) throw std::runtime_error("cannot load the tokenizer " + path + ": " + error);
  return tokenizer;
}

void CheckMemory(size_t needed_mb, size_t keep_free_mb) {
  const long available = AvailableMb();
  if (available >= 0 && static_cast<size_t>(available) < needed_mb + keep_free_mb)
    throw std::runtime_error("not enough memory on this node: " + std::to_string(available) + " MB are available, " + std::to_string(needed_mb) + " MB are needed and " +
                             std::to_string(keep_free_mb) + " MB must stay free. Try again later, or with a smaller max_tokens");
}

void ReturnFreedMemory() {
#ifdef __GLIBC__
  malloc_trim(0);
#endif
}

}  // namespace vai
