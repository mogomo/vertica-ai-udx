// Loading models: once per process, and only if the host has the memory.
#pragma once

#include "tokenizer.h"

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace vai {

// Throws std::runtime_error.
std::unique_ptr<const Tokenizer> LoadTokenizer(const std::string& path);

// Throws std::runtime_error if the host would have less than keep_free_mb of available memory afterwards.
void CheckMemory(size_t needed_mb, size_t keep_free_mb);

// Gives freed memory back to the system: a session can stay open for hours, and the C library keeps much of it.
void ReturnFreedMemory();

// The first call with a key loads the model, other threads wait; later calls return the same object.
// check(loaded) runs before, for one thread at a time, and may throw.
template <class T>
std::shared_ptr<const T> LoadOnce(const std::string& key, const std::function<void(bool loaded)>& check, const std::function<std::shared_ptr<const T>()>& load) {
  static std::mutex mutex;
  // Never destroyed: ONNX Runtime must not be torn down at process exit.
  static auto* models = new std::map<std::string, std::shared_ptr<const T>>;
  std::lock_guard<std::mutex> guard(mutex);
  const auto it = models->find(key);
  check(it != models->end());
  return it != models->end() ? it->second : models->emplace(key, load()).first->second;
}

}  // namespace vai
