// ONNX Runtime behind a small class. The runtime is loaded with dlopen and used through its C API, which
// is ABI stable: our library needs it only at run time, and a missing file gives an error message.
#pragma once

#include "onnxruntime_c_api.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vai {

template <class T>
using OrtHandle = std::unique_ptr<T, void (*)(T*)>;

class OnnxSession {
 public:
  // Lets another thread stop a running call. A canceler that was used stays used.
  class Canceler {
   public:
    void Cancel();

   private:
    friend class OnnxSession;
    explicit Canceler(const OrtApi* api);
    const OrtApi* api_;
    OrtHandle<OrtRunOptions> options_;
  };

  struct Input {
    const char* name;
    const std::vector<int64_t>* data;
    std::vector<int64_t> shape;
  };

  // Every call uses one thread, the caller's: Vertica decides how many instances run.
  // arena: ONNX Runtime keeps the memory of the largest calls for the next ones. A little faster.
  // Throws std::runtime_error; so do the methods.
  OnnxSession(const std::string& runtime, const std::string& path, bool arena);

  std::unique_ptr<Canceler> NewCanceler() const;

  const std::vector<std::string>& inputs() const { return inputs_; }
  // The shape of the first output, -1 for a free size. Throws if it does not hold floats.
  std::vector<int64_t> OutputShape() const;

  // Computes the first output. It must have `expected` elements and lives until the next call with the same
  // handle. Any number of threads may call Run at the same time.
  const float* Run(const std::vector<Input>& inputs, size_t expected, const Canceler& canceler, OrtHandle<OrtValue>* result) const;
  OrtHandle<OrtValue> NewResult() const;

  // Writes a copy of a model with its weights in a second file, OUT.data. That file is mapped into
  // memory, so all processes on a host share one copy.
  static void SplitWeights(const std::string& runtime, const std::string& in, const std::string& out);

 private:
  const OrtApi* api_;
  OrtHandle<OrtSession> session_;
  OrtHandle<OrtMemoryInfo> memory_;
  std::vector<std::string> inputs_;
  std::string output_;
};

}  // namespace vai
