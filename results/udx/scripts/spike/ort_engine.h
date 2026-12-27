// Spike: ONNX Runtime behind a small class, loaded with dlopen through its C API.
// The C API is ABI stable, so the library needs no ONNX Runtime at link time.
#pragma once
#include "onnxruntime_c_api.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vai_spike {

struct SessionOptions {
    std::string runtime;      // path of libonnxruntime.so.1
    std::string model;        // path of the .onnx file
    int  intra = 1;           // threads of one Run call (1 = only the calling thread)
    bool prepack = true;      // false: keep MatMul weights in the mapped file, slower
    bool arena = true;        // CPU memory arena
    std::string key() const;
};

// One loaded model. run() may be called by many threads at the same time.
class Model {
public:
    explicit Model(const SessionOptions &o);
    ~Model();
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    int dimensions() const { return dims_; }
    double load_seconds() const { return load_seconds_; }

    // A handle that lets another thread stop a running call.
    struct Canceler;
    std::shared_ptr<Canceler> make_canceler() const;
    static void cancel(Canceler &c);

    // ids: rows x width, padded with pad_id; lengths: tokens of each row.
    // out: rows x dimensions() floats (mean pooling over the real tokens). Throws on error or cancel.
    void run(const std::int64_t *ids, const int *lengths, std::size_t rows, std::size_t width,
             float *out, Canceler *c) const;

    static constexpr std::int64_t pad_id = 1;

private:
    const OrtApi *api_;
    OrtEnv *env_ = nullptr;
    OrtSession *session_ = nullptr;
    OrtMemoryInfo *mem_ = nullptr;
    int dims_ = 0;
    double load_seconds_ = 0;
    std::vector<std::string> inputs_, outputs_;
};

// One Model per process and option set. loaded_now tells whether this call loaded it.
std::shared_ptr<Model> shared_model(const SessionOptions &o, bool &loaded_now);
std::size_t shared_model_count();

} // namespace vai_spike
