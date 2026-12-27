#include "ort_engine.h"

#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

#include <dlfcn.h>

namespace vai_spike {
namespace {

const OrtApi *load_api(const std::string &path)
{
    static std::mutex m;
    static const OrtApi *api = nullptr;
    std::lock_guard<std::mutex> g(m);
    if (api) return api;
    // RTLD_LOCAL keeps the symbols private. RTLD_NODELETE: a library that started threads must stay mapped.
    void *h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!h) throw std::runtime_error(std::string("cannot load ONNX Runtime: ") + dlerror());
    using Base = const OrtApiBase *(*)();
    Base base = reinterpret_cast<Base>(dlsym(h, "OrtGetApiBase"));
    if (!base) throw std::runtime_error("OrtGetApiBase not found in " + path);
    api = base()->GetApi(ORT_API_VERSION);
    if (!api) throw std::runtime_error(std::string("ONNX Runtime is too old: ") + base()->GetVersionString());
    return api;
}

void check(const OrtApi *api, OrtStatus *s, const char *what)
{
    if (!s) return;
    std::string msg = std::string(what) + ": " + api->GetErrorMessage(s);
    api->ReleaseStatus(s);
    throw std::runtime_error(msg);
}

} // namespace

std::string SessionOptions::key() const
{
    return model + "|" + std::to_string(intra) + (prepack ? "|p" : "|-") + (arena ? "|a" : "|-");
}

struct Model::Canceler {
    const OrtApi *api = nullptr;
    OrtRunOptions *opts = nullptr;
    ~Canceler() { if (opts) api->ReleaseRunOptions(opts); }
};

Model::Model(const SessionOptions &o) : api_(load_api(o.runtime))
{
    const auto t0 = std::chrono::steady_clock::now();
    check(api_, api_->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "vai", &env_), "CreateEnv");
    OrtSessionOptions *so = nullptr;
    check(api_, api_->CreateSessionOptions(&so), "CreateSessionOptions");
    std::unique_ptr<OrtSessionOptions, void (*)(OrtSessionOptions *)> guard(so, api_->ReleaseSessionOptions);
    check(api_, api_->SetIntraOpNumThreads(so, o.intra), "SetIntraOpNumThreads");
    check(api_, api_->SetInterOpNumThreads(so, 1), "SetInterOpNumThreads");
    check(api_, api_->SetSessionExecutionMode(so, ORT_SEQUENTIAL), "SetSessionExecutionMode");
    check(api_, api_->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL), "SetSessionGraphOptimizationLevel");
    if (!o.prepack) check(api_, api_->AddSessionConfigEntry(so, "session.disable_prepacking", "1"), "disable_prepacking");
    if (!o.arena) check(api_, api_->DisableCpuMemArena(so), "DisableCpuMemArena");
    check(api_, api_->CreateSession(env_, o.model.c_str(), so, &session_), "CreateSession");
    check(api_, api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_), "CreateCpuMemoryInfo");

    OrtAllocator *al = nullptr;
    check(api_, api_->GetAllocatorWithDefaultOptions(&al), "GetAllocator");
    std::size_t n = 0;
    check(api_, api_->SessionGetInputCount(session_, &n), "InputCount");
    for (std::size_t i = 0; i < n; ++i) {
        char *s = nullptr;
        check(api_, api_->SessionGetInputName(session_, i, al, &s), "InputName");
        inputs_.push_back(s);
        check(api_, api_->AllocatorFree(al, s), "Free");
    }
    char *s = nullptr;
    check(api_, api_->SessionGetOutputName(session_, 0, al, &s), "OutputName");
    outputs_.push_back(s);
    check(api_, api_->AllocatorFree(al, s), "Free");

    OrtTypeInfo *ti = nullptr;
    check(api_, api_->SessionGetOutputTypeInfo(session_, 0, &ti), "OutputTypeInfo");
    const OrtTensorTypeAndShapeInfo *shape = nullptr;
    check(api_, api_->CastTypeInfoToTensorInfo(ti, &shape), "CastTypeInfo");
    std::size_t rank = 0;
    check(api_, api_->GetDimensionsCount(shape, &rank), "DimensionsCount");
    std::vector<std::int64_t> d(rank);
    check(api_, api_->GetDimensions(shape, d.data(), rank), "Dimensions");
    api_->ReleaseTypeInfo(ti);
    if (rank != 3 || d[2] <= 0) throw std::runtime_error("model output is not (batch, tokens, dimensions)");
    dims_ = static_cast<int>(d[2]);
    load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Model::~Model()
{
    if (mem_) api_->ReleaseMemoryInfo(mem_);
    if (session_) api_->ReleaseSession(session_);
    if (env_) api_->ReleaseEnv(env_);
}

std::shared_ptr<Model::Canceler> Model::make_canceler() const
{
    auto c = std::make_shared<Canceler>();
    c->api = api_;
    check(api_, api_->CreateRunOptions(&c->opts), "CreateRunOptions");
    return c;
}

void Model::cancel(Canceler &c)
{
    if (OrtStatus *s = c.api->RunOptionsSetTerminate(c.opts)) c.api->ReleaseStatus(s);
}

void Model::run(const std::int64_t *ids, const int *lengths, std::size_t rows, std::size_t width,
                float *out, Canceler *c) const
{
    std::vector<std::int64_t> mask(rows * width, 0), types(rows * width, 0);
    for (std::size_t r = 0; r < rows; ++r)
        for (int t = 0; t < lengths[r]; ++t) mask[r * width + t] = 1;
    const std::int64_t dims[2] = {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(width)};

    std::vector<OrtValue *> in(inputs_.size(), nullptr);
    std::vector<const char *> names;
    OrtValue *result = nullptr;
    struct Release {
        const OrtApi *api; std::vector<OrtValue *> &in; OrtValue *&out;
        ~Release() { for (OrtValue *v : in) if (v) api->ReleaseValue(v); if (out) api->ReleaseValue(out); }
    } release{api_, in, result};
    for (std::size_t i = 0; i < inputs_.size(); ++i) {
        const std::string &n = inputs_[i];
        const std::int64_t *src = n == "input_ids" ? ids : n == "attention_mask" ? mask.data() : n == "token_type_ids" ? types.data() : nullptr;
        if (!src) throw std::runtime_error("unknown model input " + n);
        check(api_, api_->CreateTensorWithDataAsOrtValue(mem_, const_cast<std::int64_t *>(src), rows * width * sizeof(std::int64_t),
                                                         dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in[i]), "CreateTensor");
        names.push_back(n.c_str());
    }
    const char *out_name = outputs_[0].c_str();
    check(api_, api_->Run(session_, c ? c->opts : nullptr, names.data(), in.data(), in.size(), &out_name, 1, &result), "Run");
    float *h = nullptr;
    check(api_, api_->GetTensorMutableData(result, reinterpret_cast<void **>(&h)), "GetTensorData");

    const std::size_t D = dims_;
    std::memset(out, 0, rows * D * sizeof(float));
    for (std::size_t r = 0; r < rows; ++r) {
        float *o = out + r * D;
        for (int t = 0; t < lengths[r]; ++t) {
            const float *x = h + (r * width + t) * D;
            for (std::size_t k = 0; k < D; ++k) o[k] += x[k];
        }
        const float s = 1.0f / static_cast<float>(lengths[r] > 0 ? lengths[r] : 1);
        for (std::size_t k = 0; k < D; ++k) o[k] *= s;
    }
}

namespace {
std::mutex registry_mutex;
std::map<std::string, std::shared_ptr<Model>> &registry()
{
    // Never destroyed: ONNX Runtime must not be torn down from a static destructor.
    static auto *r = new std::map<std::string, std::shared_ptr<Model>>;
    return *r;
}
} // namespace

std::shared_ptr<Model> shared_model(const SessionOptions &o, bool &loaded_now)
{
    std::lock_guard<std::mutex> g(registry_mutex); // the other instances wait while the first one loads
    auto &slot = registry()[o.key()];
    loaded_now = !slot;
    if (!slot) slot = std::make_shared<Model>(o);
    return slot;
}

std::size_t shared_model_count()
{
    std::lock_guard<std::mutex> g(registry_mutex);
    return registry().size();
}

} // namespace vai_spike
