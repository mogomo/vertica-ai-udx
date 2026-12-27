#include "onnx_session.h"

#include "onnxruntime_session_options_config_keys.h"

#include <mutex>
#include <stdexcept>
#include <unistd.h>

#include <dlfcn.h>

namespace vai {
namespace {

void Check(const OrtApi* api, OrtStatus* status, const std::string& what) {
  if (!status) return;
  const std::string message = what + ": " + api->GetErrorMessage(status);
  api->ReleaseStatus(status);
  throw std::runtime_error(message);
}

void NeedFile(const std::string& path, const char* what) {
  if (access(path.c_str(), R_OK) != 0) throw std::runtime_error(std::string(what) + " is missing or not readable: " + path);
}

// One runtime per process. The path of the first call counts.
const OrtApi* Api(const std::string& runtime) {
  static std::mutex mutex;
  static const OrtApi* api = nullptr;
  std::lock_guard<std::mutex> guard(mutex);
  if (api) return api;
  NeedFile(runtime, "the ONNX Runtime library");
  // RTLD_LOCAL keeps its symbols private. RTLD_NODELETE: it must never be unloaded while threads may use it.
  void* handle = dlopen(runtime.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
  if (!handle) throw std::runtime_error(std::string("cannot load ONNX Runtime: ") + dlerror());
  const auto base = reinterpret_cast<const OrtApiBase* (*)()>(dlsym(handle, "OrtGetApiBase"));
  if (!base) throw std::runtime_error("not an ONNX Runtime library: " + runtime);
  const OrtApi* found = base()->GetApi(ORT_API_VERSION);
  if (!found) throw std::runtime_error(std::string("this ONNX Runtime is too old: ") + base()->GetVersionString());
  return api = found;
}

// One environment per process, never released: the runtime must not be torn down at process exit.
const OrtEnv* Env(const OrtApi* api) {
  static std::mutex mutex;
  static OrtEnv* env = nullptr;
  std::lock_guard<std::mutex> guard(mutex);
  if (!env) Check(api, api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "vai", &env), "ONNX Runtime does not start");
  return env;
}

OrtHandle<OrtSessionOptions> OneThread(const OrtApi* api) {
  OrtSessionOptions* raw = nullptr;
  Check(api, api->CreateSessionOptions(&raw), "session options");
  OrtHandle<OrtSessionOptions> options(raw, api->ReleaseSessionOptions);
  Check(api, api->SetIntraOpNumThreads(raw, 1), "session options");
  Check(api, api->SetInterOpNumThreads(raw, 1), "session options");
  return options;
}

OrtHandle<OrtSession> Open(const OrtApi* api, const std::string& path, const OrtSessionOptions* options) {
  NeedFile(path, "the model file");
  OrtSession* raw = nullptr;
  Check(api, api->CreateSession(Env(api), path.c_str(), options, &raw), "cannot load the model " + path);
  return OrtHandle<OrtSession>(raw, api->ReleaseSession);
}

}  // namespace

OnnxSession::Canceler::Canceler(const OrtApi* api) : api_(api), options_(nullptr, api->ReleaseRunOptions) {
  OrtRunOptions* raw = nullptr;
  Check(api, api->CreateRunOptions(&raw), "run options");
  options_.reset(raw);
}

void OnnxSession::Canceler::Cancel() {
  if (OrtStatus* status = api_->RunOptionsSetTerminate(options_.get())) api_->ReleaseStatus(status);
}

OnnxSession::OnnxSession(const std::string& runtime, const std::string& path, bool arena)
    : api_(Api(runtime)), session_(nullptr, api_->ReleaseSession), memory_(nullptr, api_->ReleaseMemoryInfo) {
  const auto options = OneThread(api_);
  Check(api_, api_->SetSessionGraphOptimizationLevel(options.get(), ORT_ENABLE_ALL), "session options");
  if (!arena) Check(api_, api_->DisableCpuMemArena(options.get()), "session options");
  session_ = Open(api_, path, options.get());
  OrtMemoryInfo* memory = nullptr;
  Check(api_, api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory), "memory info");
  memory_.reset(memory);

  OrtAllocator* allocator = nullptr;
  Check(api_, api_->GetAllocatorWithDefaultOptions(&allocator), "allocator");
  const auto take = [&](char* name) {
    const std::string copy = name;
    Check(api_, api_->AllocatorFree(allocator, name), "allocator");
    return copy;
  };
  size_t count = 0;
  Check(api_, api_->SessionGetInputCount(session_.get(), &count), "model inputs");
  for (size_t i = 0; i < count; i++) {
    char* name = nullptr;
    Check(api_, api_->SessionGetInputName(session_.get(), i, allocator, &name), "model inputs");
    inputs_.push_back(take(name));
  }
  char* name = nullptr;
  Check(api_, api_->SessionGetOutputName(session_.get(), 0, allocator, &name), "model outputs");
  output_ = take(name);
}

std::unique_ptr<OnnxSession::Canceler> OnnxSession::NewCanceler() const { return std::unique_ptr<Canceler>(new Canceler(api_)); }

OrtHandle<OrtValue> OnnxSession::NewResult() const { return OrtHandle<OrtValue>(nullptr, api_->ReleaseValue); }

std::vector<int64_t> OnnxSession::OutputShape() const {
  OrtTypeInfo* raw = nullptr;
  Check(api_, api_->SessionGetOutputTypeInfo(session_.get(), 0, &raw), "model outputs");
  const OrtHandle<OrtTypeInfo> type(raw, api_->ReleaseTypeInfo);
  const OrtTensorTypeAndShapeInfo* shape = nullptr;
  Check(api_, api_->CastTypeInfoToTensorInfo(type.get(), &shape), "model outputs");
  ONNXTensorElementDataType element = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  size_t rank = 0;
  if (shape) {
    Check(api_, api_->GetTensorElementType(shape, &element), "model outputs");
    Check(api_, api_->GetDimensionsCount(shape, &rank), "model outputs");
  }
  if (element != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) throw std::runtime_error("the first output of the model does not hold numbers of type float");
  std::vector<int64_t> d(rank);
  if (rank) Check(api_, api_->GetDimensions(shape, d.data(), rank), "model outputs");
  return d;
}

const float* OnnxSession::Run(const std::vector<Input>& inputs, size_t expected, const Canceler& canceler, OrtHandle<OrtValue>* result) const {
  std::vector<OrtHandle<OrtValue>> owned;
  std::vector<const OrtValue*> values;
  std::vector<const char*> names;
  for (const Input& input : inputs) {
    // The runtime does not write to its inputs.
    OrtValue* raw = nullptr;
    Check(api_, api_->CreateTensorWithDataAsOrtValue(memory_.get(), const_cast<int64_t*>(input.data->data()), input.data->size() * sizeof(int64_t),
                                                     input.shape.data(), input.shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &raw), "input tensor");
    owned.emplace_back(raw, api_->ReleaseValue);
    values.push_back(raw);
    names.push_back(input.name);
  }
  const char* output = output_.c_str();
  OrtValue* raw = nullptr;
  Check(api_, api_->Run(session_.get(), canceler.options_.get(), names.data(), values.data(), values.size(), &output, 1, &raw),
        "the model failed");
  result->reset(raw);

  // The sizes come from the model file: check before reading.
  OrtTensorTypeAndShapeInfo* info = nullptr;
  Check(api_, api_->GetTensorTypeAndShape(raw, &info), "result");
  const OrtHandle<OrtTensorTypeAndShapeInfo> guard(info, api_->ReleaseTensorTypeAndShapeInfo);
  size_t elements = 0;
  Check(api_, api_->GetTensorShapeElementCount(info, &elements), "result");
  if (elements != expected) throw std::runtime_error("the model gave a result of unexpected size");
  float* numbers = nullptr;
  Check(api_, api_->GetTensorMutableData(raw, reinterpret_cast<void**>(&numbers)), "result");
  return numbers;
}

void OnnxSession::SplitWeights(const std::string& runtime, const std::string& in, const std::string& out) {
  const OrtApi* api = Api(runtime);
  const auto options = OneThread(api);
  const std::string data = out.substr(out.rfind('/') + 1) + ".data";
  // No optimization here: it depends on the processor. It is done when the model is loaded.
  Check(api, api->SetSessionGraphOptimizationLevel(options.get(), ORT_DISABLE_ALL), "session options");
  Check(api, api->SetOptimizedModelFilePath(options.get(), out.c_str()), "session options");
  Check(api, api->AddSessionConfigEntry(options.get(), kOrtSessionOptionsOptimizedModelExternalInitializersFileName, data.c_str()),
        "session options");
  Check(api, api->AddSessionConfigEntry(options.get(), kOrtSessionOptionsOptimizedModelExternalInitializersMinSizeInBytes, "1024"),
        "session options");
  Open(api, in, options.get());
}

}  // namespace vai
