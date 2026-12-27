// vai.classify(id, text USING PARAMETERS categories = 'refund|delivery problem|...' [, max_tokens]) OVER (PARTITION BEST)
//   RETURNS (id, category, probability)
//
// Chooses one of several named categories for each text, without examples. The id can have any simple type and
// comes back unchanged. A library of its own, because the model is large: vai.embed and vai.learn work without it.
#include "common.h"

#include "classifier.h"
#include "text_limit.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace Vertica;

RegisterLibrary("Moshe Goldberg", __DATE__, "1", "26.3", "", "vertica-ai-udx: choosing one of several named categories", "", "");

namespace {

const char kName[] = "vai.classify";

std::vector<std::string> Categories(ServerInterface& srv) {
  ParamReader parameters = srv.getParamReader();
  const bool there = parameters.containsParameter("categories") && !parameters.getStringRef("categories").isNull();
  return vai::ParseCategories(there ? parameters.getStringRef("categories").str() : "");
}

size_t MaxTokens(ServerInterface& srv) { return vai::MaxTokens(srv, vai::kDefaultClassifyTokens, vai::kMaxClassifyTokens); }

class Classify : public TransformFunction {
  void setup(ServerInterface& srv, const SizedColumnTypes& arguments) override {
    try {
      const auto files = vai::InstalledFiles(srv);
      const auto find = [&](const char* name) { return vai::InstalledFile(files, name, "make deploy_classify"); };
      const size_t max_tokens = MaxTokens(srv);
      const auto classifier = vai::Classifier::Get({vai::RuntimeFile(files), find("model.onnx"), find("classify.tok")}, max_tokens);
      classification_.reset(new vai::Classification(classifier, Categories(srv), max_tokens));
      id_.reset(new vai::IdColumn(arguments.getColumnType(0)));
      ready_ = true;
    } VAI_CATCH(kName)
  }

  // Comes from another thread at any time.
  void cancel(ServerInterface&) override {
    if (ready_) classification_->Stop();
  }

  void processPartition(ServerInterface&, PartitionReader& in, PartitionWriter& out) override {
    try {
      const auto stopped = [&] { return isCanceled(); };
      do {
        const bool no_text = in.isNull(1) || vai::IsBlank(in.getStringRef(1).data(), in.getStringRef(1).length());
        if (!no_text && !classification_->Run(in.getStringRef(1).data(), in.getStringRef(1).length(), stopped)) return;
        if (in.isNull(0)) out.setNull(0);
        else id_->Write(out, 0, id_->Read(in, 0));
        if (no_text) {
          out.setNull(1);
          out.setNull(2);
        } else {
          out.getStringRef(1).copy(classification_->category());
          out.setFloat(2, classification_->probability());
        }
        out.next();
      } while (in.next() && !stopped());
    } VAI_CATCH(kName)
  }

  std::unique_ptr<vai::Classification> classification_;
  std::unique_ptr<vai::IdColumn> id_;
  std::atomic<bool> ready_{false};
};

class ClassifyFactory : public TransformFunctionFactory {
 public:
  void getPrototype(ServerInterface&, ColumnTypes& arguments, ColumnTypes& result) override {
    arguments.addAny();
    result.addAny();
  }
  void getReturnType(ServerInterface& srv, const SizedColumnTypes& arguments, SizedColumnTypes& result) override {
    try {
      vai::CheckIdAndTexts(arguments);
      size_t longest = 0;
      for (const std::string& name : Categories(srv)) longest = std::max(longest, name.size());
      MaxTokens(srv);
      result.addArg(arguments.getColumnType(0), "id");
      result.addVarchar(static_cast<int32>(longest), "category");
      result.addFloat("probability");
    } VAI_CATCH(kName)
  }
  void getParameterType(ServerInterface&, SizedColumnTypes& types) override {
    types.addVarchar(65000, "categories", {true, false, false, "The names of the categories, separated by |"});
    types.addInt("max_tokens", {true, false, false, "Limit for categories and text together; default 512, at most 1024"});
  }
  // The working memory of one instance, and its share of the model, which all instances of a session have in
  // common. The number of instances is not known here; it is about the number of cores if the pool allows it.
  void getPerInstanceResources(ServerInterface& srv, VResources& resources) override {
    try {
      const size_t cores = std::max(1u, std::thread::hardware_concurrency());
      resources.scratchMemory = static_cast<vint>((vai::ClassifyWorkMb(MaxTokens(srv)) + vai::kClassifierMb / cores) * 1024 * 1024);
    } VAI_CATCH(kName)
  }
  TransformFunction* createTransformFunction(ServerInterface& srv) override { return vt_createFuncObject<Classify>(srv.allocator); }
};

}  // namespace

RegisterFactory(ClassifyFactory);
