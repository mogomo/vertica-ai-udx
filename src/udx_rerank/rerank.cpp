// vai.rerank(id, query, passage [USING PARAMETERS max_tokens]) OVER (PARTITION BY MOD(HASH(id), 16))
//   RETURNS (id, score)
//
// Says how well each passage answers the query, from 0 to 1: a second, better look at the first results of a vector
// search. The id can have any simple type and comes back unchanged. A library of its own, like vai.classify.
#include "common.h"

#include "reranker.h"
#include "text_limit.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>

using namespace Vertica;

RegisterLibrary("Moshe Goldberg", __DATE__, "1", "26.3", "", "vertica-ai-udx: a better order for search results", "", "");

namespace {

const char kName[] = "vai.rerank";

size_t MaxTokens(ServerInterface& srv) { return vai::MaxTokens(srv, vai::kDefaultRerankTokens, vai::kMaxRerankTokens); }

class Rerank : public TransformFunction {
  void setup(ServerInterface& srv, const SizedColumnTypes& arguments) override {
    try {
      const auto files = vai::InstalledFiles(srv);
      const auto find = [&](const char* name) { return vai::InstalledFile(files, name, "make deploy_rerank"); };
      const size_t max_tokens = MaxTokens(srv);
      reranking_.reset(new vai::Reranking(vai::Reranker::Get({vai::RuntimeFile(files), find("rerank.onnx"), find("rerank.tok")}, max_tokens), max_tokens));
      id_.reset(new vai::IdColumn(arguments.getColumnType(0)));
      ready_ = true;
    } VAI_CATCH(kName)
  }

  // Comes from another thread at any time.
  void cancel(ServerInterface&) override {
    if (ready_) reranking_->Stop();
  }

  void processPartition(ServerInterface&, PartitionReader& in, PartitionWriter& out) override {
    try {
      const auto stopped = [&] { return isCanceled(); };
      const auto missing = [&](size_t column) { return in.isNull(column) || vai::IsBlank(in.getStringRef(column).data(), in.getStringRef(column).length()); };
      do {
        const bool no_score = missing(1) || missing(2);
        if (!no_score) {
          const VString &query = in.getStringRef(1), &passage = in.getStringRef(2);
          if (!reranking_->Run(query.data(), query.length(), passage.data(), passage.length(), stopped)) return;
        }
        if (in.isNull(0)) out.setNull(0);
        else id_->Write(out, 0, id_->Read(in, 0));
        if (no_score) out.setNull(1);
        else out.setFloat(1, reranking_->score());
        out.next();
      } while (in.next() && !stopped());
    } VAI_CATCH(kName)
  }

  std::unique_ptr<vai::Reranking> reranking_;
  std::unique_ptr<vai::IdColumn> id_;
  std::atomic<bool> ready_{false};
};

class RerankFactory : public TransformFunctionFactory {
 public:
  void getPrototype(ServerInterface&, ColumnTypes& arguments, ColumnTypes& result) override {
    arguments.addAny();
    result.addAny();
  }
  void getReturnType(ServerInterface& srv, const SizedColumnTypes& arguments, SizedColumnTypes& result) override {
    try {
      vai::CheckIdAndTexts(arguments, 2, "three arguments are needed: an id, a query and a passage");
      MaxTokens(srv);
      result.addArg(arguments.getColumnType(0), "id");
      result.addFloat("score");
    } VAI_CATCH(kName)
  }
  void getParameterType(ServerInterface&, SizedColumnTypes& types) override {
    types.addInt("max_tokens", {true, false, false, "Limit for query and passage together; default 512, at most 1024"});
  }
  // The working memory of one instance, and its share of the model, as in vai.classify.
  void getPerInstanceResources(ServerInterface& srv, VResources& resources) override {
    try {
      const size_t cores = std::max(1u, std::thread::hardware_concurrency());
      resources.scratchMemory = static_cast<vint>((vai::RerankWorkMb(MaxTokens(srv)) + vai::kRerankerMb / cores) * 1024 * 1024);
    } VAI_CATCH(kName)
  }
  TransformFunction* createTransformFunction(ServerInterface& srv) override { return vt_createFuncObject<Rerank>(srv.allocator); }
};

}  // namespace

RegisterFactory(RerankFactory);
