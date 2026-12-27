// vai.embed_rows(id, text [USING PARAMETERS model, max_tokens]) OVER (PARTITION BEST) RETURNS (id, vec)
//
// The same vectors as vai.embed, for many rows: Vertica runs several instances per node. The id can have
// any simple type and comes back unchanged.
#include "embedding.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Vertica;

namespace {

const char kName[] = "vai.embed_rows";

class EmbedRows : public TransformFunction {
  void setup(ServerInterface& srv, const SizedColumnTypes& arguments) override {
    try {
      worker_.Setup(srv);
      id_.reset(new vai::IdColumn(arguments.getColumnType(0)));
    } VAI_CATCH(kName)
  }

  void cancel(ServerInterface&) override { worker_.Cancel(); }

  void processPartition(ServerInterface&, PartitionReader& in, PartitionWriter& out) override {
    try {
      const auto stopped = [&] { return isCanceled(); };
      vai::TextBatch& batch = worker_.batch();
      bool more = true;
      while (more) {
        batch.Clear();
        rows_.clear();
        do {
          rows_.push_back({id_->Read(in, 0), in.isNull(0), in.isNull(1)});
          if (!rows_.back().no_text) batch.Add(in.getStringRef(1).data(), in.getStringRef(1).length());
          more = in.next();
        } while (more && rows_.size() < batch.good_size());
        if (!batch.Run(stopped)) return;
        size_t i = 0;
        for (const Row& row : rows_) {
          if (row.no_id) out.setNull(0);
          else id_->Write(out, 0, row.id);
          if (row.no_text) out.setNull(1);
          else vai::WriteVector(out, 1, batch.vector(i++), batch.dimensions());
          out.next();
        }
      }
    } VAI_CATCH(kName)
  }

  vai::Worker worker_;
  struct Row {
    std::string id;
    bool no_id, no_text;
  };
  std::unique_ptr<vai::IdColumn> id_;
  std::vector<Row> rows_;
};

class EmbedRowsFactory : public TransformFunctionFactory {
 public:
  void getPrototype(ServerInterface&, ColumnTypes& arguments, ColumnTypes& result) override {
    arguments.addAny();
    result.addAny();
  }
  void getReturnType(ServerInterface& srv, const SizedColumnTypes& arguments, SizedColumnTypes& result) override {
    try {
      vai::CheckIdAndTexts(arguments);
      result.addArg(arguments.getColumnType(0), "id");
      vai::AddVectorColumn(srv, result, "vec");
    } VAI_CATCH(kName)
  }
  void getParameterType(ServerInterface&, SizedColumnTypes& types) override { vai::AddParameters(types); }
  void getPerInstanceResources(ServerInterface& srv, VResources& resources) override {
    try {
      vai::DeclareMemory(srv, resources);
    } VAI_CATCH(kName)
  }
  TransformFunction* createTransformFunction(ServerInterface& srv) override { return vt_createFuncObject<EmbedRows>(srv.allocator); }
};

}  // namespace

RegisterFactory(EmbedRowsFactory);
