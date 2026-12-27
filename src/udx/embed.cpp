// vai.embed(text [USING PARAMETERS model, max_tokens]) RETURNS ARRAY[FLOAT]
//
// One text to one vector, for a query text, new rows and small sets. Vertica runs a scalar function in
// one thread per node; embed_rows is the one for many rows.
#include "embedding.h"

#include <chrono>
#include <stdexcept>
#include <vector>

using namespace Vertica;

namespace {

const char kName[] = "vai.embed";

// Vertica stops a fenced function that needs more than 60 seconds for one block of rows (setting
// UDxFencedBlockTimeout), with an error that does not help. We stop earlier and say what to do.
constexpr std::chrono::seconds kBlockLimit{50};

class Embed : public ScalarFunction {
  void setup(ServerInterface& srv, const SizedColumnTypes&) override {
    try {
      worker_.Setup(srv);
    } VAI_CATCH(kName)
  }

  void cancel(ServerInterface&) override { worker_.Cancel(); }

  void processBlock(ServerInterface&, BlockReader& in, BlockWriter& out) override {
    try {
      const auto end = std::chrono::steady_clock::now() + kBlockLimit;
      const auto stopped = [&] {
        if (std::chrono::steady_clock::now() > end)
          throw std::runtime_error("more than 50 seconds for one block of rows. For many or long texts use "
                                   "SELECT vai.embed_rows(id, text) OVER (PARTITION BEST) FROM ...");
        return isCanceled();
      };
      vai::TextBatch& batch = worker_.batch();
      bool more = true;
      while (more) {
        batch.Clear();
        null_.clear();
        do {
          null_.push_back(in.isNull(0));
          if (!null_.back()) batch.Add(in.getStringRef(0).data(), in.getStringRef(0).length());
          more = in.next();
        } while (more && null_.size() < batch.good_size());
        if (!batch.Run(stopped)) return;
        size_t i = 0;
        for (const bool is_null : null_) {
          if (is_null) out.setNull();
          else vai::WriteVector(out, 0, batch.vector(i++), batch.dimensions());
          out.next();
        }
      }
    } VAI_CATCH(kName)
  }

  vai::Worker worker_;
  std::vector<bool> null_;
};

// Two functions with the same name: a text constant has no type yet when Vertica looks for a function
// with any argument type, and is refused there.
class EmbedFactory : public ScalarFunctionFactory {
 public:
  EmbedFactory() { vol = IMMUTABLE; }
  void getPrototype(ServerInterface&, ColumnTypes& arguments, ColumnTypes& result) override {
    arguments.addVarchar();
    result.addArrayType(Float8OID);
  }
  void getReturnType(ServerInterface& srv, const SizedColumnTypes&, SizedColumnTypes& result) override {
    try {
      vai::AddVectorColumn(srv, result, "embed");
    } VAI_CATCH(kName)
  }
  void getParameterType(ServerInterface&, SizedColumnTypes& types) override { vai::AddParameters(types); }
  void getPerInstanceResources(ServerInterface& srv, VResources& resources) override {
    try {
      vai::DeclareMemory(srv, resources);
    } VAI_CATCH(kName)
  }
  ScalarFunction* createScalarFunction(ServerInterface& srv) override { return vt_createFuncObject<Embed>(srv.allocator); }
};

class EmbedLongFactory : public EmbedFactory {
 public:
  void getPrototype(ServerInterface&, ColumnTypes& arguments, ColumnTypes& result) override {
    arguments.addLongVarchar();
    result.addArrayType(Float8OID);
  }
};

}  // namespace

RegisterFactory(EmbedFactory);
RegisterFactory(EmbedLongFactory);
