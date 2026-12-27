// vai.suggest(id, score [USING PARAMETERS n, first, seed]) OVER () RETURNS (id, reason, score)
//
// The rows that a person should mark next, see src/engine/picker.h. Leave out marked rows with WHERE.
#include "common.h"

#include "picker.h"

#include <memory>
#include <stdexcept>
#include <string>

using namespace Vertica;

namespace {

const char kName[] = "vai.suggest";

class Suggest : public TransformFunction {
  void setup(ServerInterface&, const SizedColumnTypes& arguments) override { id_.reset(new vai::IdColumn(arguments.getColumnType(0))); }

  void processPartition(ServerInterface& srv, PartitionReader& in, PartitionWriter& out) override {
    try {
      ParamReader parameters = srv.getParamReader();
      const auto number = [&](const char* name, vint value) { return parameters.containsParameter(name) ? parameters.getIntRef(name) : value; };
      const vint n = number("n", 10), seed = number("seed", 1);
      if (n < 1 || n > 1000) throw std::runtime_error("n must be from 1 to 1000");
      const bool first = parameters.containsParameter("first") && parameters.getBoolRef("first") == vbool_true;

      vai::Picker picker(static_cast<size_t>(n), first, static_cast<uint64_t>(seed));
      do {
        if (in.isNull(0) || in.isNull(1)) continue;
        picker.Add(id_->Read(in, 0), in.getFloatRef(1));
      } while (in.next() && !isCanceled());
      if (isCanceled()) return;
      for (const auto& pick : picker.Choose()) {
        id_->Write(out, 0, pick.id);
        out.getStringRef(1).copy(pick.reason);
        out.setFloat(2, pick.score);
        out.next();
      }
    } VAI_CATCH(kName)
  }

  std::unique_ptr<vai::IdColumn> id_;
};

class SuggestFactory : public TransformFunctionFactory {
 public:
  void getPrototype(ServerInterface&, ColumnTypes& arguments, ColumnTypes& result) override {
    arguments.addAny();
    result.addAny();
  }
  void getReturnType(ServerInterface&, const SizedColumnTypes& arguments, SizedColumnTypes& result) override {
    try {
      if (arguments.getColumnCount() != 2) throw std::runtime_error("two arguments are needed: an id and a score");
      vai::IdColumn::Check(arguments.getColumnType(0));
      if (!arguments.getColumnType(1).isFloat()) throw std::runtime_error("the score must be a FLOAT. Add ::FLOAT to another number");
      result.addArg(arguments.getColumnType(0), "id");
      result.addVarchar(6, "reason");
      result.addFloat("score");
    } VAI_CATCH(kName)
  }
  void getParameterType(ServerInterface&, SizedColumnTypes& types) override {
    types.addInt("n", {true, false, false, "How many rows to choose, default 10"});
    types.addBool("first", {true, false, false, "First round: half the highest scores, half random"});
    types.addInt("seed", {true, false, false, "Another number gives other random rows, default 1"});
  }
  TransformFunction* createTransformFunction(ServerInterface& srv) override { return vt_createFuncObject<Suggest>(srv.allocator); }
};

}  // namespace

RegisterFactory(SuggestFactory);
