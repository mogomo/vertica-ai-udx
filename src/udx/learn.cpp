// vai.learn(vec, label BOOLEAN [USING PARAMETERS model]) OVER (...) RETURNS (rule, examples, positives, cv_f1)
// vai.learn(vec, label VARCHAR [USING PARAMETERS model]) OVER (...) RETURNS (rule, examples, categories, cv_accuracy)
//
// Learns a rule from marked examples, one rule per partition: yes or no, or one of several categories. Rows
// without a vector or a label do not count.
#include "common.h"

#include "learner.h"

#include <stdexcept>
#include <string>

using namespace Vertica;

namespace {

const char kName[] = "vai.learn";

std::string ModelName(ServerInterface& srv) {
  std::string model;
  ParamReader parameters = srv.getParamReader();
  if (parameters.containsParameter("model") && !parameters.getStringRef("model").isNull()) model = parameters.getStringRef("model").str();
  if (!model.empty() && !vai::IsModelName(model))
    throw std::runtime_error("the model name may have only letters, digits and . _ - and at most 64 characters");
  return model;
}

// Reads the examples of a partition. label(in) is the label of a row.
template <class Learner, class Label, class Stopped>
void ReadExamples(PartitionReader& in, Learner* learner, Label label, Stopped stopped) {
  do {
    if (in.isNull(0) || in.isNull(1)) continue;
    size_t size = 0;
    const vfloat* vector = vai::ReadVector(in, 0, &size);
    learner->Add(vector, size, label(in));
  } while (in.next() && !stopped());
}

void WriteResult(PartitionWriter& out, const std::string& rule, size_t examples, size_t classes, bool has_quality, double quality) {
  out.getStringRef(0).copy(rule);
  out.setInt(1, static_cast<vint>(examples));
  out.setInt(2, static_cast<vint>(classes));
  if (has_quality) out.setFloat(3, quality);
  else out.setNull(3);
  out.next();
}

class Learn : public TransformFunction {
  void processPartition(ServerInterface& srv, PartitionReader& in, PartitionWriter& out) override {
    try {
      const auto stopped = [&] { return isCanceled(); };
      vai::Learner learner;
      ReadExamples(in, &learner, [](PartitionReader& row) { return row.getBoolRef(1) == vbool_true; }, stopped);
      const std::string model = ModelName(srv);
      vai::LearnResult result;
      if (!learner.Learn(stopped, &result)) return;
      result.rule.model = model;
      WriteResult(out, result.rule.ToText(), result.examples, result.positives, result.has_cv_f1, result.cv_f1);
    } VAI_CATCH(kName)
  }
};

class LearnCategories : public TransformFunction {
  void processPartition(ServerInterface& srv, PartitionReader& in, PartitionWriter& out) override {
    try {
      const auto stopped = [&] { return isCanceled(); };
      vai::CategoryLearner learner;
      ReadExamples(in, &learner, [](PartitionReader& row) { return row.getStringRef(1).str(); }, stopped);
      vai::CategoryResult result;
      if (!learner.Learn(ModelName(srv), stopped, &result)) return;
      WriteResult(out, result.rule.ToText(), result.examples, result.rule.names.size(), result.has_cv_accuracy, result.cv_accuracy);
    } VAI_CATCH(kName)
  }
};

class LearnFactory : public TransformFunctionFactory {
 public:
  void getPrototype(ServerInterface&, ColumnTypes& arguments, ColumnTypes& result) override {
    arguments.addArrayType(Float8OID);
    arguments.addBool();
    AddResult(result);
  }
  void getReturnType(ServerInterface&, const SizedColumnTypes&, SizedColumnTypes& result) override { NameResult(result, "positives", "cv_f1"); }
  void getParameterType(ServerInterface&, SizedColumnTypes& types) override {
    types.addVarchar(128, "model", {true, false, false, "Name of the model that made the vectors; written into the rule"});
  }
  void getPerInstanceResources(ServerInterface&, VResources& resources) override { DeclareMemory(resources, 1); }
  TransformFunction* createTransformFunction(ServerInterface& srv) override { return vt_createFuncObject<Learn>(srv.allocator); }

 protected:
  static void AddResult(ColumnTypes& result) {
    result.addVarchar();
    result.addInt();
    result.addInt();
    result.addFloat();
  }
  static void NameResult(SizedColumnTypes& result, const char* classes, const char* quality) {
    result.addVarchar(static_cast<int32>(vai::kMaxRuleBytes), "rule");
    result.addInt("examples");
    result.addInt(classes);
    result.addFloat(quality);
  }
  // tables: how many tables of kMaxNumbers the training needs
  static void DeclareMemory(VResources& resources, int tables) {
    resources.scratchMemory = static_cast<vint>(vai::Learner::kMaxNumbers * sizeof(double) * 5 / 4) * tables;
  }
};

class LearnCategoriesFactory : public LearnFactory {
 public:
  void getPrototype(ServerInterface&, ColumnTypes& arguments, ColumnTypes& result) override {
    arguments.addArrayType(Float8OID);
    arguments.addVarchar();
    AddResult(result);
  }
  void getReturnType(ServerInterface&, const SizedColumnTypes&, SizedColumnTypes& result) override {
    NameResult(result, "categories", "cv_accuracy");
  }
  void getPerInstanceResources(ServerInterface&, VResources& resources) override { DeclareMemory(resources, 2); }
  TransformFunction* createTransformFunction(ServerInterface& srv) override { return vt_createFuncObject<LearnCategories>(srv.allocator); }
};

}  // namespace

RegisterFactory(LearnFactory);
RegisterFactory(LearnCategoriesFactory);
