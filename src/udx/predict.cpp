// vai.predict(vec, rule)  RETURNS FLOAT    the probability that the row belongs to the learned class, or, with a
//                                          rule for several categories, that of the most probable one
// vai.matches(vec, rule)  RETURNS BOOLEAN  whether it reaches the threshold in the rule; only for yes/no rules
// vai.category(vec, rule) RETURNS VARCHAR  the most probable category; only for rules for several categories
//
// NULL if an argument is NULL or the vector has no direction (all zero, or an element that is NULL).
#include "common.h"

#include "rule.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace Vertica;

namespace {

struct AnyRule {
  std::string text;
  bool has_categories;
  vai::Rule yes_no;
  vai::CategoryRule categories;

  size_t dimensions() const { return has_categories ? categories.dimensions : yes_no.weights.size(); }
  const std::string& model() const { return has_categories ? categories.model : yes_no.model; }
};

// Rules that were read before. The rule is mostly the same in all rows, or one of a few.
class RuleCache {
 public:
  const AnyRule& Get(const VString& text) {
    for (const AnyRule& r : rules_)
      if (r.text.size() == text.length() && std::memcmp(r.text.data(), text.data(), r.text.size()) == 0) return r;
    AnyRule rule;
    rule.text = text.str();
    rule.has_categories = vai::CategoryRule::IsOne(rule.text.data(), rule.text.size());
    if (rule.has_categories) rule.categories = vai::CategoryRule::FromText(rule.text.data(), rule.text.size());
    else rule.yes_no = vai::Rule::FromText(rule.text.data(), rule.text.size());
    if (rules_.size() == 32) rules_.clear();
    rules_.push_back(std::move(rule));
    return rules_.back();
  }

 private:
  std::vector<AnyRule> rules_;
};

// What the three functions do with a rule and a vector of the right size. False for NULL.
struct Predict {
  static constexpr const char* kName = "vai.predict";
  static bool Set(const AnyRule& rule, const vfloat* vector, BlockWriter& out) {
    double probability = 0;
    size_t best = 0;
    if (!(rule.has_categories ? rule.categories.Choose(vector, &best, &probability) : rule.yes_no.Score(vector, &probability))) return false;
    out.setFloat(probability);
    return true;
  }
};

struct Matches {
  static constexpr const char* kName = "vai.matches";
  static bool Set(const AnyRule& rule, const vfloat* vector, BlockWriter& out) {
    if (rule.has_categories) throw std::runtime_error("this rule chooses one of several categories. Use vai.category(vec, rule) = 'NAME'");
    double probability = 0;
    if (!rule.yes_no.Score(vector, &probability)) return false;
    out.setBool(probability >= rule.yes_no.threshold ? vbool_true : vbool_false);
    return true;
  }
};

struct Category {
  static constexpr const char* kName = "vai.category";
  static bool Set(const AnyRule& rule, const vfloat* vector, BlockWriter& out) {
    if (!rule.has_categories) throw std::runtime_error("this rule answers yes or no. Use vai.matches(vec, rule)");
    double probability = 0;
    size_t best = 0;
    if (!rule.categories.Choose(vector, &best, &probability)) return false;
    out.getStringRef().copy(rule.categories.names[best]);
    return true;
  }
};

template <class Use>
class Apply : public ScalarFunction {
  void processBlock(ServerInterface&, BlockReader& in, BlockWriter& out) override {
    try {
      do {
        if (in.isNull(0) || in.isNull(1)) {
          out.setNull();
        } else {
          const AnyRule& rule = rules_.Get(in.getStringRef(1));
          size_t size = 0;
          const vfloat* vector = vai::ReadVector(in, 0, &size);
          if (size != rule.dimensions())
            throw std::runtime_error("the vector has " + std::to_string(size) + " elements, the rule needs " + std::to_string(rule.dimensions()) +
                                     (rule.model() == "-" ? "" : " from the model " + rule.model()));
          if (!Use::Set(rule, vector, out)) out.setNull();
        }
        out.next();
      } while (in.next());
    } VAI_CATCH(Use::kName)
  }
  RuleCache rules_;
};

template <class Use>
class ApplyFactory : public ScalarFunctionFactory {
 public:
  // Not strict: with RETURN_NULL_ON_NULL_INPUT a WHERE clause took 7 times longer.
  ApplyFactory() { vol = IMMUTABLE; }
  void getPrototype(ServerInterface&, ColumnTypes& arguments, ColumnTypes& result) override {
    arguments.addArrayType(Float8OID);
    arguments.addVarchar();
    AddResult(result, static_cast<Use*>(nullptr));
  }
  void getReturnType(ServerInterface& srv, const SizedColumnTypes& arguments, SizedColumnTypes& result) override {
    SizeResult(srv, arguments, result, static_cast<Use*>(nullptr));
  }
  ScalarFunction* createScalarFunction(ServerInterface& srv) override { return vt_createFuncObject<Apply<Use>>(srv.allocator); }

 private:
  static void AddResult(ColumnTypes& result, Predict*) { result.addFloat(); }
  static void AddResult(ColumnTypes& result, Matches*) { result.addBool(); }
  static void AddResult(ColumnTypes& result, Category*) { result.addVarchar(); }
  template <class Other>
  void SizeResult(ServerInterface& srv, const SizedColumnTypes& arguments, SizedColumnTypes& result, Other*) {
    ScalarFunctionFactory::getReturnType(srv, arguments, result);
  }
  void SizeResult(ServerInterface&, const SizedColumnTypes&, SizedColumnTypes& result, Category*) {
    result.addVarchar(static_cast<int32>(vai::kMaxCategoryBytes), "category");
  }
};

using PredictFactory = ApplyFactory<Predict>;
using MatchesFactory = ApplyFactory<Matches>;
using CategoryFactory = ApplyFactory<Category>;

}  // namespace

RegisterFactory(PredictFactory);
RegisterFactory(MatchesFactory);
RegisterFactory(CategoryFactory);
