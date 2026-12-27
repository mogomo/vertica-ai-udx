#include "learner.h"

#include "hash.h"
#include "minimize.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vai {
namespace {

constexpr double kStrength = 7.5;
constexpr double kLeastSpread = 0.05;  // for examples that are almost the same
constexpr double kPrecision = 1e-10;

// log(1 + exp(-m)) without overflow
double LogLoss(double m) { return m > 0 ? std::log1p(std::exp(-m)) : -m + std::log1p(std::exp(m)); }

double Cost(double c, size_t examples, size_t classes, size_t of_class) {
  return c * static_cast<double>(examples) / (static_cast<double>(classes) * static_cast<double>(of_class));
}

// Yes or no. The variables are the weights and, as the last one, the bias.
class YesNo : public Function {
 public:
  struct Row {
    const double* x;
    bool label;
  };
  YesNo(std::vector<Row> rows, size_t dims, double c) : rows_(std::move(rows)), dims_(dims), curve_(rows_.size()) {
    size_t positives = 0;
    for (const Row& r : rows_) positives += r.label;
    cost_[0] = Cost(c, rows_.size(), 2, rows_.size() - positives);
    cost_[1] = Cost(c, rows_.size(), 2, positives);
  }

  double Value(const Vector& w) override {
    double sum = 0.5 * Dot(w.data(), w.data(), dims_);
    for (const Row& r : rows_) sum += cost_[r.label] * LogLoss(r.label ? Product(r, w) : -Product(r, w));
    return sum;
  }
  void Gradient(const Vector& w, Vector* g) override {
    std::fill(g->begin(), g->end(), 0.0);
    for (size_t i = 0; i < rows_.size(); i++) {
      const Row& r = rows_[i];
      const double p = 1 / (1 + std::exp(-Product(r, w)));
      curve_[i] = cost_[r.label] * p * (1 - p);
      Collect(cost_[r.label] * (p - (r.label ? 1 : 0)), r, g);
    }
    AddScaled(1, w.data(), dims_, g->data());
  }
  void Curve(const Vector& direction, Vector* image) override {
    std::fill(image->begin(), image->end(), 0.0);
    for (size_t i = 0; i < rows_.size(); i++) Collect(curve_[i] * Product(rows_[i], direction), rows_[i], image);
    AddScaled(1, direction.data(), dims_, image->data());
  }

 private:
  double Product(const Row& r, const Vector& w) const { return Dot(r.x, w.data(), dims_) + w[dims_]; }
  void Collect(double d, const Row& r, Vector* to) const {
    AddScaled(d, r.x, dims_, to->data());
    (*to)[dims_] += d;
  }
  std::vector<Row> rows_;
  size_t dims_;
  double cost_[2];
  Vector curve_;
};

// One of several categories. The variables are in the order of CategoryRule::weights.
class OneOfSeveral : public Function {
 public:
  struct Row {
    const double* x;
    size_t label;
  };
  OneOfSeveral(std::vector<Row> rows, size_t dims, size_t classes, double c)
      : rows_(std::move(rows)), dims_(dims), classes_(classes), cost_(classes), p_(rows_.size() * classes), score_(classes) {
    std::vector<size_t> count(classes);
    for (const Row& r : rows_) count[r.label]++;
    for (size_t k = 0; k < classes; k++) cost_[k] = Cost(c, rows_.size(), classes, count[k]);
  }

  double Value(const Vector& w) override {
    double sum = 0.5 * Dot(w.data(), w.data(), dims_ * classes_);
    for (const Row& r : rows_) {
      Scores(r, w);
      const double top = *std::max_element(score_.begin(), score_.end());
      double all = 0;
      for (const double s : score_) all += std::exp(s - top);
      sum += cost_[r.label] * (std::log(all) + top - score_[r.label]);
    }
    return sum;
  }
  void Gradient(const Vector& w, Vector* g) override {
    std::fill(g->begin(), g->end(), 0.0);
    double* p = p_.data();
    for (const Row& r : rows_) {
      Scores(r, w);
      const double top = *std::max_element(score_.begin(), score_.end());
      double all = 0;
      for (size_t k = 0; k < classes_; k++) all += p[k] = std::exp(score_[k] - top);
      for (size_t k = 0; k < classes_; k++) {
        p[k] /= all;
        score_[k] = cost_[r.label] * (p[k] - (k == r.label ? 1 : 0));
      }
      Collect(r, g);
      p += classes_;
    }
    AddScaled(1, w.data(), dims_ * classes_, g->data());
  }
  void Curve(const Vector& direction, Vector* image) override {
    std::fill(image->begin(), image->end(), 0.0);
    const double* p = p_.data();
    for (const Row& r : rows_) {
      Scores(r, direction);
      const double mean = Dot(p, score_.data(), classes_);
      for (size_t k = 0; k < classes_; k++) score_[k] = cost_[r.label] * p[k] * (score_[k] - mean);
      Collect(r, image);
      p += classes_;
    }
    AddScaled(1, direction.data(), dims_ * classes_, image->data());
  }

 private:
  void Scores(const Row& r, const Vector& w) {
    std::copy(w.end() - static_cast<std::ptrdiff_t>(classes_), w.end(), score_.begin());
    for (size_t i = 0; i < dims_; i++) AddScaled(r.x[i], &w[i * classes_], classes_, score_.data());
  }
  void Collect(const Row& r, Vector* to) const {
    for (size_t i = 0; i < dims_; i++) AddScaled(r.x[i], score_.data(), classes_, &(*to)[i * classes_]);
    AddScaled(1, score_.data(), classes_, &(*to)[dims_ * classes_]);
  }
  std::vector<Row> rows_;
  size_t dims_, classes_;
  Vector cost_, p_, score_;
};

}  // namespace

void Examples::Add(const double* vector, size_t size, size_t label) {
  if (size == 0 || size > kMaxRuleDimensions)
    throw std::runtime_error("a vector has " + std::to_string(size) + " elements; possible are 1 to " + std::to_string(kMaxRuleDimensions));
  if (!examples_.empty() && examples_[0].x.size() != size)
    throw std::runtime_error("the vectors have different lengths: " + std::to_string(examples_[0].x.size()) + " and " + std::to_string(size) +
                             ". Were they made with different models?");
  if ((examples_.size() + 1) * size > kMaxNumbers)
    throw std::runtime_error("too many examples: at most " + std::to_string(kMaxNumbers / size) + " with " + std::to_string(size) + " dimensions");
  Example e{0, std::vector<double>(size), label};
  if (!ToUnitLength(vector, size, e.x.data()))
    throw std::runtime_error("a vector has the length zero, or an element that is NULL or not a number");
  e.hash = Hash(e.x.data(), size * sizeof(double), 0);
  examples_.push_back(std::move(e));
}

void Examples::Sort() {
  // The order by hash is as good as random.
  std::sort(examples_.begin(), examples_.end(), [](const Example& a, const Example& b) {
    if (a.hash != b.hash) return a.hash < b.hash;
    if (a.x != b.x) return a.x < b.x;
    return a.label < b.label;
  });
}

std::vector<size_t> Examples::Count(size_t classes) const {
  std::vector<size_t> count(classes);
  for (const Example& e : examples_) count[e.label]++;
  return count;
}

double Examples::Strength(const std::vector<size_t>& rows) const {
  // For vectors of length 1, the mean squared distance to the mean is 1 - |mean|^2.
  std::vector<double> mean(examples_[0].x.size());
  for (const size_t i : rows) AddScaled(1 / static_cast<double>(rows.size()), examples_[i].x.data(), mean.size(), mean.data());
  return kStrength / std::max(1 - Dot(mean.data(), mean.data(), mean.size()), kLeastSpread);
}

std::vector<int> Examples::Folds(size_t classes) const {
  std::vector<int> fold;
  std::vector<size_t> seen(classes);
  for (const Example& e : examples_) fold.push_back(static_cast<int>(seen[e.label]++ % kFolds));
  return fold;
}

bool Learner::Learn(const std::function<bool()>& stopped, LearnResult* result) {
  Sort();
  const size_t n = examples_.size();
  const std::vector<size_t> count = Count(2);
  if (!count[0] || !count[1])
    throw std::runtime_error("examples of both classes are needed, but there are " + std::to_string(count[1]) + " with label true and " +
                             std::to_string(count[0]) + " with label false");
  *result = LearnResult();
  result->examples = n;
  result->positives = count[1];
  std::vector<size_t> all(n);
  for (size_t i = 0; i < n; i++) all[i] = i;
  if (!Train(all, stopped, &result->rule)) return false;

  if (std::min(count[0], count[1]) < static_cast<size_t>(kFolds)) return true;
  const std::vector<int> fold = Folds(2);
  size_t hits = 0, answers = 0;
  for (int f = 0; f < kFolds; f++) {
    std::vector<size_t> rest;
    for (size_t i = 0; i < n; i++)
      if (fold[i] != f) rest.push_back(i);
    Rule rule;
    if (!Train(rest, stopped, &rule)) return false;
    for (size_t i = 0; i < n; i++) {
      double p = 0;
      if (fold[i] != f || !rule.Score(examples_[i].x.data(), &p) || p < rule.threshold) continue;
      answers++;
      hits += examples_[i].label;
    }
  }
  result->has_cv_f1 = true;
  result->cv_f1 = 2.0 * static_cast<double>(hits) / static_cast<double>(answers + result->positives);
  return true;
}

bool Learner::Train(const std::vector<size_t>& rows, const std::function<bool()>& stopped, Rule* rule) const {
  const size_t dims = examples_[0].x.size();
  std::vector<YesNo::Row> chosen;
  for (const size_t i : rows) chosen.push_back({examples_[i].x.data(), examples_[i].label == 1});
  const double c = Strength(rows);
  YesNo function(std::move(chosen), dims, c);
  Vector w(dims + 1, 0);
  if (!Minimize(&function, kPrecision * c * static_cast<double>(rows.size()), stopped, &w)) return false;
  rule->bias = w[dims];
  rule->weights.assign(w.begin(), w.end() - 1);
  rule->threshold = 0.5;
  return true;
}

void CategoryLearner::Add(const double* vector, size_t size, const std::string& category) {
  if (category.empty()) throw std::runtime_error("a label is empty. Use NULL for rows without a label");
  if (category.size() > kMaxCategoryBytes)
    throw std::runtime_error("a label has " + std::to_string(category.size()) + " bytes; possible are at most " + std::to_string(kMaxCategoryBytes));
  Examples::Add(vector, size, names_.emplace(category, names_.size()).first->second);
}

bool CategoryLearner::Learn(const std::string& model, const std::function<bool()>& stopped, CategoryResult* result) {
  *result = CategoryResult();
  if (examples_.empty()) throw std::runtime_error("there are no examples: no row has a vector and a label");
  // The labels in the order of the names, not of the rows.
  std::vector<size_t> sorted(names_.size());
  for (const auto& name : names_) {
    sorted[name.second] = result->rule.names.size();
    result->rule.names.push_back(name.first);
  }
  for (Example& e : examples_) e.label = sorted[e.label];
  for (auto& name : names_) name.second = sorted[name.second];
  Sort();
  const size_t n = examples_.size(), classes = names_.size();
  const std::vector<size_t> count = Count(classes);
  if (classes < 2) throw std::runtime_error("at least two categories are needed, but all " + std::to_string(n) + " examples have the label '" + names_.begin()->first + "'");
  result->examples = n;
  result->rule.model = model;
  result->rule.dimensions = examples_[0].x.size();
  if (result->rule.TextSize() > kMaxRuleBytes) {
    // Often some of them are misspelled, so name the rarest.
    std::vector<size_t> order(classes);
    for (size_t k = 0; k < classes; k++) order[k] = k;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return count[a] < count[b]; });
    std::string rare;
    for (size_t k = 0; k < std::min<size_t>(classes, 5); k++)
      rare += (k ? ", '" : "'") + result->rule.names[order[k]] + "' (" + std::to_string(count[order[k]]) + ")";
    throw std::runtime_error("too many categories: the rule for " + std::to_string(classes) + " would not fit into a VARCHAR. With " +
                             std::to_string(result->rule.dimensions) + " dimensions and short names, " +
                             std::to_string(CategoryRule::MaxCategories(result->rule.dimensions)) + " are possible. Those with the fewest examples: " + rare);
  }
  if (n * classes > kMaxNumbers)
    throw std::runtime_error("too many examples: at most " + std::to_string(kMaxNumbers / classes) + " with " + std::to_string(classes) + " categories");
  std::vector<size_t> all(n);
  for (size_t i = 0; i < n; i++) all[i] = i;
  if (!Train(all, stopped, &result->rule)) return false;

  if (*std::min_element(count.begin(), count.end()) < static_cast<size_t>(kFolds)) return true;
  const std::vector<int> fold = Folds(classes);
  size_t hits = 0;
  for (int f = 0; f < kFolds; f++) {
    std::vector<size_t> rest;
    for (size_t i = 0; i < n; i++)
      if (fold[i] != f) rest.push_back(i);
    CategoryRule rule = result->rule;
    if (!Train(rest, stopped, &rule)) return false;
    for (size_t i = 0; i < n; i++) {
      size_t best = 0;
      double p = 0;
      hits += fold[i] == f && rule.Choose(examples_[i].x.data(), &best, &p) && best == examples_[i].label;
    }
  }
  result->has_cv_accuracy = true;
  result->cv_accuracy = static_cast<double>(hits) / static_cast<double>(n);
  return true;
}

bool CategoryLearner::Train(const std::vector<size_t>& rows, const std::function<bool()>& stopped, CategoryRule* rule) const {
  std::vector<OneOfSeveral::Row> chosen;
  for (const size_t i : rows) chosen.push_back({examples_[i].x.data(), examples_[i].label});
  const double c = Strength(rows);
  OneOfSeveral function(std::move(chosen), rule->dimensions, rule->names.size(), c);
  Vector w((rule->dimensions + 1) * rule->names.size(), 0);
  if (!Minimize(&function, kPrecision * c * static_cast<double>(rows.size()), stopped, &w)) return false;
  rule->weights.assign(w.begin(), w.end());
  return true;
}

}  // namespace vai
