// Learns a rule from marked examples: logistic regression on vectors of length 1.
//
// Minimizes 0.5 * |w|^2 + C * sum(weight * log loss) with class weights examples / (classes * examples of the class); the
// bias is not penalized. The same as LogisticRegression(C=C, class_weight="balanced") of scikit-learn.
//
// C = 7.5 / spread; the spread is the mean squared distance of the examples to their mean. Some models put all texts close
// together (e5-small: spread about 0.17), others far apart (minilm: 0.75). With one C for all, the probabilities of the
// first kind stay close to 0.5. The number 7.5 was chosen in quality/spread.py; for minilm it means C = 10 as before.
//
// Learner learns yes or no, CategoryLearner (multinomial) one of several categories. With two categories the
// second one is penalized half as much as the first, so their probabilities differ a little.
#pragma once

#include "rule.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace vai {

// The part that both share.
class Examples {
 public:
  // More numbers than this (examples x dimensions, examples x categories) are refused: 80 MB.
  static constexpr size_t kMaxNumbers = 10000000;

 protected:
  struct Example {
    uint64_t hash;
    std::vector<double> x;
    size_t label;
  };
  // Throws std::runtime_error, as do the functions Learn.
  void Add(const double* vector, size_t size, size_t label);
  // One order for the same examples: the folds and the last digits must not depend on how the rows arrive.
  void Sort();
  std::vector<size_t> Count(size_t classes) const;
  // The part in which each example is judged, 0 to kFolds - 1, dealt out separately for each class.
  std::vector<int> Folds(size_t classes) const;
  // C for these rows.
  double Strength(const std::vector<size_t>& rows) const;

  static constexpr int kFolds = 5;
  std::vector<Example> examples_;
};

struct LearnResult {
  Rule rule;
  size_t examples = 0, positives = 0;
  bool has_cv_f1 = false;  // false if a class has fewer than 5 examples
  // F1 at the threshold, from 5-fold cross-validation: every example is judged by a rule that did not see it.
  double cv_f1 = 0;
};

class Learner : private Examples {
 public:
  using Examples::kMaxNumbers;
  void Add(const double* vector, size_t size, bool label) { Examples::Add(vector, size, label); }

  // The order of the examples does not matter. Asks stopped() from time to time; returns false if it said true.
  bool Learn(const std::function<bool()>& stopped, LearnResult* result);

 private:
  bool Train(const std::vector<size_t>& rows, const std::function<bool()>& stopped, Rule* rule) const;
};

struct CategoryResult {
  CategoryRule rule;
  size_t examples = 0;
  bool has_cv_accuracy = false;  // false if a category has fewer than 5 examples
  double cv_accuracy = 0;        // the part of the examples that got the right category, judged as for cv_f1
};

class CategoryLearner : private Examples {
 public:
  using Examples::kMaxNumbers;
  void Add(const double* vector, size_t size, const std::string& category);
  // As Learner::Learn. model is written into the rule.
  bool Learn(const std::string& model, const std::function<bool()>& stopped, CategoryResult* result);

 private:
  bool Train(const std::vector<size_t>& rows, const std::function<bool()>& stopped, CategoryRule* rule) const;
  std::map<std::string, size_t> names_;  // name -> label
};

}  // namespace vai
