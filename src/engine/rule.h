// Learned rules: weights for the elements of a vector. No Vertica headers here.
//
// As text, so that they can be kept in a table column. Format 1 answers yes or no, format 2 chooses one of
// several categories:
//   vai-rule 1 model=e5-small dimensions=384 threshold=0.5 bias=-1.25 weights=0.5,-0.25,... end
//   vai-rule 2 model=e5-small dimensions=384 categories=3 names=invoice,lost%20card,other weights=BASE64 end
// In format 1 every number has 9 digits. model is - if it was not given.
// In format 2 the names are in the order of their bytes; a space, a comma, % and control characters are written
// as %XX. The weights are 32-bit floating point numbers, lowest byte first: for each dimension one per
// category, and at the end one bias per category.
//
// All vectors are scaled to length 1 before use, in training and in scoring.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace vai {

// The longest rule stays below the 65,000 bytes of a VARCHAR.
constexpr size_t kMaxRuleDimensions = 3072;
constexpr size_t kMaxRuleBytes = 65000;
constexpr size_t kMaxCategoryBytes = 128;

struct Rule {
  std::string model;  // letters, digits, . _ - ; at most 64
  double threshold = 0.5;
  double bias = 0;
  std::vector<double> weights;

  std::string ToText() const;
  // Reads untrusted text. Everything that ToText does not write is refused with std::runtime_error.
  static Rule FromText(const char* text, size_t size);

  // The probability for a vector with weights.size() elements. False if the vector has no direction: its
  // length is zero, or an element is not a finite number.
  bool Score(const double* vector, double* probability) const;
};

struct CategoryRule {
  std::string model;
  size_t dimensions = 0;
  std::vector<std::string> names;  // at least 2, sorted, all different
  std::vector<float> weights;      // (dimensions + 1) x names.size(), see above

  std::string ToText() const;
  // The length of ToText, known without the weights.
  size_t TextSize() const;
  // About how many categories fit into a rule if their names are short.
  static size_t MaxCategories(size_t dimensions);
  static bool IsOne(const char* text, size_t size);  // looks only at the start
  static CategoryRule FromText(const char* text, size_t size);

  // The most probable category and its probability. False as in Rule::Score.
  bool Choose(const double* vector, size_t* best, double* probability) const;
};

bool IsModelName(const std::string& name);

// Scales a vector to length 1. False if it has no direction, see above.
bool ToUnitLength(const double* vector, size_t size, double* out);

}  // namespace vai
