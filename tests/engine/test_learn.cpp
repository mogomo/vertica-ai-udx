// Tests of learning, rules and the choice of rows, without Vertica:
//   test_learn REFERENCE ...       files of tests/data/make_learn_reference.py; those for categories start with
//                                  one number in the first line
#include "check.h"
#include "learner.h"
#include "picker.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>

namespace {

struct Row {
  bool use, label;
  double probability;
  std::vector<double> x;
};


vai::LearnResult Learn(const std::vector<Row>& rows) {
  vai::Learner learner;
  for (const Row& r : rows)
    if (r.use) learner.Add(r.x.data(), r.x.size(), r.label);
  vai::LearnResult result;
  learner.Learn(Never, &result);
  return result;
}

void CategoryReference(const std::string& file, std::ifstream& in, size_t categories);

void Reference(const std::string& file) {
  std::vector<Row> rows;
  std::ifstream in(file);
  for (std::string line; std::getline(in, line);) {
    if (rows.empty() && line.find(' ') == std::string::npos) return CategoryReference(file, in, std::stoul(line));
    std::istringstream fields(line);
    Row r;
    fields >> r.use >> r.label >> r.probability;
    for (double v; fields >> v;) r.x.push_back(v);
    rows.push_back(r);
  }
  const auto start = std::chrono::steady_clock::now();
  const vai::LearnResult result = Learn(rows);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  // Through the text, as in the database.
  const std::string text = result.rule.ToText();
  const vai::Rule rule = vai::Rule::FromText(text.data(), text.size());
  double largest = 0;
  for (const Row& r : rows) {
    double p = -1;
    rule.Score(r.x.data(), &p);
    largest = std::max(largest, std::fabs(p - r.probability));
  }
  CHECK(!rows.empty() && largest < 1e-6, "%s: %zu examples, probabilities as scikit-learn, largest difference %.1e; cv_f1 %.3f; %.0f ms",
        file.substr(file.rfind('/') + 1).c_str(), result.examples, largest, result.cv_f1, ms);

  std::shuffle(rows.begin(), rows.end(), std::mt19937(1));
  const vai::LearnResult other = Learn(rows);
  CHECK(other.rule.ToText() == text && other.cv_f1 == result.cv_f1, "the same rule for another order of the rows");
}

std::string Name(size_t label) { return "category " + std::to_string(100 + label); }

struct CategoryRow {
  bool use;
  size_t label;
  std::vector<double> probabilities, x;
};

vai::CategoryResult LearnCategories(const std::vector<CategoryRow>& rows) {
  vai::CategoryLearner learner;
  for (const CategoryRow& r : rows)
    if (r.use) learner.Add(r.x.data(), r.x.size(), Name(r.label));
  vai::CategoryResult result;
  learner.Learn("minilm", Never, &result);
  return result;
}

void CategoryReference(const std::string& file, std::ifstream& in, size_t categories) {
  std::vector<CategoryRow> rows;
  for (std::string line; std::getline(in, line);) {
    std::istringstream fields(line);
    CategoryRow r;
    fields >> r.use >> r.label;
    r.probabilities.resize(categories);
    for (double& p : r.probabilities) fields >> p;
    for (double v; fields >> v;) r.x.push_back(v);
    rows.push_back(r);
  }
  const auto start = std::chrono::steady_clock::now();
  const vai::CategoryResult result = LearnCategories(rows);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  const std::string text = result.rule.ToText();
  const vai::CategoryRule rule = vai::CategoryRule::FromText(text.data(), text.size());
  double largest = 0;
  size_t same = 0, right = 0, others = 0;
  for (const CategoryRow& r : rows) {
    size_t best = 0;
    double p = -1;
    rule.Choose(r.x.data(), &best, &p);
    largest = std::max(largest, std::fabs(p - r.probabilities[best]));
    same += static_cast<size_t>(std::max_element(r.probabilities.begin(), r.probabilities.end()) - r.probabilities.begin()) == best;
    others += !r.use;
    right += !r.use && best == r.label;
  }
  CHECK(!rows.empty() && rule.names.size() == categories && largest < 1e-6 && same == rows.size(),
        "%s: %zu examples, %zu categories, %zu of %zu choices as scikit-learn, largest difference of a probability %.1e; cv_accuracy %.3f, of the other rows %.3f; %zu bytes; %.0f ms",
        file.substr(file.rfind('/') + 1).c_str(), result.examples, categories, same, rows.size(), largest, result.cv_accuracy,
        static_cast<double>(right) / static_cast<double>(others), text.size(), ms);
  std::shuffle(rows.begin(), rows.end(), std::mt19937(1));
  const vai::CategoryResult other = LearnCategories(rows);
  CHECK(other.rule.ToText() == text && other.cv_accuracy == result.cv_accuracy, "the same rule for another order of the rows");

  // The categories 0 and 1 alone, with both forms.
  vai::Learner yes_no;
  vai::CategoryLearner two;
  for (const CategoryRow& r : rows) {
    if (!r.use || r.label > 1) continue;
    yes_no.Add(r.x.data(), r.x.size(), r.label == 1);
    two.Add(r.x.data(), r.x.size(), Name(r.label));
  }
  vai::LearnResult one;
  vai::CategoryResult pair;
  yes_no.Learn(Never, &one);
  two.Learn("", Never, &pair);
  size_t n = 0, agree = 0;
  for (const CategoryRow& r : rows) {
    size_t best = 0;
    double p = 0;
    if (r.label > 1) continue;
    pair.rule.Choose(r.x.data(), &best, &p);
    one.rule.Score(r.x.data(), &p);
    n++;
    agree += (p >= 0.5) == (best == 1);
  }
  CHECK(agree >= n - n / 20, "two categories: the yes/no form chooses the same for %zu of %zu rows", agree, n);
}

void Examples() {
  const double a[] = {1, 2}, b[] = {2, 1}, zero[] = {0, 0}, bad[] = {1, std::numeric_limits<double>::quiet_NaN()}, longer[] = {1, 2, 3};
  vai::Learner learner;
  vai::LearnResult result;
  CHECK(Has(Error([&] { learner.Add(zero, 2, true); }), "length zero"), "zero vector");
  CHECK(Has(Error([&] { learner.Add(bad, 2, true); }), "not a number"), "NaN in a vector");
  learner.Add(a, 2, true);
  CHECK(Has(Error([&] { learner.Add(longer, 3, true); }), "2 and 3"), "mixed dimensions");
  const std::string one = Error([&] { learner.Learn(Never, &result); });
  CHECK(Has(one, "1 with label true and 0 with label false"), "one class: %s", one.c_str());
  learner.Add(b, 2, false);
  learner.Learn(Never, &result);
  CHECK(result.examples == 2 && result.positives == 1 && !result.has_cv_f1, "two examples are enough, without cv_f1");
  // The same vectors with both labels: nothing to learn, but it must end.
  vai::Learner same;
  for (int i = 0; i < 20; i++) same.Add(a, 2, i % 2);
  same.Learn(Never, &result);
  double p = 0;
  result.rule.Score(a, &p);
  CHECK(std::fabs(p - 0.5) < 1e-6, "contradicting labels give 0.5");
  const std::string many = Error([&] {
    vai::Learner full;
    std::vector<double> x(vai::kMaxRuleDimensions, 1);
    for (;;) full.Add(x.data(), x.size(), true);
  });
  CHECK(Has(many, "too many examples: at most 3255"), "%s", many.c_str());
}

void Rules() {
  vai::Rule rule;
  rule.model = "minilm";
  rule.bias = -1.5e-7;
  rule.weights.assign(vai::kMaxRuleDimensions, -1.23456789e-15);
  const std::string longest = rule.ToText();
  CHECK(longest.size() <= vai::kMaxRuleBytes, "%zu dimensions need %zu bytes", rule.weights.size(), longest.size());
  rule.weights = {0.5, -2, 1e-9};
  const std::string good = rule.ToText();
  CHECK(vai::Rule::FromText(good.data(), good.size()).ToText() == good, "%s", good.c_str());

  const auto refused = [](const std::string& text) { return Has(Error([&] { vai::Rule::FromText(text.data(), text.size()); }), "not a valid rule"); };
  bool all = true;
  for (size_t n = 0; n < good.size(); n++) all = all && refused(good.substr(0, n));
  CHECK(all, "every cut-off rule is refused");
  const auto changed = [&](const std::string& from, const std::string& to) {
    std::string text = good;
    text.replace(text.find(from), from.size(), to);
    if (!refused(text)) all = false, std::printf("accepted: %s\n", text.c_str());
  };
  for (const char* bad : {"nan", "inf", "-inf", "1e999", "1e200", "0x1p3", "", "1.2.3", "5 ", " 5", "--5", "1e", "5;", "00000000000000000000000000000000000001"})
    changed("0.5,", std::string(bad) + ","), changed("=-1.5e-07", std::string("=") + bad), changed("threshold=0.5", std::string("threshold=") + bad);
  changed("weights=", "weights=1,");
  changed(",-2", "");
  changed("dimensions=3", "dimensions=2");
  changed("dimensions=3", "dimensions=99999999999999999999");
  changed("dimensions=3", "dimensions=-3");
  changed("dimensions=3", "dimensions=3.5");
  changed("threshold=0.5", "threshold=1");
  changed("threshold=0.5", "threshold=0");
  changed("model=minilm", "model=a'b");
  changed("rule 1", "rule 2");
  changed("rule 1", "rule 3");
  changed(" end", " end ");
  changed(" end", std::string(" end\0", 5));
  changed("minilm", std::string(vai::kMaxRuleBytes, 'x'));
  // Random damage: refused or accepted, but never a crash or a number that is not finite.
  std::mt19937 random(1);
  for (int i = 0; i < 200000; i++) {
    std::string text = good;
    for (int k = 0; k < 3; k++) text[random() % text.size()] = "0123456789+-.e, =nxd\0\xff"[random() % 22];
    try {
      const vai::Rule r = vai::Rule::FromText(text.data(), text.size());
      const std::vector<double> x(r.weights.size(), 1);
      double p = -1;
      if (!r.Score(x.data(), &p) || !(p >= 0 && p <= 1)) all = false;
    } catch (const std::runtime_error&) {
    }
  }
  CHECK(all, "damaged rules are refused");
}

void Categories() {
  const double a[] = {1, 2}, b[] = {2, 1};
  const std::string odd[] = {" ", ",", "%", "%2C", "a b", "a,b", "it's \"new\"", "end", "weights=", "\xd7\xaa\xd7\xa9\xd7\x9c\xd7\x95\xd7\x9d", std::string("a\0b", 3),
                             "\n\t\x7f", "\xff", std::string(vai::kMaxCategoryBytes, ',')};
  vai::CategoryLearner learner;
  vai::CategoryResult result;
  CHECK(Has(Error([&] { learner.Learn("", Never, &result); }), "no examples"), "categories: no examples");
  CHECK(Has(Error([&] { learner.Add(a, 2, ""); }), "label is empty"), "empty label");
  CHECK(Has(Error([&] { learner.Add(a, 2, std::string(vai::kMaxCategoryBytes + 1, 'x')); }), "129 bytes"), "long label");
  learner.Add(a, 2, "only one");
  const std::string one = Error([&] { learner.Learn("", Never, &result); });
  CHECK(Has(one, "all 1 examples have the label 'only one'"), "%s", one.c_str());
  vai::CategoryLearner names;
  for (const std::string& name : odd) names.Add(a, 2, name), names.Add(b, 2, name);
  names.Learn("", Never, &result);
  const std::string text = result.rule.ToText();
  const vai::CategoryRule back = vai::CategoryRule::FromText(text.data(), text.size());
  std::vector<std::string> sorted(std::begin(odd), std::end(odd));
  std::sort(sorted.begin(), sorted.end());
  CHECK(back.names == sorted && back.weights == result.rule.weights && text.size() == back.TextSize() && !result.has_cv_accuracy,
        "%zu names with odd characters come back unchanged", sorted.size());

  for (const size_t dims : {384, 768, 1024, 3072}) {
    const auto learn = [&](size_t categories) {
      vai::CategoryLearner many;
      std::vector<double> x(dims, 1);
      for (size_t k = 0; k < categories; k++) x[k] = 5, many.Add(x.data(), dims, Name(k));
      return Error([&] { many.Learn("minilm", Never, &result); });
    };
    const size_t most = vai::CategoryRule::MaxCategories(dims);
    const std::string fits = learn(most);
    const size_t size = result.rule.TextSize();
    const std::string error = learn(most + 1);
    CHECK(fits.empty() && size <= vai::kMaxRuleBytes && Has(error, (std::to_string(most) + " are possible").c_str()), "%zu dimensions: at most %zu categories, %zu bytes; one more: %s", dims,
          most, size, error.c_str());
  }

  vai::CategoryRule rule;
  rule.model = "minilm";
  rule.dimensions = 2;
  rule.names = {"a b", "c", "d"};
  rule.weights = {1, -2, 0.5f, 0, 3, -1e-9f, 0.25f, 0, -1};
  const std::string good = rule.ToText();
  CHECK(vai::CategoryRule::FromText(good.data(), good.size()).ToText() == good, "%s", good.c_str());
  size_t best = 9;
  double p = 0;
  // scores for (0.6, 0.8): 0.85, 1.2, -0.7
  const double x[] = {3, 4}, zero[] = {0, 0};
  CHECK(rule.Choose(x, &best, &p) && best == 1 && std::fabs(p - std::exp(1.2) / (std::exp(0.85) + std::exp(1.2) + std::exp(-0.7))) < 1e-8, "Choose is softmax: %.9f", p);
  CHECK(!rule.Choose(zero, &best, &p), "Choose: no direction");

  bool all = true;
  const auto refused = [](const std::string& t) { return Has(Error([&] { vai::CategoryRule::FromText(t.data(), t.size()); }), "not a valid rule"); };
  for (size_t n = 0; n < good.size(); n++) all = all && refused(good.substr(0, n));
  CHECK(all, "every cut-off category rule is refused");
  const auto changed = [&](const std::string& from, const std::string& to) {
    std::string t = good;
    t.replace(t.find(from), from.size(), to);
    if (!refused(t)) all = false, std::printf("accepted: %s\n", t.c_str());
  };
  const std::string first = good.substr(good.find("weights=") + 8, 8);
  changed(first, "AADAfwAA");      // not a number
  changed(first, "AACAfwAA");      // infinite
  changed(first, "");
  changed(first, first + first);
  changed(first, "AAAA*AAA");
  changed(first, "AAAA=AAA");
  changed("a%20b", "a%2");
  changed("a%20b", "a%2g");
  changed("a%20b", "%61%20b");     // only characters that need it are escaped
  changed("a%20b", "a%2c");        // small letters
  changed("a%20b", "");
  changed("a%20b", "c");
  changed("a%20b", "z");
  changed("a%20b", std::string(vai::kMaxCategoryBytes + 1, 'a'));
  changed(",c,d", "");
  changed("categories=3", "categories=2");
  changed("categories=3", "categories=03");
  changed("dimensions=2", "dimensions=1");
  changed("dimensions=2", "dimensions=2.0");
  changed("dimensions=2", "dimensions=99999999");
  changed("rule 2", "rule 1");
  changed("rule 2", "rule 3");
  changed(" end", " end ");
  changed(" end", "  end");
  changed("minilm", std::string(vai::kMaxRuleBytes, 'x'));
  std::mt19937 random(1);
  for (int i = 0; i < 200000; i++) {
    std::string t = good;
    for (int k = 0; k < 3; k++) t[random() % t.size()] = "0123456789+-.e, =nxdAZ/%\0\xff"[random() % 26];
    try {
      const vai::CategoryRule r = vai::CategoryRule::FromText(t.data(), t.size());
      const std::vector<double> v(r.dimensions, 1);
      if (!r.Choose(v.data(), &best, &p) || !(p > 0 && p <= 1) || best >= r.names.size()) all = false;
    } catch (const std::runtime_error&) {
    }
  }
  CHECK(all, "damaged category rules are refused");
}

void Picks() {
  // 1,000 rows with the probabilities 0.000 to 0.999
  std::vector<int> order(1000);
  for (int i = 0; i < 1000; i++) order[i] = i;
  const auto choose = [&](size_t n, bool first, uint64_t seed) {
    vai::Picker picker(n, first, seed);
    for (const int i : order) picker.Add(std::to_string(i), i / 1000.0);
    std::string all;
    for (const auto& p : picker.Choose()) all += p.id + ":" + p.reason[0] + " ";
    return all;
  };
  const std::string later = choose(10, false, 1), first = choose(20, true, 1);
  std::printf("        %s\n        %s\n", later.c_str(), first.c_str());
  const auto count = [](const std::string& s, const char* what) {
    int n = 0;
    for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + 1)) n++;
    return n;
  };
  CHECK(count(later, ":u ") == 5 && count(later, ":h ") == 2 && count(later, ":r ") == 3 && Has(later, "500:u ") && Has(later, "998:h "), "5 unsure, 2 high, 3 random");
  CHECK(count(first, ":h ") == 10 && count(first, ":r ") == 10 && Has(first, "990:h "), "first round: 10 high, 10 random");
  std::shuffle(order.begin(), order.end(), std::mt19937(1));
  CHECK(choose(10, false, 1) == later && choose(10, false, 2) != later, "the same choice for another order of the rows, another one for another seed");
  order = {1, 2, 3, 3, 499, 500, 501};
  const std::string few = choose(10, false, 1);
  CHECK(count(few, ":") == 6, "few rows: every row once: %s", few.c_str());
  vai::Picker picker(10, false, 1);
  CHECK(Has(Error([&] { picker.Add("a", 1.5); }), "must be a probability"), "a similarity needs first");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string error = Error([&] {
    for (int i = 1; i < argc; i++) Reference(argv[i]);
    Examples();
    Rules();
    Categories();
    Picks();
  });
  if (argc < 2 || !error.empty()) CHECK(false, "%s", argc < 2 ? "no reference file" : error.c_str());
  return Finish("learning");
}
