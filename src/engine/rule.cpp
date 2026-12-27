#include "rule.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace vai {
namespace {

const char kStart[] = "vai-rule 1 ";
const char kStart2[] = "vai-rule 2 ";
constexpr double kLargest = 1e100;  // far from an overflow in Score

[[noreturn]] void Fail(const std::string& why) { throw std::runtime_error("not a valid rule: " + why); }

// Reads "key=value" and the character after it.
std::string Take(const std::string& text, size_t* at, const std::string& key, char after) {
  const std::string start = key + "=";
  if (text.compare(*at, start.size(), start) != 0) Fail(key + " expected at byte " + std::to_string(*at));
  const size_t begin = *at + start.size(), end = text.find(after, begin);
  if (end == std::string::npos || end == begin) Fail("it ends inside " + key);
  *at = end + 1;
  return text.substr(begin, end - begin);
}

// Not strtod: that depends on the locale of the process and accepts nan, inf and hexadecimal numbers.
double Number(const std::string& s, const std::string& what) {
  double value = 0;
  if (s.empty() || s.size() > 32 || s.find_first_not_of("0123456789+-.e") != std::string::npos) Fail(what + " is not a number");
  std::istringstream in(s);
  in.imbue(std::locale::classic());
  in >> value;
  if (in.fail() || in.peek() != std::istringstream::traits_type::eof()) Fail(what + " is not a number");
  if (!(std::fabs(value) <= kLargest)) Fail(what + " is too large");
  return value;
}

size_t Dimensions(const std::string& s) {
  const double n = Number(s, "dimensions");
  if (!(n >= 1 && n <= kMaxRuleDimensions) || n != std::floor(n)) Fail("bad number of dimensions");
  return static_cast<size_t>(n);
}

std::string Escape(const std::string& name) {
  std::string out;
  for (const char c : name) {
    const unsigned char b = static_cast<unsigned char>(c);
    if (b > ' ' && b != ',' && b != '%' && b != 127) out += c;
    else out += {'%', "0123456789ABCDEF"[b >> 4], "0123456789ABCDEF"[b & 15]};
  }
  return out;
}

int HexDigit(char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; }

std::string Unescape(const std::string& text) {
  std::string out;
  for (size_t i = 0; i < text.size(); i++) {
    if (text[i] != '%') {
      out += text[i];
      continue;
    }
    const int high = i + 2 < text.size() ? HexDigit(text[i + 1]) : -1, low = high < 0 ? -1 : HexDigit(text[i + 2]);
    if (low < 0) Fail("bad category name");
    out += static_cast<char>(high * 16 + low);
    i += 2;
  }
  return out;
}

const char kBase64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string ToBase64(const std::vector<float>& numbers) {
  std::string bytes, out;
  for (const float number : numbers) {
    uint32_t bits;
    std::memcpy(&bits, &number, 4);
    for (int k = 0; k < 4; k++) bytes += static_cast<char>(bits >> 8 * k & 255);
  }
  for (size_t i = 0; i < bytes.size(); i += 3) {
    uint32_t group = 0;
    for (size_t k = 0; k < 3; k++) group = group << 8 | (i + k < bytes.size() ? static_cast<unsigned char>(bytes[i + k]) : 0);
    for (size_t k = 0; k < 4; k++) out += i + k <= bytes.size() ? kBase64[group >> (18 - 6 * k) & 63] : '=';
  }
  return out;
}

// Bits that do not belong to a number are not looked at: FromText compares with the text of ToText.
std::vector<float> FromBase64(const std::string& text) {
  int8_t value[256];
  std::memset(value, -1, sizeof(value));
  for (int8_t i = 0; i < 64; i++) value[static_cast<unsigned char>(kBase64[i])] = i;
  std::vector<float> numbers;
  numbers.reserve(text.size() * 3 / 16);
  uint32_t word = 0, bits = 0;
  int have = 0, filled = 0;
  for (size_t i = 0; i < text.size() && text[i] != '='; i++) {
    const int8_t v = value[static_cast<unsigned char>(text[i])];
    if (v < 0) Fail("a weight is not a number");
    bits = bits << 6 | static_cast<uint32_t>(v);
    have += 6;
    if (have < 8) continue;
    have -= 8;
    word |= (bits >> have & 255) << 8 * filled;
    if (++filled < 4) continue;
    float number;
    std::memcpy(&number, &word, 4);
    if (!std::isfinite(number)) Fail("a weight is not a number");
    numbers.push_back(number);
    word = 0;
    filled = 0;
  }
  return numbers;
}

}  // namespace

bool IsModelName(const std::string& name) {
  return !name.empty() && name.size() <= 64 &&
         name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") == std::string::npos;
}

bool ToUnitLength(const double* vector, size_t size, double* out) {
  double sum = 0;
  for (size_t i = 0; i < size; i++) sum += vector[i] * vector[i];
  if (!(sum > 0) || !std::isfinite(sum)) return false;
  const double scale = 1 / std::sqrt(sum);
  for (size_t i = 0; i < size; i++) out[i] = vector[i] * scale;
  return true;
}

std::string Rule::ToText() const {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out.precision(9);
  out << kStart << "model=" << (model.empty() ? "-" : model) << " dimensions=" << weights.size() << " threshold=" << threshold
      << " bias=" << bias << " weights=";
  for (size_t i = 0; i < weights.size(); i++) out << (i ? "," : "") << weights[i];
  out << " end";
  return out.str();
}

Rule Rule::FromText(const char* data, size_t size) {
  if (size > kMaxRuleBytes) Fail("it is too long");
  const std::string text(data, size);
  size_t at = sizeof(kStart) - 1;
  if (text.compare(0, at, kStart) != 0) Fail("it does not start with vai-rule 1. Rules come from vai.learn");
  Rule rule;
  rule.model = Take(text, &at, "model", ' ');
  if (!IsModelName(rule.model)) Fail("bad model name");
  const size_t dimensions = Dimensions(Take(text, &at, "dimensions", ' '));
  rule.threshold = Number(Take(text, &at, "threshold", ' '), "threshold");
  if (!(rule.threshold > 0 && rule.threshold < 1)) Fail("the threshold must be between 0 and 1");
  rule.bias = Number(Take(text, &at, "bias", ' '), "bias");
  const std::string weights = Take(text, &at, "weights", ' ');
  // Without the word at the end, a rule cut off in its last number would look valid.
  if (text.compare(at, std::string::npos, "end") != 0) Fail("its end is missing");
  for (size_t begin = 0; begin <= weights.size();) {
    const size_t comma = std::min(weights.find(',', begin), weights.size());
    rule.weights.push_back(Number(weights.substr(begin, comma - begin), "weight " + std::to_string(rule.weights.size() + 1)));
    if (rule.weights.size() > kMaxRuleDimensions) Fail("too many weights");
    begin = comma + 1;
  }
  if (rule.weights.size() != dimensions)
    Fail("it has " + std::to_string(rule.weights.size()) + " weights for " + std::to_string(dimensions) + " dimensions");
  return rule;
}

bool Rule::Score(const double* x, double* probability) const {
  double product = 0, squares = 0;
  for (size_t i = 0; i < weights.size(); i++) {
    product += weights[i] * x[i];
    squares += x[i] * x[i];
  }
  if (!(squares > 0) || !std::isfinite(squares)) return false;
  *probability = 1 / (1 + std::exp(-(bias + product / std::sqrt(squares))));
  return true;
}

namespace {

// The text before the weights.
std::string Head(const CategoryRule& rule) {
  std::string out = std::string(kStart2) + "model=" + (rule.model.empty() ? "-" : rule.model) + " dimensions=" + std::to_string(rule.dimensions) +
                    " categories=" + std::to_string(rule.names.size()) + " names=";
  for (size_t i = 0; i < rule.names.size(); i++) out += (i ? "," : "") + Escape(rule.names[i]);
  return out + " weights=";
}

size_t Base64Size(size_t numbers) { return (numbers * 4 + 2) / 3 * 4; }

}  // namespace

std::string CategoryRule::ToText() const { return Head(*this) + ToBase64(weights) + " end"; }

size_t CategoryRule::TextSize() const { return Head(*this).size() + Base64Size((dimensions + 1) * names.size()) + 4; }

size_t CategoryRule::MaxCategories(size_t dimensions) {
  // 150 bytes for the other parts, 10 for a name
  size_t n = 2;
  while (150 + (n + 1) * 10 + Base64Size((dimensions + 1) * (n + 1)) <= kMaxRuleBytes) n++;
  return n;
}

bool CategoryRule::IsOne(const char* text, size_t size) {
  return size >= sizeof(kStart2) - 1 && std::memcmp(text, kStart2, sizeof(kStart2) - 1) == 0;
}

CategoryRule CategoryRule::FromText(const char* data, size_t size) {
  if (size > kMaxRuleBytes) Fail("it is too long");
  if (!IsOne(data, size)) Fail("it does not start with vai-rule 2. Rules come from vai.learn");
  const std::string text(data, size);
  size_t at = sizeof(kStart2) - 1;
  CategoryRule rule;
  rule.model = Take(text, &at, "model", ' ');
  if (!IsModelName(rule.model)) Fail("bad model name");
  rule.dimensions = Dimensions(Take(text, &at, "dimensions", ' '));
  Take(text, &at, "categories", ' ');
  const std::string names = Take(text, &at, "names", ' ');
  for (size_t begin = 0; begin <= names.size();) {
    const size_t comma = std::min(names.find(',', begin), names.size());
    std::string name = Unescape(names.substr(begin, comma - begin));
    if (name.empty() || name.size() > kMaxCategoryBytes) Fail("bad category name");
    if (!rule.names.empty() && rule.names.back() >= name) Fail("the category names are not in order");
    rule.names.push_back(std::move(name));
    begin = comma + 1;
  }
  if (rule.names.size() < 2) Fail("it has only one category");
  rule.weights = FromBase64(Take(text, &at, "weights", ' '));
  if (rule.weights.size() != (rule.dimensions + 1) * rule.names.size())
    Fail("it has " + std::to_string(rule.weights.size()) + " weights for " + std::to_string(rule.names.size()) + " categories and " +
         std::to_string(rule.dimensions) + " dimensions");
  // There is one way to write a rule. This finds every other deviation, such as a missing end.
  if (rule.ToText() != text) Fail("it was changed or cut off");
  return rule;
}

bool CategoryRule::Choose(const double* x, size_t* best, double* probability) const {
  double squares = 0;
  for (size_t i = 0; i < dimensions; i++) squares += x[i] * x[i];
  if (!(squares > 0) || !std::isfinite(squares)) return false;
  const double scale = 1 / std::sqrt(squares);
  const size_t count = names.size();
  // Blocks of categories, so that no memory is needed: there can be thousands of them.
  constexpr size_t kBlock = 32;
  double top = 0, rest = 0;  // rest: the sum of exp(score - top)
  for (size_t from = 0; from < count; from += kBlock) {
    const size_t n = std::min(kBlock, count - from);
    double score[kBlock];
    const float* w = weights.data() + from + dimensions * count;
    for (size_t k = 0; k < n; k++) score[k] = w[k];
    w = weights.data() + from;
    for (size_t i = 0; i < dimensions; i++, w += count) {
      const double value = x[i] * scale;
      for (size_t k = 0; k < n; k++) score[k] += w[k] * value;
    }
    for (size_t k = 0; k < n; k++) {
      if (from + k == 0 || score[k] > top) {
        rest = from + k == 0 ? 0 : rest * std::exp(top - score[k]);
        top = score[k];
        *best = from + k;
        rest += 1;
      } else {
        rest += std::exp(score[k] - top);
      }
    }
  }
  *probability = 1 / rest;
  return true;
}

}  // namespace vai
