#include "json.h"

#include <cstdint>
#include <cstring>

#include "unicode.h"

namespace vai {
namespace {

constexpr int kMaxDepth = 64;

class Parser {
 public:
  Parser(const char* p, size_t size) : begin_(p), p_(p), end_(p + size) {}

  bool Run(Json* out) {
    return Value(out, 0) && (SkipSpace(), p_ == end_);
  }
  size_t position() const { return static_cast<size_t>(p_ - begin_); }

 private:
  void SkipSpace() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
  }
  bool Accept(char c) { return p_ < end_ && *p_ == c ? (++p_, true) : false; }
  bool Word(const char* word) {
    const size_t n = std::strlen(word);
    if (static_cast<size_t>(end_ - p_) < n || std::memcmp(p_, word, n) != 0) return false;
    p_ += n;
    return true;
  }

  bool Value(Json* out, int depth) {
    SkipSpace();
    if (p_ == end_ || depth > kMaxDepth) return false;
    switch (*p_) {
      case '{': return List(out, depth, Json::kObject, '}');
      case '[': return List(out, depth, Json::kArray, ']');
      case '"': out->type = Json::kString; return String(&out->string);
      case 'n': return Word("null");
      case 't': out->type = Json::kBool, out->number = 1; return Word("true");
      case 'f': out->type = Json::kBool; return Word("false");
      default: out->type = Json::kNumber; return Number(&out->number);
    }
  }

  bool List(Json* out, int depth, Json::Type type, char close) {
    out->type = type;
    ++p_;
    SkipSpace();
    if (Accept(close)) return true;
    do {
      if (type == Json::kObject) {
        SkipSpace();
        out->items.emplace_back();
        out->items.back().type = Json::kString;
        if (p_ == end_ || *p_ != '"' || !String(&out->items.back().string)) return false;
        SkipSpace();
        if (!Accept(':')) return false;
      }
      out->items.emplace_back();
      if (!Value(&out->items.back(), depth + 1)) return false;
      SkipSpace();
    } while (Accept(','));
    return Accept(close);
  }

  bool Hex4(uint32_t* out) {
    *out = 0;
    for (int i = 0; i < 4; i++) {
      if (p_ == end_) return false;
      const char c = *p_++;
      const int digit = c >= '0' && c <= '9' ? c - '0' : (c | 32) >= 'a' && (c | 32) <= 'f' ? (c | 32) - 'a' + 10 : -1;
      if (digit < 0) return false;
      *out = *out * 16 + static_cast<uint32_t>(digit);
    }
    return true;
  }

  bool String(std::string* out) {
    ++p_;
    while (p_ < end_) {
      const char* run = p_;
      while (p_ < end_ && *p_ != '"' && *p_ != '\\') ++p_;
      out->append(run, p_);
      if (Accept('"')) return true;
      if (end_ - p_ < 2) return false;
      const char escape = p_[1];
      p_ += 2;
      const char* found = std::strchr("\"\\/bfnrt", escape);
      if (escape && found) {
        out->push_back("\"\\/\b\f\n\r\t"[found - "\"\\/bfnrt"]);
      } else if (escape == 'u') {
        uint32_t c, low;
        if (!Hex4(&c)) return false;
        if (c >= 0xD800 && c < 0xDC00) {
          if (!Word("\\u") || !Hex4(&low) || low < 0xDC00 || low > 0xDFFF) return false;
          c = 0x10000 + ((c - 0xD800) << 10) + (low - 0xDC00);
        } else if (c >= 0xDC00 && c < 0xE000) {
          return false;
        }
        AppendUtf8(c, out);
      } else {
        return false;
      }
    }
    return false;
  }

  // Not the nearest double on purpose. The reference reads numbers with serde_json, which rounds
  // twice: the digits to a double, then the division by a power of ten. A score that differs in the
  // last bit can change a token. This also avoids strtod, which depends on the locale.
  bool Number(double* out) {
    const bool negative = Accept('-');
    uint64_t digits = 0;
    int exponent = 0;
    const char* start = p_;
    bool fraction = false, full = false;
    for (; p_ < end_ && ((*p_ >= '0' && *p_ <= '9') || (*p_ == '.' && !fraction)); ++p_) {
      if (*p_ == '.') {
        fraction = true;
        continue;
      }
      const uint64_t d = static_cast<uint64_t>(*p_ - '0');
      full = full || digits > (UINT64_MAX - d) / 10;
      if (!full) digits = digits * 10 + d;
      if (full && !fraction && exponent < 10000) ++exponent;
      if (!full && fraction) --exponent;
    }
    if (p_ == start) return false;
    if (Accept('e') || Accept('E')) {
      const bool minus = Accept('-');
      if (!minus) Accept('+');
      int e = 0;
      if (p_ == end_ || *p_ < '0' || *p_ > '9') return false;
      for (; p_ < end_ && *p_ >= '0' && *p_ <= '9'; ++p_)
        if (e < 10000) e = e * 10 + (*p_ - '0');
      exponent += minus ? -e : e;
    }
    double value = static_cast<double>(digits);
    for (; exponent < -308 && value != 0; exponent += 308) value /= 1e308;
    if (exponent > 308 && value != 0) return false;
    if (value != 0) {
      const double power = PowerOfTen(exponent < 0 ? -exponent : exponent);
      value = exponent < 0 ? value / power : value * power;
    }
    *out = negative ? -value : value;
    return value - value == 0;  // not infinite
  }

  // 10 to the n, correctly rounded up to 22, which covers the scores of real models.
  static double PowerOfTen(int n) {
    static constexpr double kSmall[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                                        1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    double power = 1;
    for (; n > 22; n -= 22) power *= 1e22;
    return power * kSmall[n];
  }

  const char *begin_, *p_, *end_;
};

}  // namespace

const Json& Json::operator[](const char* key) const {
  static const Json kNull;
  if (type == kObject)
    for (size_t i = 0; i + 1 < items.size(); i += 2)
      if (items[i].string == key) return items[i + 1];
  return kNull;
}

bool ParseJson(const char* text, size_t size, Json* out, std::string* error) {
  Parser parser(text, size);
  if (ValidUtf8Prefix(text, size) == size && parser.Run(out)) return true;
  if (error) *error = "tokenizer: not valid JSON near byte " + std::to_string(parser.position());
  return false;
}

}  // namespace vai
