#include "classify_input.h"

#include <algorithm>
#include <iterator>

namespace vai {
namespace {

struct Range { uint32_t first, last; };
const Range kWordRanges[] = {
#include "word_ranges.inc"
};

bool IsWord(uint32_t c) {
  if (c < 128) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
  const Range* r = std::upper_bound(std::begin(kWordRanges), std::end(kWordRanges), c, [](uint32_t v, const Range& x) { return v < x.first; });
  return r != std::begin(kWordRanges) && c <= (r - 1)->last;
}

// [a-z] of a Python pattern that ignores case: these four other characters match it too.
bool IsLatin(uint32_t c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == 0x130 || c == 0x131 || c == 0x17F || c == 0x212A;
}
bool IsDigit(uint32_t c) { return c >= '0' && c <= '9'; }
bool IsLocal(uint32_t c) { return IsLatin(c) || IsDigit(c) || c == '.' || c == '_' || c == '%' || c == '+' || c == '-'; }
bool IsDomain(uint32_t c) { return IsLatin(c) || IsDigit(c) || c == '.' || c == '-'; }

bool Is(uint32_t c, char lower) {
  return c == uint32_t(lower) || (lower >= 'a' && lower <= 'z' && c == uint32_t(lower - 32)) || (lower == 's' && c == 0x17F);
}

// Greek capital sigma at the end of a word becomes U+03C2, elsewhere U+03C3 (what Lowercase of the tokenizer always writes).
void FixFinalSigma(const std::string& word, std::string* lower) {
  if (word.find("\xCE\xA3") == std::string::npos) return;
  std::vector<uint32_t> w, l;
  for (const char *p = word.data(), *end = p + word.size(); p < end;) w.push_back(DecodeUtf8(&p));
  for (const char *p = lower->data(), *end = p + lower->size(); p < end;) l.push_back(DecodeUtf8(&p));
  if (w.size() != l.size()) return;
  const auto letter = [&](size_t i) { return IsWord(w[i]) && !IsDigit(w[i]) && w[i] != '_'; };
  lower->clear();
  for (size_t i = 0; i < w.size(); i++)
    AppendUtf8(w[i] == 0x3A3 && i > 0 && letter(i - 1) && (i + 1 == w.size() || !letter(i + 1)) ? 0x3C2 : l[i], lower);
}

}  // namespace

void ClassifyInputBuilder::SplitWords(const std::string& text, const Unicode& unicode, std::vector<std::string>* words) {
  std::vector<uint32_t> c;
  std::vector<size_t> at;
  c.reserve(text.size());
  at.reserve(text.size() + 1);
  for (const char *p = text.data(), *end = p + text.size(); p < end;) {
    at.push_back(size_t(p - text.data()));
    c.push_back(DecodeUtf8(&p));
  }
  at.push_back(text.size());
  const size_t n = c.size();
  // Python counts U+001C to U+001F as spaces, the tokenizer tables do not.
  const auto space = [&](size_t i) { return (unicode.Props(c[i]) & kSpace) != 0 || (c[i] >= 0x1C && c[i] <= 0x1F); };
  const auto starts = [&](size_t i, const char* s) {
    for (; *s; s++, i++) if (i >= n || !Is(c[i], *s)) return false;
    return true;
  };
  size_t local_end = 0;             // end of the run of address characters that was looked at last
  for (size_t i = 0; i < n;) {
    if (space(i)) { i++; continue; }
    size_t e = i;
    // http://..., https://..., www. and at least one more character: up to the next space
    size_t body = starts(i, "http://") ? i + 7 : starts(i, "https://") ? i + 8 : starts(i, "www.") ? i + 4 : 0;
    if (body && body < n && !space(body)) for (e = body; e < n && !space(e);) e++;
    if (e == i && IsLocal(c[i])) {  // name@domain.xx
      if (local_end <= i) for (local_end = i; local_end < n && IsLocal(c[local_end]);) local_end++;
      if (local_end < n && c[local_end] == '@') {
        const size_t d = local_end + 1;
        size_t end = d;
        while (end < n && IsDomain(c[end])) end++;
        for (size_t dot = end; dot-- > d + 1;) {
          if (c[dot] != '.') continue;
          size_t z = dot + 1;
          while (z < n && IsLatin(c[z])) z++;
          if (z >= dot + 3) { e = z; break; }
        }
      }
    }
    if (e == i && c[i] == '@') {    // @name
      size_t z = i + 1;
      while (z < n && (IsLatin(c[z]) || IsDigit(c[z]) || c[z] == '_')) z++;
      if (z > i + 1) e = z;
    }
    if (e == i && IsWord(c[i])) {
      for (e = i; e < n && (IsWord(c[e]) || (c[e] == '-' && e + 1 < n && IsWord(c[e + 1])));) e++;
    }
    if (e == i) e++;
    words->push_back(text.substr(at[i], at[e] - at[i]));
    i = e;
  }
}

bool ClassifyInputBuilder::Append(const std::string& piece, std::vector<int64_t>* ids, std::string* error) const {
  Encoding e;
  if (!tokenizer_.Encode(piece.data(), piece.size(), 0, false, &e, error)) return false;
  ids->insert(ids->end(), e.ids.begin(), e.ids.end());
  return true;
}

bool ClassifyInputBuilder::Prefix(const std::string& task, const std::vector<std::string>& categories, ClassifyInput* out, std::string* error) const {
  *out = ClassifyInput();
  const int64_t p = tokenizer_.TokenId("[P]"), l = tokenizer_.TokenId("[L]"), sep = tokenizer_.TokenId("[SEP_TEXT]");
  if (p < 0 || l < 0 || sep < 0) return *error = "the tokenizer has no [P], [L] or [SEP_TEXT] token", false;
  if (!Append("(", &out->ids, error)) return false;
  out->ids.push_back(p);
  if (!Append(task, &out->ids, error) || !Append("(", &out->ids, error)) return false;
  for (const std::string& name : categories) {
    out->positions.push_back(int64_t(out->ids.size()));
    out->ids.push_back(l);
    if (!Append(name, &out->ids, error)) return false;
  }
  if (!Append(")", &out->ids, error) || !Append(")", &out->ids, error)) return false;
  out->ids.push_back(sep);
  return true;
}

bool ClassifyInputBuilder::AddText(const char* text, size_t size, size_t max_tokens, ClassifyInput* out, std::string* error) const {
  std::string t;
  ReplaceInvalidUtf8(text, size, &t);
  if (t.empty() || (t.back() != '.' && t.back() != '!' && t.back() != '?')) t += '.';
  std::vector<std::string> words;
  SplitWords(t, unicode_, &words);
  std::string lower;
  for (const std::string& w : words) {
    if (max_tokens && out->ids.size() >= max_tokens) break;
    unicode_.Lowercase(w, &lower);
    FixFinalSigma(w, &lower);
    if (!Append(lower, &out->ids, error)) return false;
  }
  if (max_tokens && out->ids.size() > max_tokens) out->ids.resize(max_tokens);
  return true;
}

}  // namespace vai
