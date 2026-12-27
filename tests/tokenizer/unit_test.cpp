// Unit tests of the tokenizer. No network, no Python: the expected ids are in golden.inc.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "format.h"
#include "tokenizer.h"
#include "unicode.h"

using vai::Encoding;
using vai::Tokenizer;

struct Golden {
  const char* const* json;  // the parts of a tokenizer.json
  const char* text;
  size_t size;
  const char* other;  // second text of a pair, or null
  size_t other_size;
  size_t max_tokens;
  std::vector<int64_t> ids, type_ids;  // type_ids only for pairs
};
#include "golden.inc"

static int failures = 0;
#define CHECK(condition)                                              \
  do {                                                                \
    if (!(condition)) {                                               \
      std::printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #condition); \
      failures++;                                                     \
    }                                                                 \
  } while (0)

static std::string Json(const char* const* parts) {
  std::string s;
  for (; *parts; ++parts) s += *parts;
  return s;
}

static std::unique_ptr<Tokenizer> FromString(const std::string& data, std::string* error) {
  return Tokenizer::FromMemory(data.data(), data.size(), error);
}

static std::vector<int64_t> Ids(const Tokenizer& t, const std::string& text, size_t max_tokens = 0,
                                bool special = true) {
  Encoding e;
  std::string error;
  CHECK(t.Encode(text.data(), text.size(), max_tokens, special, &e, &error));
  CHECK(e.ids.size() == e.type_ids.size());
  return e.ids;
}

static const std::vector<const char* const*> kAll = {k_xlmr, k_e5, k_potion, k_strip, k_uncased, k_cased, k_bpe};

static std::map<const char* const*, std::unique_ptr<Tokenizer>> LoadAll() {
  std::map<const char* const*, std::unique_ptr<Tokenizer>> all;
  std::string error;
  for (auto json : kAll) {
    all[json] = FromString(Json(json), &error);
    if (!all[json]) std::printf("%s\n", error.c_str()), std::exit(1);
  }
  return all;
}

static void TestGolden() {
  const auto all = LoadAll();
  for (const Golden& g : kGolden) {
    const Tokenizer& t = *all.at(g.json);
    Encoding e;
    std::string error;
    if (g.other) {
      CHECK(t.EncodePair(g.text, g.size, g.other, g.other_size, g.max_tokens, true, &e, &error));
      CHECK(e.type_ids == g.type_ids);
    } else {
      CHECK(t.Encode(g.text, g.size, 0, true, &e, &error));
    }
    if (e.ids != g.ids) {
      std::printf("different ids for \"%.*s\"\n", static_cast<int>(g.size), g.text);
      failures++;
    }
    // A token limit gives the start of the full result.
    if (!g.other && g.ids.size() > 5) {
      CHECK(t.Encode(g.text, g.size, 5, true, &e, &error));
      CHECK(e.ids.size() == 5 && std::equal(e.ids.begin(), e.ids.end() - 1, g.ids.begin()));
    }
  }
}

static void TestApi() {
  std::string error;
  const auto t = FromString(Json(k_xlmr), &error);
  CHECK(t->TokenId("<pad>") == 1 && t->TokenId("hello") > 3 && t->TokenId("nothing") == -1);
  CHECK(t->unk_id() == 3 && t->vocab_size() > 50);
  CHECK(Ids(*t, "", 0, false).empty());
  CHECK(Ids(*t, "", 0, true) == (std::vector<int64_t>{0, 2}));
  CHECK(Ids(*t, "hello", 2) == (std::vector<int64_t>{0, 2}));
  Encoding e;
  CHECK(!t->Encode("hello", 5, 1, true, &e, &error) && !error.empty());
  CHECK(t->Encode(nullptr, 0, 0, true, &e, &error) && e.ids.size() == 2);
  CHECK(!Tokenizer::Load("/does/not/exist", &error));
  CHECK(!Tokenizer::Load("/", &error));
  CHECK(!FromString("", nullptr));
}

static void TestInvalidUtf8() {
  // The same as Python: bytes.decode("utf-8", "replace").
  const std::pair<std::string, std::string> cases[] = {
      {"a\xFF" "b", "a\uFFFD" "b"},          {"\xC0\x80", "\uFFFD\uFFFD"},
      {"\xE2\x82", "\uFFFD"},                {"\xE2\x82" "a", "\uFFFD" "a"},
      {"\xED\xA0\x80", "\uFFFD\uFFFD\uFFFD"}, {"\xF0\x9F\x98", "\uFFFD"},
      {"\xF0\x9F\x98\x80", "\U0001F600"},    {"\xF4\x90\x80\x80", "\uFFFD\uFFFD\uFFFD\uFFFD"},
      {"\xF0\x80\x80", "\uFFFD\uFFFD\uFFFD"}, {"\x80\x80", "\uFFFD\uFFFD"},
      {"12345678\xE0\x9F\x80", "12345678\uFFFD\uFFFD\uFFFD"}};
  for (const auto& c : cases) {
    std::string out;
    vai::ReplaceInvalidUtf8(c.first.data(), c.first.size(), &out);
    CHECK(out == c.second);
    CHECK((vai::ValidUtf8Prefix(c.first.data(), c.first.size()) == c.first.size()) == (c.first == c.second));
  }
}

// Random bytes and random mixtures: no crash, and the token limit only cuts.
static void TestRandomInput() {
  const auto all = LoadAll();
  std::mt19937 rng(1);
  const std::string parts[] = {"hello", " ", "\u2581", "<s>", "<mask>", "[N]", "\u0301", "\u094D", "\u0915", "\u200D",
                               "\U0001F1EE", "\u1100", "\uAC00", "!", ",", "\r", "\n", "\u05E9\u05DC", std::string(1, '\0')};
  for (int i = 0; i < 3000; i++) {
    std::string text;
    const size_t n = rng() % 40;
    for (size_t k = 0; k < n; k++) {
      if (rng() % 3) text += parts[rng() % (sizeof parts / sizeof *parts)];
      else text += static_cast<char>(rng());
    }
    for (const auto& t : all) {
      const std::vector<int64_t> full = Ids(*t.second, text, 0, false);
      const size_t limit = 1 + rng() % 12;
      const std::vector<int64_t> cut = Ids(*t.second, text, limit, false);
      CHECK(cut.size() == std::min(limit, full.size()) && std::equal(cut.begin(), cut.end(), full.begin()));
    }
  }
}

static double Seconds(const std::function<void()>& f) {
  const auto start = std::chrono::steady_clock::now();
  f();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Texts that are bad for a naive algorithm. Four times the text must not take much more than four
// times as long; the margin is wide because test machines are noisy.
static void TestLongInput() {
  const auto all = LoadAll();
  const std::string units[] = {"a", "aaaa ", "\u0301", "a\u0301\u0327", "<", "<mask>", " ", " <mask>", "\u4E2D",
                               "\u2581", "\xFF", "\u0915\u094D", "!", "\U0001F1EE", "#", "x", std::string(1, '\0'),
                               "\u1100", "[N]", "hello world "};
  const size_t big = 1 << 20;
  for (const std::string& unit : units) {
    std::string text;
    while (text.size() < big) text += unit;
    const std::string quarter = text.substr(0, big / 4 / unit.size() * unit.size());
    for (const auto& t : all) {
      const double small = Seconds([&] { Ids(*t.second, quarter); });
      const double large = Seconds([&] { Ids(*t.second, text); });
      CHECK(large < 12 * small + 0.5);
    }
  }
}

static void TestThreads() {
  const auto all = LoadAll();
  std::atomic<int> wrong{0};
  std::vector<std::thread> pool;
  for (int i = 0; i < 8; i++)
    pool.emplace_back([&] {
      for (int round = 0; round < 5; round++)
        for (const Golden& g : kGolden) {
          Encoding e;
          std::string error;
          if (!g.other && (!all.at(g.json)->Encode(g.text, g.size, 0, true, &e, &error) || e.ids != g.ids)) wrong++;
        }
    });
  for (auto& t : pool) t.join();
  CHECK(wrong == 0);
}

// A damaged file is refused. If the damage has a right checksum, encoding must still not crash.
static void TestDamagedFile() {
  std::mt19937 rng(2);
  for (auto json : kAll) {
    const std::string source = Json(json);
    std::string file, error;
    CHECK(Tokenizer::Compile(source.data(), source.size(), &file, &error));
    std::vector<uint64_t> aligned(file.size() / 8 + 1);
    char* data = reinterpret_cast<char*>(aligned.data());
    std::memcpy(data, file.data(), file.size());
    CHECK(Tokenizer::FromMemory(data, file.size(), &error));
    CHECK(!Tokenizer::FromMemory(data, file.size() - 8, &error));
    CHECK(!Tokenizer::FromMemory(data, 20, &error));
    data[file.size() / 2] ^= 1;
    CHECK(!Tokenizer::FromMemory(data, file.size(), &error));

    vai::Header header;
    std::memcpy(&header, file.data(), sizeof header);
    for (int i = 0; i < 400; i++) {
      std::memcpy(data, file.data(), file.size());
      for (int k = 0; k < 1 + i % 20; k++) {
        // Damage all sections equally often: the config is small.
        const auto& s = header.sections[rng() % vai::kSections];
        if (s.size) data[s.offset + rng() % s.size] = static_cast<char>(rng());
      }
      vai::Header damaged = header;
      damaged.checksum = vai::Checksum(data + sizeof header, file.size() - sizeof header);
      std::memcpy(data, &damaged, sizeof damaged);
      const auto t = Tokenizer::FromMemory(data, file.size(), &error);
      if (!t) continue;
      Encoding e;
      for (size_t g = i % 5; g < sizeof kGolden / sizeof *kGolden; g += 5)
        t->Encode(kGolden[g].text, kGolden[g].size, 0, true, &e, &error);
    }
  }
}

static void TestBadJson() {
  const std::string good = Json(k_uncased);
  std::string error;
  for (size_t n = 0; n < good.size(); n += 7) CHECK(!FromString(good.substr(0, n), &error));
  CHECK(!FromString(std::string(100000, '['), &error));
  std::mt19937 rng(3);
  for (int i = 0; i < 2000; i++) {
    std::string bad = good;
    for (int k = 0; k < 3; k++) bad[rng() % bad.size()] = static_cast<char>(rng());
    FromString(bad, &error);
  }
  // What the encoder does not do exactly must be refused.
  const std::pair<const char*, const char*> changes[] = {
      {"\"BertNormalizer\"", "\"NFKC\""},       {"\"BertPreTokenizer\"", "\"Whitespace\""},
      {"\"WordPiece\"", "\"BPE\""},             {"\"single_word\": false", "\"single_word\": true"},
      {"\"TemplateProcessing\"", "\"Other\""},  {"\"[UNK]\", \"cont", "\"[NO]\", \"cont"}};
  for (const auto& c : changes) {
    std::string changed = good;
    const size_t at = changed.find(c.first);
    CHECK(at != std::string::npos);
    changed.replace(at, std::strlen(c.first), c.second);
    error.clear();
    CHECK(!FromString(changed, &error) && !error.empty());
  }
}

// The same for BPE.
static void TestBadBpe() {
  const std::string good = Json(k_bpe);
  std::string error;
  const std::pair<const char*, const char*> changes[] = {
      {"\"dropout\": null", "\"dropout\": 0.1"},
      {"\"continuing_subword_prefix\": null", "\"continuing_subword_prefix\": \"##\""},
      {"\"end_of_word_suffix\": null", "\"end_of_word_suffix\": \"</w>\""},
      {"\"byte_fallback\": true", "\"byte_fallback\": false"},
      {"\"ignore_merges\": false", "\"ignore_merges\": true"},
      {"\"<0x41>\"", "\"<0x4->\""},
      {"[\"l\", \"o\"]", "[\"l\", \"l\"]"},
      {"[\"l\", \"o\"]", "[\"l\", \"z\"]"},
      {"\"Metaspace\"", "\"WhitespaceSplit\""}};
  for (const auto& c : changes) {
    std::string changed = good;
    const size_t at = changed.find(c.first);
    CHECK(at != std::string::npos);
    changed.replace(at, std::strlen(c.first), c.second);
    error.clear();
    CHECK(!FromString(changed, &error) && !error.empty());
  }
}

static void TestMappedFile(const std::string& directory) {
  std::string file, error;
  const std::string source = Json(k_potion);
  CHECK(Tokenizer::Compile(source.data(), source.size(), &file, &error));
  const std::string path = directory + "/unit_test.tok";
  std::ofstream(path, std::ios::binary) << file;
  const auto mapped = Tokenizer::Load(path, &error), from_json = FromString(source, &error);
  CHECK(mapped && Ids(*mapped, "hello, world") == Ids(*from_json, "hello, world"));
  std::remove(path.c_str());
}

int main(int argc, char** argv) {
  const std::string directory = argc > 1 ? argv[1] : ".";
  const std::pair<const char*, std::function<void()>> tests[] = {
      {"golden", TestGolden},          {"api", TestApi},         {"invalid utf-8", TestInvalidUtf8},
      {"random input", TestRandomInput}, {"long input", TestLongInput}, {"threads", TestThreads},
      {"damaged file", TestDamagedFile}, {"bad json", TestBadJson}, {"bad bpe", TestBadBpe},
      {"mapped file", [&] { TestMappedFile(directory); }}};
  for (const auto& t : tests) {
    const int before = failures;
    const double s = Seconds(t.second);
    std::printf("%-14s %s %.1f s\n", t.first, failures == before ? "ok" : "FAILED", s);
    std::fflush(stdout);
  }
  std::printf(failures ? "%d checks FAILED\n" : "all tests passed\n", failures);
  return failures != 0;
}
