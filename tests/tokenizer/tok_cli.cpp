// Command line tool for the tests, and to compile a tokenizer.json.
//   tok_cli compile tokenizer.json out.tok
//   tok_cli encode  tokenizer texts.bin ids.bin [max_tokens] [special 0|1] [pair 0|1] [threads]
//   tok_cli speed   tokenizer texts.bin [max_tokens] [seconds]
// texts.bin: for each text a uint32 size and the bytes. ids.bin: for each text a uint32 count and the
// uint32 ids (0xFFFFFFFF as count: error).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "tokenizer.h"

using Clock = std::chrono::steady_clock;

static double Seconds(Clock::time_point since) {
  return std::chrono::duration<double>(Clock::now() - since).count();
}

static std::string ReadFile(const char* path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

int main(int argc, char** argv) {
  auto arg = [&](int i, long fallback) { return argc > i ? std::atol(argv[i]) : fallback; };
  if (argc < 4) return std::fprintf(stderr, "see the comment in tok_cli.cpp\n"), 2;
  const std::string mode = argv[1];
  std::string error;
  if (mode == "compile") {
    const std::string json = ReadFile(argv[2]);
    std::string compiled;
    const auto start = Clock::now();
    if (!vai::Tokenizer::Compile(json.data(), json.size(), &compiled, &error))
      return std::fprintf(stderr, "%s\n", error.c_str()), 1;
    std::printf("%zu bytes, %.2f s\n", compiled.size(), Seconds(start));
    std::ofstream(argv[3], std::ios::binary) << compiled;
    return 0;
  }

  auto start = Clock::now();
  const auto tokenizer = vai::Tokenizer::Load(argv[2], &error);
  if (!tokenizer) return std::fprintf(stderr, "%s\n", error.c_str()), 1;
  const double load_seconds = Seconds(start);
  const std::string data = ReadFile(argv[3]);
  std::vector<std::pair<const char*, size_t>> texts;
  for (size_t at = 0; at + 4 <= data.size();) {
    uint32_t n;
    std::memcpy(&n, &data[at], 4);
    texts.emplace_back(data.data() + at + 4, n);
    at += 4 + n;
  }

  if (mode == "speed") {
    const size_t max_tokens = static_cast<size_t>(arg(4, 0));
    const double seconds = static_cast<double>(arg(5, 5));
    vai::Encoding e;
    double tokens = 0, bytes = 0, count = 0;
    start = Clock::now();
    do {
      for (const auto& t : texts) {
        tokenizer->Encode(t.first, t.second, max_tokens, true, &e, &error);
        tokens += static_cast<double>(e.ids.size()), bytes += static_cast<double>(t.second), count++;
      }
    } while (Seconds(start) < seconds);
    const double s = Seconds(start);
    std::printf("load_ms=%.1f texts=%zu texts_per_s=%.0f tokens_per_s=%.0f MB_per_s=%.1f\n", load_seconds * 1e3,
                texts.size(), count / s, tokens / s, bytes / s / 1e6);
    return 0;
  }

  const size_t max_tokens = static_cast<size_t>(arg(5, 0));
  const bool special = arg(6, 1) != 0, pair = arg(7, 0) != 0;
  const size_t threads = static_cast<size_t>(arg(8, 1));
  std::vector<vai::Encoding> results(pair ? texts.size() / 2 : texts.size());
  std::vector<char> ok(results.size());
  auto work = [&](size_t first) {
    std::string e;
    for (size_t i = first; i < results.size(); i += threads) {
      if (pair)
        ok[i] = tokenizer->EncodePair(texts[2 * i].first, texts[2 * i].second, texts[2 * i + 1].first,
                                      texts[2 * i + 1].second, max_tokens, special, &results[i], &e);
      else
        ok[i] = tokenizer->Encode(texts[i].first, texts[i].second, max_tokens, special, &results[i], &e);
    }
  };
  std::vector<std::thread> pool;
  for (size_t i = 1; i < threads; i++) pool.emplace_back(work, i);
  work(0);
  for (auto& t : pool) t.join();

  std::ofstream out(argv[4], std::ios::binary);
  for (size_t i = 0; i < results.size(); i++) {
    std::vector<uint32_t> row{ok[i] ? static_cast<uint32_t>(results[i].ids.size()) : 0xFFFFFFFFu};
    row.insert(row.end(), results[i].ids.begin(), results[i].ids.end());
    for (int64_t t : results[i].type_ids) row.push_back(static_cast<uint32_t>(t));
    out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * 4));
  }
  return out.good() ? 0 : 1;
}
