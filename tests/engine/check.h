// What the engine tests share.
#pragma once

#include <cstdio>
#include <exception>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failed = 0;
#define CHECK(ok, ...) \
  do { \
    const bool check_ok = (ok); \
    std::printf("%s  ", check_ok ? "ok    " : "FAILED"); \
    std::printf(__VA_ARGS__); \
    std::printf("\n"); \
    if (!check_ok) failed++; \
  } while (0)

// The message of the exception, or "".
template <class F>
std::string Error(F f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

inline bool Has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

inline bool Never() { return false; }

// The parts of a record of a reference file.
inline std::vector<std::string> Split(const std::string& s, char at) {
  std::vector<std::string> parts;
  std::istringstream in(s);
  for (std::string part; std::getline(in, part, at);) parts.push_back(part);
  return parts;
}

// A line of /proc/self/status, for example RssAnon:, the memory that this process does not share.
inline long Kb(const char* key) {
  std::ifstream in("/proc/self/status");
  std::string word;
  long kb = 0;
  while (in >> word)
    if (word == key && in >> kb) return kb;
  return 0;
}

inline int Finish(const char* what) {
  if (failed) std::printf("%d checks FAILED\n", failed);
  else std::printf("All %s tests passed.\n", what);
  return failed != 0;
}

}  // namespace
