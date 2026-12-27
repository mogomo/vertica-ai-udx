#include "model_info.h"

#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>

namespace vai {
namespace {

std::string Trim(const std::string& s) {
  const size_t a = s.find_first_not_of(" \t\r");
  return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(" \t\r") - a + 1);
}

}  // namespace

ModelInfo ReadModelInfo(const std::string& path) {
  const auto fail = [&path](const std::string& why) { throw std::runtime_error("model description " + path + ": " + why); };
  const std::string ending = ".model";
  if (path.size() <= ending.size() || path.compare(path.size() - ending.size(), ending.size(), ending) != 0)
    fail("the file name must end in .model");

  std::ifstream file(path);
  if (!file) fail("cannot be read");
  std::map<std::string, std::string> values;
  std::string line;
  while (std::getline(file, line)) {
    line = Trim(line);
    if (line.empty() || line[0] == '#') continue;
    const size_t eq = line.find('=');
    if (eq == std::string::npos) fail("not a line of the form key = value: " + line);
    std::string value = Trim(line.substr(eq + 1));
    // Quotes keep spaces at the ends, as in prefix = "query: "
    if (value.size() >= 2 && value.front() == '"' && value.back() == '"') value = value.substr(1, value.size() - 2);
    if (!values.emplace(Trim(line.substr(0, eq)), value).second) fail("a key is there twice: " + line);
  }
  if (file.bad()) fail("cannot be read");

  // Every key is needed: a forgotten one would give wrong vectors without an error.
  const auto take = [&](const std::string& key) {
    const auto it = values.find(key);
    if (it == values.end()) fail("the key " + key + " is missing");
    const std::string value = it->second;
    values.erase(it);
    return value;
  };
  const auto number = [&](const std::string& key, long max) {
    const std::string value = take(key);
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(value.c_str(), &end, 10);
    if (errno || end == value.c_str() || *end || n < 1 || n > max) fail(key + " must be a number from 1 to " + std::to_string(max));
    return static_cast<int>(n);
  };

  ModelInfo m;
  const std::string base = path.substr(0, path.size() - ending.size());
  const size_t slash = base.rfind('/');
  m.name = slash == std::string::npos ? base : base.substr(slash + 1);
  m.onnx = base + ".onnx";
  m.tokenizer = base + ".tok";
  m.dimensions = number("dimensions", 32768);
  m.max_tokens = number("max_tokens", 1000000);
  const std::string pooling = take("pooling");
  if (pooling == "mean") m.pooling = ModelInfo::kMean;
  else if (pooling == "cls") m.pooling = ModelInfo::kCls;
  else fail("pooling must be mean or cls");
  const std::string normalize = take("normalize");
  if (normalize != "yes" && normalize != "no") fail("normalize must be yes or no");
  m.normalize = normalize == "yes";
  m.prefix = take("prefix");
  m.pad_token = take("pad_token");
  m.batch = number("batch", 1024);
  m.memory_mb = number("memory_mb", 1000000);
  for (const auto& v : values)
    if (v.first.compare(0, 7, "source_") != 0) fail("unknown key " + v.first);  // source_*: for get_models.sh
  return m;
}

}  // namespace vai
