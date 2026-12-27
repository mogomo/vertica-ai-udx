// Tests of src/engine, without Vertica:
//   test_engine RUNTIME MODELS REFERENCE ...
// MODELS: folder with the prepared models. REFERENCE: unpacked files of tests/data, reference_NAME.txt
#include "check.h"
#include "embedder.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <thread>

#include <unistd.h>

namespace {

std::string ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
void WriteFile(const std::string& path, const std::string& content) { std::ofstream(path, std::ios::binary) << content; }

std::vector<float> Embed(vai::TextBatch& b, const std::string& text) {
  b.Clear();
  b.Add(text.data(), text.size());
  b.Run(Never);
  return std::vector<float>(b.vector(0), b.vector(0) + b.dimensions());
}

// The same vectors as the reference. 8-bit models give slightly different vectors for some texts on another
// type of processor than the one of the reference (AVX2 with AVX-VNNI): 27 of 200 with AVX-512. So the limits
// are: no large difference, and at least half the same, because a mistake in our code changes nearly all.
void Reference(const std::string& runtime, const std::string& models, const std::string& file) {
  std::string name = file.substr(file.rfind("reference_") + 10);
  name = name.substr(0, name.rfind(".txt"));
  const std::string all = ReadFile(file);
  vai::TextBatch b(vai::Embedder::Get(runtime, models + "/" + name + ".model"), 0);
  std::vector<std::vector<double>> want;
  for (size_t p = 0; p < all.size();) {
    const size_t end = all.find('\x02', p), a = all.find('\x01', p), c = all.find('\x01', a + 1);
    b.Add(&all[a + 1], c - a - 1);
    want.emplace_back();
    char* next = nullptr;
    for (const char* s = &all[c + 1]; *s == '[' || *s == ','; s = next) want.back().push_back(std::strtod(s + 1, &next));
    p = end + 1;
  }
  b.Run(Never);
  double largest = 0, lowest = 1;
  int same = 0;
  for (size_t i = 0; i < want.size(); i++) {
    double xy = 0, xx = 0, yy = 0, d = want[i].size() == b.dimensions() ? 0 : 1e9;
    for (size_t k = 0; k < b.dimensions(); k++) {
      const double x = b.vector(i)[k], y = want[i].at(k);
      xy += x * y, xx += x * x, yy += y * y, d = std::max(d, std::fabs(x - y));
    }
    largest = std::max(largest, d), lowest = std::min(lowest, xy / std::sqrt(xx * yy)), same += d < 1e-5;
  }
  CHECK(want.size() >= 200 && 2 * same >= static_cast<int>(want.size()) && lowest > 0.99,
        "%s: %d of %zu vectors as the reference; largest difference %.1e, lowest cosine %.6f", name.c_str(), same, want.size(), largest, lowest);
}

void Errors(const std::string& runtime, const std::string& models, const std::string& name) {
  // Next to the models, so that hard links work. ONNX Runtime refuses weights behind a symbolic link.
  std::string dir = models + "/test_XXXXXX";
  if (!mkdtemp(&dir[0])) throw std::runtime_error("cannot make a folder in " + models);
  const std::string good = models + "/" + name, bad = dir + "/bad";
  const auto load = [&] { vai::Embedder::Get(runtime, bad + ".model"); };
  const std::string text = ReadFile(good + ".model");

  CHECK(Has(Error(load), "cannot be read"), "no description: %s", Error(load).c_str());
  WriteFile(bad + ".model", text + "\ncolour = blue\n");
  CHECK(Has(Error(load), "unknown key colour"), "unknown key: %s", Error(load).c_str());
  WriteFile(bad + ".model", text.substr(text.find("max_tokens")));
  CHECK(Has(Error(load), "dimensions is missing"), "missing key: %s", Error(load).c_str());
  std::string other = text;
  other.replace(other.find("dimensions = "), 16, "dimensions = 100");
  WriteFile(bad + ".model", other);
  CHECK(Has(Error(load), "cannot load the tokenizer"), "no tokenizer: %s", Error(load).c_str());
  if (link((good + ".tok").c_str(), (bad + ".tok").c_str())) throw std::runtime_error("link");
  CHECK(Has(Error(load), "the model file is missing"), "no model: %s", Error(load).c_str());
  WriteFile(bad + ".onnx", "this is not a model");
  CHECK(Has(Error(load), "cannot load the model"), "damaged model: %s", Error(load).c_str());
  unlink((bad + ".onnx").c_str());
  // The graph alone: its weights file is missing.
  WriteFile(bad + ".onnx", ReadFile(good + ".onnx"));
  CHECK(Has(Error(load), "cannot load the model"), "no weights: %s", Error(load).c_str());
  WriteFile(dir + "/" + name + ".onnx.data", "short");
  CHECK(Has(Error(load), "cannot load the model"), "weights cut off: %s", Error(load).c_str());
  unlink((dir + "/" + name + ".onnx.data").c_str());
  if (link((good + ".onnx.data").c_str(), (dir + "/" + name + ".onnx.data").c_str())) throw std::runtime_error("link");
  CHECK(Has(Error(load), "its description says 100"), "wrong dimensions: %s", Error(load).c_str());
  WriteFile(bad + ".model", text);
  const std::string after = Error(load);
  CHECK(after.empty(), "a good load after failed ones %s", after.c_str());
  if (std::system(("rm -r " + dir).c_str())) throw std::runtime_error("rm");
}

void Behaviour(const std::string& runtime, const std::string& models, const std::string& name) {
  const auto e = vai::Embedder::Get(runtime, models + "/" + name + ".model");
  CHECK(vai::Embedder::Get(runtime, models + "/" + name + ".model") == e, "one model per process");
  const std::string limit = Error([&] { vai::TextBatch(e, 100000); });
  CHECK(Has(limit, "max_tokens must be"), "too many tokens: %s", limit.c_str());

  vai::TextBatch b(e, 0), two(e, 3);
  CHECK(Embed(b, "one two three four") != Embed(two, "one two three four"), "max_tokens cuts");
  const std::vector<float> alone = Embed(b, "The printer does not work.");
  std::vector<int> wrong(8, 0);
  std::vector<std::thread> threads;
  for (size_t t = 0; t < wrong.size(); t++)
    threads.emplace_back([&, t] {
      vai::TextBatch mine(e, 0);
      for (int i = 0; i < 20; i++) wrong[t] += Embed(mine, "The printer does not work.") != alone;
    });
  for (auto& t : threads) t.join();
  int sum = 0;
  for (const int w : wrong) sum += w;
  CHECK(sum == 0, "8 threads give the same bits");

  std::string words;
  for (int i = 0; i < 2000; i++) words += "word ";
  b.Clear();
  for (int i = 0; i < 5000; i++) b.Add(words.data(), words.size());
  std::atomic<bool> stop{false};
  std::chrono::steady_clock::time_point asked;
  std::thread stopper([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    asked = std::chrono::steady_clock::now();
    stop = true;
    b.Stop();
  });
  const bool finished = b.Run([&] { return stop.load(); });
  stopper.join();
  const double after = std::chrono::duration<double>(std::chrono::steady_clock::now() - asked).count();
  CHECK(!finished && after < 0.5, "Stop ends a running call after %.3f s", after);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: test_engine RUNTIME MODELS reference_NAME.txt ...\n");
    return 2;
  }
  try {
    std::string name = argv[3];
    name = name.substr(name.rfind("reference_") + 10);
    name = name.substr(0, name.rfind(".txt"));
    const std::string no = Error([&] { vai::Embedder::Get("/no/libonnxruntime.so.1", std::string(argv[2]) + "/" + name + ".model"); });
    CHECK(Has(no, "ONNX Runtime library is missing"), "no runtime: %s", no.c_str());
    Errors(argv[1], argv[2], name);
    for (int i = 3; i < argc; i++) Reference(argv[1], argv[2], argv[i]);
    Behaviour(argv[1], argv[2], name);
  } catch (const std::exception& e) {
    CHECK(false, "%s", e.what());
  }
  return Finish("engine");
}
