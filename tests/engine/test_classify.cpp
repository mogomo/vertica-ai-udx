// Tests of the classifier without Vertica:
//   test_classify RUNTIME MODEL_DIR REFERENCE.txt [THREADS]
// REFERENCE: from tests/data/make_classify_reference.py, unpacked: ids of the Python package, scores of ONNX Runtime
// in Python. Ends with the memory of this process.
#include "check.h"
#include "classifier.h"
#include "text_limit.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <thread>

namespace {

struct Row {
  std::string categories, text, answer;
  std::vector<int64_t> ids;
  std::vector<float> scores;
};

template <class T>
std::vector<T> Numbers(const std::string& s) {
  std::istringstream in(s);
  return std::vector<T>(std::istream_iterator<T>(in), {});
}

void Reference(const std::shared_ptr<const vai::Classifier>& classifier, const std::string& file, size_t threads) {
  std::ifstream in(file, std::ios::binary);
  std::vector<Row> rows;
  for (std::string record; std::getline(in, record, '\2');) {
    const auto f = Split(record, '\1');
    if (f.size() == 7) rows.push_back({f[1], f[2], f[3], Numbers<int64_t>(f[5]), Numbers<float>(f[6])});
  }
  std::atomic<size_t> next{0}, same_ids{0}, same_answer{0};
  std::vector<double> largest(threads);
  const long before = Kb("RssAnon:");
  std::atomic<long> peak{before};
  std::atomic<bool> done{false};
  std::thread watch([&] {
    while (!done) {
      peak = std::max<long>(peak, Kb("RssAnon:"));
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  });
  const auto start = std::chrono::steady_clock::now();
  std::vector<std::thread> workers;
  for (size_t t = 0; t < threads; t++)
    workers.emplace_back([&, t] {
      std::unique_ptr<vai::Classification> c;
      std::string categories;
      for (size_t i; (i = next++) < rows.size();) {
        const Row& r = rows[i];
        if (!c || categories != r.categories) c.reset(new vai::Classification(classifier, vai::ParseCategories(categories = r.categories), vai::kDefaultClassifyTokens));
        c->Run(r.text.data(), r.text.size(), Never);
        same_ids += c->ids() == r.ids;
        same_answer += c->category() == r.answer;
        for (size_t k = 0; k < r.scores.size(); k++) largest[t] = std::max(largest[t], std::fabs(static_cast<double>(c->scores()[k]) - r.scores[k]));
      }
    });
  for (auto& w : workers) w.join();
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  done = true;
  watch.join();
  CHECK(!rows.empty() && same_ids == rows.size() && same_answer == rows.size(), "%zu texts: %zu with the ids and %zu with the category of the reference", rows.size(),
        same_ids.load(), same_answer.load());
  const double most = *std::max_element(largest.begin(), largest.end());
  CHECK(most < 0.01, "largest difference of a score %.1e", most);
  std::printf("        %zu threads, %.1f texts/s; memory of its own: %ld MB before, %ld MB at most, %ld MB afterwards\n", threads, static_cast<double>(rows.size()) / seconds,
              before / 1024, peak / 1024, Kb("RssAnon:") / 1024);
}

void Names(const std::shared_ptr<const vai::Classifier>& classifier) {
  using vai::ParseCategories;
  CHECK((ParseCategories(" a b |c\t| d") == std::vector<std::string>{"a b", "c", "d"}), "spaces around names are removed");
  for (const char* bad : {"", "  ", "one"}) CHECK(Has(Error([&] { ParseCategories(bad); }), "at least two"), "refused: '%s'", bad);
  for (const char* bad : {"a|", "|a", "a||b", "a| |b"}) CHECK(Has(Error([&] { ParseCategories(bad); }), "is empty"), "refused: '%s'", bad);
  CHECK(Has(Error([&] { ParseCategories("a|b| a"); }), "'a' is there twice"), "a name that is there twice");
  const auto make = [&](const std::string& names, size_t tokens) { return Error([&] { vai::Classification(classifier, ParseCategories(names), tokens); }); };
  for (const char* token : {"[L]", "[P]", "[SEP_TEXT]", "[SEP]", "[UNK]", "[MASK]", "[DESCRIPTION]", "<extra_id_5>"})
    CHECK(Has(make(std::string("a|x ") + token + "y", 512), "special meaning"), "refused: a name with %s", token);
  CHECK(make("a|[b]|[1]|[ L ]|[]|[X]|[|]", 512).empty(), "other brackets are allowed");
  std::string many = "a";
  for (int i = 0; i < 300; i++) many += "|category " + std::to_string(i);
  const std::string error = make(many, 512);
  CHECK(Has(error, "the categories are too long"), "%s", error.c_str());
  CHECK(Has(make("a|b", 2000), "from 1 to 1024"), "max_tokens too large");
  CHECK(vai::IsBlank("", 0) && vai::IsBlank(" \r\n\t", 4) && !vai::IsBlank(" . ", 3), "blank texts");
}

void Limits(const std::shared_ptr<const vai::Classifier>& classifier, const vai::Classifier::Files& files) {
  const std::vector<std::string> names = {"refund", "delivery problem"};
  vai::Classification c(classifier, names, 64);
  std::string text = "My parcel has not arrived.";
  for (int i = 0; i < 5000; i++) text += " \xD7\xA9\xD7\x9C\xD7\x95\xD7\x9D";
  c.Run(text.data(), text.size(), Never);
  CHECK(c.ids().size() == 64 && c.scores().size() == 2 && c.probability() >= 0.5 && c.probability() <= 1, "a long text is cut: %zu tokens, %s %.3f", c.ids().size(), c.category().c_str(), c.probability());
  const char odd[] = "a\0b \xff\xfe [L] refund [SEP_TEXT]";
  c.Run(odd, sizeof(odd) - 1, Never);
  CHECK(std::count(c.ids().begin(), c.ids().end(), 250108) == 2 && std::count(c.ids().begin(), c.ids().end(), 250103) == 1, "[L] in a text is no category");

  vai::Classification canceled(classifier, names, 1024);
  for (int i = 0; i < 2000; i++) text += " parcel";
  std::atomic<bool> stop{false};
  std::thread other([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    stop = true;
    canceled.Stop();
  });
  const auto start = std::chrono::steady_clock::now();
  const bool finished = canceled.Run(text.data(), text.size(), [&] { return stop.load(); });
  other.join();
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  CHECK(!finished && ms < 1000, "Stop ends a running call after %.0f ms", ms);

  const std::string error = Error([&] { vai::Classifier::Get(files, 512, 100000000); });
  CHECK(Has(error, "not enough memory on this node"), "%s", error.c_str());
  CHECK(Has(Error([&] { vai::Classifier::Get({files.runtime, "/nowhere/model.onnx", files.tokenizer}, 512); }), "missing"), "a missing model file");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) return std::fprintf(stderr, "see the comment in test_classify.cpp\n"), 2;
  const std::string error = Error([&] {
    const std::string dir = argv[2];
    const vai::Classifier::Files files = {argv[1], dir + "/model.onnx", dir + "/classify.tok"};
    const auto classifier = vai::Classifier::Get(files, vai::kDefaultClassifyTokens);
    std::printf("        loaded: %ld MB of its own\n", Kb("RssAnon:") / 1024);
    Reference(classifier, argv[3], argc > 4 ? std::stoul(argv[4]) : 4);
    Names(classifier);
    Limits(classifier, files);
  });
  if (!error.empty()) CHECK(false, "%s", error.c_str());
  return Finish("classify");
}
