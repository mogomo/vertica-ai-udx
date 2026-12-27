// Tests of the reranker without Vertica:
//   test_rerank RUNTIME MODEL_DIR REFERENCE.txt [THREADS]
// REFERENCE: from tests/data/make_rerank_reference.py, unpacked. Ends with the memory of this process.
#include "check.h"
#include "reranker.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iterator>
#include <sstream>
#include <thread>

namespace {

struct Row {
  std::string query, passage;
  double score;
  std::vector<int64_t> ids;
  double output;
};

bool Run(vai::Reranking* r, const std::string& query, const std::string& passage, const std::function<bool()>& stopped = Never) {
  return r->Run(query.data(), query.size(), passage.data(), passage.size(), stopped);
}

void Reference(const std::shared_ptr<const vai::Reranker>& reranker, const std::string& file, size_t threads) {
  std::ifstream in(file, std::ios::binary);
  std::vector<Row> rows;
  for (std::string record; std::getline(in, record, '\2');) {
    const auto f = Split(record, '\1');
    std::istringstream ids(f.at(4));
    rows.push_back({f[1], f[2], std::stod(f[3]), std::vector<int64_t>(std::istream_iterator<int64_t>(ids), {}), std::stod(f.at(5))});
  }
  std::atomic<size_t> next{0}, same_ids{0};
  std::vector<double> output(threads), score(threads);
  const long before = Kb("RssAnon:");
  const auto start = std::chrono::steady_clock::now();
  std::vector<std::thread> workers;
  for (size_t t = 0; t < threads; t++)
    workers.emplace_back([&, t] {
      vai::Reranking r(reranker, vai::kDefaultRerankTokens);
      for (size_t i; (i = next++) < rows.size();) {
        Run(&r, rows[i].query, rows[i].passage);
        same_ids += r.ids() == rows[i].ids;
        output[t] = std::max(output[t], std::fabs(r.output() - rows[i].output));
        score[t] = std::max(score[t], std::fabs(r.score() - rows[i].score));
      }
    });
  for (auto& w : workers) w.join();
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  CHECK(!rows.empty() && same_ids == rows.size(), "%zu pairs, %zu with the ids of the reference", rows.size(), same_ids.load());
  const double most = *std::max_element(output.begin(), output.end());
  CHECK(most < 0.01, "largest difference of an output %.1e, of a score %.1e", most, *std::max_element(score.begin(), score.end()));
  std::printf("        %zu threads, %.1f pairs/s; memory of its own: %ld MB before, %ld MB afterwards, all memory at most %ld MB\n", threads,
              static_cast<double>(rows.size()) / seconds, before / 1024, Kb("RssAnon:") / 1024, Kb("VmHWM:") / 1024);
}

void Limits(const std::shared_ptr<const vai::Reranker>& reranker, const vai::Reranker::Files& files) {
  std::string text = "You can follow your parcel with the number in the e-mail.";
  for (int i = 0; i < 5000; i++) text += " \xD7\xA9\xD7\x9C\xD7\x95\xD7\x9D";
  vai::Reranking r(reranker, 64);
  Run(&r, "Where is my parcel?", text);
  const std::vector<int64_t> cut = r.ids();
  const double score = r.score();
  CHECK(cut.size() == 64 && cut.front() == 2 && cut.back() == 1 && score > 0 && score < 1, "a long passage is cut: %zu tokens, score %.3f", cut.size(), score);
  for (const std::string& query : {text, std::string(70000, 'a'), std::string("a b c d e f g h i j k l m n o p q r s t u v w x y z a b c d e f")}) {
    const std::string error = Error([&] { Run(&r, query, "x"); });
    CHECK(Has(error, "the query is too long"), "%s", error.c_str());
  }
  Run(&r, "Where is my parcel?", text);
  CHECK(r.ids() == cut && r.score() == score, "the same after an error");
  const std::string odd("a\0b \xff\xfe <eos>", 12);
  Run(&r, odd, odd);
  CHECK(r.ids().size() > 10 && r.score() > 0, "odd bytes");
  CHECK(Has(Error([&] { vai::Reranking(reranker, 1025); }), "from 1 to 1024"), "max_tokens too large");

  vai::Reranking canceled(reranker, 1024);
  std::atomic<bool> stop{false};
  std::thread other([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    stop = true;
    canceled.Stop();
  });
  const auto start = std::chrono::steady_clock::now();
  const bool finished = Run(&canceled, "Where is my parcel?", text, [&] { return stop.load(); });
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  other.join();
  CHECK(!finished && ms < 1000, "Stop ends a running call after %.0f ms", ms);

  CHECK(Has(Error([&] { vai::Reranker::Get(files, 512, 100000000); }), "not enough memory on this node"), "too little memory");
  CHECK(Has(Error([&] { vai::Reranker::Get({files.runtime, "/nowhere/rerank.onnx", files.tokenizer}, 512); }), "missing"), "a missing model file");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) return std::fprintf(stderr, "see the comment in test_rerank.cpp\n"), 2;
  const std::string error = Error([&] {
    const std::string dir = argv[2];
    const vai::Reranker::Files files = {argv[1], dir + "/rerank.onnx", dir + "/rerank.tok"};
    const auto reranker = vai::Reranker::Get(files, vai::kDefaultRerankTokens);
    std::printf("        loaded: %ld MB of its own\n", Kb("RssAnon:") / 1024);
    Reference(reranker, argv[3], argc > 4 ? std::stoul(argv[4]) : 4);
    Limits(reranker, files);
  });
  if (!error.empty()) CHECK(false, "%s", error.c_str());
  return Finish("rerank");
}
