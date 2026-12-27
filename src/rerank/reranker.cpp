#include "reranker.h"

#include "loading.h"
#include "text_limit.h"

#include <cmath>
#include <stdexcept>

namespace vai {

size_t RerankWorkMb(size_t max_tokens) { return 10 + 90 * max_tokens / 512; }

Reranker::Reranker(const Files& files) : tokenizer_(LoadTokenizer(files.tokenizer)), session_(files.runtime, files.onnx, false) {
  const std::vector<std::string>& in = session_.inputs();
  const std::vector<int64_t> out = session_.OutputShape();
  if (in.size() != 2 || in[0] != "input_ids" || in[1] != "attention_mask" || out.size() != 2 || out[1] != 1)
    throw std::runtime_error("this is not the model of vai.rerank: " + files.onnx);
}

std::shared_ptr<const Reranker> Reranker::Get(const Files& files, size_t max_tokens, size_t keep_free_mb) {
  return LoadOnce<Reranker>(files.onnx, [&](bool loaded) { CheckMemory((loaded ? 0 : kRerankerMb) + RerankWorkMb(max_tokens), keep_free_mb); },
                            [&] { return std::make_shared<const Reranker>(files); });
}

Reranking::Reranking(std::shared_ptr<const Reranker> reranker, size_t max_tokens)
    : reranker_(std::move(reranker)), max_tokens_(max_tokens), canceler_(reranker_->session_.NewCanceler()), result_(reranker_->session_.NewResult()) {
  if (max_tokens < 1 || max_tokens > kMaxRerankTokens) throw std::runtime_error("max_tokens must be from 1 to " + std::to_string(kMaxRerankTokens));
}

Reranking::~Reranking() {
  result_.reset();
  ReturnFreedMemory();
}

void Reranking::SetQuery(const char* query, size_t size) {
  if (!query_tokens_.ids.empty() && query_.size() == size && query_.compare(0, size, query, size) == 0) return;
  query_tokens_.ids.clear();
  std::string error;
  if (size > kMaxTextBytes) throw std::runtime_error("the query is too long: " + std::to_string(size) + " bytes");
  if (!reranker_->tokenizer_->Encode(query, size, 0, true, &query_tokens_, &error)) throw std::runtime_error(error);
  const size_t needed = query_tokens_.ids.size() + kMinPassageTokens + 1;
  if (needed > max_tokens_) {
    const size_t tokens = query_tokens_.ids.size();
    query_tokens_.ids.clear();
    throw std::runtime_error("the query is too long: it needs " + std::to_string(tokens) + " of " + std::to_string(max_tokens_) + " tokens, and " +
                             std::to_string(kMinPassageTokens) + " must be left for the passage. Use a shorter query, or a larger max_tokens (at most " +
                             std::to_string(kMaxRerankTokens) + ")");
  }
  query_.assign(query, size);
}

bool Reranking::Run(const char* query, size_t query_size, const char* passage, size_t passage_size, const std::function<bool()>& stopped) {
  SetQuery(query, query_size);
  // The model wants <bos> query <eos> passage <eos>: the passage without its <bos>.
  std::string error;
  const size_t left = max_tokens_ - query_tokens_.ids.size() + 1;
  if (!reranker_->tokenizer_->Encode(passage, LimitText(passage, passage_size), left, true, &passage_tokens_, &error)) throw std::runtime_error(error);
  ids_ = query_tokens_.ids;
  ids_.insert(ids_.end(), passage_tokens_.ids.begin() + 1, passage_tokens_.ids.end());
  mask_.assign(ids_.size(), 1);
  if (stopped()) return false;
  const std::vector<int64_t> shape = {1, static_cast<int64_t>(ids_.size())};
  try {
    output_ = *reranker_->session_.Run({{"input_ids", &ids_, shape}, {"attention_mask", &mask_, shape}}, 1, *canceler_, &result_);
  } catch (const std::exception&) {
    if (stopped()) return false;  // ended by Stop
    throw;
  }
  if (!std::isfinite(output_)) throw std::runtime_error("the model gave a score that is not a number");
  return true;
}

double Reranking::score() const { return 1 / (1 + std::exp(-static_cast<double>(output_))); }

}  // namespace vai
