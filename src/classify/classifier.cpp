#include "classifier.h"

#include "loading.h"
#include "text_limit.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace vai {
namespace {

const char kSpaces[] = " \t\r\n\f\v";

// The model would read [L] in a name as the start of a category.
void RefuseSpecialTokens(const Tokenizer& tokenizer, const std::string& name) {
  const auto refuse = [&](const std::string& token) { throw std::runtime_error("the category '" + name + "' contains " + token + ", which has a special meaning for the model"); };
  if (name.find("<extra_id_") != std::string::npos) refuse("<extra_id_");
  for (size_t open = name.find('['); open != std::string::npos; open = name.find('[', open + 1)) {
    const size_t close = name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ_", open + 1);
    if (close == std::string::npos || name[close] != ']' || close == open + 1) continue;
    const std::string token = name.substr(open, close - open + 1);
    if (tokenizer.TokenId(token) >= 0) refuse(token);
  }
}

}  // namespace

size_t ClassifyWorkMb(size_t max_tokens) { return 10 + 190 * max_tokens * max_tokens / (512 * 512); }

std::vector<std::string> ParseCategories(const std::string& list) {
  std::vector<std::string> names;
  std::set<std::string> seen;
  for (size_t begin = 0; begin <= list.size();) {
    const size_t end = std::min(list.find('|', begin), list.size());
    std::string name = list.substr(begin, end - begin);
    const size_t first = name.find_first_not_of(kSpaces);
    name = first == std::string::npos ? "" : name.substr(first, name.find_last_not_of(kSpaces) - first + 1);
    if (name.empty() && !IsBlank(list.data(), list.size())) throw std::runtime_error("category " + std::to_string(names.size() + 1) + " is empty");
    if (!name.empty() && !seen.insert(name).second) throw std::runtime_error("the category '" + name + "' is there twice");
    if (!name.empty()) names.push_back(name);
    begin = end + 1;
  }
  if (names.size() < 2) throw std::runtime_error("at least two categories are needed, for example categories = 'refund|delivery problem'");
  return names;
}

Classifier::Classifier(const Files& files) : tokenizer_(LoadTokenizer(files.tokenizer)), builder_(*tokenizer_), session_(files.runtime, files.onnx, false) {
  const std::vector<std::string>& in = session_.inputs();
  if (in.size() != 2 || in[0] != "input_ids" || in[1] != "label_positions" || session_.OutputShape().size() != 1)
    throw std::runtime_error("this is not the model of vai.classify: " + files.onnx);
}

std::shared_ptr<const Classifier> Classifier::Get(const Files& files, size_t max_tokens, size_t keep_free_mb) {
  return LoadOnce<Classifier>(files.onnx, [&](bool loaded) { CheckMemory((loaded ? 0 : kClassifierMb) + ClassifyWorkMb(max_tokens), keep_free_mb); },
                              [&] { return std::make_shared<const Classifier>(files); });
}

Classification::Classification(std::shared_ptr<const Classifier> classifier, std::vector<std::string> categories, size_t max_tokens)
    : classifier_(std::move(classifier)), categories_(std::move(categories)), max_tokens_(max_tokens), canceler_(classifier_->session_.NewCanceler()),
      result_(classifier_->session_.NewResult()) {
  if (max_tokens < 1 || max_tokens > kMaxClassifyTokens) throw std::runtime_error("max_tokens must be from 1 to " + std::to_string(kMaxClassifyTokens));
  for (const std::string& name : categories_) RefuseSpecialTokens(*classifier_->tokenizer_, name);
  std::string error;
  // The name of the task is a free word, the one of the quality test.
  if (!classifier_->builder_.Prefix("answer", categories_, &prefix_, &error)) throw std::runtime_error(error);
  if (prefix_.ids.size() + kMinTextTokens > max_tokens)
    throw std::runtime_error("the categories are too long: they need " + std::to_string(prefix_.ids.size()) + " of " + std::to_string(max_tokens) + " tokens, and " +
                             std::to_string(kMinTextTokens) + " must be left for the text. Use fewer or shorter names, or a larger max_tokens (at most " +
                             std::to_string(kMaxClassifyTokens) + ")");
}

Classification::~Classification() {
  result_.reset();
  ReturnFreedMemory();
}

bool Classification::Run(const char* text, size_t size, const std::function<bool()>& stopped) {
  input_ = prefix_;
  std::string error;
  if (!classifier_->builder_.AddText(text, LimitText(text, size), max_tokens_, &input_, &error)) throw std::runtime_error(error);
  if (stopped()) return false;
  const size_t n = categories_.size();
  const float* scores;
  try {
    scores = classifier_->session_.Run({{"input_ids", &input_.ids, {1, static_cast<int64_t>(input_.ids.size())}}, {"label_positions", &input_.positions, {static_cast<int64_t>(n)}}},
                                       n, *canceler_, &result_);
  } catch (const std::exception&) {
    if (stopped()) return false;  // ended by Stop
    throw;
  }
  scores_.assign(scores, scores + n);
  best_ = static_cast<size_t>(std::max_element(scores_.begin(), scores_.end()) - scores_.begin());
  double sum = 0;
  for (const float s : scores_) sum += std::exp(static_cast<double>(s) - scores_[best_]);
  if (!std::isfinite(sum)) throw std::runtime_error("the model gave a score that is not a number");
  probability_ = 1 / sum;
  return true;
}

}  // namespace vai
