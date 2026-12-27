#include "picker.h"

#include "hash.h"

#include <cmath>
#include <iterator>
#include <stdexcept>

namespace vai {

// Each kind keeps enough rows to skip those that an earlier kind has taken.
Picker::Picker(size_t count, bool first, uint64_t seed)
    : count_(count), first_(first), seed_(seed), unsure_{first ? 0 : count / 2, {}},
      high_{first ? count / 2 : count / 2 + count / 4, {}}, random_{count, {}} {}

void Picker::Best::Offer(double key, uint64_t hash, const std::string& id, double score) {
  if (size == 0) return;
  if (rows.size() == size) {
    const auto& worst = *rows.rbegin();
    if (std::tie(key, hash) > std::tie(std::get<0>(worst), std::get<1>(worst))) return;
  }
  rows.emplace(key, hash, id, score);
  if (rows.size() > size) rows.erase(std::prev(rows.end()));
}

void Picker::Add(const std::string& id, double score) {
  if (!std::isfinite(score)) throw std::runtime_error("a score is not a number");
  if (!first_ && (score < 0 || score > 1))
    throw std::runtime_error("the score must be a probability from vai.predict. For another score, such as a similarity, add first = true");
  const uint64_t hash = Hash(id.data(), id.size(), seed_);
  unsure_.Offer(std::fabs(score - 0.5), hash, id, score);
  high_.Offer(-score, hash, id, score);
  random_.Offer(0, hash, id, score);
}

std::vector<Picker::Pick> Picker::Choose() const {
  std::vector<Pick> picks;
  std::set<std::string> taken;
  const auto take = [&](const Best& best, size_t wanted, const char* reason) {
    for (const auto& row : best.rows) {
      if (wanted == 0) return;
      if (!taken.insert(std::get<2>(row)).second) continue;
      picks.push_back({std::get<2>(row), reason, std::get<3>(row)});
      wanted--;
    }
  };
  if (!first_) take(unsure_, count_ / 2, "unsure");
  take(high_, first_ ? count_ / 2 : count_ / 4, "high");
  take(random_, count_ - picks.size(), "random");
  return picks;
}

}  // namespace vai
