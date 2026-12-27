// Chooses the rows that a person should mark next.
//
// First round: half the rows with the highest scores, half random ones. Later rounds, with the
// probabilities of the rule so far: half the rows nearest to 0.5, where the rule is unsure, a quarter with the
// highest probability, the rest random. No row twice.
//
// The choice depends only on the rows and the seed, not on the order of the rows. The memory depends only on
// the number of rows to choose.
#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace vai {

class Picker {
 public:
  struct Pick {
    std::string id;
    const char* reason;  // unsure, high or random
    double score;
  };

  Picker(size_t count, bool first, uint64_t seed);

  // id: any bytes that identify the row. Throws std::runtime_error if score is not a number, or not a
  // probability in a later round.
  void Add(const std::string& id, double score);
  std::vector<Pick> Choose() const;

 private:
  // The best rows of one kind: smallest key first; the hash decides between equal keys.
  struct Best {
    size_t size;
    std::set<std::tuple<double, uint64_t, std::string, double>> rows;  // key, hash, id, score
    void Offer(double key, uint64_t hash, const std::string& id, double score);
  };
  size_t count_;
  bool first_;
  uint64_t seed_;
  Best unsure_, high_, random_;
};

}  // namespace vai
