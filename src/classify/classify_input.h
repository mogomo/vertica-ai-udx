// Builds the input of the GLiNER2 classification model, the same ids as the Python package gliner2 2.2.2 (see README.md).
#pragma once

#include "tokenizer.h"
#include "unicode.h"

#include <cstdint>
#include <string>
#include <vector>

namespace vai {

struct ClassifyInput {
  std::vector<int64_t> ids;        // model input "input_ids", shape [1, ids.size()]
  std::vector<int64_t> positions;  // model input "label_positions": the [L] token of each category
};

class ClassifyInputBuilder {
 public:
  // The tokenizer must outlive the builder.
  explicit ClassifyInputBuilder(const Tokenizer& tokenizer) : tokenizer_(tokenizer) {}

  // The part before the text. It depends only on the categories: build it once per query.
  bool Prefix(const std::string& task, const std::vector<std::string>& categories, ClassifyInput* out, std::string* error) const;

  // Appends the text to a copy of the prefix. Stops after max_tokens ids in total; 0 means no limit.
  bool AddText(const char* text, size_t size, size_t max_tokens, ClassifyInput* out, std::string* error) const;

  // Cuts valid UTF-8 into words: a URL, an email address, an @name, a word with inner hyphens, or one other character. Not lowercased.
  static void SplitWords(const std::string& text, const Unicode& unicode, std::vector<std::string>* words);

 private:
  bool Append(const std::string& piece, std::vector<int64_t>* ids, std::string* error) const;
  const Tokenizer& tokenizer_;
  Unicode unicode_;
};

}  // namespace vai
