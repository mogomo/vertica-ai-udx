// Tokenizer: text to token ids, the same ids as the Hugging Face "tokenizers" package.
//
// Reads the tokenizer.json of a model (Unigram, WordPiece or BPE), or a compiled file made from it. The
// compiled file is mapped read-only, so all processes on a host share one copy.
// See docs/tokenizer.md for what is supported.
//
// No function here throws, aborts or writes to a global variable. A loaded Tokenizer is immutable:
// any number of threads may call Encode on it at the same time.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vai {

struct Encoding {
  std::vector<int64_t> ids;       // int64: the input type of the ONNX models
  std::vector<int64_t> type_ids;  // same length as ids; 0 for the first text, 1 for the second in BERT pairs
};

class Tokenizer {
 public:
  ~Tokenizer();
  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;

  // Loads a tokenizer.json or a compiled file. A compiled file stays mapped while the Tokenizer
  // exists: to replace it, write a new file and rename it, never change it in place.
  // Returns null and sets *error on failure.
  static std::unique_ptr<Tokenizer> Load(const std::string& path, std::string* error);

  // The same from memory. Compiled data is used in place: it must be 8-byte aligned and must outlive
  // the Tokenizer. JSON is copied.
  static std::unique_ptr<Tokenizer> FromMemory(const void* data, size_t size, std::string* error);

  // Turns a tokenizer.json into the compiled form.
  static bool Compile(const char* json, size_t size, std::string* compiled, std::string* error);

  // Encodes one text, or a pair (for a cross-encoder). Bytes that are not valid UTF-8 count as U+FFFD.
  // max_tokens is the limit for the result, special tokens included; 0 means no limit. A pair is cut
  // from the longer text first.
  // add_special adds the model's own start and end tokens; static embedding models do not use them.
  // Returns false and sets *error if max_tokens has no room for the special tokens, if a text is
  // longer than 1 GB, or if memory runs out.
  bool Encode(const char* text, size_t size, size_t max_tokens, bool add_special, Encoding* out,
              std::string* error) const;
  bool EncodePair(const char* a, size_t a_size, const char* b, size_t b_size, size_t max_tokens,
                  bool add_special, Encoding* out, std::string* error) const;

  size_t vocab_size() const;
  int64_t unk_id() const;
  // The id of a token such as "<pad>" or "[PAD]", or -1.
  int64_t TokenId(const std::string& token) const;

 private:
  struct Impl;
  explicit Tokenizer(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace vai
