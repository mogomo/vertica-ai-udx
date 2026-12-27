// Minimal JSON reader for tokenizer.json files.
#pragma once

#include <string>
#include <vector>

namespace vai {

struct Json {
  enum Type { kNull, kBool, kNumber, kString, kArray, kObject };
  Type type = kNull;
  double number = 0;         // also 0 or 1 for a bool
  std::string string;
  std::vector<Json> items;   // an object is key, value, key, value, ...

  // The value of a key, or a null value.
  const Json& operator[](const char* key) const;
  bool Is(const char* text) const { return type == kString && string == text; }
};

// Returns false and sets *error if the text is not valid JSON.
bool ParseJson(const char* text, size_t size, Json* out, std::string* error);

}  // namespace vai
