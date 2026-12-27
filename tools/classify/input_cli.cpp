// Test tool: input_cli TOKENIZER CASES.bin OUT.bin
// CASES: for each case uint32 number of categories, then the task, the categories and the text, each as uint32 size + bytes.
// OUT: for each case uint32 number of ids, the ids (int64), uint32 number of positions, the positions (int64).
#include "classify_input.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

int main(int argc, char** argv) {
  if (argc != 4) return std::fprintf(stderr, "see the comment in input_cli.cpp\n"), 2;
  std::string error;
  const auto tokenizer = vai::Tokenizer::Load(argv[1], &error);
  if (!tokenizer) return std::fprintf(stderr, "%s\n", error.c_str()), 1;
  const vai::ClassifyInputBuilder builder(*tokenizer);
  std::ifstream in(argv[2], std::ios::binary);
  const std::string data(std::istreambuf_iterator<char>(in), {});
  std::ofstream out(argv[3], std::ios::binary);
  size_t at = 0;
  const auto number = [&] { uint32_t v; std::memcpy(&v, &data[at], 4); at += 4; return v; };
  const auto text = [&] { const uint32_t n = number(); at += n; return data.substr(at - n, n); };
  const auto write = [&](const std::vector<int64_t>& v) {
    const uint32_t n = uint32_t(v.size());
    out.write(reinterpret_cast<const char*>(&n), 4);
    out.write(reinterpret_cast<const char*>(v.data()), std::streamsize(8 * v.size()));
  };
  while (at < data.size()) {
    std::vector<std::string> categories(number());
    const std::string task = text();
    for (std::string& c : categories) c = text();
    const std::string t = text();
    vai::ClassifyInput input;
    if (!builder.Prefix(task, categories, &input, &error) || !builder.AddText(t.data(), t.size(), 0, &input, &error))
      return std::fprintf(stderr, "%s\n", error.c_str()), 1;
    write(input.ids);
    write(input.positions);
  }
  return out ? 0 : 1;
}
