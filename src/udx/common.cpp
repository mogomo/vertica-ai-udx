#include "common.h"

#include <cstring>
#include <stdexcept>

namespace vai {

std::map<std::string, std::string> InstalledFiles(Vertica::ServerInterface& srv) {
  std::map<std::string, std::string> files;
  for (const auto& d : srv.getDependencies()) files[d.second.substr(d.second.rfind('/') + 1)] = d.second;
  return files;
}

std::string RuntimeFile(const std::map<std::string, std::string>& files) {
  for (const auto& f : files)
    if (f.first.compare(0, 17, "libonnxruntime.so") == 0) return f.second;
  throw std::runtime_error("ONNX Runtime is not installed with the library. Install the library again");
}

std::string InstalledFile(const std::map<std::string, std::string>& files, const std::string& name, const std::string& command) {
  const auto it = files.find(name);
  if (it == files.end()) throw std::runtime_error(name + " is not installed with the library. Install it with " + command);
  return it->second;
}

size_t MaxTokens(Vertica::ServerInterface& srv, size_t normal, size_t most) {
  Vertica::ParamReader parameters = srv.getParamReader();
  if (!parameters.containsParameter("max_tokens")) return normal;
  const Vertica::vint n = parameters.getIntRef("max_tokens");
  if (n < 1 || n > static_cast<Vertica::vint>(most)) throw std::runtime_error("max_tokens must be from 1 to " + std::to_string(most));
  return static_cast<size_t>(n);
}

void CheckIdAndTexts(const Vertica::SizedColumnTypes& arguments, size_t texts, const char* needed) {
  if (arguments.getColumnCount() != 1 + texts) throw std::runtime_error(needed);
  IdColumn::Check(arguments.getColumnType(0));
  for (size_t i = 1; i <= texts; i++) {
    const Vertica::VerticaType& text = arguments.getColumnType(i);
    if (!text.isStringType() || text.isBinary() || text.isVarbinary() || text.isLongVarbinary())
      throw std::runtime_error(std::string("the ") + (i == 1 ? "second" : "third") + " argument must be a text: VARCHAR or LONG VARCHAR. Add ::VARCHAR to a constant");
  }
}

void IdColumn::Check(const Vertica::VerticaType& type) {
  if (!type.isScalarType() || type.getMaxSize() <= 0) throw std::runtime_error("the id must have a simple type, such as INT, VARCHAR or UUID");
}

IdColumn::IdColumn(const Vertica::VerticaType& type)
    : is_string_(type.isStringType()), size_(is_string_ ? 0 : static_cast<size_t>(type.getMaxSize())) {}

std::string IdColumn::Read(Vertica::PartitionReader& in, size_t column) const {
  if (is_string_) return in.isNull(column) ? std::string() : in.getStringRef(column).str();
  return std::string(in.getColPtr<char>(column), size_);
}

void IdColumn::Write(Vertica::PartitionWriter& out, size_t column, const std::string& bytes) const {
  if (is_string_) out.getStringRef(column).copy(bytes);
  else std::memcpy(out.getColPtrForWrite<char>(column), bytes.data(), size_);
}

}  // namespace vai
