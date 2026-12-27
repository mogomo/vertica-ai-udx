// What the functions of all libraries share. All functions are thin: the work is in src/engine, src/classify and src/rerank.
#pragma once

#include "Vertica.h"
#include "Arrays/Accessors.h"

#include <exception>
#include <map>
#include <string>

namespace vai {

// The files installed with the library (DEPENDS), so they are on every node: file name -> path on this node.
std::map<std::string, std::string> InstalledFiles(Vertica::ServerInterface& srv);

// The path of ONNX Runtime among them. Throws std::runtime_error.
std::string RuntimeFile(const std::map<std::string, std::string>& files);

// The path of another file among them. The error names the command that installs it.
std::string InstalledFile(const std::map<std::string, std::string>& files, const std::string& name, const std::string& command);

// The parameter max_tokens. Throws std::runtime_error if it is not from 1 to most.
size_t MaxTokens(Vertica::ServerInterface& srv, size_t normal, size_t most);

// Throws std::runtime_error if the arguments are not an id of a simple type and this many texts, one or two.
// needed: the message for a wrong number of arguments.
void CheckIdAndTexts(const Vertica::SizedColumnTypes& arguments, size_t texts = 1,
                     const char* needed = "two arguments are needed: an id and a text");

// Id columns: any simple type, passed through unchanged as bytes. The caller handles NULL.
class IdColumn {
 public:
  // Throws std::runtime_error if the type is not simple.
  static void Check(const Vertica::VerticaType& type);
  explicit IdColumn(const Vertica::VerticaType& type);

  std::string Read(Vertica::PartitionReader& in, size_t column) const;
  void Write(Vertica::PartitionWriter& out, size_t column, const std::string& bytes) const;

 private:
  bool is_string_;
  size_t size_;
};

// The array in a column as a C array. Its elements are contiguous.
template <class Reader>
const Vertica::vfloat* ReadVector(Reader& in, size_t column, size_t* size) {
  Vertica::Array::ArrayReader array = in.getArrayRef(column);
  *size = static_cast<size_t>(array->getNumRows());
  return *size ? array->getFloatPtr(0) : nullptr;
}

template <class Writer>
void WriteVector(Writer& out, size_t column, const float* vector, size_t dimensions) {
  Vertica::Array::ArrayWriter array = out.getArrayRef(column);
  for (size_t k = 0; k < dimensions; k++) {
    array->setFloat(0, vector[k]);
    array->next();
  }
  array.commit();
}

}  // namespace vai

// The end of every function body: an exception becomes an SQL error that names the function.
#define VAI_CATCH(function) \
  catch (const std::exception& e) { vt_report_error(0, "%s: %s", function, e.what()); }
