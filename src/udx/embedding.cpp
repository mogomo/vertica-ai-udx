#include "embedding.h"

#include <map>
#include <stdexcept>

namespace vai {
namespace {

using Vertica::ParamReader;
using Vertica::ServerInterface;

std::string ModelFile(ServerInterface& srv) {
  const std::string ending = ".model";
  std::map<std::string, std::string> models;
  std::string names;
  for (const auto& f : InstalledFiles(srv)) {
    if (f.first.size() <= ending.size() || f.first.compare(f.first.size() - ending.size(), ending.size(), ending) != 0) continue;
    const std::string name = f.first.substr(0, f.first.size() - ending.size());
    models[name] = f.second;
    names += (names.empty() ? "" : ", ") + name;
  }
  if (models.empty()) throw std::runtime_error("no model is installed with the library. Install it with make deploy");

  ParamReader parameters = srv.getParamReader();
  if (!parameters.containsParameter("model") || parameters.getStringRef("model").isNull()) {
    if (models.size() == 1) return models.begin()->second;
    throw std::runtime_error("more than one model is installed. Add USING PARAMETERS model = 'NAME'. Installed: " + names);
  }
  const std::string wanted = parameters.getStringRef("model").str();
  const auto it = models.find(wanted);
  if (it == models.end()) throw std::runtime_error("the model '" + wanted + "' is not installed. Installed: " + names);
  return it->second;
}

}  // namespace

void AddParameters(Vertica::SizedColumnTypes& types) {
  types.addVarchar(128, "model", {true, false, false, "Name of an installed model; needed only if there are several"});
  types.addInt("max_tokens", {true, false, false, "Read at most this many tokens of a text; default: the limit of the model"});
}

ModelInfo FindModel(ServerInterface& srv) { return ReadModelInfo(ModelFile(srv)); }

void DeclareMemory(ServerInterface& srv, Vertica::VResources& resources) {
  resources.scratchMemory = static_cast<Vertica::vint>(FindModel(srv).memory_mb) * 1024 * 1024;
}

void AddVectorColumn(ServerInterface& srv, Vertica::SizedColumnTypes& types, const std::string& name) {
  Vertica::SizedColumnTypes element;
  element.addFloat();
  types.addArrayType(Vertica::Field(element.getColumnType(0), ""), name, FindModel(srv).dimensions);
}

void Worker::Setup(ServerInterface& srv) {
  const std::string model = ModelFile(srv);
  const std::string runtime = RuntimeFile(InstalledFiles(srv));

  ParamReader parameters = srv.getParamReader();
  int max_tokens = 0;
  if (parameters.containsParameter("max_tokens")) {
    const Vertica::vint n = parameters.getIntRef("max_tokens");
    if (n < 1 || n > 1000000) throw std::runtime_error("max_tokens must be at least 1 and not more than the limit of the model");
    max_tokens = static_cast<int>(n);
  }
  batch_.reset(new TextBatch(Embedder::Get(runtime, model), max_tokens));
  ready_ = true;
}

}  // namespace vai
