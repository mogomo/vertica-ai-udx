// What embed and embed_rows share.
#pragma once

#include "common.h"

#include "embedder.h"

#include <atomic>
#include <memory>
#include <string>

namespace vai {

// The parameters model and max_tokens.
void AddParameters(Vertica::SizedColumnTypes& types);

// The description of the installed model that the parameter model names. Throws std::runtime_error.
ModelInfo FindModel(Vertica::ServerInterface& srv);

// Declares the memory of one instance. Vertica takes the number of parallel instances from it.
void DeclareMemory(Vertica::ServerInterface& srv, Vertica::VResources& resources);

// Adds the result column: an array with the dimensions of the model.
void AddVectorColumn(Vertica::ServerInterface& srv, Vertica::SizedColumnTypes& types, const std::string& name);

// The TextBatch of one function instance. Cancel may come from another thread at any time.
class Worker {
 public:
  void Setup(Vertica::ServerInterface& srv);
  void Cancel() {
    if (ready_) batch_->Stop();
  }
  TextBatch& batch() { return *batch_; }

 private:
  std::unique_ptr<TextBatch> batch_;
  std::atomic<bool> ready_{false};
};

}  // namespace vai
