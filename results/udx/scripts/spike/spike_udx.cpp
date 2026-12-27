// Throwaway spike: ONNX Runtime inside fenced Vertica functions, and probes of the UDx process.
// Not product code. See docs/VERTICA_NOTES.md for what it showed.
#include "Vertica.h"
#include "Arrays/Accessors.h"
#include "ort_engine.h"
#include "tokenizer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

#include <sys/syscall.h>
#include <unistd.h>

using namespace Vertica;
using vai_spike::Model;
using vai_spike::SessionOptions;

RegisterLibrary("vai spike", __DATE__, "0", "26.4", "", "ONNX Runtime spike", "", "");

namespace {

std::atomic<int> g_instances{0};      // objects ever created in this process
std::atomic<int> g_active{0};         // objects now between setup and destroy
std::atomic<int> g_running{0};        // threads now inside a process call
std::atomic<int> g_peak{0};           // most threads inside a process call at once, since the last reset
std::atomic<long> g_blocks{0}, g_rows{0};
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Running {
    Running() { int n = ++g_running, p = g_peak; while (n > p && !g_peak.compare_exchange_weak(p, n)) {} }
    ~Running() { --g_running; }
};

long tid() { return syscall(SYS_gettid); }

std::string self_file(const char *path, const std::set<std::string> &keys)
{
    std::ifstream f(path);
    std::string line, out;
    while (std::getline(f, line)) {
        const std::string k = line.substr(0, line.find(':'));
        if (!keys.count(k)) continue;
        std::string v = line.substr(line.find(':') + 1);
        v.erase(0, v.find_first_not_of(" \t"));
        out += k + "=" + v + " ";
    }
    return out;
}

std::string str(ParamReader p, const char *name, const std::string &def)
{ return p.containsParameter(name) && !p.getStringRef(name).isNull() ? p.getStringRef(name).str() : def; }
vint num(ParamReader p, const char *name, vint def)
{ return p.containsParameter(name) ? p.getIntRef(name) : def; }

// The path of a dependency whose file name contains part; empty when there is none.
std::string dependency(ServerInterface &srv, const std::string &part)
{
    for (const auto &d : srv.getDependencies())
        for (const std::string &s : {d.second, d.first})
            if (s.find(part) != std::string::npos) return s;
    return "";
}

SessionOptions options_of(ServerInterface &srv)
{
    ParamReader p = srv.getParamReader();
    SessionOptions o;
    o.runtime = str(p, "runtime", dependency(srv, "libonnxruntime.so"));
    o.model = str(p, "model", dependency(srv, ".onnx"));
    o.intra = static_cast<int>(num(p, "intra", 1));
    o.prepack = num(p, "prepack", 1) != 0;
    o.arena = num(p, "arena", 1) != 0;
    if (o.runtime.empty()) throw std::runtime_error("no ONNX Runtime library: not in DEPENDS and no parameter runtime");
    if (o.model.empty()) throw std::runtime_error("no model: not in DEPENDS and no parameter model");
    return o;
}

void add_parameters(SizedColumnTypes &t)
{
    t.addVarchar(1000, "runtime");
    t.addVarchar(1000, "model");
    t.addInt("intra");        // threads inside one Run
    t.addInt("shared");       // 1: one session per process, 0: one per instance
    t.addInt("batch");        // rows in one Run
    t.addInt("prepack");
    t.addInt("arena");
    t.addInt("sort");         // 1: sort the rows of a block by length
    t.addInt("cancel");       // 1: stop the running call on cancel
    t.addInt("mem_mb");       // scratchMemory to declare
    t.addInt("maxlen");       // cut longer token lists
    t.addVarchar(1000, "tokenizer");
    t.addInt("max_bytes");    // cut longer texts before the tokenizer sees them
    t.addInt("sleep_ms");     // probe functions
    t.addVarchar(1000, "note");
}

void declare(ServerInterface &srv, VResources &res)
{ res.scratchMemory = num(srv.getParamReader(), "mem_mb", 64) * 1024 * 1024; }

// One tokenizer per process and file: it is immutable, all threads use the same one.
const vai::Tokenizer &shared_tokenizer(const std::string &path)
{
    static std::mutex m;
    static auto *all = new std::map<std::string, std::unique_ptr<vai::Tokenizer>>;
    std::lock_guard<std::mutex> g(m);
    auto it = all->find(path);
    if (it == all->end()) {
        std::string error;
        auto t = vai::Tokenizer::Load(path, &error);
        if (!t) throw std::runtime_error("cannot load the tokenizer: " + error);
        it = all->emplace(path, std::move(t)).first;
    }
    return *it->second;
}

// Token lists collected from the input, embedded together, results in input order.
class Batch {
public:
    void setup(ServerInterface &srv)
    {
        ParamReader p = srv.getParamReader();
        const SessionOptions o = options_of(srv);
        bool loaded = true;
        const double t = now_s();
        model_ = num(p, "shared", 1) ? vai_spike::shared_model(o, loaded) : std::make_shared<Model>(o);
        srv.log("model %s in %.3f s", loaded ? "loaded" : "reused", now_s() - t);
        batch_ = std::max<vint>(1, num(p, "batch", 32));
        sort_ = num(p, "sort", 1) != 0;
        maxlen_ = std::max<vint>(1, num(p, "maxlen", 128));
        if (num(p, "cancel", 1)) canceler_ = model_->make_canceler();
        ready_ = true;
    }
    void cancel() { if (ready_ && canceler_) Model::cancel(*canceler_); }

    void clear() { ids_.clear(); start_.assign(1, 0); }
    std::size_t size() const { return start_.size() - 1; }
    int dimensions() const { return model_->dimensions(); }

    template <class Reader> void add(Reader &in, std::size_t col)
    {
        Array::ArrayReader a = in.getArrayRef(col);
        const std::size_t first = ids_.size();
        for (; a->hasData() && ids_.size() - first < static_cast<std::size_t>(maxlen_); a->next()) ids_.push_back(a->getIntRef(0));
        if (ids_.size() == first) ids_.push_back(Model::pad_id);
        start_.push_back(ids_.size());
    }

    void setup_text(ServerInterface &srv)
    {
        ParamReader p = srv.getParamReader();
        const std::string path = str(p, "tokenizer", dependency(srv, ".tok"));
        if (path.empty()) throw std::runtime_error("no tokenizer: not in DEPENDS and no parameter tokenizer");
        tok_ = &shared_tokenizer(path);
        max_bytes_ = static_cast<std::size_t>(std::max<vint>(4, num(p, "max_bytes", 64000)));
    }
    void add_text(const VString &t)
    {
        const char *d = t.data();
        std::size_t n = t.length();
        if (n > max_bytes_) { // cut before a UTF-8 character
            n = max_bytes_;
            while (n > 0 && (static_cast<unsigned char>(d[n]) & 0xC0) == 0x80) --n;
        }
        std::string error;
        if (!tok_->Encode(d, n, static_cast<std::size_t>(maxlen_), true, &enc_, &error)) throw std::runtime_error("tokenizer: " + error);
        ids_.insert(ids_.end(), enc_.ids.begin(), enc_.ids.end());
        if (enc_.ids.empty()) ids_.push_back(Model::pad_id);
        start_.push_back(ids_.size());
    }

    // Returns false when the query was cancelled.
    template <class Stop> bool embed(Stop stopped)
    {
        const std::size_t n = size(), D = dimensions();
        out_.resize(n * D);
        order_.resize(n);
        std::iota(order_.begin(), order_.end(), std::size_t(0));
        if (sort_) std::sort(order_.begin(), order_.end(), [&](std::size_t a, std::size_t b) { return len(a) < len(b); });
        for (std::size_t b = 0; b < n; b += batch_) {
            if (stopped()) return false;
            const std::size_t rows = std::min<std::size_t>(batch_, n - b);
            std::size_t width = 1;
            for (std::size_t r = 0; r < rows; ++r) width = std::max(width, len(order_[b + r]));
            cells_.assign(rows * width, Model::pad_id);
            lengths_.resize(rows);
            for (std::size_t r = 0; r < rows; ++r) {
                const std::size_t i = order_[b + r];
                std::copy(ids_.begin() + start_[i], ids_.begin() + start_[i + 1], cells_.begin() + r * width);
                lengths_[r] = static_cast<int>(len(i));
            }
            part_.resize(rows * D);
            try {
                model_->run(cells_.data(), lengths_.data(), rows, width, part_.data(), canceler_.get());
            } catch (std::exception &) {
                if (stopped()) return false;
                throw;
            }
            for (std::size_t r = 0; r < rows; ++r) std::copy_n(part_.data() + r * D, D, out_.data() + order_[b + r] * D);
        }
        return true;
    }
    template <class Writer> void write(Writer &out, std::size_t col, std::size_t i)
    {
        Array::ArrayWriter w = out.getArrayRef(col);
        const float *v = out_.data() + i * dimensions();
        for (int k = 0; k < dimensions(); ++k) { w->setFloat(0, v[k]); w->next(); }
        w.commit();
    }

private:
    std::size_t len(std::size_t i) const { return start_[i + 1] - start_[i]; }
    std::shared_ptr<Model> model_;
    std::shared_ptr<Model::Canceler> canceler_;
    std::atomic<bool> ready_{false};
    const vai::Tokenizer *tok_ = nullptr;
    vai::Encoding enc_;
    std::size_t max_bytes_ = 64000;
    vint batch_ = 32, maxlen_ = 128;
    bool sort_ = true;
    std::vector<std::int64_t> ids_, cells_;
    std::vector<std::size_t> start_{0}, order_;
    std::vector<int> lengths_;
    std::vector<float> out_, part_;
};

void add_vector(SizedColumnTypes &t, const char *name, int dims)
{
    SizedColumnTypes e;
    e.addFloat();
    t.addArrayType(Field(e.getColumnType(0), ""), name, dims);
}

} // namespace

#define VAI_CATCH catch (std::exception &e) { vt_report_error(0, "vai spike: %s", e.what()); }

// ---------------------------------------------------------------- embed as a scalar function
class Emb : public ScalarFunction
{
    void setup(ServerInterface &srv, const SizedColumnTypes &) override { try { b_.setup(srv); } VAI_CATCH }
    void cancel(ServerInterface &srv) override { srv.log("cancel callback of the scalar function"); b_.cancel(); }
    void processBlock(ServerInterface &srv, BlockReader &in, BlockWriter &out) override
    {
        try {
            Running r;
            b_.clear();
            null_.clear();
            do {
                null_.push_back(in.isNull(0));
                if (!null_.back()) b_.add(in, 0);
            } while (in.next());
            ++g_blocks; g_rows += static_cast<long>(null_.size());
            if (!b_.embed([&] { return isCanceled(); })) return;
            std::size_t i = 0;
            for (const bool isnull : null_) {
                if (isnull) out.setNull(); else b_.write(out, 0, i++);
                out.next();
            }
        } VAI_CATCH
    }
    Batch b_;
    std::vector<bool> null_;
};

class EmbFactory : public ScalarFunctionFactory
{
public:
    EmbFactory() { vol = IMMUTABLE; strict = CALLED_ON_NULL_INPUT; }
    void getPrototype(ServerInterface &, ColumnTypes &a, ColumnTypes &r) override { a.addArrayType(Int8OID); r.addArrayType(Float8OID); }
    void getReturnType(ServerInterface &, const SizedColumnTypes &, SizedColumnTypes &r) override { add_vector(r, "emb", 384); }
    void getParameterType(ServerInterface &, SizedColumnTypes &t) override { add_parameters(t); }
    void getPerInstanceResources(ServerInterface &srv, VResources &res) override { declare(srv, res); }
    ScalarFunction *createScalarFunction(ServerInterface &srv) override { return vt_createFuncObject<Emb>(srv.allocator); }
};
RegisterFactory(EmbFactory);

// ---------------------------------------------------------------- embed as a transform function
class EmbT : public TransformFunction
{
    static constexpr std::size_t CHUNK = 1024; // rows collected before they are embedded and written
    void setup(ServerInterface &srv, const SizedColumnTypes &) override { try { b_.setup(srv); } VAI_CATCH }
    void cancel(ServerInterface &srv) override { srv.log("cancel callback of the transform function"); b_.cancel(); }
    void processPartition(ServerInterface &srv, PartitionReader &in, PartitionWriter &out) override
    {
        try {
            Running r;
            bool more = true;
            while (more && !isCanceled()) {
                b_.clear();
                key_.clear();
                do {
                    key_.push_back(in.getIntRef(0));
                    b_.add(in, 1);
                    more = in.next();
                } while (more && key_.size() < CHUNK);
                ++g_blocks; g_rows += static_cast<long>(key_.size());
                if (!b_.embed([&] { return isCanceled(); })) return;
                for (std::size_t i = 0; i < key_.size(); ++i) {
                    out.setInt(0, key_[i]);
                    b_.write(out, 1, i);
                    out.next();
                }
            }
        } VAI_CATCH
    }
    Batch b_;
    std::vector<vint> key_;
};

class EmbTFactory : public TransformFunctionFactory
{
public:
    void getPrototype(ServerInterface &, ColumnTypes &a, ColumnTypes &r) override
    { a.addInt(); a.addArrayType(Int8OID); r.addInt(); r.addArrayType(Float8OID); }
    void getReturnType(ServerInterface &, const SizedColumnTypes &, SizedColumnTypes &r) override { r.addInt("id"); add_vector(r, "emb", 384); }
    void getParameterType(ServerInterface &, SizedColumnTypes &t) override { add_parameters(t); }
    void getPerInstanceResources(ServerInterface &srv, VResources &res) override { declare(srv, res); }
    TransformFunction *createTransformFunction(ServerInterface &srv) override { return vt_createFuncObject<EmbT>(srv.allocator); }
};
RegisterFactory(EmbTFactory);

// The same, marked as an exploder: callable without OVER (PARTITION ROW).
class EmbXFactory : public EmbTFactory
{
    void getFunctionProperties(ServerInterface &, const SizedColumnTypes &, Properties &p) override { p.isExploder = true; }
};
RegisterFactory(EmbXFactory);


// ---------------------------------------------------------------- text in, embedding out
// embtext(text): VARCHAR or LONG VARCHAR. embtextt(id, text) OVER(PARTITION BEST): the same for bulk work.
namespace {
void need_text(const SizedColumnTypes &a, std::size_t col)
{ if (!a.getColumnType(col).isStringType()) vt_report_error(0, "vai spike: the text argument must be VARCHAR or LONG VARCHAR"); }
}
class EmbText : public ScalarFunction
{
    void setup(ServerInterface &srv, const SizedColumnTypes &) override { try { b_.setup_text(srv); b_.setup(srv); } VAI_CATCH }
    void cancel(ServerInterface &) override { b_.cancel(); }
    void processBlock(ServerInterface &, BlockReader &in, BlockWriter &out) override
    {
        try {
            Running r;
            b_.clear();
            null_.clear();
            do {
                null_.push_back(in.isNull(0));
                if (!null_.back()) b_.add_text(in.getStringRef(0));
            } while (in.next());
            ++g_blocks; g_rows += static_cast<long>(null_.size());
            if (!b_.embed([&] { return isCanceled(); })) return;
            std::size_t i = 0;
            for (const bool isnull : null_) {
                if (isnull) out.setNull(); else b_.write(out, 0, i++);
                out.next();
            }
        } VAI_CATCH
    }
    Batch b_;
    std::vector<bool> null_;
};
class EmbTextFactory : public EmbFactory
{
public:
    void getPrototype(ServerInterface &, ColumnTypes &a, ColumnTypes &r) override { a.addAny(); r.addArrayType(Float8OID); }
    void getReturnType(ServerInterface &, const SizedColumnTypes &a, SizedColumnTypes &r) override
    { if (a.getColumnCount() != 1) vt_report_error(0, "vai spike: one argument expected"); need_text(a, 0); add_vector(r, "emb", 384); }
    ScalarFunction *createScalarFunction(ServerInterface &srv) override { return vt_createFuncObject<EmbText>(srv.allocator); }
};
RegisterFactory(EmbTextFactory);

class EmbTextT : public TransformFunction
{
    static constexpr std::size_t CHUNK = 1024;
    void setup(ServerInterface &srv, const SizedColumnTypes &) override { try { b_.setup_text(srv); b_.setup(srv); } VAI_CATCH }
    void cancel(ServerInterface &) override { b_.cancel(); }
    void processPartition(ServerInterface &, PartitionReader &in, PartitionWriter &out) override
    {
        try {
            Running r;
            bool more = true;
            while (more && !isCanceled()) {
                b_.clear(); key_.clear(); null_.clear();
                do {
                    key_.push_back(in.getIntRef(0));
                    null_.push_back(in.isNull(1));
                    if (!null_.back()) b_.add_text(in.getStringRef(1));
                    more = in.next();
                } while (more && key_.size() < CHUNK);
                ++g_blocks; g_rows += static_cast<long>(key_.size());
                if (!b_.embed([&] { return isCanceled(); })) return;
                for (std::size_t i = 0, k = 0; i < key_.size(); ++i) {
                    out.setInt(0, key_[i]);
                    if (null_[i]) out.setNull(1); else b_.write(out, 1, k++);
                    out.next();
                }
            }
        } VAI_CATCH
    }
    Batch b_;
    std::vector<vint> key_;
    std::vector<bool> null_;
};
class EmbTextTFactory : public EmbTFactory
{
public:
    void getPrototype(ServerInterface &, ColumnTypes &a, ColumnTypes &r) override { a.addInt(); a.addLongVarchar(); r.addInt(); r.addArrayType(Float8OID); }
    TransformFunction *createTransformFunction(ServerInterface &srv) override { return vt_createFuncObject<EmbTextT>(srv.allocator); }
};
RegisterFactory(EmbTextTFactory);

// ---------------------------------------------------------------- probes
// probe(x): one line per block: process, thread, object, block size, and how many threads run at once.
class Probe : public ScalarFunction
{
    void setup(ServerInterface &srv, const SizedColumnTypes &) override { id_ = ++g_instances; ++g_active; sleep_ = num(srv.getParamReader(), "sleep_ms", 0); }
    void destroy(ServerInterface &, const SizedColumnTypes &) override { --g_active; }
    void processBlock(ServerInterface &, BlockReader &in, BlockWriter &out) override
    {
        Running r;
        if (sleep_) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_));
        const std::string s = "pid=" + std::to_string(getpid()) + " tid=" + std::to_string(tid()) + " obj=" + std::to_string(id_) +
                              " active=" + std::to_string(g_active) + " running=" + std::to_string(g_running) + " block=" + std::to_string(++blocks_) +
                              " rows=" + std::to_string(in.getNumRows());
        ++g_blocks; g_rows += static_cast<long>(in.getNumRows());
        do { out.getStringRef().copy(s); out.next(); } while (in.next());
    }
    int id_ = 0, blocks_ = 0;
    vint sleep_ = 0;
};
class ProbeFactory : public ScalarFunctionFactory
{
public:
    ProbeFactory() { vol = VOLATILE; }
    void getPrototype(ServerInterface &, ColumnTypes &a, ColumnTypes &r) override { a.addAny(); r.addVarchar(); }
    void getReturnType(ServerInterface &, const SizedColumnTypes &, SizedColumnTypes &r) override { r.addVarchar(200, "probe"); }
    void getParameterType(ServerInterface &, SizedColumnTypes &t) override { add_parameters(t); }
    void getPerInstanceResources(ServerInterface &srv, VResources &res) override { declare(srv, res); }
    ScalarFunction *createScalarFunction(ServerInterface &srv) override { return vt_createFuncObject<Probe>(srv.allocator); }
};
RegisterFactory(ProbeFactory);
// The same function declared IMMUTABLE: Vertica may run it in several threads.
class ProbeIFactory : public ProbeFactory { public: ProbeIFactory() { vol = IMMUTABLE; } };
RegisterFactory(ProbeIFactory);

// probet(x) OVER(...): one row per processPartition call.
class ProbeT : public TransformFunction
{
    void setup(ServerInterface &srv, const SizedColumnTypes &) override { id_ = ++g_instances; ++g_active; sleep_ = num(srv.getParamReader(), "sleep_ms", 0); }
    void destroy(ServerInterface &, const SizedColumnTypes &) override { --g_active; }
    void processPartition(ServerInterface &srv, PartitionReader &in, PartitionWriter &out) override
    {
        Running r;
        const int peak_start = g_running;
        vint n = 0;
        do { ++n; } while (in.next());
        if (sleep_) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_));
        out.getStringRef(0).copy(srv.getCurrentNodeName());
        out.setInt(1, getpid()); out.setInt(2, tid()); out.setInt(3, id_); out.setInt(4, ++calls_); out.setInt(5, n);
        out.setInt(6, std::max<int>(peak_start, g_running));
        out.next();
    }
    int id_ = 0, calls_ = 0;
    vint sleep_ = 0;
};
class ProbeTFactory : public TransformFunctionFactory
{
public:
    void getPrototype(ServerInterface &, ColumnTypes &a, ColumnTypes &r) override
    { a.addAny(); r.addVarchar(); for (int i = 0; i < 6; ++i) r.addInt(); }
    void getReturnType(ServerInterface &, const SizedColumnTypes &, SizedColumnTypes &r) override
    { r.addVarchar(128, "node"); for (const char *n : {"pid", "tid", "obj", "call", "n_rows", "running"}) r.addInt(n); }
    void getParameterType(ServerInterface &, SizedColumnTypes &t) override { add_parameters(t); }
    void getPerInstanceResources(ServerInterface &srv, VResources &res) override { declare(srv, res); }
    TransformFunction *createTransformFunction(ServerInterface &srv) override { return vt_createFuncObject<ProbeT>(srv.allocator); }
};
RegisterFactory(ProbeTFactory);

// pinfo(x): what the process looks like. note = 'deps', 'mem', 'libs', 'limits', 'env', 'reset'.
class PInfo : public ScalarFunction
{
    void processBlock(ServerInterface &srv, BlockReader &in, BlockWriter &out) override
    {
        const std::string what = str(srv.getParamReader(), "note", "mem");
        std::ostringstream s;
        s << "node=" << srv.getCurrentNodeName() << " pid=" << getpid() << " ";
        if (what == "deps") {
            for (const auto &d : srv.getDependencies()) s << "[" << d.first << "] -> [" << d.second << "] ";
        } else if (what == "mem") {
            s << "models=" << vai_spike::shared_model_count() << " objects_ever=" << g_instances << " peak_running=" << g_peak << " blocks=" << g_blocks
              << " rows=" << g_rows << " " << self_file("/proc/self/smaps_rollup", {"Rss", "Pss", "Shared_Clean", "Private_Clean", "Private_Dirty", "Anonymous"})
              << self_file("/proc/self/status", {"Threads", "VmHWM", "VmSize"});
        } else if (what == "reset") {
            g_peak = 0; g_blocks = 0; g_rows = 0;
        } else if (what == "libs") {
            std::ifstream f("/proc/self/maps");
            std::string line; std::set<std::string> seen;
            while (std::getline(f, line)) { const auto i = line.find('/'); if (i != std::string::npos) seen.insert(line.substr(i)); }
            for (const auto &x : seen) s << x << " ";
        } else if (what == "limits") {
            std::ifstream f("/proc/self/limits"); std::string line;
            while (std::getline(f, line)) if (line.find("address") != std::string::npos || line.find("open files") != std::string::npos) s << line << "; ";
            char b[4096]; if (getcwd(b, sizeof b)) s << "cwd=" << b;
            s << " cores=" << std::thread::hardware_concurrency();
        } else if (what == "env") {
            for (const char *n : {"LD_LIBRARY_PATH", "LD_PRELOAD", "OMP_NUM_THREADS", "HOME", "TMPDIR"}) s << n << "=" << (getenv(n) ? getenv(n) : "(unset)") << " ";
        }
        std::string r = s.str();
        if (r.size() > 32000) r.resize(32000);
        do { out.getStringRef().copy(r); out.next(); } while (in.next());
    }
};
class PInfoFactory : public ScalarFunctionFactory
{
public:
    PInfoFactory() { vol = VOLATILE; }
    void getPrototype(ServerInterface &, ColumnTypes &a, ColumnTypes &r) override { a.addInt(); r.addVarchar(); }
    void getReturnType(ServerInterface &, const SizedColumnTypes &, SizedColumnTypes &r) override { r.addVarchar(32000, "pinfo"); }
    void getParameterType(ServerInterface &, SizedColumnTypes &t) override { add_parameters(t); }
    ScalarFunction *createScalarFunction(ServerInterface &srv) override { return vt_createFuncObject<PInfo>(srv.allocator); }
};
RegisterFactory(PInfoFactory);

// ---------------------------------------------------------------- learn and score with a rule kept as text
// A rule is "vai1 <bias> <w1> <w2> ..." for this spike.
namespace {
struct Rule { double bias = 0; std::vector<double> w; };
void parse_rule(const VString &s, Rule &r)
{
    const std::string t = s.str();
    const char *p = t.c_str();
    if (t.compare(0, 5, "vai1 ") != 0) throw std::runtime_error("not a vai rule");
    p += 5;
    char *e = nullptr;
    r.bias = std::strtod(p, &e);
    r.w.clear();
    for (p = e;; p = e) { const double v = std::strtod(p, &e); if (e == p) break; r.w.push_back(v); }
}
} // namespace

// score(vec, rule): probability that the row belongs to the learned class. The rule is an argument.
class Score : public ScalarFunction
{
    void processBlock(ServerInterface &, BlockReader &in, BlockWriter &out) override
    {
        try {
            do {
                if (in.isNull(0) || in.isNull(1)) { out.setNull(); out.next(); continue; }
                const VString &t = in.getStringRef(1);
                if (t.length() != text_.size() || std::memcmp(t.data(), text_.data(), text_.size()) != 0) { parse_rule(t, rule_); text_ = t.str(); ++parsed_; }
                Array::ArrayReader a = in.getArrayRef(0);
                const std::size_t n = a->getNumRows();
                if (n != rule_.w.size()) throw std::runtime_error("the vector has " + std::to_string(n) + " elements, the rule " + std::to_string(rule_.w.size()));
                const vfloat *x = a->getFloatPtr(0);
                double z = rule_.bias;
                for (std::size_t i = 0; i < n; ++i) z += rule_.w[i] * x[i];
                out.setFloat(1.0 / (1.0 + std::exp(-z)));
                out.next();
            } while (in.next());
        } VAI_CATCH
    }
    Rule rule_;
    std::string text_;
    long parsed_ = 0;
};
class ScoreFactory : public ScalarFunctionFactory
{
public:
    ScoreFactory() { vol = IMMUTABLE; }
    void getPrototype(ServerInterface &, ColumnTypes &a, ColumnTypes &r) override { a.addArrayType(Float8OID); a.addLongVarchar(); r.addFloat(); }
    ScalarFunction *createScalarFunction(ServerInterface &srv) override { return vt_createFuncObject<Score>(srv.allocator); }
};
RegisterFactory(ScoreFactory);

// learn(vec, label) OVER(): logistic regression with an L2 penalty (Newton steps solved by conjugate gradient).
class Learn : public TransformFunction
{
    void processPartition(ServerInterface &, PartitionReader &in, PartitionWriter &out) override
    {
        try {
            std::vector<double> x, y;
            std::size_t D = 0;
            do {
                if (in.isNull(0) || in.isNull(1)) continue;
                Array::ArrayReader a = in.getArrayRef(0);
                const std::size_t n = a->getNumRows();
                if (!D) D = n;
                if (n != D) throw std::runtime_error("vectors of different lengths");
                const vfloat *p = a->getFloatPtr(0);
                x.insert(x.end(), p, p + n);
                x.push_back(1.0);
                y.push_back(in.getBoolRef(1) == vbool_true ? 1.0 : 0.0);
            } while (in.next());
            const std::size_t N = y.size(), M = D + 1;
            if (!N) throw std::runtime_error("no examples");
            std::vector<double> w(M, 0), g(M), d(M), r(M), p(M), Ap(M), s(N);
            const double lambda = 1.0;
            for (int it = 0; it < 30; ++it) {
                std::fill(g.begin(), g.end(), 0.0);
                for (std::size_t i = 0; i < N; ++i) {
                    double z = 0; for (std::size_t k = 0; k < M; ++k) z += w[k] * x[i * M + k];
                    const double q = 1 / (1 + std::exp(-z)); s[i] = q * (1 - q);
                    for (std::size_t k = 0; k < M; ++k) g[k] += (q - y[i]) * x[i * M + k];
                }
                for (std::size_t k = 0; k < D; ++k) g[k] += lambda * w[k];
                double norm = 0; for (const double v : g) norm += v * v;
                if (norm < 1e-12) break;
                std::fill(d.begin(), d.end(), 0.0);
                for (std::size_t k = 0; k < M; ++k) p[k] = r[k] = -g[k];
                double rr = norm;
                for (int c = 0; c < 200 && rr > 1e-14 * norm; ++c) {
                    std::fill(Ap.begin(), Ap.end(), 0.0);
                    for (std::size_t i = 0; i < N; ++i) {
                        double z = 0; for (std::size_t k = 0; k < M; ++k) z += p[k] * x[i * M + k];
                        z *= s[i];
                        for (std::size_t k = 0; k < M; ++k) Ap[k] += z * x[i * M + k];
                    }
                    for (std::size_t k = 0; k < D; ++k) Ap[k] += lambda * p[k];
                    Ap[D] += 1e-9 * p[D];
                    double pAp = 0; for (std::size_t k = 0; k < M; ++k) pAp += p[k] * Ap[k];
                    const double al = rr / pAp; double r2 = 0;
                    for (std::size_t k = 0; k < M; ++k) { d[k] += al * p[k]; r[k] -= al * Ap[k]; r2 += r[k] * r[k]; }
                    for (std::size_t k = 0; k < M; ++k) p[k] = r[k] + r2 / rr * p[k];
                    rr = r2;
                }
                for (std::size_t k = 0; k < M; ++k) w[k] += d[k];
            }
            std::string t = "vai1 ";
            char b[40];
            std::snprintf(b, sizeof b, "%.9g", w[D]); t += b;
            for (std::size_t k = 0; k < D; ++k) { std::snprintf(b, sizeof b, " %.9g", w[k]); t += b; }
            out.getStringRef(0).copy(t);
            out.setInt(1, static_cast<vint>(N));
            out.next();
        } VAI_CATCH
    }
};
class LearnFactory : public TransformFunctionFactory
{
public:
    void getPrototype(ServerInterface &, ColumnTypes &a, ColumnTypes &r) override { a.addArrayType(Float8OID); a.addBool(); r.addLongVarchar(); r.addInt(); }
    void getReturnType(ServerInterface &, const SizedColumnTypes &, SizedColumnTypes &r) override { r.addLongVarchar(65000, "rule"); r.addInt("examples"); }
    TransformFunction *createTransformFunction(ServerInterface &srv) override { return vt_createFuncObject<Learn>(srv.allocator); }
};
RegisterFactory(LearnFactory);

// tensor(n, x): an array of n floats, to test array bounds. echo_sum(a): reads it back.
class MakeVec : public ScalarFunction
{
    void processBlock(ServerInterface &, BlockReader &in, BlockWriter &out) override
    {
        try {
            do {
                const vint n = in.getIntRef(0);
                Array::ArrayWriter w = out.getArrayRef(0);
                for (vint k = 0; k < n; ++k) { w->setFloat(0, 1.0 + k); w->next(); }
                w.commit();
                out.next();
            } while (in.next());
        } VAI_CATCH
    }
};
class MakeVecFactory : public ScalarFunctionFactory
{
public:
    MakeVecFactory() { vol = IMMUTABLE; }
    void getPrototype(ServerInterface &, ColumnTypes &a, ColumnTypes &r) override { a.addInt(); r.addArrayType(Float8OID); }
    void getReturnType(ServerInterface &srv, const SizedColumnTypes &, SizedColumnTypes &r) override { add_vector(r, "v", static_cast<int>(num(srv.getParamReader(), "maxlen", 384))); }
    void getParameterType(ServerInterface &, SizedColumnTypes &t) override { add_parameters(t); }
    ScalarFunction *createScalarFunction(ServerInterface &srv) override { return vt_createFuncObject<MakeVec>(srv.allocator); }
};
RegisterFactory(MakeVecFactory);
