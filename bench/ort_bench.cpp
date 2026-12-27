// Speed and memory of an ONNX text model on CPU with ONNX Runtime. Input: token ids made beforehand (tokenizing is NOT timed).
//
// One run = P processes (fork), each with one session, T caller threads per session, I intra-op threads per call.
//   one session, many threads      --procs 1 --callers 1 --intra N
//   many single-thread processes   --procs N --callers 1 --intra 1
//   one shared session, N callers  --procs 1 --callers N --intra 1
// Batches are made from texts sorted by length, then used in random order, so that a cut-off at the end adds no length bias.
// Throughput: every caller times its own whole batches, from its first batch that starts after the warm-up to the end of its
// last one (at least 2 batches, also when that takes longer than the time window); the result is the sum of these rates.
#include "common.h"
#include "onnxruntime_cxx_api.h"

struct Batch { std::vector<int> idx; int maxlen; };

struct Shared {               // in anonymous shared memory, seen by all processes
  std::atomic<int> ready, failed;
  std::atomic<int> go, count, stop;
  std::atomic<long long> texts, mem_done;
};

static std::vector<Batch> make_batches(const Tokens& t, int bs, bool sorted, unsigned seed) {
  std::vector<int> o(t.size());
  std::iota(o.begin(), o.end(), 0);
  if (sorted) std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return t.len[a] < t.len[b]; });
  std::vector<Batch> v;
  for (size_t i = 0; i < o.size(); i += bs) {
    Batch b;
    b.maxlen = 0;
    for (size_t j = i; j < std::min(o.size(), i + bs); j++) { b.idx.push_back(o[j]); b.maxlen = std::max(b.maxlen, t.len[o[j]]); }
    v.push_back(b);
  }
  if (seed) std::shuffle(v.begin(), v.end(), std::mt19937(seed));
  return v;
}

struct Model {
  Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "bench"};
  Ort::Session session{nullptr};
  std::vector<std::string> in_names, out_names;
  std::string pool;
  int pad_id;
  void* map = nullptr;
  size_t map_len = 0;

  Model(const Args& a) {
    Ort::SessionOptions so;
    int intra = int(a.n("intra", 1));
    so.SetIntraOpNumThreads(intra);
    so.SetInterOpNumThreads(1);
    so.SetExecutionMode(ORT_SEQUENTIAL);
    int opt = int(a.n("opt", 99));
    so.SetGraphOptimizationLevel(opt == 0 ? ORT_DISABLE_ALL : opt == 1 ? ORT_ENABLE_BASIC : opt == 2 ? ORT_ENABLE_EXTENDED : ORT_ENABLE_ALL);
    if (a.kv.count("no-prepack")) so.AddConfigEntry("session.disable_prepacking", "1");
    if (a.kv.count("no-spin")) so.AddConfigEntry("session.intra_op.allow_spinning", "0");
    if (a.kv.count("no-arena")) so.DisableCpuMemArena();
    std::string path = a.s("model");
    if (a.kv.count("ort-mmap")) {   // ORT format file, weights used directly from a shared read-only mapping
      int fd = open(path.c_str(), O_RDONLY);
      struct stat st;
      if (fd < 0 || fstat(fd, &st) != 0) throw std::runtime_error("cannot open " + path);
      map_len = st.st_size;
      map = mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, 0);
      close(fd);
      if (map == MAP_FAILED) throw std::runtime_error("mmap failed");
      so.AddConfigEntry("session.load_model_format", "ORT");
      so.AddConfigEntry("session.use_ort_model_bytes_directly", "1");
      so.AddConfigEntry("session.use_ort_model_bytes_for_initializers", "1");
      session = Ort::Session(env, map, map_len, so);
    } else {
      session = Ort::Session(env, path.c_str(), so);
    }
    Ort::AllocatorWithDefaultOptions al;
    for (size_t i = 0; i < session.GetInputCount(); i++) in_names.push_back(session.GetInputNameAllocated(i, al).get());
    for (size_t i = 0; i < session.GetOutputCount(); i++) out_names.push_back(session.GetOutputNameAllocated(i, al).get());
    pool = a.s("pool", "mean");
    pad_id = int(a.n("pad", 1));
  }

  // Runs one batch. Writes one vector (or one score) per text to out; returns its length.
  int run(const Tokens& t, const Batch& b, std::vector<float>& out) {
    int64_t n = b.idx.size(), L = b.maxlen;
    std::vector<int64_t> ids(n * L, pad_id), mask(n * L, 0), types;
    for (int64_t i = 0; i < n; i++)
      for (int j = 0; j < t.len[b.idx[i]]; j++) { ids[i * L + j] = t.ids[t.off[b.idx[i]] + j]; mask[i * L + j] = 1; }
    auto mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    int64_t shape[2] = {n, L};
    std::vector<Ort::Value> in;
    std::vector<const char*> inn;
    for (auto& nm : in_names) {
      std::vector<int64_t>* src = nm == "input_ids" ? &ids : nm == "attention_mask" ? &mask : nullptr;
      if (!src) {
        if (nm != "token_type_ids") throw std::runtime_error("unknown input " + nm);
        types.assign(n * L, 0);
        src = &types;
      }
      in.push_back(Ort::Value::CreateTensor<int64_t>(mi, src->data(), src->size(), shape, 2));
      inn.push_back(nm.c_str());
    }
    const char* on[1] = {out_names[0].c_str()};
    auto r = session.Run(Ort::RunOptions{nullptr}, inn.data(), in.data(), in.size(), on, 1);
    auto sh = r[0].GetTensorTypeAndShapeInfo().GetShape();
    const float* h = r[0].GetTensorData<float>();
    if (pool == "none") {        // cross-encoder: one logit per pair
      int d = sh.size() > 1 ? int(sh[1]) : 1;
      out.assign(h, h + n * d);
      return d;
    }
    if (sh.size() == 2) {        // the model pools by itself
      int d = int(sh[1]);
      out.assign(h, h + n * d);
      for (int64_t i = 0; i < n; i++) l2_normalize(&out[i * d], d);
      return d;
    }
    int d = int(sh[2]);
    out.assign(n * d, 0.f);
    for (int64_t i = 0; i < n; i++) {
      float* o = &out[i * d];
      int m = pool == "cls" ? 1 : t.len[b.idx[i]];
      for (int j = 0; j < m; j++) { const float* p = h + (i * L + j) * d; for (int k = 0; k < d; k++) o[k] += p[k]; }
      l2_normalize(o, d);        // the mean and the sum have the same direction
    }
    return d;
  }
};

struct Rate { double texts, tokens, padded, secs; };   // of one caller

static void worker_loop(Model& m, const Tokens& t, const std::vector<Batch>& bs, Shared* sh, int id, int total, Rate* rate) {
  std::vector<float> out;
  size_t k = bs.size() * id / total;
  while (!sh->go.load(std::memory_order_acquire)) usleep(200);
  double t0 = 0, n_texts = 0, n_tok = 0, n_pad = 0;
  int counted = 0;
  while (!sh->stop.load(std::memory_order_relaxed) || counted < 2) {
    bool counting = sh->count.load(std::memory_order_relaxed);
    if (counting && t0 == 0) t0 = now_s();
    const Batch& b = bs[k++ % bs.size()];
    m.run(t, b, out);
    sh->texts += b.idx.size();
    if (t0 > 0) {
      for (int i : b.idx) n_tok += t.len[i];
      n_texts += b.idx.size();
      n_pad += double(b.idx.size()) * b.maxlen;
      counted++;
      double el = now_s() - t0;
      *rate = {n_texts / el, n_tok / el, n_pad / el, el};
    }
  }
}

int main(int argc, char** argv) try {
  Args a(argc, argv);
  Tokens t = read_tokens(a.s("tokens"));
  int bsz = int(a.n("batch", 32)), procs = int(a.n("procs", 1)), callers = int(a.n("callers", 1)), intra = int(a.n("intra", 1));
  std::vector<int> cpus = parse_cpus(a.s("cpus", "0-" + std::to_string(sysconf(_SC_NPROCESSORS_ONLN) - 1)));

  if (a.kv.count("dump")) {      // write all vectors in input order: int32 n, int32 d, float32 data
    set_affinity(cpus);
    Model m(a);
    auto bs = make_batches(t, bsz, true, 0);
    std::vector<float> all, out;
    int d = 0;
    for (auto& b : bs) {
      d = m.run(t, b, out);
      if (all.empty()) all.resize(t.size() * d);
      for (size_t i = 0; i < b.idx.size(); i++) memcpy(&all[size_t(b.idx[i]) * d], &out[i * d], d * 4);
    }
    std::ofstream f(a.s("dump"), std::ios::binary);
    int32_t hd[2] = {int32_t(t.size()), d};
    f.write(reinterpret_cast<char*>(hd), 8);
    f.write(reinterpret_cast<char*>(all.data()), all.size() * 4);
    return f ? 0 : 1;
  }

  double secs = a.n("secs", 5), warm = a.n("warm", 1), step = a.n("step", 0);
  auto* sh = new (mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0)) Shared();
  size_t mem_bytes = sizeof(double) * 5 * procs;
  double* mem = static_cast<double*>(mmap(nullptr, mem_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
  auto* rates = static_cast<Rate*>(mmap(nullptr, sizeof(Rate) * procs * callers, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
  std::vector<pid_t> kids;
  double t_load0 = now_s();
  for (int p = 0; p < procs; p++) {
    pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("fork failed");
    if (pid == 0) {
      prctl(PR_SET_PDEATHSIG, SIGKILL);   // do not stay behind when the parent is stopped
      int rc = 0;
      try {
        // --pin 1: process p gets the p-th CPU of the list; otherwise all processes may use the whole list.
        if (a.kv.count("pin")) set_affinity({cpus[p % cpus.size()]}); else set_affinity(cpus);
        Model m(a);
        auto bs = make_batches(t, bsz, !a.kv.count("unsorted"), 12345);
        std::vector<float> out;
        m.run(t, bs[0], out);
        m.run(t, *std::max_element(bs.begin(), bs.end(), [](const Batch& x, const Batch& y) { return x.maxlen < y.maxlen; }), out);
        sh->ready++;
        std::vector<std::thread> th;
        for (int c = 0; c < callers; c++)
          th.emplace_back([&, c] { try { worker_loop(m, t, bs, sh, p * callers + c, procs * callers, rates + p * callers + c); } catch (std::exception& e) { fprintf(stderr, "%s\n", e.what()); sh->failed++; } });
        for (auto& x : th) x.join();
        auto r = self_memory();  // all processes are still alive and hold their weights here
        double* q = mem + 5 * p;
        q[0] = r["Rss"]; q[1] = r["Pss"]; q[2] = r["Shared_Clean"] + r["Shared_Dirty"]; q[3] = r["Private_Clean"] + r["Private_Dirty"]; q[4] = r["Anonymous"];
        sh->mem_done++;
        while (sh->mem_done.load() < procs) usleep(1000);
      } catch (std::exception& e) {
        fprintf(stderr, "worker %d: %s\n", p, e.what());
        sh->failed++; sh->ready++; sh->mem_done++;
        rc = 1;
      }
      fflush(stderr);
      _exit(rc);
    }
    kids.push_back(pid);
  }
  while (sh->ready.load() < procs) {
    usleep(2000);
    int st;
    pid_t w = waitpid(-1, &st, WNOHANG);
    if (w > 0) { fprintf(stderr, "a worker ended early\n"); for (pid_t k : kids) if (k != w) kill(k, 9); return 1; }
  }
  if (sh->failed) { sh->stop = 1; sh->count = 1; sh->go = 1; for (pid_t k : kids) waitpid(k, nullptr, 0); return 1; }
  double load_s = now_s() - t_load0;
  sh->go.store(1, std::memory_order_release);
  usleep(useconds_t(warm * 1e6));
  double t0 = now_s(), last = t0;
  sh->count = 1;
  long long lx = sh->texts;
  std::vector<double> mhz, temp;
  std::ostringstream steps;
  while (true) {
    double left = secs - (now_s() - t0);
    if (left <= 0) break;
    usleep(useconds_t(std::min(left, 0.5) * 1e6));
    mhz.push_back(mean_mhz(cpus));
    temp.push_back(package_temp());
    double n = now_s();
    if (step > 0 && n - last >= step - 0.01) {
      long long x = sh->texts;
      char buf[160];
      snprintf(buf, sizeof buf, "%s[%.1f,%.1f,%.0f,%.0f]", steps.tellp() ? "," : "", n - t0, (x - lx) / (n - last), mhz.back(), temp.back());
      steps << buf;
      lx = x; last = n;
    }
  }
  sh->stop = 1;
  int bad = 0;
  for (pid_t k : kids) { int st = 0; waitpid(k, &st, 0); if (st) bad++; }
  if (bad || sh->failed) { fprintf(stderr, "failed workers: %d\n", bad); return 1; }
  Rate sum = {0, 0, 0, 0};
  for (int i = 0; i < procs * callers; i++) { sum.texts += rates[i].texts; sum.tokens += rates[i].tokens; sum.padded += rates[i].padded; sum.secs = std::max(sum.secs, rates[i].secs); }
  double mm[5] = {0, 0, 0, 0, 0};
  for (int p = 0; p < procs; p++) for (int i = 0; i < 5; i++) mm[i] += mem[5 * p + i];
  auto avg = [](const std::vector<double>& v) { return v.empty() ? -1 : std::accumulate(v.begin(), v.end(), 0.0) / v.size(); };
  printf("{\"tag\":\"%s\",\"tokens_file\":\"%s\",\"batch\":%d,\"procs\":%d,\"callers\":%d,\"intra\":%d,\"cpus\":\"%s\",\"pinned\":%d,\"secs\":%.2f,"
         "\"texts_per_s\":%.2f,\"tokens_per_s\":%.0f,\"padded_tokens_per_s\":%.0f,\"load_s\":%.2f,\"mhz_avg\":%.0f,\"mhz_end\":%.0f,"
         "\"temp_start\":%.0f,\"temp_max\":%.0f,\"rss_mb_per_proc\":%.1f,\"pss_mb_per_proc\":%.1f,\"shared_mb_per_proc\":%.1f,\"private_mb_per_proc\":%.1f,"
         "\"anon_mb_per_proc\":%.1f,\"pss_mb_total\":%.1f,\"steps\":[%s]}\n",
         a.s("tag").c_str(), a.s("tokens").substr(a.s("tokens").rfind('/') + 1).c_str(), bsz, procs, callers, intra, a.s("cpus", "all").c_str(), int(a.kv.count("pin")), sum.secs,
         sum.texts, sum.tokens, sum.padded, load_s, avg(mhz), mhz.empty() ? -1 : mhz.back(),
         temp.empty() ? -1 : temp.front(), temp.empty() ? -1 : *std::max_element(temp.begin(), temp.end()),
         mm[0] / procs, mm[1] / procs, mm[2] / procs, mm[3] / procs, mm[4] / procs, mm[1], steps.str().c_str());
  return 0;
} catch (std::exception& e) {
  fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
