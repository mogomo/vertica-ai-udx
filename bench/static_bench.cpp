// Speed and memory of a static (Model2Vec) embedding model: table lookup, mean, normalize. Input: token ids (tokenizing is NOT timed).
// The table is used directly from a shared read-only mapping of model.safetensors.
#include "common.h"

struct Table { const float* data; int64_t rows, dim; };

// Minimal reader for the one tensor that is needed: "embeddings", F32.
static Table map_table(const std::string& path) {
  int fd = open(path.c_str(), O_RDONLY);
  struct stat st;
  if (fd < 0 || fstat(fd, &st) != 0) throw std::runtime_error("cannot open " + path);
  char* p = static_cast<char*>(mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0));
  close(fd);
  if (p == MAP_FAILED) throw std::runtime_error("mmap failed");
  uint64_t hl;
  memcpy(&hl, p, 8);
  std::string h(p + 8, hl);
  if (h.find("\"weights\"") != std::string::npos || h.find("\"mapping\"") != std::string::npos) throw std::runtime_error("weights/mapping tensors are not supported here");
  size_t e = h.find("\"embeddings\"");
  if (e == std::string::npos || h.find("\"F32\"", e) == std::string::npos) throw std::runtime_error("need an F32 tensor named embeddings: " + h.substr(0, 300));
  long long r, d, o0, o1;
  if (sscanf(h.c_str() + h.find("\"shape\"", e), "\"shape\":[%lld,%lld]", &r, &d) != 2) throw std::runtime_error("shape");
  if (sscanf(h.c_str() + h.find("\"data_offsets\"", e), "\"data_offsets\":[%lld,%lld]", &o0, &o1) != 2) throw std::runtime_error("offsets");
  if (o1 - o0 != r * d * 4) throw std::runtime_error("size mismatch");
  if ((8 + hl + o0) % 4) throw std::runtime_error("table not aligned");
  return {reinterpret_cast<const float*>(p + 8 + hl + o0), r, d};
}

static void embed(const Table& tb, const int32_t* ids, int n, float* out) {
  int d = int(tb.dim);
  for (int k = 0; k < d; k++) out[k] = 0;
  for (int j = 0; j < n; j++) {
    const float* v = tb.data + int64_t(ids[j]) * d;
    for (int k = 0; k < d; k++) out[k] += v[k];
  }
  l2_normalize(out, d);
}

int main(int argc, char** argv) try {
  Args a(argc, argv);
  Tokens t = read_tokens(a.s("tokens"));
  Table tb = map_table(a.s("model"));
  for (int32_t i : t.ids) if (i < 0 || i >= tb.rows) throw std::runtime_error("token id out of range");
  if (a.kv.count("dump")) {
    std::vector<float> all(t.size() * tb.dim);
    for (size_t i = 0; i < t.size(); i++) embed(tb, &t.ids[t.off[i]], t.len[i], &all[i * tb.dim]);
    std::ofstream f(a.s("dump"), std::ios::binary);
    int32_t hd[2] = {int32_t(t.size()), int32_t(tb.dim)};
    f.write(reinterpret_cast<char*>(hd), 8);
    f.write(reinterpret_cast<char*>(all.data()), all.size() * 4);
    return f ? 0 : 1;
  }
  int nth = int(a.n("callers", 1));
  double secs = a.n("secs", 5), warm = a.n("warm", 1);
  std::vector<int> cpus = parse_cpus(a.s("cpus"));
  std::vector<int> order(t.size());
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), std::mt19937(12345));
  std::atomic<bool> stop{false};
  std::atomic<long long> texts{0}, toks{0};
  std::vector<std::thread> th;
  std::atomic<float> sink{0};
  for (int c = 0; c < nth; c++) th.emplace_back([&, c] {
    set_affinity({cpus[c % cpus.size()]});
    std::vector<float> out(tb.dim);
    size_t k = t.size() * c / nth;
    float s = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      long long tk = 0;
      for (int b = 0; b < 256; b++) { int i = order[k++ % order.size()]; embed(tb, &t.ids[t.off[i]], t.len[i], out.data()); tk += t.len[i]; s += out[0]; }
      texts += 256; toks += tk;
    }
    sink = sink + s;
  });
  usleep(useconds_t(warm * 1e6));
  double t0 = now_s();
  long long x0 = texts, k0 = toks;
  double tmax = 0, mz = 0;
  int ns = 0;
  while (now_s() - t0 < secs) { usleep(250000); tmax = std::max(tmax, package_temp()); mz += mean_mhz(cpus); ns++; }
  long long x1 = texts, k1 = toks;
  double el = now_s() - t0;
  stop = true;
  for (auto& x : th) x.join();
  auto m = self_memory();
  printf("{\"tag\":\"%s\",\"tokens_file\":\"%s\",\"callers\":%d,\"cpus\":\"%s\",\"secs\":%.2f,\"texts_per_s\":%.0f,\"tokens_per_s\":%.0f,\"mhz_avg\":%.0f,\"temp_max\":%.0f,"
         "\"rss_mb\":%.1f,\"pss_mb\":%.1f,\"file_mapped_mb\":%.1f,\"anon_mb\":%.1f}\n",
         a.s("tag").c_str(), a.s("tokens").substr(a.s("tokens").rfind('/') + 1).c_str(), nth, a.s("cpus").c_str(), el, (x1 - x0) / el, (k1 - k0) / el, mz / ns, tmax,
         m["Rss"], m["Pss"], m["Rss"] - m["Anonymous"], m["Anonymous"]);
  return 0;
} catch (std::exception& e) {
  fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
