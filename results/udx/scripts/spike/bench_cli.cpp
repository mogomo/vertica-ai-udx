// Spike: the same engine code outside Vertica, the reference for the overhead of the UDx.
//   bench_cli runtime.so model.onnx ids.txt threads batch rows [prepack] [shared]
#include "ort_engine.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <thread>
using namespace vai_spike;
int main(int c, char **v)
{
    if (c < 7) return 2;
    SessionOptions o; o.runtime = v[1]; o.model = v[2];
    const int threads = atoi(v[4]); const std::size_t batch = atoi(v[5]), limit = atol(v[6]);
    if (c > 7) o.prepack = atoi(v[7]) != 0;
    const bool shared = c > 8 ? atoi(v[8]) != 0 : true;
    std::vector<std::vector<std::int64_t>> rows;
    std::ifstream f(v[3]); std::string l;
    while (rows.size() < limit && std::getline(f, l)) {
        const char *p = l.c_str() + l.find('[') + 1; char *e; rows.emplace_back();
        for (;; p = e + 1) { rows.back().push_back(strtol(p, &e, 10)); if (*e != ',') break; }
    }
    std::vector<std::unique_ptr<Model>> m;
    for (int i = 0; i < (shared ? 1 : threads); ++i) m.push_back(std::make_unique<Model>(o));
    std::atomic<std::size_t> next{0};
    const std::size_t chunk = 1024;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) ts.emplace_back([&, t] {
        const Model &md = *m[shared ? 0 : t]; std::vector<float> out(batch * md.dimensions());
        for (std::size_t s; (s = next.fetch_add(chunk)) < rows.size();) {
            std::vector<const std::vector<std::int64_t> *> x;
            for (std::size_t i = s; i < std::min(rows.size(), s + chunk); ++i) x.push_back(&rows[i]);
            std::sort(x.begin(), x.end(), [](auto a, auto b) { return a->size() < b->size(); });
            for (std::size_t b = 0; b < x.size(); b += batch) {
                const std::size_t n = std::min(batch, x.size() - b), w = x[b + n - 1]->size();
                std::vector<std::int64_t> ids(n * w, Model::pad_id); std::vector<int> len(n);
                for (std::size_t r = 0; r < n; ++r) { std::copy(x[b + r]->begin(), x[b + r]->end(), ids.begin() + r * w); len[r] = x[b + r]->size(); }
                md.run(ids.data(), len.data(), n, w, out.data(), nullptr);
            }
        }
    });
    for (auto &t : ts) t.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("cli %s threads=%d batch=%zu shared=%d prepack=%d rows=%zu load=%.3f s run=%.2f s %.0f texts/s\n", o.model.substr(o.model.rfind('/') + 1).c_str(),
                threads, batch, shared, o.prepack, rows.size(), m[0]->load_seconds(), s, rows.size() / s);
}
