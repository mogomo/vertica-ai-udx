// Helpers shared by the test A benchmark programs. Linux only. C++17.
#pragma once
#include <sched.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <new>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
inline double now_s() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

// Token file: int32 n, int32 len[n], int32 ids[sum(len)].
struct Tokens {
  std::vector<int32_t> len;
  std::vector<int64_t> off;
  std::vector<int32_t> ids;
  size_t size() const { return len.size(); }
};

inline Tokens read_tokens(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  int32_t n = 0;
  f.read(reinterpret_cast<char*>(&n), 4);
  Tokens t;
  t.len.resize(n);
  f.read(reinterpret_cast<char*>(t.len.data()), 4LL * n);
  t.off.resize(n);
  int64_t s = 0;
  for (int i = 0; i < n; i++) { t.off[i] = s; s += t.len[i]; }
  t.ids.resize(s);
  f.read(reinterpret_cast<char*>(t.ids.data()), 4 * s);
  if (!f) throw std::runtime_error("short token file " + path);
  return t;
}

inline std::vector<int> parse_cpus(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string p;
  while (std::getline(ss, p, ',')) {
    size_t d = p.find('-');
    int a = std::stoi(p), b = d == std::string::npos ? a : std::stoi(p.substr(d + 1));
    for (int i = a; i <= b; i++) v.push_back(i);
  }
  return v;
}

inline void set_affinity(const std::vector<int>& cpus) {
  if (cpus.empty()) return;
  cpu_set_t m;
  CPU_ZERO(&m);
  for (int c : cpus) CPU_SET(c, &m);
  if (sched_setaffinity(0, sizeof m, &m) != 0) throw std::runtime_error("sched_setaffinity failed");
}

inline double read_num(const std::string& path) {
  std::ifstream f(path);
  double v = -1;
  if (f) f >> v;
  return v;
}

// Package temperature in degrees C, or -1.
inline double package_temp() {
  static std::string path = [] {
    for (int i = 0; i < 40; i++) {
      std::string b = "/sys/class/thermal/thermal_zone" + std::to_string(i);
      std::ifstream f(b + "/type");
      std::string t;
      if (f && std::getline(f, t) && t == "x86_pkg_temp") return b + "/temp";
    }
    return std::string();
  }();
  if (path.empty()) return -1;
  double v = read_num(path);
  return v < 0 ? -1 : v / 1000.0;
}

// Mean current frequency in MHz over the given CPUs.
inline double mean_mhz(const std::vector<int>& cpus) {
  double s = 0;
  int n = 0;
  for (int c : cpus) {
    double v = read_num("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/scaling_cur_freq");
    if (v > 0) { s += v / 1000.0; n++; }
  }
  return n ? s / n : -1;
}

// Memory of this process in MB, from /proc/self/smaps_rollup.
inline std::map<std::string, double> self_memory() {
  std::map<std::string, double> m;
  std::ifstream f("/proc/self/smaps_rollup");
  std::string k, line;
  while (std::getline(f, line)) {
    std::istringstream is(line);
    double v;
    if (is >> k >> v && !k.empty() && k.back() == ':') m[k.substr(0, k.size() - 1)] = v / 1024.0;
  }
  return m;
}

struct Args {
  std::map<std::string, std::string> kv;
  Args(int argc, char** argv) {
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      if (a.rfind("--", 0) != 0) throw std::runtime_error("bad argument " + a);
      a = a.substr(2);
      if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) kv[a] = argv[++i];
      else kv[a] = "1";
    }
  }
  std::string s(const std::string& k, const std::string& d = "") const { auto i = kv.find(k); return i == kv.end() ? d : i->second; }
  double n(const std::string& k, double d) const { auto i = kv.find(k); return i == kv.end() ? d : std::stod(i->second); }
};

inline void l2_normalize(float* v, int d) {
  double s = 0;
  for (int i = 0; i < d; i++) s += double(v[i]) * v[i];
  float r = s > 0 ? float(1.0 / std::sqrt(s)) : 0.f;
  for (int i = 0; i < d; i++) v[i] *= r;
}
