#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <signal.h>
#include <sys/time.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

namespace dg {

inline std::mutex& mu() {
  static std::mutex m;
  return m;
}
inline char* phase() {
  static char p[128] = "start";
  return p;
}
inline std::atomic<long long>& done() {
  static std::atomic<long long> v{0};
  return v;
}
inline std::atomic<long long>& total() {
  static std::atomic<long long> v{0};
  return v;
}
inline std::atomic<int>& failing() {
  static std::atomic<int> v{0};
  return v;
}
constexpr int RING = 64;
inline char (&ring())[RING][256] {
  static char r[RING][256];
  return r;
}
inline int& ringpos() {
  static int p = 0;
  return p;
}
inline long long ms() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return (long long)tv.tv_sec * 1000 + tv.tv_usec / 1000;
}

inline void emit(const char* fmt, ...) {
  char body[200];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(body, sizeof(body), fmt, ap);
  va_end(ap);
  std::lock_guard<std::mutex> g(mu());
  char line[256];
  std::snprintf(line, sizeof(line), "diag %lld %s %s", ms(), phase(), body);
  std::fprintf(stderr, "%s\n", line);
  std::fflush(stderr);
  std::strncpy(ring()[ringpos() % RING], line, 255);
  ring()[ringpos() % RING][255] = 0;
  ++ringpos();
}

inline void host_mem(long long& avail_kb, long long& rss_kb, long long& lck_kb) {
  avail_kb = rss_kb = lck_kb = -1;
  FILE* f = std::fopen("/proc/meminfo", "r");
  char b[256];
  if (f) {
    while (std::fgets(b, sizeof(b), f))
      if (!std::strncmp(b, "MemAvailable:", 13)) avail_kb = std::atoll(b + 13);
    std::fclose(f);
  }
  f = std::fopen("/proc/self/status", "r");
  if (f) {
    while (std::fgets(b, sizeof(b), f)) {
      if (!std::strncmp(b, "VmRSS:", 6)) rss_kb = std::atoll(b + 6);
      if (!std::strncmp(b, "VmLck:", 6)) lck_kb = std::atoll(b + 6);
    }
    std::fclose(f);
  }
}

inline void gpu_mem(const char* tag) {
  int n = 0, cur = -1;
  if (cudaGetDeviceCount(&n) != cudaSuccess) {
    cudaGetLastError();
    emit("%s gpu_mem device count unreadable", tag);
    return;
  }
  cudaGetDevice(&cur);
  for (int g = 0; g < n; ++g) {
    size_t fr = 0, tot = 0;
    cudaError_t e = cudaSetDevice(g);
    if (e == cudaSuccess) e = cudaMemGetInfo(&fr, &tot);
    if (e != cudaSuccess) {
      emit("%s gpu %d mem unreadable (%s)", tag, g, cudaGetErrorString(e));
      cudaGetLastError();
    } else
      emit("%s gpu %d free_B %zu total_B %zu used_B %zu", tag, g, fr, tot, tot - fr);
  }
  if (cur >= 0) cudaSetDevice(cur);
}

inline void host_line(const char* tag) {
  long long a, r, l;
  host_mem(a, r, l);
  emit("%s host MemAvailable_kB %lld VmRSS_kB %lld VmLck_kB %lld", tag, a, r, l);
}

inline void set_phase(const char* fmt, ...) {
  char p[128];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(p, sizeof(p), fmt, ap);
  va_end(ap);
  for (char* c = p; *c; ++c)
    if (*c == ' ') *c = '_';
  {
    std::lock_guard<std::mutex> g(mu());
    std::strncpy(phase(), p, 127);
  }
  done() = 0;
  total() = 0;
  emit("begin");
  host_line("begin");
  gpu_mem("begin");
}

inline void dump_ring() {
  std::lock_guard<std::mutex> g(mu());
  int n = ringpos() < RING ? ringpos() : RING;
  std::fprintf(stderr, "diag ring of the last %d lines:\n", n);
  for (int i = ringpos() - n; i < ringpos(); ++i) std::fprintf(stderr, "  %s\n", ring()[i % RING]);
  std::fflush(stderr);
}

[[noreturn]] inline void fatal(const char* kind, const char* err, const char* call, const char* file, int line) {
  int first = failing().fetch_add(1);
  int dev = -1;
  cudaGetDevice(&dev);
  if (first) {
    std::fprintf(stderr, "diag %lld %s later_error %s %s at %s:%d dev %d call %s\n", ms(), phase(), kind, err, file, line, dev, call);
    std::fflush(stderr);
    std::_Exit(1);
  }
  std::fprintf(stderr, "%s %s at %s:%d\n", kind, err, file, line);
  emit("FATAL %s %s at %s:%d dev %d done %lld of %lld call %.120s", kind, err, file, line, dev, (long long)done(), (long long)total(), call);
  host_line("FATAL");
  gpu_mem("FATAL");
  dump_ring();
  std::exit(1);
}

inline void on_signal(int sig) {
  char b[256];
  int n = std::snprintf(b, sizeof(b), "diag %lld %s FATAL signal %d done %lld of %lld\n", ms(), phase(), sig, (long long)done(), (long long)total());
  ssize_t w = write(2, b, n);
  (void)w;
  int k = ringpos() < RING ? ringpos() : RING;
  for (int i = ringpos() - k; i < ringpos(); ++i) {
    const char* s = ring()[i % RING];
    w = write(2, "  ", 2);
    w = write(2, s, std::strlen(s));
    w = write(2, "\n", 1);
  }
  signal(sig, SIG_DFL);
  raise(sig);
}

inline void start() {
  static bool on = false;
  if (on) return;
  on = true;
  signal(SIGSEGV, on_signal);
  signal(SIGBUS, on_signal);
  signal(SIGABRT, on_signal);
  signal(SIGFPE, on_signal);
  signal(SIGILL, on_signal);
  std::thread([]() {
    long long k = 0;
    for (;;) {
      std::this_thread::sleep_for(std::chrono::seconds(10));
      ++k;
      emit("heartbeat done %lld of %lld", (long long)done(), (long long)total());
      host_line("heartbeat");
      if (k % 3 == 0) gpu_mem("heartbeat");
    }
  }).detach();
  emit("diag on");
}

}
