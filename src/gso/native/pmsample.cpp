// gso-pmsample: GPU-wide activity counters through CUPTI PM sampling (CUDA 12.6 or newer).
//
// Built by `gso cupti build`; started by gso (usually as `sudo -n gso-pmsample ...`), which
// reads its stdout. Protocol, one flushed line each:
//   # gso-pmsample 1 chip=<chip> device=<n> trigger=time|sysclk
//   # fields <kind> ...
//   # dropped <kind>: <reason>          (zero or more)
//   GPU <n> <v> ...                     (one per --interval-ms; % with one decimal, or N/A)
// Exit codes: 0 ok, 1 other error, 3 no permission for counters, 4 PM sampling not available.
// Stops cleanly on SIGINT and SIGTERM; with --seconds N > 0 after N seconds, with --seconds 0
// (open-ended) also at end of stdin, so it ends when its reader goes away.
//
// Usage: gso-pmsample [--device N | --uuid GPU-...] [--interval-ms N] [--metrics k1,k2]
//                     [--seconds N] [--list]

#include <cuda.h>
#include <cupti_pmsampling.h>
#include <cupti_profiler_host.h>
#include <cupti_profiler_target.h>
#include <cupti_result.h>
#include <cupti_target.h>

#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitNoPermission = 3;
constexpr int kExitNoPmSampling = 4;

constexpr uint64_t kSampleNs = 100ull * 1000 * 1000;      // hardware sample every 100 ms
constexpr uint64_t kFallbackSysclkCycles = 10000000ull;  // ~50-90 samples/s on GA10B
constexpr size_t kHwBufferBytes = 32ull * 1024 * 1024;
constexpr uint32_t kMaxSamplesPerImage = 1000;

std::atomic<bool> g_stop{false};
static_assert(std::atomic<bool>::is_always_lock_free, "signal handler needs lock-free atomic");

void on_signal(int) { g_stop.store(true); }

// One table: candidate CUPTI metrics per counter kind, tried in order. A candidate with two
// metrics is their sum, and both must be accepted by the chip.
struct Candidate {
    const char* metrics[2];
};
struct KindDef {
    const char* kind;
    Candidate candidates[2];
};
const KindDef kKinds[] = {
    {"gr_active", {{{"gr__cycles_active.avg.pct_of_peak_sustained_elapsed", nullptr}}}},
    {"sm_active", {{{"sm__cycles_active.avg.pct_of_peak_sustained_elapsed", nullptr}}}},
    {"sm_occupancy", {{{"sm__warps_active.avg.pct_of_peak_sustained_elapsed", nullptr}}}},
    {"tensor_active",
     {{{"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed", nullptr}},
      {{"sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed", nullptr}}}},
    {"dram_active",
     {{{"dram__throughput.avg.pct_of_peak_sustained_elapsed", nullptr}},
      {{"mcc__dram_throughput_srcnode_gpu_op_read.avg.pct_of_peak_sustained_elapsed",
        "mcc__dram_throughput_srcnode_gpu_op_write.avg.pct_of_peak_sustained_elapsed"}}}},
};
constexpr size_t kNumKinds = sizeof kKinds / sizeof kKinds[0];
// When the kinds do not fit one pass, drop in this order (tensor last).
const char* const kDropOrder[] = {"dram_active", "sm_occupancy", "gr_active", "sm_active",
                                  "tensor_active"};

// Exit code for the first failure that ends the run.
int g_exit = kExitError;

const char* cupti_err(CUptiResult r) {
    const char* s = nullptr;
    cuptiGetResultString(r, &s);
    return s ? s : "unknown";
}

// pm: the call is a cuptiPmSampling* call, where NOT_SUPPORTED/NOT_COMPATIBLE mean
// "PM sampling not available here" (exit 4).
bool check(CUptiResult r, const char* what, bool pm = false) {
    if (r == CUPTI_SUCCESS) return true;
    std::fprintf(stderr, "gso-pmsample: %s failed: %s (%d)\n", what, cupti_err(r),
                 static_cast<int>(r));
    if (r == CUPTI_ERROR_INSUFFICIENT_PRIVILEGES) {
        std::fprintf(stderr, "gso-pmsample: GPU counters need root here (run with sudo)\n");
        g_exit = kExitNoPermission;
    } else if (pm && (r == CUPTI_ERROR_NOT_SUPPORTED || r == CUPTI_ERROR_NOT_COMPATIBLE)) {
        g_exit = kExitNoPmSampling;
    } else {
        g_exit = kExitError;
    }
    return false;
}

bool check_cu(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return true;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    std::fprintf(stderr, "gso-pmsample: %s failed: %s (%d)\n", what, s ? s : "unknown",
                 static_cast<int>(r));
    g_exit = kExitError;
    return false;
}

// hwBufferAppendMode exists only in newer CUPTI (absent in CUDA 12.6); set it when present.
template <typename P>
auto set_keep_latest(P& p, int) -> decltype(p.hwBufferAppendMode, void()) {
    p.hwBufferAppendMode = static_cast<decltype(p.hwBufferAppendMode)>(1);  // KEEP_LATEST
}
template <typename P>
void set_keep_latest(P&, long) {}

// The GPU sys clock rate in Hz, or 0 when not readable. CUPTI and the driver API do not
// expose it; Jetson BPMP debugfs does (root only). Best effort.
uint64_t sysclk_hz() {
    const char* paths[] = {
        "/sys/kernel/debug/bpmp/debug/clk/gpusysclk/rate",
        "/sys/kernel/debug/bpmp/debug/clk/sysclk/rate",
    };
    for (const char* p : paths) {
        std::FILE* f = std::fopen(p, "r");
        if (!f) continue;
        unsigned long long hz = 0;
        int n = std::fscanf(f, "%llu", &hz);
        std::fclose(f);
        if (n == 1 && hz >= 1000000ull) return hz;
    }
    return 0;
}

// ---- Profiler host helpers -------------------------------------------------------------

CUpti_Profiler_Host_Object* host_init(const char* chip, const uint8_t* avail) {
    CUpti_Profiler_Host_Initialize_Params p = {CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
    p.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
    p.pChipName = chip;
    p.pCounterAvailabilityImage = avail;
    if (!check(cuptiProfilerHostInitialize(&p), "cuptiProfilerHostInitialize")) return nullptr;
    return p.pHostObject;
}

void host_free(CUpti_Profiler_Host_Object* h) {
    if (!h) return;
    CUpti_Profiler_Host_Deinitialize_Params p = {
        CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
    p.pHostObject = h;
    cuptiProfilerHostDeinitialize(&p);
}

CUptiResult host_add(CUpti_Profiler_Host_Object* h, std::vector<const char*>& names) {
    CUpti_Profiler_Host_ConfigAddMetrics_Params p = {
        CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
    p.pHostObject = h;
    p.ppMetricNames = names.data();
    p.numMetrics = names.size();
    return cuptiProfilerHostConfigAddMetrics(&p);
}

bool host_config(CUpti_Profiler_Host_Object* h, std::vector<uint8_t>& image) {
    CUpti_Profiler_Host_GetConfigImageSize_Params s = {
        CUpti_Profiler_Host_GetConfigImageSize_Params_STRUCT_SIZE};
    s.pHostObject = h;
    if (!check(cuptiProfilerHostGetConfigImageSize(&s), "GetConfigImageSize")) return false;
    image.assign(s.configImageSize, 0);
    CUpti_Profiler_Host_GetConfigImage_Params g = {
        CUpti_Profiler_Host_GetConfigImage_Params_STRUCT_SIZE};
    g.pHostObject = h;
    g.configImageSize = image.size();
    g.pConfigImage = image.data();
    return check(cuptiProfilerHostGetConfigImage(&g), "GetConfigImage");
}

size_t num_passes(std::vector<uint8_t>& image) {
    CUpti_Profiler_Host_GetNumOfPasses_Params p = {
        CUpti_Profiler_Host_GetNumOfPasses_Params_STRUCT_SIZE};
    p.configImageSize = image.size();
    p.pConfigImage = image.data();
    if (!check(cuptiProfilerHostGetNumOfPasses(&p), "GetNumOfPasses")) return 0;
    return p.numOfPasses;
}

bool metric_supported(const char* chip, const uint8_t* avail, const char* name, bool* ok) {
    CUpti_Profiler_Host_Object* h = host_init(chip, avail);
    if (!h) return false;
    std::vector<const char*> one = {name};
    *ok = host_add(h, one) == CUPTI_SUCCESS;
    host_free(h);
    return true;
}

void list_base_metrics(CUpti_Profiler_Host_Object* h) {
    const CUpti_MetricType types[] = {CUPTI_METRIC_TYPE_COUNTER, CUPTI_METRIC_TYPE_RATIO,
                                      CUPTI_METRIC_TYPE_THROUGHPUT};
    const char* keys[] = {"tensor", "sm__cycles", "sm__warps", "gr__cycles", "dram", "pipe",
                          "throughput"};
    for (CUpti_MetricType t : types) {
        CUpti_Profiler_Host_GetBaseMetrics_Params p = {
            CUpti_Profiler_Host_GetBaseMetrics_Params_STRUCT_SIZE};
        p.pHostObject = h;
        p.metricType = t;
        if (!check(cuptiProfilerHostGetBaseMetrics(&p), "GetBaseMetrics")) continue;
        std::printf("base metrics, type %d: %zu total, matching:\n", static_cast<int>(t),
                    p.numMetrics);
        for (size_t i = 0; i < p.numMetrics; ++i) {
            const char* n = p.ppMetricNames[i];
            for (const char* k : keys)
                if (std::strstr(n, k)) {
                    std::printf("  %s\n", n);
                    break;
                }
        }
    }
}

// ---- Teardown in reverse order, whichever way main leaves --------------------------------

struct Session {
    CUdevice dev = 0;
    bool ctx = false;
    bool profiler = false;
    CUpti_Profiler_Host_Object* host = nullptr;
    CUpti_PmSampling_Object* pm = nullptr;
    bool started = false;

    ~Session() {
        if (started) {
            CUpti_PmSampling_Stop_Params p = {CUpti_PmSampling_Stop_Params_STRUCT_SIZE};
            p.pPmSamplingObject = pm;
            cuptiPmSamplingStop(&p);
        }
        if (pm) {
            CUpti_PmSampling_Disable_Params p = {CUpti_PmSampling_Disable_Params_STRUCT_SIZE};
            p.pPmSamplingObject = pm;
            cuptiPmSamplingDisable(&p);
        }
        host_free(host);
        if (profiler) {
            CUpti_Profiler_DeInitialize_Params p = {CUpti_Profiler_DeInitialize_Params_STRUCT_SIZE};
            cuptiProfilerDeInitialize(&p);
        }
        if (ctx) cuDevicePrimaryCtxRelease(dev);
    }
};

// ---- Arguments ---------------------------------------------------------------------------

struct Args {
    long device = 0;
    std::string uuid;
    long interval_ms = 1000;
    long seconds = 0;
    bool kinds[kNumKinds] = {true, true, true, true, true};
    bool list = false;
};

const char kUsage[] =
    "usage: gso-pmsample [--device N | --uuid GPU-...] [--interval-ms N (>=100, default 1000)]\n"
    "                    [--metrics k1,k2] [--seconds N (0 = until stopped)] [--list]\n"
    "--seconds 0 also stops at end of stdin; --seconds N > 0 ignores stdin\n"
    "kinds: gr_active sm_active sm_occupancy tensor_active dram_active\n";

bool parse_long(const char* s, long* out) {
    if (!s || !*s) return false;
    errno = 0;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (errno || *end) return false;
    *out = v;
    return true;
}

int kind_index(const std::string& k) {
    for (size_t i = 0; i < kNumKinds; ++i)
        if (k == kKinds[i].kind) return static_cast<int>(i);
    return -1;
}

// 0 = parsed, -1 = --help printed, >0 = usage error.
int parse_args(int argc, char** argv, Args* a) {
    bool have_device = false;
    for (int i = 1; i < argc; ++i) {
        std::string opt = argv[i];
        const char* val = i + 1 < argc ? argv[i + 1] : nullptr;
        if (opt == "-h" || opt == "--help") {
            std::fputs(kUsage, stdout);
            return -1;
        } else if (opt == "--list") {
            a->list = true;
        } else if (opt == "--device") {
            if (!parse_long(val, &a->device) || a->device < 0) {
                std::fprintf(stderr, "gso-pmsample: --device needs an index >= 0\n");
                return 1;
            }
            have_device = true;
            ++i;
        } else if (opt == "--uuid") {
            if (!val || !*val) {
                std::fprintf(stderr, "gso-pmsample: --uuid needs a GPU UUID\n");
                return 1;
            }
            a->uuid = val;
            ++i;
        } else if (opt == "--interval-ms") {
            if (!parse_long(val, &a->interval_ms) || a->interval_ms < 100) {
                std::fprintf(stderr, "gso-pmsample: --interval-ms must be an integer >= 100\n");
                return 1;
            }
            ++i;
        } else if (opt == "--seconds") {
            if (!parse_long(val, &a->seconds) || a->seconds < 0) {
                std::fprintf(stderr, "gso-pmsample: --seconds must be an integer >= 0\n");
                return 1;
            }
            ++i;
        } else if (opt == "--metrics") {
            if (!val) {
                std::fprintf(stderr, "gso-pmsample: --metrics needs a list of kinds\n");
                return 1;
            }
            for (bool& k : a->kinds) k = false;
            std::string list = val;
            size_t pos = 0;
            bool any = false;
            while (pos <= list.size()) {
                size_t comma = list.find(',', pos);
                if (comma == std::string::npos) comma = list.size();
                std::string k = list.substr(pos, comma - pos);
                if (!k.empty()) {
                    int idx = kind_index(k);
                    if (idx < 0) {
                        std::fprintf(stderr, "gso-pmsample: unknown kind %s\n", k.c_str());
                        return 1;
                    }
                    a->kinds[idx] = true;
                    any = true;
                }
                pos = comma + 1;
            }
            if (!any) {
                std::fprintf(stderr, "gso-pmsample: --metrics names no kind\n");
                return 1;
            }
            ++i;
        } else {
            std::fprintf(stderr, "gso-pmsample: unknown argument %s\n%s", opt.c_str(), kUsage);
            return 1;
        }
    }
    if (have_device && !a->uuid.empty()) {
        std::fprintf(stderr, "gso-pmsample: give --device or --uuid, not both\n");
        return 1;
    }
    return 0;
}

std::string uuid_text(const CUuuid& u) {
    const unsigned char* b = reinterpret_cast<const unsigned char*>(u.bytes);
    char buf[64];
    std::snprintf(buf, sizeof buf,
                  "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                  b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11],
                  b[12], b[13], b[14], b[15]);
    return buf;
}

// The CUDA ordinal to sample, or -1 (message printed).
int pick_device(const Args& a) {
    int count = 0;
    if (!check_cu(cuDeviceGetCount(&count), "cuDeviceGetCount")) return -1;
    if (a.uuid.empty()) {
        if (a.device >= count) {
            std::fprintf(stderr, "gso-pmsample: no CUDA device %ld (%d found)\n", a.device, count);
            return -1;
        }
        return static_cast<int>(a.device);
    }
    for (int i = 0; i < count; ++i) {
        CUdevice d;
        CUuuid u;
        if (cuDeviceGet(&d, i) != CUDA_SUCCESS || cuDeviceGetUuid(&u, d) != CUDA_SUCCESS)
            continue;
        if (strcasecmp(uuid_text(u).c_str(), a.uuid.c_str()) == 0) return i;
    }
    std::fprintf(stderr, "gso-pmsample: no CUDA device has UUID %s\n", a.uuid.c_str());
    return -1;
}

// Blocks on stdin; its end (the reader went away) stops the run. Open-ended runs only:
// bounded runs (--seconds N > 0) may have stdin on /dev/null.
void stdin_watch() {
    char buf[256];
    for (;;) {
        ssize_t n = read(0, buf, sizeof buf);
        if (n > 0) continue;
        if (n < 0 && errno == EINTR) continue;
        g_stop.store(true);
        return;
    }
}

// A chosen kind: the flat metric indices whose sum is its value.
struct Active {
    size_t kind;
    std::vector<size_t> idx;
};

}  // namespace

int main(int argc, char** argv) {
    Args args;
    int pa = parse_args(argc, argv, &args);
    if (pa < 0) return kExitOk;
    if (pa > 0) return kExitError;

    struct sigaction sa = {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);  // a closed stdout shows up as a write error instead

    Session s;
    if (!check_cu(cuInit(0), "cuInit")) return g_exit;
    int ordinal = pick_device(args);
    if (ordinal < 0) return kExitError;
    // A context on the device so CUPTI can talk to the GPU; it runs no kernels itself.
    CUcontext ctx;
    if (!check_cu(cuDeviceGet(&s.dev, ordinal), "cuDeviceGet") ||
        !check_cu(cuDevicePrimaryCtxRetain(&ctx, s.dev), "cuDevicePrimaryCtxRetain"))
        return g_exit;
    s.ctx = true;
    if (!check_cu(cuCtxSetCurrent(ctx), "cuCtxSetCurrent")) return g_exit;

    CUpti_Profiler_Initialize_Params pi = {CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    if (!check(cuptiProfilerInitialize(&pi), "cuptiProfilerInitialize")) return g_exit;
    s.profiler = true;

    CUpti_Device_GetChipName_Params cn = {CUpti_Device_GetChipName_Params_STRUCT_SIZE};
    cn.deviceIndex = static_cast<size_t>(ordinal);
    if (!check(cuptiDeviceGetChipName(&cn), "cuptiDeviceGetChipName")) return g_exit;
    const char* chip = cn.pChipName;

    CUpti_PmSampling_GetCounterAvailability_Params av = {
        CUpti_PmSampling_GetCounterAvailability_Params_STRUCT_SIZE};
    av.deviceIndex = static_cast<size_t>(ordinal);
    if (!check(cuptiPmSamplingGetCounterAvailability(&av), "PmSamplingGetCounterAvailability",
               true))
        return g_exit;
    std::vector<uint8_t> avail(av.counterAvailabilityImageSize);
    av.pCounterAvailabilityImage = avail.data();
    if (!check(cuptiPmSamplingGetCounterAvailability(&av), "PmSamplingGetCounterAvailability",
               true))
        return g_exit;

    if (args.list) {
        std::printf("chip %s, CUDA device %d\n", chip, ordinal);
        for (const KindDef& k : kKinds)
            for (const Candidate& c : k.candidates)
                for (const char* m : c.metrics) {
                    if (!m) continue;
                    bool ok = false;
                    if (!metric_supported(chip, avail.data(), m, &ok)) return g_exit;
                    std::printf("%-14s %-80s %s\n", k.kind, m, ok ? "supported" : "NOT supported");
                }
        s.host = host_init(chip, avail.data());
        if (!s.host) return g_exit;
        list_base_metrics(s.host);
        return kExitOk;
    }

    // Pick the first accepted candidate per requested kind.
    std::string dropped_reason[kNumKinds];
    const Candidate* chosen[kNumKinds] = {};
    for (size_t k = 0; k < kNumKinds; ++k) {
        if (!args.kinds[k]) continue;
        for (const Candidate& c : kKinds[k].candidates) {
            if (!c.metrics[0]) continue;
            bool all = true;
            for (const char* m : c.metrics) {
                if (!m) continue;
                bool ok = false;
                if (!metric_supported(chip, avail.data(), m, &ok)) return g_exit;
                all = all && ok;
            }
            if (all) {
                chosen[k] = &c;
                break;
            }
        }
        if (!chosen[k]) dropped_reason[k] = std::string("not supported on ") + chip;
    }

    // PM sampling needs one pass: drop kinds in kDropOrder until the rest fit.
    std::vector<const char*> names;
    std::vector<Active> active;
    std::vector<uint8_t> config;
    size_t next_drop = 0;
    for (;;) {
        names.clear();
        active.clear();
        for (size_t k = 0; k < kNumKinds; ++k) {
            if (!chosen[k]) continue;
            Active a{k, {}};
            for (const char* m : chosen[k]->metrics) {
                if (!m) continue;
                a.idx.push_back(names.size());
                names.push_back(m);
            }
            active.push_back(a);
        }
        if (names.empty()) break;
        host_free(s.host);
        s.host = host_init(chip, avail.data());
        if (!s.host) return g_exit;
        if (!check(host_add(s.host, names), "cuptiProfilerHostConfigAddMetrics")) return g_exit;
        if (!host_config(s.host, config)) return g_exit;
        size_t passes = num_passes(config);
        if (passes == 0) return g_exit;
        if (passes == 1) break;
        // Drop the next kind in order that is still chosen.
        while (next_drop < kNumKinds && !chosen[kind_index(kDropOrder[next_drop])]) ++next_drop;
        if (next_drop >= kNumKinds) break;  // unreachable: names was not empty
        int k = kind_index(kDropOrder[next_drop]);
        chosen[k] = nullptr;
        dropped_reason[k] = "needs " + std::to_string(passes) + " passes";
    }
    if (active.empty()) {
        std::fprintf(stderr, "gso-pmsample: no counter kind is supported on %s\n", chip);
        for (size_t k = 0; k < kNumKinds; ++k)
            if (!dropped_reason[k].empty())
                std::fprintf(stderr, "  %s: %s\n", kKinds[k].kind, dropped_reason[k].c_str());
        return kExitNoPmSampling;
    }

    CUpti_PmSampling_Enable_Params en = {CUpti_PmSampling_Enable_Params_STRUCT_SIZE};
    en.deviceIndex = static_cast<size_t>(ordinal);
    if (!check(cuptiPmSamplingEnable(&en), "cuptiPmSamplingEnable", true)) return g_exit;
    s.pm = en.pPmSamplingObject;

    CUpti_PmSampling_SetConfig_Params sc = {CUpti_PmSampling_SetConfig_Params_STRUCT_SIZE};
    sc.pPmSamplingObject = s.pm;
    sc.configSize = config.size();
    sc.pConfig = config.data();
    sc.hardwareBufferSize = kHwBufferBytes;
    sc.samplingInterval = kSampleNs;
    sc.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
    set_keep_latest(sc, 0);  // only where this CUPTI has the field (not in 12.6)
    const char* trigger = "time";
    if (cuptiPmSamplingSetConfig(&sc) != CUPTI_SUCCESS) {
        // Time trigger refused (e.g. GA10B, Turing, GA100): count sys clock cycles instead.
        uint64_t hz = sysclk_hz();
        sc.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_SYSCLK_INTERVAL;
        sc.samplingInterval = hz ? hz / 10 : kFallbackSysclkCycles;
        if (!check(cuptiPmSamplingSetConfig(&sc), "cuptiPmSamplingSetConfig", true))
            return g_exit;
        trigger = "sysclk";
    }

    CUpti_PmSampling_GetCounterDataSize_Params ds = {
        CUpti_PmSampling_GetCounterDataSize_Params_STRUCT_SIZE};
    ds.pPmSamplingObject = s.pm;
    ds.pMetricNames = names.data();
    ds.numMetrics = names.size();
    ds.maxSamples = kMaxSamplesPerImage;
    if (!check(cuptiPmSamplingGetCounterDataSize(&ds), "PmSamplingGetCounterDataSize", true))
        return g_exit;
    std::vector<uint8_t> data(ds.counterDataSize);
    auto init_data = [&]() {
        CUpti_PmSampling_CounterDataImage_Initialize_Params ci = {
            CUpti_PmSampling_CounterDataImage_Initialize_Params_STRUCT_SIZE};
        ci.pPmSamplingObject = s.pm;
        ci.counterDataSize = data.size();
        ci.pCounterData = data.data();
        return check(cuptiPmSamplingCounterDataImageInitialize(&ci),
                     "PmSamplingCounterDataImageInitialize", true);
    };
    if (!init_data()) return g_exit;

    CUpti_PmSampling_Start_Params st = {CUpti_PmSampling_Start_Params_STRUCT_SIZE};
    st.pPmSamplingObject = s.pm;
    if (!check(cuptiPmSamplingStart(&st), "cuptiPmSamplingStart", true)) return g_exit;
    s.started = true;

    std::string head = "# gso-pmsample 1 chip=" + std::string(chip) +
                       " device=" + std::to_string(ordinal) + " trigger=" + trigger + "\n# fields";
    for (const Active& a : active) head += std::string(" ") + kKinds[a.kind].kind;
    head += "\n";
    for (size_t k = 0; k < kNumKinds; ++k)
        if (args.kinds[k] && !dropped_reason[k].empty())
            head += std::string("# dropped ") + kKinds[k].kind + ": " + dropped_reason[k] + "\n";
    std::fputs(head.c_str(), stdout);
    if (std::fflush(stdout) != 0) return kExitOk;  // nobody is reading

    if (args.seconds == 0) std::thread(stdin_watch).detach();

    using clock = std::chrono::steady_clock;
    const auto interval = std::chrono::milliseconds(args.interval_ms);
    const auto t0 = clock::now();
    const auto end = args.seconds > 0 ? t0 + std::chrono::seconds(args.seconds) : clock::time_point::max();
    auto next = t0 + interval;
    std::vector<double> values(names.size());
    bool warned_overflow = false;
    int code = kExitOk;

    while (!g_stop.load()) {
        const auto target = next < end ? next : end;
        while (!g_stop.load() && clock::now() < target)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (g_stop.load()) break;
        if (clock::now() >= next) {
            std::vector<double> sum(active.size(), 0.0);
            std::vector<size_t> cnt(active.size(), 0);
            bool failed = false;
            for (;;) {  // decode until the hardware buffer is drained
                CUpti_PmSampling_DecodeData_Params dd = {
                    CUpti_PmSampling_DecodeData_Params_STRUCT_SIZE};
                dd.pPmSamplingObject = s.pm;
                dd.pCounterDataImage = data.data();
                dd.counterDataImageSize = data.size();
                if (!check(cuptiPmSamplingDecodeData(&dd), "PmSamplingDecodeData", true)) {
                    failed = true;
                    break;
                }
                if (dd.overflow && !warned_overflow) {
                    std::fprintf(stderr, "gso-pmsample: hardware buffer overflow, samples lost\n");
                    warned_overflow = true;
                }
                CUpti_PmSampling_GetCounterDataInfo_Params info = {
                    CUpti_PmSampling_GetCounterDataInfo_Params_STRUCT_SIZE};
                info.pCounterDataImage = data.data();
                info.counterDataImageSize = data.size();
                if (!check(cuptiPmSamplingGetCounterDataInfo(&info), "PmSamplingGetCounterDataInfo",
                           true)) {
                    failed = true;
                    break;
                }
                for (size_t i = 0; i < info.numCompletedSamples && !failed; ++i) {
                    CUpti_Profiler_Host_EvaluateToGpuValues_Params ev = {
                        CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
                    ev.pHostObject = s.host;
                    ev.pCounterDataImage = data.data();
                    ev.counterDataImageSize = data.size();
                    ev.rangeIndex = i;
                    ev.ppMetricNames = names.data();
                    ev.numMetrics = names.size();
                    ev.pMetricValues = values.data();
                    if (!check(cuptiProfilerHostEvaluateToGpuValues(&ev), "EvaluateToGpuValues")) {
                        failed = true;
                        break;
                    }
                    for (size_t a = 0; a < active.size(); ++a) {
                        double v = 0.0;
                        for (size_t m : active[a].idx) v += values[m];
                        if (std::isfinite(v)) {
                            sum[a] += v;
                            ++cnt[a];
                        }
                    }
                }
                if (failed || !init_data()) {
                    failed = true;
                    break;
                }
                if (dd.decodeStopReason != CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNTER_DATA_FULL)
                    break;
            }
            if (failed) {
                code = g_exit;
                break;
            }
            std::string row = "GPU " + std::to_string(ordinal);
            for (size_t a = 0; a < active.size(); ++a) {
                char buf[32];
                if (cnt[a])
                    std::snprintf(buf, sizeof buf, " %.1f", sum[a] / static_cast<double>(cnt[a]));
                else
                    std::snprintf(buf, sizeof buf, " N/A");
                row += buf;
            }
            row += "\n";
            std::fputs(row.c_str(), stdout);
            if (std::fflush(stdout) != 0) break;  // the reader went away
            next += interval;
        }
        if (clock::now() >= end) break;
    }
    return code;  // Session stops, disables and deinitializes
}
