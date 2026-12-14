// Throwaway spike: can CUPTI PM sampling read GPU-wide SM and Tensor Core activity
// on a Jetson Orin, including work from OTHER processes?
//
// Build: ./build.sh     Run: sudo ./pm_probe [seconds] [--list]
//
// Prints, once per second, the average of ~10 hardware samples (100 ms each) for every
// candidate metric the chip accepts. Not part of gso; delete after the experiment.

#include <cuda.h>
#include <cupti_pmsampling.h>
#include <cupti_profiler_host.h>
#include <cupti_profiler_target.h>
#include <cupti_result.h>
#include <cupti_target.h>
#include <cupti_version.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <vector>

namespace {

volatile std::sig_atomic_t g_stop = 0;
void on_sigint(int) { g_stop = 1; }

struct Candidate {
    const char* name;
    const char* label;
};

// Names follow Nsight Compute / DCGM conventions; the probe reports which ones this chip takes.
const Candidate kCandidates[] = {
    {"gr__cycles_active.avg.pct_of_peak_sustained_elapsed", "GR active"},
    {"sm__cycles_active.avg.pct_of_peak_sustained_elapsed", "SM active"},
    {"sm__warps_active.avg.pct_of_peak_sustained_elapsed", "SM occupancy"},
    {"sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed", "Tensor HMMA"},
    {"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed", "Tensor all"},
    {"sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed", "FMA pipe"},
    {"sm__throughput.avg.pct_of_peak_sustained_elapsed", "SM throughput"},
    {"dram__throughput.avg.pct_of_peak_sustained_elapsed", "DRAM throughput"},
};

const char* cupti_err(CUptiResult r) {
    const char* s = nullptr;
    cuptiGetResultString(r, &s);
    return s ? s : "unknown";
}

bool check(CUptiResult r, const char* what) {
    if (r == CUPTI_SUCCESS) return true;
    std::fprintf(stderr, "FAIL %s: %s (%d)\n", what, cupti_err(r), static_cast<int>(r));
    if (r == CUPTI_ERROR_INSUFFICIENT_PRIVILEGES)
        std::fprintf(stderr, "  -> counters need root here: run with sudo\n");
    return false;
}

bool check_cu(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return true;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    std::fprintf(stderr, "FAIL %s: %s (%d)\n", what, s ? s : "unknown", static_cast<int>(r));
    return false;
}

std::string now_hms() {
    std::time_t t = std::time(nullptr);
    char buf[16];
    std::strftime(buf, sizeof buf, "%H:%M:%S", std::localtime(&t));
    return buf;
}

// hwBufferAppendMode exists only in newer CUPTI (absent in CUDA 12.6); set it when present.
template <typename P>
auto set_keep_latest(P& p, int) -> decltype(p.hwBufferAppendMode, void()) {
    p.hwBufferAppendMode = static_cast<decltype(p.hwBufferAppendMode)>(1);  // KEEP_LATEST
}
template <typename P>
void set_keep_latest(P&, long) {}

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
    CUpti_Profiler_Host_Deinitialize_Params p = {CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
    p.pHostObject = h;
    cuptiProfilerHostDeinitialize(&p);
}

bool host_add(CUpti_Profiler_Host_Object* h, std::vector<const char*>& names) {
    CUpti_Profiler_Host_ConfigAddMetrics_Params p = {CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
    p.pHostObject = h;
    p.ppMetricNames = names.data();
    p.numMetrics = names.size();
    return cuptiProfilerHostConfigAddMetrics(&p) == CUPTI_SUCCESS;
}

bool host_config(CUpti_Profiler_Host_Object* h, std::vector<uint8_t>& image) {
    CUpti_Profiler_Host_GetConfigImageSize_Params s = {CUpti_Profiler_Host_GetConfigImageSize_Params_STRUCT_SIZE};
    s.pHostObject = h;
    if (!check(cuptiProfilerHostGetConfigImageSize(&s), "GetConfigImageSize")) return false;
    image.assign(s.configImageSize, 0);
    CUpti_Profiler_Host_GetConfigImage_Params g = {CUpti_Profiler_Host_GetConfigImage_Params_STRUCT_SIZE};
    g.pHostObject = h;
    g.configImageSize = image.size();
    g.pConfigImage = image.data();
    return check(cuptiProfilerHostGetConfigImage(&g), "GetConfigImage");
}

size_t num_passes(std::vector<uint8_t>& image) {
    CUpti_Profiler_Host_GetNumOfPasses_Params p = {CUpti_Profiler_Host_GetNumOfPasses_Params_STRUCT_SIZE};
    p.configImageSize = image.size();
    p.pConfigImage = image.data();
    if (!check(cuptiProfilerHostGetNumOfPasses(&p), "GetNumOfPasses")) return 0;
    return p.numOfPasses;
}

void list_metrics(CUpti_Profiler_Host_Object* h) {
    const CUpti_MetricType types[] = {CUPTI_METRIC_TYPE_COUNTER, CUPTI_METRIC_TYPE_RATIO,
                                      CUPTI_METRIC_TYPE_THROUGHPUT};
    const char* keys[] = {"tensor", "sm__cycles", "sm__warps", "gr__cycles", "dram", "pipe", "throughput"};
    for (CUpti_MetricType t : types) {
        CUpti_Profiler_Host_GetBaseMetrics_Params p = {CUpti_Profiler_Host_GetBaseMetrics_Params_STRUCT_SIZE};
        p.pHostObject = h;
        p.metricType = t;
        if (!check(cuptiProfilerHostGetBaseMetrics(&p), "GetBaseMetrics")) continue;
        std::printf("base metrics, type %d: %zu total, matching:\n", static_cast<int>(t), p.numMetrics);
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

}  // namespace

int main(int argc, char** argv) {
    int seconds = 30;
    bool list = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--list") == 0) list = true;
        else seconds = std::atoi(argv[i]);
    }
    if (seconds <= 0) seconds = 30;
    std::signal(SIGINT, on_sigint);

    uint32_t ver = 0;
    cuptiGetVersion(&ver);
    std::printf("CUPTI API version %u (built against %d)\n", ver, CUPTI_API_VERSION);

    // A context on device 0 so CUPTI can talk to the GPU; it runs no kernels itself.
    CUdevice dev;
    CUcontext ctx;
    if (!check_cu(cuInit(0), "cuInit") || !check_cu(cuDeviceGet(&dev, 0), "cuDeviceGet") ||
        !check_cu(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain") ||
        !check_cu(cuCtxSetCurrent(ctx), "cuCtxSetCurrent"))
        return 1;
    char devname[128] = {0};
    cuDeviceGetName(devname, sizeof devname, dev);
    std::printf("device 0: %s\n", devname);

    CUpti_Profiler_Initialize_Params pi = {CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    if (!check(cuptiProfilerInitialize(&pi), "cuptiProfilerInitialize")) return 1;

    CUpti_Device_GetChipName_Params cn = {CUpti_Device_GetChipName_Params_STRUCT_SIZE};
    cn.deviceIndex = 0;
    if (!check(cuptiDeviceGetChipName(&cn), "cuptiDeviceGetChipName")) return 1;
    std::printf("chip: %s\n", cn.pChipName);

    CUpti_PmSampling_GetCounterAvailability_Params av = {CUpti_PmSampling_GetCounterAvailability_Params_STRUCT_SIZE};
    av.deviceIndex = 0;
    if (!check(cuptiPmSamplingGetCounterAvailability(&av), "PmSamplingGetCounterAvailability (size)")) return 1;
    std::vector<uint8_t> avail(av.counterAvailabilityImageSize);
    av.pCounterAvailabilityImage = avail.data();
    if (!check(cuptiPmSamplingGetCounterAvailability(&av), "PmSamplingGetCounterAvailability")) return 1;
    std::printf("counter availability: ok (%zu bytes)\n", avail.size());

    if (list) {
        CUpti_Profiler_Host_Object* h = host_init(cn.pChipName, avail.data());
        if (h) list_metrics(h);
        host_free(h);
    }

    // Which candidates does this chip accept for PM sampling?
    std::vector<const char*> names;
    std::vector<const char*> labels;
    for (const Candidate& c : kCandidates) {
        CUpti_Profiler_Host_Object* h = host_init(cn.pChipName, avail.data());
        if (!h) return 1;
        std::vector<const char*> one = {c.name};
        bool okm = host_add(h, one);
        host_free(h);
        std::printf("metric %-74s %s\n", c.name, okm ? "supported" : "NOT supported");
        if (okm) {
            names.push_back(c.name);
            labels.push_back(c.label);
        }
    }
    if (names.empty()) {
        std::fprintf(stderr, "no candidate metric is supported; try --list\n");
        return 1;
    }

    // PM sampling needs one pass: drop metrics from the end until it fits.
    CUpti_Profiler_Host_Object* host = nullptr;
    std::vector<uint8_t> config;
    while (!names.empty()) {
        host_free(host);
        host = host_init(cn.pChipName, avail.data());
        if (!host || !host_add(host, names) || !host_config(host, config)) return 1;
        size_t passes = num_passes(config);
        if (passes == 1) break;
        std::printf("%zu metrics need %zu passes; dropping %s\n", names.size(), passes, names.back());
        names.pop_back();
        labels.pop_back();
    }
    if (names.empty()) return 1;

    CUpti_PmSampling_Enable_Params en = {CUpti_PmSampling_Enable_Params_STRUCT_SIZE};
    en.deviceIndex = 0;
    if (!check(cuptiPmSamplingEnable(&en), "cuptiPmSamplingEnable")) return 1;
    CUpti_PmSampling_Object* pm = en.pPmSamplingObject;

    const uint64_t kIntervalNs = 100ull * 1000 * 1000;  // 100 ms
    CUpti_PmSampling_SetConfig_Params sc = {CUpti_PmSampling_SetConfig_Params_STRUCT_SIZE};
    sc.pPmSamplingObject = pm;
    sc.configSize = config.size();
    sc.pConfig = config.data();
    sc.hardwareBufferSize = 32ull * 1024 * 1024;
    sc.samplingInterval = kIntervalNs;
    sc.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
    set_keep_latest(sc, 0);  // only where this CUPTI has the field (not in 12.6)
    if (cuptiPmSamplingSetConfig(&sc) == CUPTI_SUCCESS) {
        std::printf("trigger: GPU time, every 100 ms\n");
    } else {
        sc.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_SYSCLK_INTERVAL;
        sc.samplingInterval = 10ull * 1000 * 1000;  // sys clock cycles
        if (!check(cuptiPmSamplingSetConfig(&sc), "cuptiPmSamplingSetConfig")) return 1;
        std::printf("trigger: sys clock, every 10M cycles (time mode refused)\n");
    }

    CUpti_PmSampling_GetCounterDataSize_Params ds = {CUpti_PmSampling_GetCounterDataSize_Params_STRUCT_SIZE};
    ds.pPmSamplingObject = pm;
    ds.pMetricNames = names.data();
    ds.numMetrics = names.size();
    ds.maxSamples = 1000;
    if (!check(cuptiPmSamplingGetCounterDataSize(&ds), "GetCounterDataSize")) return 1;
    std::vector<uint8_t> data(ds.counterDataSize);
    auto init_data = [&]() {
        CUpti_PmSampling_CounterDataImage_Initialize_Params ci = {
            CUpti_PmSampling_CounterDataImage_Initialize_Params_STRUCT_SIZE};
        ci.pPmSamplingObject = pm;
        ci.counterDataSize = data.size();
        ci.pCounterData = data.data();
        return check(cuptiPmSamplingCounterDataImageInitialize(&ci), "CounterDataImageInitialize");
    };
    if (!init_data()) return 1;

    CUpti_PmSampling_Start_Params st = {CUpti_PmSampling_Start_Params_STRUCT_SIZE};
    st.pPmSamplingObject = pm;
    if (!check(cuptiPmSamplingStart(&st), "cuptiPmSamplingStart")) return 1;
    std::printf("sampling for %d s (Ctrl-C stops); values are %% of peak, averaged per second\n", seconds);
    std::printf("%-8s %4s", "time", "n");
    for (const char* l : labels) std::printf(" %15s", l);
    std::printf("\n");

    std::vector<double> values(names.size());
    for (int s = 0; s < seconds && !g_stop; ++s) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        CUpti_PmSampling_DecodeData_Params dd = {CUpti_PmSampling_DecodeData_Params_STRUCT_SIZE};
        dd.pPmSamplingObject = pm;
        dd.pCounterDataImage = data.data();
        dd.counterDataImageSize = data.size();
        if (!check(cuptiPmSamplingDecodeData(&dd), "DecodeData")) break;

        CUpti_PmSampling_GetCounterDataInfo_Params info = {CUpti_PmSampling_GetCounterDataInfo_Params_STRUCT_SIZE};
        info.pCounterDataImage = data.data();
        info.counterDataImageSize = data.size();
        if (!check(cuptiPmSamplingGetCounterDataInfo(&info), "GetCounterDataInfo")) break;

        std::vector<double> sum(names.size(), 0.0);
        size_t n = info.numCompletedSamples;
        for (size_t i = 0; i < n; ++i) {
            CUpti_Profiler_Host_EvaluateToGpuValues_Params ev = {
                CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
            ev.pHostObject = host;
            ev.pCounterDataImage = data.data();
            ev.counterDataImageSize = data.size();
            ev.rangeIndex = i;
            ev.ppMetricNames = names.data();
            ev.numMetrics = names.size();
            ev.pMetricValues = values.data();
            if (!check(cuptiProfilerHostEvaluateToGpuValues(&ev), "EvaluateToGpuValues")) break;
            for (size_t m = 0; m < names.size(); ++m) sum[m] += values[m];
        }
        std::printf("%-8s %4zu", now_hms().c_str(), n);
        for (size_t m = 0; m < names.size(); ++m) {
            if (n) std::printf(" %15.1f", sum[m] / n);
            else std::printf(" %15s", "-");
        }
        std::printf("%s\n", dd.overflow ? "  (hw buffer overflow)" : "");
        std::fflush(stdout);
        if (!init_data()) break;
    }

    CUpti_PmSampling_Stop_Params sp = {CUpti_PmSampling_Stop_Params_STRUCT_SIZE};
    sp.pPmSamplingObject = pm;
    check(cuptiPmSamplingStop(&sp), "cuptiPmSamplingStop");
    CUpti_PmSampling_Disable_Params di = {CUpti_PmSampling_Disable_Params_STRUCT_SIZE};
    di.pPmSamplingObject = pm;
    check(cuptiPmSamplingDisable(&di), "cuptiPmSamplingDisable");
    host_free(host);
    CUpti_Profiler_DeInitialize_Params pd = {CUpti_Profiler_DeInitialize_Params_STRUCT_SIZE};
    cuptiProfilerDeInitialize(&pd);
    cuDevicePrimaryCtxRelease(dev);
    return 0;
}
