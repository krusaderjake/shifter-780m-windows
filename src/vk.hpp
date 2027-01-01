// Minimal Vulkan compute layer: one device, one queue, buffers addressed by
// buffer device address (shaders take 64-bit pointers in push constants, so
// there are no descriptor sets), pipelines compiled from SPIR-V files.
#pragma once

#include <vulkan/vulkan.h>

#include "vk_diag_report.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include "fa_route.hpp"

namespace vk {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void check(VkResult r, const char *what);
uint32_t select_device(const std::vector<VkPhysicalDeviceProperties> &properties,
                       const std::string &device);

// Enumerate all physical Vulkan devices (creates a 1.3 instance). Standalone
// diagnostic path; the engine's Gpu keeps its own init. The instance stays live
// in the returned inventory so the caller can gather device properties, then
// destroy it when done.
struct VkDeviceInventory {
  std::vector<VkPhysicalDevice> devices;
  VkInstance instance = VK_NULL_HANDLE;
};
VkDeviceInventory enumerate_vulkan_devices();

struct Buffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceAddress address = 0;
  std::size_t size = 0;
  void *map = nullptr; // host-visible buffers only
  bool sparse = false;
  uint32_t sparseMemType = 0;
  uint32_t sparseTypeBits = 0;  // memoryTypeBits of the sparse resource (for GTT fallback)
  VkDeviceSize sparseAlign = 0;
  std::size_t sparseCommitted = 0;
  std::vector<VkDeviceMemory> sparseSlabs;
  std::vector<std::pair<uint64_t, uint64_t>> sparseRanges;  // per slab: [oldOff, newOff) within each slice
};

struct Pipeline {
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  uint32_t push = 0;
  uint64_t sharedMemory = 0;  // Reflected Shared-variable requirement (bytes).
  std::string name;
};

struct Info {
  std::string name;
  uint64_t deviceLocalBytes = 0, deviceLocalBudget = 0;
  uint64_t hostBytes = 0, hostBudget = 0;
  bool integerDot4x8Accelerated = false;
  bool cooperativeMatrix = false;
  bool sparseBuffer = false;
  uint32_t maxPush = 0;
  uint64_t maxBufferSize = 0, maxMemoryAllocationSize = 0;
  // Max compute workgroup shared memory (VK limit). The dense production
  // attn_fa shaders exceed this on the 780M (32768 B), so the capability-aware
  // FA routing needs it; a zero value means the limit was not reported.
  uint32_t maxComputeSharedMemorySize = 0;
};

// Comprehensive Vulkan device capability inventory. One struct per physical
// device, gathered with a single property query per category (see
// gather_device_caps). The engine's Gpu::info_ (above) is a deliberately narrow
// subset for allocation; DeviceCaps is the full record the diagnostic reports.
// Fields default to "absent" (0 / false / empty) so an unsupported capability is
// never inferred from the device name or vendor ID.
struct DeviceCaps {
  // Identity.
  std::string name;
  uint32_t vendorID = 0, deviceID = 0;
  VkPhysicalDeviceType deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
  uint32_t apiVersion = 0;
  std::string driverName;
  uint32_t driverVersion = 0;
  VkDriverId driverType = VK_DRIVER_ID_MAX_ENUM;

  // Compute queue (the queue family the engine selects).
  bool computeQueue = false;
  uint32_t computeQueueFamily = UINT32_MAX;
  uint32_t queueCount = 0;
  bool queueCompute = false, queueGraphics = false, queueTransfer = false;
  bool timestampValid = false;

  // Memory heaps and types (reliable UMA source; NOT Win32_VideoController).
  struct Heap {
    uint32_t index = 0;
    VkDeviceSize size = 0;
    VkMemoryHeapFlags flags = 0;
    VkDeviceSize memoryLimits = 0;
  };
  struct MemType {
    uint32_t index = 0;
    VkMemoryPropertyFlags properties = 0;
  };
  std::vector<Heap> heaps;
  std::vector<MemType> memoryTypes;
  uint64_t deviceLocalBytes = 0, deviceLocalBudget = 0;
  uint64_t hostBytes = 0, hostBudget = 0;

  // Sparse residency.
  bool sparseBinding = false, sparseResidencyBuffer = false;
  bool sparseResidencyBufferLinear = false, sparseBindingPartialResidency = false;

  // Subgroup size + supported operations (core Vulkan 1.1). subgroupReported is
  // set only when the driver actually returned the size/props structs, so an
  // unsupported device is never inferred as having subgroups from the 32 default.
  uint32_t subgroupSize = 32;
  bool subgroupSizeCustom = false;
  VkSubgroupFeatureFlags subgroupOps = 0;
  bool subgroupReported = false;

  // Cooperative matrix (VK_KHR_cooperative_matrix).
  bool cooperativeMatrix = false;
  uint32_t coopMinSubgroupSize = 0;

  // Integer dot product (VK_EXT_shader_integer_dot_product).
  bool integerDotProduct = false;
  bool integerDot4x8Accelerated = false;

  // Engine-relevant limits (subset of Gpu::info_).
  uint32_t maxPush = 0;
  uint64_t maxBufferSize = 0, maxMemoryAllocationSize = 0;
  uint32_t maxComputeSharedMemorySize = 0;

  // Discovered, fully-enumerable sets.
  std::vector<std::string> extensions;
  std::vector<std::string> features;
};

// Gather the full DeviceCaps for one physical device. One Vulkan query per
// category; every optional query is guarded by extension / API-version presence
// so it never reads a struct the driver does not expose.
void gather_device_caps(VkPhysicalDevice phys, DeviceCaps& out);

// Convert a gathered DeviceCaps (Vulkan-derived) into the vulkan-free
// vkdiag::DeviceReport shape the standalone diagnostic reports.
void diagnose_into(const DeviceCaps& c, vkdiag::DeviceReport& out);

class Gpu {
public:
  explicit Gpu(bool verbose = false, const std::string &device = "");
  ~Gpu();
  Gpu(const Gpu &) = delete;
  Gpu &operator=(const Gpu &) = delete;

  const Info &info() const { return info_; }

  // Device-local (preferred) storage buffer; falls back to host-visible
  // memory when the device-local heap cannot hold it.
  Buffer alloc(std::size_t bytes, const char *what);
  // Device-local memory exportable as a dma-buf (for HSA interop). Throws if
  // the driver lacks VK_EXT_external_memory_dma_buf.
  Buffer alloc_exportable(std::size_t bytes, const char *what);
  int export_fd(const Buffer &b); // new dma-buf fd; caller closes
  bool can_export() const { return canExport_; }
  // Host-visible, host-coherent, persistently mapped (staging and readback).
  Buffer alloc_host(std::size_t bytes, const char *what);
  // Sparse virtual device-local buffer (commits physical pages on demand).
  Buffer alloc_sparse(std::size_t virtualBytes, const char *what);
  void bind_sparse_slices(Buffer &b, uint32_t nSlices, uint64_t sliceStride,
                          uint64_t oldOff, uint64_t newOff, const char *what);
  // Unbind and free the most recent slabs that start at or after keepOff (per-slice offset).
  // Returns the per-slice offset still committed afterwards.
  uint64_t unbind_sparse_tail(Buffer &b, uint32_t nSlices, uint64_t sliceStride, uint64_t keepOff);
  void free(Buffer &b);
  uint64_t allocated() const { return allocated_; }

  // Synchronous copies through a staging ring (blocking).
  void upload(const Buffer &dst, std::size_t offset, const void *src, std::size_t n);
  // Batched upload: pack chunks into the staging buffer and issue ONE submit
  // per flush instead of one per chunk (small-copy loads otherwise pay a full
  // fence round trip per chunk). Call upload_flush() before any GPU work that
  // reads the destinations; host-visible destinations memcpy directly.
  void upload_stage(const Buffer &dst, std::size_t offset, const void *src, std::size_t n);
  // Like upload_stage, but sources the bytes via pread() from a file descriptor
  // (for data that lives in an mmapped file: avoids minor-fault page-in, which
  // benchmarks ~2.4x slower than pread on this machine).
  void upload_stage_fd(int fd, std::size_t fileOff, const Buffer &dst, std::size_t offset, std::size_t n);
  void upload_flush();
  // Accumulated upload_stage/upload_flush times (ns) + flush count, for load profiling.
  // directNs covers copies that bypass staging: host-visible arenas (direct
  // memcpy/pread) and tensors >= one staging slot (chunked upload() streaming).
  void upload_stats(uint64_t &cpuNs, uint64_t &gpuNs, uint64_t &directNs, uint32_t &flushes) const {
    cpuNs = stageCpuNs_; gpuNs = stageGpuNs_; directNs = stageDirectNs_; flushes = stageFlushes_;
  }
  void download(const Buffer &src, std::size_t offset, void *dst, std::size_t n);
  void fill_zero(const Buffer &dst);
  void fill_zero_slices(const Buffer &dst, uint32_t nSlices, uint64_t sliceStride, uint64_t sliceBytes);

  Pipeline pipeline(const std::filesystem::path &spv, uint32_t pushBytes,
                    std::vector<uint32_t> specialization = {});

  // Reflect the Shared-variable requirement (bytes) of a compiled SPIR-V file
  // without creating a pipeline. Used by the capability-aware FA routing to
  // compare the production attn_fa shader against maxComputeSharedMemorySize.
  // Returns an eng::SharedMem tri-state so an unverified reflection (reflected
  // == false) is distinguishable from a verified zero-byte requirement.
  eng::SharedMem shaderSharedMemory(const std::filesystem::path &spv) const;

  // Command recording into the single command buffer.
  void begin();
  void begin_aux();  // start auxiliary cmdbuf (submitted without CPU wait via submit_aux)
  void submit_aux(); // end & submit auxiliary cmdbuf without waiting; pair with begin_cont()
  void begin_cont(); // resume recording in main cmdbuf after submit_aux() (keeps timestamps)
  void dispatch(const Pipeline &p, const void *push, uint32_t gx, uint32_t gy = 1,
                uint32_t gz = 1);
  void dispatch_indirect(const Pipeline &p, const void *push, const Buffer &buf, std::size_t off);
  void barrier(); // compute -> compute/transfer memory barrier
  void host_barrier(); // make shader/transfer writes visible to host reads
  void copy(const Buffer &src, std::size_t so, const Buffer &dst, std::size_t dof, std::size_t n);
  void submit();      // end & submit main cmdbuf with fence_ (caller must call wait())
  void wait();        // wait & reset fence_ after submit()
  void submit_wait();
  // Timestamps (GPU ticks to ns), for profiling: write_ts(i) inside a recording.
  void write_ts(uint32_t index);
  std::vector<double> read_ts(uint32_t count); // nanoseconds since slot 0

  template <class T> void dispatch(const Pipeline &p, const T &push, uint32_t gx,
                                   uint32_t gy = 1, uint32_t gz = 1) {
    // Checked before sizeof(T) != p.push: pipe_[key] default-inserts an empty
    // pipeline (push == 0), so an unavailable pipeline must fail on its own.
    if (p.pipeline == VK_NULL_HANDLE)
      throw Error("attempted dispatch of unavailable pipeline (requires cooperativeMatrix): " +
                  p.name);
    if (sizeof(T) != p.push)
      throw Error("push constant size mismatch for " + p.name);
    dispatch(p, static_cast<const void *>(&push), gx, gy, gz);
  }
  template <class T> void dispatch_indirect(const Pipeline &p, const T &push, const Buffer &buf,
                                            std::size_t off) {
    if (p.pipeline == VK_NULL_HANDLE)
      throw Error("attempted dispatch of unavailable pipeline (requires cooperativeMatrix): " +
                  p.name);
    if (sizeof(T) != p.push)
      throw Error("push constant size mismatch for " + p.name);
    dispatch_indirect(p, static_cast<const void *>(&push), buf, off);
  }

private:
  uint32_t find_memory(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid);
  Buffer make(std::size_t bytes, VkMemoryPropertyFlags props, uint32_t type, const char *what,
              bool exportable = false);
  bool canExport_ = false;
  PFN_vkGetMemoryFdKHR getMemoryFd_ = nullptr;
  bool hasExecProps_ = false;
  bool dumpStats_ = false;
  std::string dumpIsaFilter_;
  PFN_vkGetPipelineExecutablePropertiesKHR getExecProps_ = nullptr;
  PFN_vkGetPipelineExecutableStatisticsKHR getExecStats_ = nullptr;
  PFN_vkGetPipelineExecutableInternalRepresentationsKHR getExecIRs_ = nullptr;
  void dump_pipeline_info(VkPipeline pipe, const std::string &name,
                          const std::vector<uint32_t> &spec) const;

  VkInstance instance_ = VK_NULL_HANDLE;
  VkPhysicalDevice phys_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t family_ = 0;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkCommandBuffer cmdMain_ = VK_NULL_HANDLE;
  VkCommandBuffer cmdAux_ = VK_NULL_HANDLE;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
  VkPipelineLayout layouts_[5] = {}; // by push size bucket
  uint32_t layoutPush_[5] = {16, 32, 64, 128, 256};
  VkQueryPool timestamps_ = VK_NULL_HANDLE;
  double tsPeriod_ = 1.0;
  VkPhysicalDeviceMemoryProperties mem_{};
  Buffer staging_;
  struct StagedCopy { std::size_t stagingOff; Buffer dst; std::size_t dstOff; std::size_t n; };
  std::vector<StagedCopy> staged_;
  std::size_t stagedUsed_ = 0;
  uint64_t stageCpuNs_ = 0, stageGpuNs_ = 0, stageDirectNs_ = 0;
  uint32_t stageFlushes_ = 0;
  bool recording_ = false;
  uint64_t allocated_ = 0;
  Info info_;
  VkPipelineCache pipeCache_ = VK_NULL_HANDLE;
  std::filesystem::path pipeCachePath_;
  std::size_t pipeCacheInitSize_ = 0;
  std::vector<VkPipeline> pipelines_;
  std::vector<VkShaderModule> modules_;
};

} // namespace vk
