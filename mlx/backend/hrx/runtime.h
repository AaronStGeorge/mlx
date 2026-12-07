#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <hrx_runtime_cxx.h>
#include <initializer_list>
#include <span>
#include <string>
#include <utility>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/dtype.h"
#include "mlx/event.h"

namespace mlx::core {
class array;
}

namespace mlx::core::hrx {

bool available();
void require_available();
const std::unordered_map<std::string, std::variant<std::string, size_t>>&
device_info();

[[noreturn]] void unsupported(const char* primitive, const array& out);

// An allocation owns the HRX buffer and its persistent CPU mapping.
void* allocate(size_t bytes);
void release(void* allocation);
void* mapped(void* allocation);
size_t size(void* allocation);

void new_stream(Stream s, bool thread_unsafe);
void finalize(Stream s);
void synchronize(Stream s);
void clear_streams();

// Gfx1151 limits grid X to INT32_MAX workitems. Grid-stride kernels can
// cover a uint32_t element count with this power-of-two cap on the launch.
constexpr uint32_t grid_stride_groups(uint32_t count, uint32_t width) {
  constexpr uint32_t max_workitems = 1u << 30;
  return std::min(count / width + (count % width != 0), max_workitems / width);
}

using LoomConfig = std::pair<std::string, int64_t>;

// Each binding starts at its MLX view, plus the optional per-binding offset
// in elements. Constants are the kernel's 32-bit launch arguments.
void dispatch(
    Stream s,
    const char* name,
    uint32_t groups,
    uint32_t width,
    std::initializer_list<const array*> arrays,
    std::initializer_list<uint32_t> constants = {},
    std::initializer_list<size_t> element_offsets = {},
    std::initializer_list<LoomConfig> config = {});

// Resolved exports remain valid for the lifetime of the HRX runtime.
struct Kernel;
const Kernel& resolve_loom(
    const std::string& source,
    const char* entry,
    std::initializer_list<LoomConfig> config = {});
void dispatch_loom(
    Stream s,
    const Kernel& kernel,
    uint32_t groups,
    uint32_t width,
    std::span<const array* const> arrays,
    std::span<const uint32_t> constants = {});

// A reduction binds a contiguous input and allocated contiguous result at
// slots 0 and 1, then private scratch in declaration order.
struct ReductionStep {
  const char* root;
  uint32_t groups;
  uint32_t width;
  std::initializer_list<size_t> bindings;
  std::initializer_list<uint32_t> constants;
  std::initializer_list<LoomConfig> config = {};
};

void dispatch_reduction(
    Stream s,
    const array& row,
    const array& out,
    std::initializer_list<std::pair<int, Dtype>> scratch,
    std::initializer_list<ReductionStep> steps);

void check(hrx_status_t status, const char* operation);
::hrx::runtime::semaphore_ptr make_semaphore();
void wait_on(Stream s, hrx_timeline_point_t point, Event event);
void signal(Stream s, hrx_timeline_point_t point, Event event);

// The native timeline orders device access. MLX stream errors travel with the
// same event value and must be published before a host consumer detaches it.
void await_publication(const Event& event);
void publish(
    Event& event,
    const std::shared_ptr<Error>& stream_error,
    bool signal_on_host);

} // namespace mlx::core::hrx
