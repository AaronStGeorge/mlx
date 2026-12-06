#pragma once

#include <cstddef>
#include <cstdint>
#include <hrx_runtime_cxx.h>
#include <initializer_list>

#include "mlx/event.h"

namespace mlx::core {
class array;
}

namespace mlx::core::hrx {

bool available();

// An allocation owns the HRX buffer and its persistent CPU mapping.
void* allocate(size_t bytes);
void release(void* allocation);
void* mapped(void* allocation);
size_t size(void* allocation);

void new_stream(Stream s, bool thread_unsafe);
void finalize(Stream s);
void synchronize(Stream s);
void clear_streams();

// Dispatch a 1D grid. Each binding starts at the view's byte offset and
// extends through its allocation. Constants are the kernel's 32-bit words.
void dispatch(
    Stream s,
    const char* name,
    uint32_t groups,
    uint32_t width,
    std::initializer_list<const array*> arrays,
    std::initializer_list<uint32_t> constants = {});
void add(Stream s, const array& a, const array& b, const array& out);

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
