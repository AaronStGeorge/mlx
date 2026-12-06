#include "mlx/backend/hrx/runtime.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

#include "add_gfx1151.h"
#include "mlx/array.h"
#include "mlx/scheduler.h"
#include "model_gfx1151.h"

namespace mlx::core::hrx {
namespace api = ::hrx::runtime;

void check(hrx_status_t status, const char* operation) {
  if (!hrx_status_is_ok(status)) {
    auto message = api::format_status(status);
    hrx_status_ignore(status);
    throw std::runtime_error(std::string("[HRX] ") + operation + ": " + message);
  }
}

namespace {

using Executable = api::hrx_ptr<
    hrx_executable_t,
    hrx_executable_retain,
    hrx_executable_release>;
using NativeEvent =
    api::hrx_ptr<hrx_event_t, hrx_event_retain, hrx_event_release>;

uint32_t dispatch_family(hrx_device_t device) {
  for (uint32_t i = 0; i < hrx_device_queue_family_count(device); ++i) {
    hrx_queue_family_info_t info;
    check(hrx_device_query_queue_family(device, i, &info), "query queue family");
    if (info.supports_acquisition && (info.roles & HRX_QUEUE_ROLE_DISPATCH)) {
      return i;
    }
  }
  throw std::runtime_error("[HRX] The device has no acquirable dispatch queue.");
}

struct Runtime {
  struct Kernel {
    hrx_executable_t module;
    uint32_t ordinal;
    hrx_executable_export_info_t info;
  };

  api::device_group_ptr group;
  hrx_device_t device;
  hrx_allocator_t allocator;
  uint32_t family;
  Executable add_module;
  Executable model_module;
  std::unordered_map<std::string_view, Kernel> kernels;

  Runtime() {
    api::runtime_ptr runtime;
    check(
        hrx_runtime_create(
            nullptr, hrx_host_allocator_system(), runtime.for_output()),
        "create runtime");
    const hrx_device_create_params_t params = {
        .uri = "amdgpu://0", .completion_wait_flags = HRX_WAIT_FLAG_NONE};
    check(hrx_device_group_create(runtime, 1, &params, group.for_output()),
          "open amdgpu://0");
    device = hrx_device_group_get_device(group, 0);
    allocator = hrx_device_allocator(device);
    family = dispatch_family(device);
    load(add_module, add_gfx1151);
    load(model_module, model_gfx1151);
  }

  void load(Executable& module, std::span<const unsigned char> image) {
    check(
        hrx_executable_load_data(
            device, image.data(), image.size(), "amdgpu", "gfx1151",
            module.for_output()),
        "load gfx1151 kernels");
    size_t count;
    check(hrx_executable_export_count(module, &count), "count kernel exports");
    for (uint32_t ordinal = 0; ordinal < count; ++ordinal) {
      hrx_executable_export_info_t info;
      check(hrx_executable_export_info(module, ordinal, &info), "query kernel export");
      kernels.emplace(info.name, Kernel{module.get(), ordinal, info});
    }
  }
};

struct RuntimeState {
  std::optional<Runtime> runtime;
  std::exception_ptr error;

  RuntimeState() {
    try {
      runtime.emplace();
    } catch (const std::runtime_error&) {
      error = std::current_exception();
    }
  }

  Runtime& get() {
    if (error) {
      std::rethrow_exception(error);
    }
    return *runtime;
  }
};

RuntimeState& state() {
  // MLX scheduler threads can still dispatch during static destruction.
  static auto* state = new RuntimeState;
  return *state;
}

struct Allocation {
  api::buffer_ptr buffer;
  void* data;
  size_t bytes;

  explicit Allocation(size_t bytes) : bytes(bytes) {
    const hrx_buffer_params_t params = {
        .type = HRX_MEMORY_TYPE_HOST_LOCAL | HRX_MEMORY_TYPE_HOST_COHERENT |
            HRX_MEMORY_TYPE_DEVICE_VISIBLE,
        .access = HRX_MEMORY_ACCESS_ALL,
        .usage = HRX_BUFFER_USAGE_STORAGE | HRX_BUFFER_USAGE_MAPPING_PERSISTENT,
    };
    check(hrx_allocator_allocate_buffer(
              state().get().allocator, params, bytes, buffer.for_output()),
          "allocate shared buffer");
    check(hrx_buffer_map(buffer, HRX_MAP_READ | HRX_MAP_WRITE, 0, bytes, &data),
          "map shared buffer");
  }

  ~Allocation() {
    hrx_status_ignore(hrx_buffer_unmap(buffer));
  }

  Allocation(const Allocation&) = delete;
  Allocation& operator=(const Allocation&) = delete;
};

struct Submission {
  Stream stream;
  std::shared_ptr<Error> error;
  Event signal;
  NativeEvent completion;
  std::vector<std::shared_ptr<array::Data>> buffers;
  std::vector<Event> waits;
  std::atomic<bool> retired{false};

  // On rejection, observe the accepted prefix even if the completion event
  // itself could not be recorded.
  api::semaphore_ptr accepted;
  uint64_t accepted_value{0};
  std::shared_ptr<std::string> rejection;
  bool signal_on_host{false};

  void retire() {
    if (rejection && !error->valid()) {
      error->set_message(rejection);
    }
    try {
      if (accepted) {
        check(hrx_semaphore_wait(accepted, accepted_value, UINT64_MAX,
                                 HRX_WAIT_FLAG_NONE),
              "wait for accepted GPU work");
      } else {
        check(hrx_event_synchronize(completion, HRX_WAIT_FLAG_NONE),
              "observe GPU completion");
      }
      for (const auto& event : waits) {
        await_publication(event);
        if (!error->valid()) {
          error->store_if_valid(event.load_error());
        }
      }
    } catch (const std::exception& e) {
      if (!error->valid()) {
        error->set_message(std::make_shared<std::string>(e.what()));
      }
    }
    // MLX can recycle a buffer as soon as its last Data owner disappears.
    // Release owners before announcing this batch's completion to MLX.
    buffers.clear();
    waits.clear();
    if (signal.valid()) {
      publish(signal, error, signal_on_host);
    }
    retired.store(true);
    retired.notify_all();
    scheduler::notify_task_completion(stream);
  }
};

struct DispatchStream {
  Stream mlx_stream;
  std::shared_ptr<Error> error = std::make_shared<Error>();
  std::vector<std::shared_ptr<array::Data>> buffers;
  int pending_dispatches = 0;
  std::vector<Event> waits;
  std::shared_ptr<Submission> last;
  api::stream_ptr native;

  explicit DispatchStream(Stream s) : mlx_stream(s) {
    auto& runtime = state().get();
    api::queue_ptr queue;
    check(hrx_queue_acquire(
              runtime.device, runtime.family, nullptr, queue.for_output()),
          "acquire dispatch queue");
    check(hrx_stream_create(queue, 0, native.for_output()),
          "create dispatch stream");
  }

  ~DispatchStream() {
    // Final HRX release joins any commands still recording while their MLX
    // owners are live. Submitted batches retire independently of this object.
    native.reset();
    if (last) {
      last->retired.wait(false);
    }
  }

  // Publish the MLX value and the next producer position together. This keeps
  // successive fence updates ordered even on an out-of-order native queue.
  void signal_timeline(hrx_timeline_point_t point) {
    hrx_timeline_point_t tail;
    check(hrx_stream_get_timeline_position(native, &tail),
          "get producer position");
    const hrx_semaphore_list_t before{
        &tail.semaphore, &tail.value, tail.value ? 1u : 0u};
    hrx_semaphore_t semaphores[] = {tail.semaphore, point.semaphore};
    uint64_t values[] = {tail.value + 1, point.value};
    const hrx_semaphore_list_t after{semaphores, values, 2};
    check(hrx_queue_barrier(
              hrx_stream_get_queue(native), &before, &after, nullptr),
          "signal GPU timeline");
    check(hrx_stream_advance_timeline(native, &tail.value),
          "advance producer position");
  }

  void submit(Event signal = {}, hrx_timeline_point_t point = {}) {
    if (!pending_dispatches && waits.empty() && !signal.valid()) {
      return;
    }
    auto batch = std::make_shared<Submission>(mlx_stream, error, std::move(signal));
    bool signaled = false;
    try {
      check(hrx_event_create(state().get().device, HRX_EVENT_FLAG_DISABLE_TIMING,
                             batch->completion.for_output()),
            "create completion event");
      check(hrx_stream_flush(native), "submit GPU work");
      if (batch->signal.valid()) {
        signal_timeline(point);
        signaled = true;
      }
      check(hrx_event_record(batch->completion, native), "record GPU completion");
    } catch (const std::runtime_error& e) {
      // A failed event must still retire: other streams may already be waiting
      // on it, and throwing out of eval's signal loop abandons their events.
      batch->rejection = std::make_shared<std::string>(e.what());
      batch->signal_on_host = batch->signal.valid() && !signaled;
      hrx_status_ignore(hrx_stream_flush(native));
      hrx_timeline_point_t tail;
      check(hrx_stream_get_timeline_position(native, &tail),
            "capture accepted GPU work");
      batch->accepted = api::semaphore_ptr::borrow(tail.semaphore);
      batch->accepted_value = tail.value;
    }
    buffers.swap(batch->buffers);
    pending_dispatches = 0;
    waits.swap(batch->waits);
    scheduler::notify_new_task(mlx_stream);
    try {
      scheduler::enqueue(mlx_stream, [batch] { batch->retire(); });
    } catch (const std::exception& e) {
      if (last) {
        last->retired.wait(false);
      }
      if (!batch->rejection) {
        batch->rejection = std::make_shared<std::string>(e.what());
      }
      batch->retire();
    }
    last = std::move(batch);
  }

  void dispatch(
      const Runtime::Kernel& kernel,
      uint32_t groups,
      uint32_t width,
      std::initializer_list<const array*> arrays,
      std::initializer_list<uint32_t> constants,
      size_t relative_offset = 0,
      std::optional<size_t> length = {}) {
    SmallVector<hrx_buffer_ref_t, 4> bindings(arrays.size());
    const size_t first_owner = buffers.size();
    buffers.resize(first_owner + arrays.size());
    size_t i = 0;
    for (auto* arr : arrays) {
      auto* allocation = static_cast<Allocation*>(arr->buffer().ptr());
      const size_t offset = arr->offset() + relative_offset;
      bindings[i] = {allocation->buffer.get(), offset,
                     length.value_or(allocation->bytes - offset)};
      buffers[first_owner + i] = arr->data_shared_ptr();
      ++i;
    }
    const hrx_dispatch_config_t config = {{groups, 1, 1}, {width, 1, 1}, 0};
    auto status = hrx_stream_dispatch(
        native, kernel.module, kernel.ordinal, &config,
        constants.begin(), constants.size() * sizeof(uint32_t), bindings.data(),
        bindings.size(), HRX_DISPATCH_FLAG_NONE);
    if (!hrx_status_is_ok(status)) {
      buffers.resize(first_owner);
      check(status, kernel.info.name);
    }
    if (++pending_dispatches >= env::max_ops_per_buffer(32) ||
        allocator::over_memory_limit()) {
      submit();
    }
  }
};

using Streams = std::unordered_map<int, std::shared_ptr<DispatchStream>>;

Streams& local_streams() {
  static thread_local Streams streams;
  return streams;
}

struct SharedStreams {
  std::shared_mutex mutex;
  Streams streams;
};

SharedStreams& shared_streams() {
  static auto* shared = new SharedStreams;
  return *shared;
}

std::shared_ptr<DispatchStream> get_stream(Stream s) {
  auto& local = local_streams();
  if (auto it = local.find(s.index); it != local.end()) {
    return it->second;
  }
  auto& shared = shared_streams();
  std::shared_lock lock(shared.mutex);
  if (auto it = shared.streams.find(s.index); it != shared.streams.end()) {
    return it->second;
  }
  throw std::runtime_error("There is no Stream(gpu, " + std::to_string(s.index) +
                           ") in current thread.");
}

} // namespace

bool available() {
  return state().runtime.has_value();
}

void* allocate(size_t bytes) {
  return bytes ? new Allocation(bytes) : nullptr;
}

void release(void* allocation) {
  delete static_cast<Allocation*>(allocation);
}

void* mapped(void* allocation) {
  return allocation ? static_cast<Allocation*>(allocation)->data : nullptr;
}

size_t size(void* allocation) {
  return allocation ? static_cast<Allocation*>(allocation)->bytes : 0;
}

api::semaphore_ptr make_semaphore() {
  api::semaphore_ptr semaphore;
  check(hrx_semaphore_create(state().get().device, 0, semaphore.for_output()),
        "create event timeline");
  return semaphore;
}

void new_stream(Stream s, bool thread_unsafe) {
  if (s.device.index != 0 || !available()) {
    throw std::invalid_argument("[new_stream] HRX device is unavailable.");
  }
  auto stream = std::make_shared<DispatchStream>(s);
  if (thread_unsafe) {
    auto& shared = shared_streams();
    std::lock_guard lock(shared.mutex);
    shared.streams.emplace(s.index, std::move(stream));
  } else {
    local_streams().emplace(s.index, std::move(stream));
  }
}

void finalize(Stream s) {
  get_stream(s)->submit();
}

void synchronize(Stream s) {
  auto stream = get_stream(s);
  stream->submit();
  check(hrx_stream_synchronize(stream->native, HRX_WAIT_FLAG_NONE),
        "synchronize GPU stream");
  if (stream->last) {
    stream->last->retired.wait(false);
  }
  stream->error->check();
}

void clear_streams() {
  local_streams().clear();
  if (is_main_thread()) {
    Streams removed;
    auto& shared = shared_streams();
    std::lock_guard lock(shared.mutex);
    removed.swap(shared.streams);
  }
}

void wait_on(Stream s, hrx_timeline_point_t point, Event event) {
  auto stream = get_stream(s);
  stream->submit();
  stream->waits.push_back(std::move(event));
  try {
    check(hrx_stream_wait_on(stream->native, point), "wait on producer timeline");
  } catch (...) {
    stream->waits.pop_back();
    throw;
  }
}

void signal(Stream s, hrx_timeline_point_t point, Event event) {
  get_stream(s)->submit(std::move(event), point);
}

void dispatch(
    Stream s,
    const char* name,
    uint32_t groups,
    uint32_t width,
    std::initializer_list<const array*> arrays,
    std::initializer_list<uint32_t> constants) {
  if (groups) {
    get_stream(s)->dispatch(
        state().get().kernels.at(name), groups, width, arrays, constants);
  }
}

void add(Stream s, const array& a, const array& b, const array& out) {
  size_t count = out.size();
  if (!count) {
    return;
  }
  const auto& kernel = state().get().kernels.at("add_f32");
  const auto width = kernel.info.workgroup_size[0];
  auto stream = get_stream(s);
  // Each grid and its element count must fit the kernel's 32-bit index.
  const size_t max_chunk = std::numeric_limits<int32_t>::max() / width * width;
  size_t offset = 0;
  while (count) {
    const auto n = static_cast<uint32_t>(std::min(count, max_chunk));
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    stream->dispatch(
        kernel, (n + width - 1) / width, width, {&a, &b, &out}, {n}, offset, bytes);
    offset += bytes;
    count -= n;
  }
}

} // namespace mlx::core::hrx
