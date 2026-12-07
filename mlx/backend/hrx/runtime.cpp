#include "mlx/backend/hrx/runtime.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <map>
#include <mutex>
#include <new>
#include <optional>
#include <shared_mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "hrx_kernels.h"
#include "mlx/array.h"
#include "mlx/backend/hrx/loom_jit.h"
#include "mlx/scheduler.h"

namespace mlx::core::hrx {
namespace api = ::hrx::runtime;

void check(hrx_status_t status, const char* operation) {
  if (!hrx_status_is_ok(status)) {
    auto message = api::format_status(status);
    hrx_status_ignore(status);
    throw std::runtime_error(std::string("[HRX] ") + operation + ": " + message);
  }
}

struct Kernel {
  hrx_executable_t module;
  uint32_t ordinal;
  hrx_executable_export_info_t info;
};

namespace {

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
  static constexpr char target[] = "gfx1151";
  using DeviceInfo =
      std::unordered_map<std::string, std::variant<std::string, size_t>>;

  struct KernelKey {
    bool authored;
    std::string module;
    std::string root;
    std::vector<LoomConfig> config;

    auto operator<=>(const KernelKey&) const = default;
  };

  struct CacheEntry {
    std::once_flag ready;
    Executable executable;
    Kernel kernel;
  };

  api::device_group_ptr group;
  hrx_device_t device;
  hrx_allocator_t allocator;
  uint32_t family;
  DeviceInfo info;
  std::mutex cache_mutex;
  std::map<KernelKey, CacheEntry> cache;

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
    char architecture[64];
    check(hrx_device_get_property(
              device, HRX_DEVICE_PROPERTY_ARCHITECTURE, architecture,
              sizeof(architecture)),
          "query device architecture");
    if (std::string_view(architecture) != target) {
      throw std::runtime_error(
          std::string("[HRX] amdgpu://0 has architecture ") + architecture +
          ", expected " + target + ".");
    }
    char name[256];
    check(
        hrx_device_get_property(device, HRX_DEVICE_PROPERTY_NAME, name, sizeof(name)),
        "query device name");
    uint64_t memory;
    check(hrx_device_get_property(
              device, HRX_DEVICE_PROPERTY_TOTAL_MEMORY, &memory, sizeof(memory)),
          "query device memory");
    info = {
        {"device_name", std::string(name)},
        {"architecture", std::string(architecture)},
        {"memory_size", static_cast<size_t>(memory)}};

    allocator = hrx_device_allocator(device);
    family = dispatch_family(device);
  }

  const Kernel& loom_kernel(
      bool authored,
      std::string_view module,
      std::string_view source,
      std::string_view root,
      const char* export_name,
      std::initializer_list<LoomConfig> config) {
    KernelKey key{authored, std::string(module), std::string(root), config};
    std::sort(key.config.begin(), key.config.end());
    CacheEntry* entry;
    const KernelKey* cached_key;
    {
      std::lock_guard lock(cache_mutex);
      const auto it = cache.try_emplace(std::move(key)).first;
      cached_key = &it->first;
      entry = &it->second;
    }
    std::call_once(entry->ready, [&] {
      auto executable =
          compile_loom(device, target, source, root, cached_key->config);
      uint32_t ordinal;
      check(hrx_executable_lookup_export_by_name(executable, export_name, &ordinal),
            "resolve Loom export");
      hrx_executable_export_info_t info;
      check(hrx_executable_export_info(executable, ordinal, &info),
            "query Loom export");
      entry->kernel = {executable.get(), ordinal, info};
      entry->executable = std::move(executable);
    });
    return entry->kernel;
  }

  const Kernel& authored_kernel(
      const char* name,
      std::initializer_list<LoomConfig> config = {}) {
    for (const auto& entry : detail::authored_sources) {
      if (entry.name == name) {
        return loom_kernel(
            true, entry.module, entry.source, entry.root, name, config);
      }
    }
    throw std::invalid_argument(std::string("[HRX] unknown Loom export ") + name);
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
        .usage = HRX_BUFFER_USAGE_STORAGE | HRX_BUFFER_USAGE_TRANSFER |
            HRX_BUFFER_USAGE_MAPPING_PERSISTENT,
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

hrx_buffer_ref_t buffer_ref(
    const array& arr,
    const char* operation,
    size_t element_offset = 0) {
  auto* allocation = static_cast<Allocation*>(arr.buffer().ptr());
  const auto base = static_cast<size_t>(arr.offset());
  if (!allocation || base > allocation->bytes ||
      element_offset > (allocation->bytes - base) / arr.itemsize()) {
    throw std::invalid_argument(
        std::string("[HRX] buffer offset out of range for ") + operation);
  }
  const size_t offset = base + element_offset * arr.itemsize();
  return {allocation->buffer.get(), offset, allocation->bytes - offset};
}

hrx_dispatch_config_t dispatch_config(uint32_t groups, uint32_t width) {
  return {{groups, 1, 1}, {width, 1, 1}, 0};
}

using ScratchSpecs = SmallVector<std::pair<int, Dtype>, 3>;
using Scratch = SmallVector<array, 3>;
using ReductionArrays = SmallVector<const array*, 5>;

Scratch allocate_scratch(const ScratchSpecs& scratch) {
  Scratch result;
  for (const auto& [count, dtype] : scratch) {
    result.emplace_back(
        allocator::malloc(count * dtype.size()), Shape{count}, dtype);
  }
  return result;
}

ReductionArrays reduction_arrays(
    const array& row,
    const array& out,
    const Scratch& scratch) {
  ReductionArrays arrays{&row, &out};
  for (const auto& value : scratch) {
    arrays.push_back(&value);
  }
  return arrays;
}

struct ReductionDispatch {
  const Kernel* kernel;
  uint32_t groups;
  uint32_t width;
  SmallVector<size_t, 4> bindings;
  SmallVector<uint32_t, 4> constants;

  bool operator==(const ReductionDispatch&) const = default;
};

struct ReductionPlan {
  Dtype row_dtype;
  Dtype out_dtype;
  size_t row_bytes;
  size_t out_bytes;
  ScratchSpecs scratch;
  SmallVector<ReductionDispatch, 3> steps;

  bool operator==(const ReductionPlan&) const = default;
};

using NativeGraph =
    api::hrx_ptr<hrx_graph_t, hrx_graph_retain, hrx_graph_release>;
using NativeGraphExec =
    api::hrx_ptr<hrx_graph_exec_t, hrx_graph_exec_retain, hrx_graph_exec_release>;

struct ReductionGraph {
  ReductionPlan plan;
  array row;
  array out;
  Scratch scratch;
  NativeGraphExec executable;

  ReductionGraph(
      ReductionPlan plan,
      const array& input,
      const array& output,
      hrx_stream_t native)
      : plan(std::move(plan)),
        row(allocator::malloc(input.nbytes()), input.shape(), input.dtype()),
        out(allocator::malloc(output.nbytes()), output.shape(), output.dtype()),
        scratch(allocate_scratch(this->plan.scratch)) {
    NativeGraph graph;
    check(hrx_graph_create(state().get().device, 0, graph.for_output()),
          "create reduction graph");
    auto arrays = reduction_arrays(row, out, scratch);
    hrx_graph_node_t previous{};
    for (const auto& step : this->plan.steps) {
      SmallVector<hrx_buffer_ref_t, 4> bindings;
      for (auto slot : step.bindings) {
        const auto& value = *arrays[slot];
        auto ref = buffer_ref(value, step.kernel->info.name);
        ref.length = value.nbytes();
        bindings.push_back(ref);
      }
      const hrx_graph_kernel_node_attrs_t node{
          .executable = step.kernel->module,
          .export_ordinal = step.kernel->ordinal,
          .config = dispatch_config(step.groups, step.width),
          .constants = step.constants.data(),
          .constants_size = step.constants.size() * sizeof(uint32_t),
          .bindings = bindings.data(),
          .binding_count = bindings.size(),
          .flags = HRX_DISPATCH_FLAG_NONE,
      };
      hrx_graph_node_t current;
      check(hrx_graph_add_kernel_node(
                graph,
                previous ? &previous : nullptr,
                previous ? 1 : 0,
                &node,
                &current),
            "record reduction kernel");
      previous = current;
    }
    check(hrx_graph_instantiate(
              graph, hrx_stream_get_queue(native), 0, executable.for_output()),
          "instantiate reduction graph");
  }
};

struct SubmissionOwners {
  std::vector<std::shared_ptr<array::Data>> buffers;
  std::vector<std::shared_ptr<ReductionGraph>> graphs;
};

class StreamFailure {
 public:
  Error::Message diagnostic(const char* text) const noexcept {
    try {
      return std::make_shared<std::string>(text);
    } catch (const std::bad_alloc&) {
      return fallback_;
    }
  }

  Error::Message record(const char* text) noexcept {
    Error::Message current;
    auto message = diagnostic(text);
    if (terminal_.compare_exchange_strong(current, message)) {
      return message;
    }
    return current;
  }

  Error::Message load() const noexcept {
    return terminal_.load();
  }

  void check() const {
    if (auto message = load()) {
      throw std::runtime_error(*message);
    }
  }

 private:
  std::atomic<Error::Message> terminal_;
  const Error::Message fallback_ =
      std::make_shared<std::string>("[HRX] could not confirm GPU retirement");
};

struct Submission {
  Stream stream;
  std::shared_ptr<Error> error;
  std::shared_ptr<StreamFailure> failure;
  Event signal;
  Error signal_error;
  NativeEvent completion;
  SubmissionOwners owners;
  std::vector<Event> waits;
  std::atomic<bool> retired{false};

  // On rejection, observe the accepted prefix even if the completion event
  // itself could not be recorded.
  api::semaphore_ptr accepted;
  uint64_t accepted_value{0};
  std::shared_ptr<std::string> rejection;
  bool signal_on_host{false};
  std::shared_ptr<Submission> quarantined;

  void retire(const std::shared_ptr<Submission>& self) {
    struct NotifyCompletion {
      Submission& submission;

      ~NotifyCompletion() {
        submission.retired.store(true);
        submission.retired.notify_all();
        scheduler::notify_task_completion(submission.stream);
      }
    } notify{*this};

    if (rejection && !error->valid()) {
      error->set_message(rejection);
    }
    bool completed = false;
    Error::Message terminal;
    try {
      if (accepted) {
        check(hrx_semaphore_wait(accepted, accepted_value, UINT64_MAX,
                                 HRX_WAIT_FLAG_NONE),
              "wait for accepted GPU work");
      } else {
        check(hrx_event_synchronize(completion, HRX_WAIT_FLAG_NONE),
              "observe GPU completion");
      }
      completed = true;
      for (const auto& event : waits) {
        await_publication(event);
        if (!error->valid()) {
          error->store_if_valid(event.load_error());
        }
      }
    } catch (const std::exception& e) {
      if (!completed) {
        terminal = failure->record(e.what());
      } else if (!error->valid()) {
        error->set_message(failure->diagnostic(e.what()));
      }
    }
    // A failed timeline can still have an accepted block in flight. Keep
    // this batch for the rest of the process without allocating here.
    if (!completed && (!owners.buffers.empty() || !owners.graphs.empty())) {
      quarantined = self;
    } else {
      owners = {};
    }
    waits.clear();
    completion.reset();
    accepted.reset();
    if (signal.valid()) {
      auto event = std::move(signal);
      if (!terminal && rejection) {
        terminal = failure->load();
      }
      if (terminal) {
        signal_error.set_message(std::move(terminal));
        publish(event, std::shared_ptr<Error>(self, &signal_error), signal_on_host);
      } else {
        publish(event, error, signal_on_host);
      }
    }
  }
};

struct DispatchStream {
  Stream mlx_stream;
  std::shared_ptr<Error> error = std::make_shared<Error>();
  SubmissionOwners owners;
  std::shared_ptr<ReductionGraph> reduction_graph;
  std::shared_ptr<StreamFailure> failure = std::make_shared<StreamFailure>();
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
    auto batch = std::make_shared<Submission>(
        mlx_stream, error, failure, std::move(signal));
    bool signaled = false;
    batch->rejection = failure->load();
    if (!batch->rejection) {
      try {
        check(
            hrx_event_create(
                state().get().device,
                HRX_EVENT_FLAG_DISABLE_TIMING,
                batch->completion.for_output()),
            "create completion event");
        check(hrx_stream_flush(native), "submit GPU work");
        if (batch->signal.valid()) {
          signal_timeline(point);
          signaled = true;
        }
        check(
            hrx_event_record(batch->completion, native), "record GPU completion");
      } catch (const std::exception& e) {
        batch->rejection = failure->diagnostic(e.what());
      }
    }
    if (batch->rejection) {
      // A failed event must still retire so its host and stream waiters wake.
      batch->signal_on_host = batch->signal.valid() && !signaled;
      hrx_status_ignore(hrx_stream_flush(native));
      hrx_timeline_point_t tail;
      check(hrx_stream_get_timeline_position(native, &tail),
            "capture accepted GPU work");
      batch->accepted = api::semaphore_ptr::borrow(tail.semaphore);
      batch->accepted_value = tail.value;
    }
    std::swap(owners, batch->owners);
    pending_dispatches = 0;
    waits.swap(batch->waits);
    scheduler::notify_new_task(mlx_stream);
    try {
      scheduler::enqueue(mlx_stream, [batch] { batch->retire(batch); });
    } catch (const std::exception& e) {
      if (last) {
        last->retired.wait(false);
      }
      if (!batch->rejection) {
        batch->rejection = failure->diagnostic(e.what());
      }
      batch->retire(batch);
    }
    last = std::move(batch);
  }

  void dispatch(
      const Kernel& kernel,
      uint32_t groups,
      uint32_t width,
      std::span<const array* const> arrays,
      std::span<const uint32_t> constants,
      std::span<const size_t> element_offsets = {}) {
    failure->check();
    SmallVector<hrx_buffer_ref_t, 4> bindings(arrays.size());
    for (size_t i = 0; i < arrays.size(); ++i) {
      bindings[i] = buffer_ref(
          *arrays[i],
          kernel.info.name,
          element_offsets.empty() ? 0 : element_offsets[i]);
    }
    auto& buffers = owners.buffers;
    const size_t first_owner = buffers.size();
    buffers.resize(first_owner + arrays.size());
    for (size_t i = 0; i < arrays.size(); ++i) {
      buffers[first_owner + i] = arrays[i]->data_shared_ptr();
    }
    const auto config = dispatch_config(groups, width);
    auto status = hrx_stream_dispatch(
        native, kernel.module, kernel.ordinal, &config,
        constants.data(), constants.size_bytes(), bindings.data(),
        bindings.size(), HRX_DISPATCH_FLAG_NONE);
    if (!hrx_status_is_ok(status)) {
      buffers.resize(first_owner);
      check(status, kernel.info.name);
    }
    ++pending_dispatches;
    submit_if_full();
  }

  void submit_if_full() {
    if (pending_dispatches >= env::max_ops_per_buffer(32) ||
        allocator::over_memory_limit()) {
      submit();
    }
  }

  void copy_reduction_buffer(const array& src, const array& dst) {
    const auto from = buffer_ref(src, "reduction copy");
    const auto to = buffer_ref(dst, "reduction copy");
    check(
        hrx_stream_copy_buffer_linear(
            native, from.buffer, from.offset, to.buffer, to.offset, src.nbytes()),
        "stage reduction buffer");
    ++pending_dispatches;
  }

  void replay_reduction(const array& row, const array& out) {
    failure->check();
    auto& recording = *reduction_graph;
    // Keep the recording and both external allocations through the last copy.
    owners.graphs.push_back(reduction_graph);
    owners.buffers.push_back(row.data_shared_ptr());
    owners.buffers.push_back(out.data_shared_ptr());
    copy_reduction_buffer(row, recording.row);
    try {
      check(
          hrx_graph_exec_launch(recording.executable, native),
          "launch reduction graph");
    } catch (const std::exception& e) {
      failure->record(e.what());
      throw;
    }
    ++pending_dispatches;
    copy_reduction_buffer(recording.out, out);
    submit_if_full();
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

void require_available() {
  state().get();
}

const std::unordered_map<std::string, std::variant<std::string, size_t>>&
device_info() {
  return state().get().info;
}

void unsupported(const char* primitive, const array& out) {
  std::ostringstream message;
  message << "[HRX] unsupported " << primitive << " for dtype " << out.dtype()
          << " and shape " << out.shape();
  throw std::runtime_error(message.str());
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
  require_available();
  if (s.device.index != 0) {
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
  if (!stream->failure->load()) {
    try {
      check(hrx_stream_wait(stream->native, HRX_WAIT_FLAG_NONE),
            "synchronize GPU stream");
    } catch (const std::exception& e) {
      stream->failure->record(e.what());
    }
  }
  if (stream->last) {
    stream->last->retired.wait(false);
  }
  stream->failure->check();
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
  stream->failure->check();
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
    std::initializer_list<uint32_t> constants,
    std::initializer_list<size_t> element_offsets,
    std::initializer_list<LoomConfig> config) {
  if (groups) {
    get_stream(s)->dispatch(
        state().get().authored_kernel(name, config),
        groups,
        width,
        arrays,
        constants,
        element_offsets);
  }
}

const Kernel& resolve_loom(
    const std::string& source,
    const char* entry,
    std::initializer_list<LoomConfig> config) {
  return state().get().loom_kernel(false, source, source, entry, entry, config);
}

void dispatch_loom(
    Stream s,
    const Kernel& kernel,
    uint32_t groups,
    uint32_t width,
    std::span<const array* const> arrays,
    std::span<const uint32_t> constants) {
  if (groups) {
    get_stream(s)->dispatch(kernel, groups, width, arrays, constants);
  }
}

void dispatch_reduction(
    Stream s,
    const array& row,
    const array& out,
    std::initializer_list<std::pair<int, Dtype>> scratch,
    std::initializer_list<ReductionStep> steps) {
  auto stream = get_stream(s);
  stream->failure->check();
  ReductionPlan plan{
      row.dtype(), out.dtype(), row.nbytes(), out.nbytes(), scratch, {}};
  auto& runtime = state().get();
  for (const auto& step : steps) {
    plan.steps.push_back({
        &runtime.authored_kernel(step.root, step.config),
        step.groups,
        step.width,
        step.bindings,
        step.constants,
    });
  }

  const auto* setting = std::getenv("MLX_HRX_GRAPH_REPLAY");
  const bool replay = setting && std::string_view(setting) == "1";
  if (replay && stream->reduction_graph &&
      stream->reduction_graph->plan == plan) {
    stream->replay_reduction(row, out);
    return;
  }

  auto intermediates = allocate_scratch(plan.scratch);
  auto arrays = reduction_arrays(row, out, intermediates);
  for (const auto& step : plan.steps) {
    SmallVector<const array*, 4> bindings;
    for (auto slot : step.bindings) {
      bindings.push_back(arrays[slot]);
    }
    stream->dispatch(
        *step.kernel, step.groups, step.width, bindings, step.constants);
  }
  if (replay) {
    // The first call with a new plan runs directly and prepares its successor.
    stream->reduction_graph = std::make_shared<ReductionGraph>(
        std::move(plan), row, out, stream->native);
  }
}

} // namespace mlx::core::hrx
