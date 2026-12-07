// Copyright © 2023-2026 Apple Inc.

#include <algorithm>
#include <mutex>

#include "mlx/allocator.h"
#include "mlx/backend/common/buffer_cache.h"
#include "mlx/backend/hrx/runtime.h"
#include "mlx/memory.h"
#include "mlx/stream.h"

#ifdef __APPLE__
#include "mlx/backend/no_gpu/apple_memory.h"
#elif defined(__linux__)
#include "mlx/backend/no_gpu/linux_memory.h"
#else
size_t get_memory_size() {
  return 0;
}
#endif

namespace mlx::core {

namespace {

#ifndef MLX_HRX_ONLY
void* host_allocate(size_t size) {
  auto ptr = static_cast<size_t*>(std::malloc(size + sizeof(size_t)));
  if (ptr) {
    *ptr = size;
  }
  return ptr;
}

size_t host_size(void* ptr) {
  return ptr ? *static_cast<size_t*>(ptr) : 0;
}

void* host_data(void* ptr) {
  return ptr ? static_cast<size_t*>(ptr) + 1 : nullptr;
}

#endif

struct BufferStorage {
  void* (*allocate)(size_t);
  void (*release)(void*);
  size_t (*size)(void*);
  void* (*data)(void*);
};

const BufferStorage& buffer_storage() {
  // Every buffer in the process, including a CPU output, uses the same storage.
  static constexpr BufferStorage mapped{
      hrx::allocate, hrx::release, hrx::size, hrx::mapped};
#ifdef MLX_HRX_ONLY
  return mapped;
#else
  static constexpr BufferStorage host{
      host_allocate, std::free, host_size, host_data};
  static const auto& storage = hrx::available() ? mapped : host;
  return storage;
#endif
}

} // namespace

namespace allocator {

class HrxAllocator : public Allocator {
 public:
  virtual Buffer malloc(size_t size) override;
  virtual void free(Buffer buffer) override;
  virtual size_t size(Buffer buffer) const override;

  size_t get_active_memory() const {
    std::unique_lock lk(mutex_);
    return active_memory_;
  };
  size_t get_peak_memory() const {
    std::unique_lock lk(mutex_);
    return peak_memory_;
  };
  void reset_peak_memory() {
    std::unique_lock lk(mutex_);
    peak_memory_ = 0;
  };
  size_t get_memory_limit() {
    std::unique_lock lk(mutex_);
    return memory_limit_;
  }
  bool over_memory_limit() const {
    std::unique_lock lk(mutex_);
    return active_memory_ > memory_limit_;
  }
  size_t set_memory_limit(size_t limit) {
    std::unique_lock lk(mutex_);
    std::swap(memory_limit_, limit);
    return limit;
  }

  size_t get_cache_memory() const;
  size_t set_cache_limit(size_t limit);
  void clear_cache();

 private:
  friend HrxAllocator& hrx_allocator();
  HrxAllocator();

  size_t memory_limit_;
  size_t cache_limit_;
  size_t active_memory_{0};
  size_t peak_memory_{0};
  mutable std::mutex mutex_;
  mutable BufferCache<void> buffer_cache_;
};

HrxAllocator::HrxAllocator()
    : memory_limit_(0.8 * get_memory_size()),
      cache_limit_(32UL << 20), // 32 MB default cache limit
      buffer_cache_(4096, buffer_storage().size, buffer_storage().release) {
  if (memory_limit_ == 0) {
    memory_limit_ = 1ULL << 33;
  }
}

Buffer HrxAllocator::malloc(size_t size) {
  std::unique_lock lk(mutex_);
  // Try cache first
  void* cached = buffer_cache_.reuse_from_cache(size);
  if (cached) {
    active_memory_ += buffer_storage().size(cached);
    peak_memory_ = std::max(active_memory_, peak_memory_);
    return Buffer{cached};
  }
  lk.unlock();

  void* ptr = buffer_storage().allocate(size);
  lk.lock();
  active_memory_ += buffer_storage().size(ptr);
  peak_memory_ = std::max(active_memory_, peak_memory_);
  return Buffer{ptr};
}

void HrxAllocator::free(Buffer buffer) {
  auto sz = size(buffer);
  std::unique_lock lk(mutex_);
  active_memory_ -= sz;

  if (sz > 0 && buffer_cache_.cache_size() + sz <= cache_limit_) {
    buffer_cache_.recycle_to_cache(buffer.ptr());
  } else {
    lk.unlock();
    buffer_storage().release(buffer.ptr());
  }
}

size_t HrxAllocator::size(Buffer buffer) const {
  return buffer_storage().size(buffer.ptr());
}

size_t HrxAllocator::get_cache_memory() const {
  std::unique_lock lk(mutex_);
  return buffer_cache_.cache_size();
}

size_t HrxAllocator::set_cache_limit(size_t limit) {
  std::unique_lock lk(mutex_);
  std::swap(cache_limit_, limit);
  if (buffer_cache_.cache_size() > cache_limit_) {
    buffer_cache_.release_cached_buffers(
        buffer_cache_.cache_size() - cache_limit_);
  }
  return limit;
}

void HrxAllocator::clear_cache() {
  std::unique_lock lk(mutex_);
  buffer_cache_.clear();
}

HrxAllocator& hrx_allocator() {
  // The scheduler can release a mapped buffer during process teardown.
  static auto* allocator_ = new HrxAllocator;
  return *allocator_;
}

Allocator& allocator() {
  return hrx_allocator();
}

bool over_memory_limit() {
  return hrx_allocator().over_memory_limit();
}

void* Buffer::raw_ptr() {
  return buffer_storage().data(ptr_);
}

bool can_reuse_alien_buffer(void*) {
  return true;
}

void move_to_device_memory(Buffer, StreamOrDevice s) {}

} // namespace allocator

size_t get_active_memory() {
  return allocator::hrx_allocator().get_active_memory();
}
size_t get_peak_memory() {
  return allocator::hrx_allocator().get_peak_memory();
}
void reset_peak_memory() {
  return allocator::hrx_allocator().reset_peak_memory();
}
size_t set_memory_limit(size_t limit) {
  return allocator::hrx_allocator().set_memory_limit(limit);
}
size_t get_memory_limit() {
  return allocator::hrx_allocator().get_memory_limit();
}

size_t get_cache_memory() {
  return allocator::hrx_allocator().get_cache_memory();
}
size_t set_cache_limit(size_t limit) {
  return allocator::hrx_allocator().set_cache_limit(limit);
}
size_t set_wired_limit(size_t) {
  return 0;
}
void clear_cache() {
  allocator::hrx_allocator().clear_cache();
}

} // namespace mlx::core
