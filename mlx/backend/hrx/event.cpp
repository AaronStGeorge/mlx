#include "mlx/backend/hrx/runtime.h"
#include "mlx/scheduler.h"

#include <future>
#include <map>
#include <mutex>

namespace mlx::core {
namespace {

struct EventValue {
  std::atomic<Error*> error{nullptr};
  std::shared_ptr<Error> owner;

  void set_error(std::shared_ptr<Error> cause) {
    owner = std::move(cause);
    error.store(owner.get());
  }
};

struct Timeline {
  ::hrx::runtime::semaphore_ptr semaphore;
  std::atomic<uint64_t> published{0};
  std::mutex mutex;
  std::map<uint64_t, EventValue> values;

  EventValue& at(uint64_t value) {
    std::lock_guard lock(mutex);
    return values[value];
  }

  void publish(uint64_t value) {
    published.store(value);
    published.notify_all();
  }
};

} // namespace

namespace hrx {

void await_publication(const Event& event) {
  auto& published = event.cast<Timeline>().published;
  for (auto seen = published.load(); seen < event.value();
       seen = published.load()) {
    published.wait(seen);
  }
}

void publish(
    Event& event,
    const std::shared_ptr<Error>& stream_error,
    bool signal_on_host) {
  auto& timeline = event.cast<Timeline>();
  auto& point = timeline.at(event.value());
  if (stream_error && stream_error->valid()) {
    point.set_error(stream_error);
  }
  if (signal_on_host && timeline.semaphore) {
    auto signal_status = hrx_semaphore_signal(timeline.semaphore, event.value());
    if (!hrx_status_is_ok(signal_status)) {
      if (!point.error.load()) {
        auto error = std::make_shared<Error>();
        error->set_message(std::make_shared<std::string>(
            "[HRX] signal host timeline: " +
            ::hrx::runtime::format_status(signal_status)));
        point.set_error(std::move(error));
      }
      hrx_status_ignore(signal_status);
      // A rejected signal leaves live device waits on this value. Retry on a
      // healthy timeline, including when an earlier device signal won the race.
      uint64_t current = 0;
      auto status = hrx_semaphore_query(timeline.semaphore, &current);
      if (hrx_status_is_ok(status) && current < event.value()) {
        hrx_status_ignore(hrx_semaphore_signal(timeline.semaphore, event.value()));
      }
      hrx_status_ignore(status);
    }
  }
  timeline.publish(event.value());
}

} // namespace hrx

Event::Event(Stream stream)
    : stream_(stream), event_(std::make_shared<Timeline>()) {
  if (hrx::available()) {
    cast<Timeline>().semaphore = hrx::make_semaphore();
  }
}

void Event::wait() {
  hrx::await_publication(*this);
  check_error();
}

void Event::wait(Stream s) {
  if (s.device == Device::cpu) {
    scheduler::wait_event(s, *this, [](Event& event) {
      hrx::await_publication(event);
    });
  } else {
    hrx::wait_on(s, {cast<Timeline>().semaphore, value()}, *this);
  }
}

void Event::signal(Stream s) {
  auto& timeline = cast<Timeline>();
  // Reserve error storage on the submitting thread, including for a CPU
  // signal that the upstream scheduler may attach an exception to.
  timeline.at(value());
  if (s.device == Device::cpu) {
    try {
      scheduler::signal_event(s, *this, [](Event& event) {
        hrx::publish(event, nullptr, true);
      });
    } catch (const std::runtime_error& e) {
      // Posting on the main thread can consume a previous CPU worker error
      // before enqueueing anything. Post the failed value from another thread
      // so it still follows all earlier CPU writes.
      auto error = std::make_shared<Error>();
      error->set_message(std::make_shared<std::string>(e.what()));
      std::async(std::launch::async, [s, event = *this, error] {
        scheduler::signal_event(s, event, [error](Event& self) {
          hrx::publish(self, error, true);
        });
      }).get();
    }
  } else {
    hrx::signal(s, {timeline.semaphore, value()}, *this);
  }
}

bool Event::is_signaled() const {
  if (cast<Timeline>().published.load() < value()) {
    return false;
  }
  auto* failure = load_error();
  return !failure || !failure->valid();
}

std::atomic<Error*>& Event::error() {
  return cast<Timeline>().at(value()).error;
}

} // namespace mlx::core
