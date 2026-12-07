#include "mlx/backend/hrx/loom_jit.h"

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <vector>

#include <fmt/format.h>

namespace mlx::core::hrx {
namespace {

namespace fs = std::filesystem;

struct BuildDirectory {
  std::string path;

  BuildDirectory()
      : path((fs::temp_directory_path() / "mlx-hrx-XXXXXX").string()) {
    if (!mkdtemp(path.data())) {
      throw std::system_error(
          errno, std::generic_category(), "[HRX] create Loom build directory");
    }
  }

  ~BuildDirectory() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
};

void run_compiler(
    const std::vector<std::string>& args,
    const std::string& log,
    std::string_view root) {
  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (const auto& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }
  argv.push_back(nullptr);

  pid_t pid;
  posix_spawn_file_actions_t actions;
  int err = posix_spawn_file_actions_init(&actions);
  if (!err) {
    err = posix_spawn_file_actions_addopen(
        &actions, STDERR_FILENO, log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (!err) {
      err = posix_spawn_file_actions_adddup2(
          &actions, STDERR_FILENO, STDOUT_FILENO);
    }
    if (!err) {
      err = posix_spawnp(
          &pid, argv.front(), &actions, nullptr, argv.data(), environ);
    }
    posix_spawn_file_actions_destroy(&actions);
  }
  if (err) {
    throw std::system_error(
        err,
        std::generic_category(),
        fmt::format("[HRX] launch {} for Loom root {}", args.front(), root));
  }

  int status;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      throw std::system_error(
          errno, std::generic_category(), "[HRX] wait for loom-compile");
    }
  }
  if (status) {
    std::ifstream diagnostics(log);
    std::ostringstream message;
    message << "[HRX] loom-compile for " << root;
    for (const auto& arg : args) {
      if (arg.starts_with("--config=")) {
        message << ' ' << arg;
      }
    }
    if (WIFSIGNALED(status)) {
      message << " received signal " << WTERMSIG(status);
    } else {
      message << " exited with code " << WEXITSTATUS(status);
    }
    message << '\n' << diagnostics.rdbuf();
    throw std::runtime_error(message.str());
  }
}

} // namespace

Executable compile_loom(
    hrx_device_t device,
    std::string_view target,
    std::string_view source,
    std::string_view root,
    std::span<const LoomConfig> config) {
  const char* compiler = std::getenv("MLX_HRX_LOOM_COMPILE");
  if (!compiler || !*compiler) {
    compiler = MLX_HRX_LOOM_COMPILE;
  }

  BuildDirectory dir;
  auto input = dir.path + "/kernel.loom";
  auto output = dir.path + "/kernel.hsaco";
  std::ofstream file(input);
  file << source;
  file.close();
  if (!file) {
    throw std::runtime_error("[HRX] failed to write Loom source to " + input);
  }

  std::vector<std::string> args{
      compiler,
      input,
      fmt::format("--root={}", root),
      fmt::format("--target=amdgpu:{}", target),
      "--format=amdgpu-hsaco",
      "--output=" + output,
  };
  for (const auto& [key, value] : config) {
    args.push_back(fmt::format("--config={}={}", key, value));
  }
  run_compiler(args, dir.path + "/compiler.log", root);

  std::ifstream artifact(output, std::ios::binary);
  std::string image{std::istreambuf_iterator<char>(artifact), {}};
  if (image.empty()) {
    throw std::runtime_error(
        fmt::format("[HRX] empty Loom artifact for {}", root));
  }
  Executable executable;
  const auto load_operation =
      fmt::format("load executable for Loom root {}", root);
  check(
      hrx_executable_load_data(
          device, image.data(), image.size(), "amdgpu", target.data(),
          executable.for_output()),
      load_operation.c_str());
  return executable;
}

} // namespace mlx::core::hrx
