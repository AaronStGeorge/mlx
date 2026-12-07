// Pointwise kernels share a scalar emitter for eager primitives and fusions.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>

#include <fmt/format.h>

#include "mlx/backend/hrx/elementwise.h"
#include "mlx/backend/hrx/runtime.h"
#include "mlx/backend/hrx/unsupported.h"
#include "mlx/primitives.h"

namespace mlx::core {
namespace {

constexpr uint32_t workgroup_size = 256;

constexpr char sigmoid[] = R"(func.def inline @sigmoid(%x: f32) -> (f32) {
  %zero = scalar.constant 0.0 : f32
  %one = scalar.constant 1.0 : f32
  %neg_log2e = scalar.constant -1.4426950408889634 : f32
  %magnitude = scalar.absf %x : f32
  %scaled = scalar.mulf %magnitude, %neg_log2e : f32
  %z = scalar.exp2f<afn> %scaled : f32
  %positive = scalar.cmpf oge, %x, %zero : f32
  %num = scf.select %positive, %one, %z : f32
  %den = scalar.addf %one, %z : f32
  %value = scalar.divf %num, %den : f32
  func.return %value : f32
}
)";

// Loom's AMD power expansion uses log2 and exp2. Restore the sign and
// exceptional values around the magnitude calculation.
constexpr char power[] =
    R"(func.def inline @power(%base: f32, %exp: f32) -> (f32) {
  %zero = scalar.constant 0.0 : f32
  %one = scalar.constant 1.0 : f32
  %half = scalar.constant 0.5 : f32
  %two = scalar.constant 2.0 : f32
  %inf = scalar.constant inf : f32
  %nan = scalar.constant nan : f32
  %zero_bits = scalar.constant 0 : i32
  %abs_base = scalar.absf %base : f32
  %abs_exp = scalar.absf %exp : f32
  %magnitude = scalar.powf<afn> %abs_base, %exp : f32
  %bits = scalar.bitcast %base : f32 to i32
  %negative = scalar.cmpi slt, %bits, %zero_bits : i32
  %integral = scalar.truncf %exp : f32
  %is_integer = scalar.cmpf oeq, %integral, %exp : f32
  %non_integer = scalar.cmpf one, %integral, %exp : f32
  %half_exp = scalar.mulf %exp, %half : f32
  %half_integer = scalar.truncf %half_exp : f32
  %even = scalar.mulf %half_integer, %two : f32
  %not_even = scalar.cmpf one, %even, %exp : f32
  %odd = scalar.andi %is_integer, %not_even : i1
  %negate = scalar.andi %negative, %odd : i1
  %negated = scalar.negf %magnitude : f32
  %signed = scf.select %negate, %negated, %magnitude : f32
  %negative_base = scalar.cmpf olt, %base, %zero : f32
  %finite_base = scalar.cmpf olt, %abs_base, %inf : f32
  %finite_negative = scalar.andi %negative_base, %finite_base : i1
  %invalid = scalar.andi %finite_negative, %non_integer : i1
  %domain = scf.select %invalid, %nan, %signed : f32
  %zero_exp = scalar.cmpf oeq, %exp, %zero : f32
  %unit_base = scalar.cmpf oeq, %base, %one : f32
  %unit_magnitude = scalar.cmpf oeq, %abs_base, %one : f32
  %inf_exp = scalar.cmpf oeq, %abs_exp, %inf : f32
  %unit_limit = scalar.andi %unit_magnitude, %inf_exp : i1
  %unit = scalar.ori %zero_exp, %unit_base : i1
  %result_is_one = scalar.ori %unit, %unit_limit : i1
  %result = scf.select %result_is_one, %one, %domain : f32
  func.return %result : f32
}
)";

bool narrow_float(Dtype dtype) {
  return dtype == float16 || dtype == bfloat16;
}

bool int32_type(Dtype dtype) {
  return dtype == int32 || dtype == uint32;
}

const char* loom_type(Dtype dtype) {
  switch (dtype) {
    case bool_:
      return "i1";
    case int32:
    case uint32:
      return "i32";
    case float16:
      return "f16";
    case bfloat16:
      return "bf16";
    case float32:
      return "f32";
    default:
      return nullptr;
  }
}

const char* bits_type(size_t itemsize) {
  switch (itemsize) {
    case 1:
      return "i8";
    case 2:
      return "i16";
    case 4:
      return "i32";
    default:
      return "i64";
  }
}

const char* binary_op(const Primitive& op, Dtype dtype) {
  const bool integral = int32_type(dtype);
  if (typeid(op) == typeid(Add)) {
    return dtype == bool_ ? "ori" : (integral ? "addi" : "addf");
  }
  if (typeid(op) == typeid(Subtract) && dtype != bool_) {
    return integral ? "subi" : "subf";
  }
  if (typeid(op) == typeid(Multiply)) {
    return dtype == bool_ ? "andi" : (integral ? "muli" : "mulf");
  }
  if (typeid(op) == typeid(Divide) && issubdtype(dtype, floating)) {
    return "divf";
  }
  if (typeid(op) == typeid(LogicalAnd)) {
    return "andi";
  }
  if (typeid(op) == typeid(LogicalOr)) {
    return "ori";
  }
  if (typeid(op) == typeid(BitwiseBinary)) {
    switch (static_cast<const BitwiseBinary&>(op).state()) {
      case BitwiseBinary::And:
        return "andi";
      case BitwiseBinary::Or:
        return "ori";
      case BitwiseBinary::Xor:
        return "xori";
      default:
        break;
    }
  }
  return nullptr;
}

const char* comparison(const Primitive& op, Dtype dtype) {
  const bool fp = issubdtype(dtype, floating);
  const bool sign = dtype == int32;
  if (typeid(op) == typeid(Equal) && !static_cast<const Equal&>(op).state()) {
    return fp ? "cmpf oeq" : "cmpi eq";
  }
  if (typeid(op) == typeid(NotEqual)) {
    return fp ? "cmpf une" : "cmpi ne";
  }
  if (typeid(op) == typeid(Less)) {
    return fp ? "cmpf olt" : (sign ? "cmpi slt" : "cmpi ult");
  }
  if (typeid(op) == typeid(LessEqual)) {
    return fp ? "cmpf ole" : (sign ? "cmpi sle" : "cmpi ule");
  }
  if (typeid(op) == typeid(Greater)) {
    return fp ? "cmpf ogt" : (sign ? "cmpi sgt" : "cmpi ugt");
  }
  if (typeid(op) == typeid(GreaterEqual)) {
    return fp ? "cmpf oge" : (sign ? "cmpi sge" : "cmpi uge");
  }
  return nullptr;
}

class Pointwise {
 public:
  Pointwise(const Shape& shape, size_t count, size_t input_count)
      : shape_(shape), count_(count) {
    if (count > std::numeric_limits<uint32_t>::max()) {
      throw std::runtime_error("[HRX] Pointwise element count exceeds uint32.");
    }
    constants_.push_back(static_cast<uint32_t>(count));
    bases_.reserve(input_count);
  }

  std::string input(const array& in, const char* type) {
    const bool predicate = std::string_view(type) == "i1";
    const char* storage = predicate ? "i8" : type;
    auto buffer = bind(in);
    auto value = next();
    std::string offset = "%zero";
    if (in.data_size() > 1 && in.size() > 1) {
      std::string element = "%linear";
      if (!in.flags().row_contiguous || in.size() != count_) {
        // Rebase negative-stride views at their lowest address. Coordinates
        // still start at the original element zero in the kernel.
        coordinates();
        int pad = shape_.size() - in.ndim();
        int64_t low = 0;
        Strides strides(shape_.size(), 0);
        for (int d = pad; d < shape_.size(); ++d) {
          if (in.shape(d - pad) > 1) {
            strides[d] = in.strides()[d - pad];
            low += std::min<int64_t>(0, strides[d] * (shape_[d] - 1));
          }
        }
        if (low) {
          auto& base = bases_.emplace_back(
              in.shape(), in.dtype(), nullptr, std::vector<array>{});
          base.copy_shared_buffer(
              in, in.strides(), in.flags(), in.data_size(), low);
          bindings_.back() = &base;
        }
        element = wide_parameter(-low);
        for (int d = 0; d < shape_.size(); ++d) {
          auto stride = wide_parameter(strides[d]);
          auto delta =
              instruction("scalar.muli {}, {} : i64", coords_[d], stride);
          element = instruction("scalar.addi {}, {} : i64", element, delta);
        }
      }
      offset = byte_offset(element, in.itemsize());
    }
    auto view = instruction(
        "buffer.view {}[{}] : buffer -> view<1x{}>", buffer, offset, storage);
    if (predicate) {
      auto byte = instruction("view.load {}[0] : view<1xi8> -> i8", view);
      body_ +=
          fmt::format("    {} = scalar.trunci {} : i8 to i1\n", value, byte);
    } else {
      body_ += fmt::format(
          "    {} = view.load {}[0] : view<1x{}> -> {}\n",
          value,
          view,
          storage,
          storage);
    }
    return value;
  }

  std::string literal(const array& in, const char* type) {
    if (in.dtype() == bool_) {
      return instruction("scalar.constant {} : i1", *in.data<bool>());
    }
    // The compile frontend marks only already materialized graph literals.
    // Encode their exact bits, including signed zero and NaN payloads.
    int32_t bits;
    if (in.itemsize() == 2) {
      int16_t narrow;
      std::memcpy(&narrow, in.data<char>(), sizeof(narrow));
      bits = narrow;
    } else {
      std::memcpy(&bits, in.data<char>(), sizeof(bits));
    }
    auto value =
        instruction("scalar.constant {} : {}", bits, bits_type(in.itemsize()));
    if (int32_type(in.dtype())) {
      return value;
    }
    return instruction(
        "scalar.bitcast {} : {} to {}", value, bits_type(in.itemsize()), type);
  }

  std::string eval(
      const Primitive& op,
      const std::vector<std::string>& values,
      const std::vector<Dtype>& dtypes,
      Dtype dtype) {
    const auto* type = loom_type(dtype);
    if (!type) {
      hrx::unsupported(op.name(), dtype, shape_);
    }
    const auto& x = values[0];
    if (typeid(op) == typeid(Broadcast)) {
      return x;
    }
    if (typeid(op) == typeid(AsType)) {
      return cast(x, dtypes[0], dtype);
    }
    if (typeid(op) == typeid(Sigmoid) && issubdtype(dtype, floating)) {
      uses_sigmoid_ = true;
      auto wide = cast(x, dtype, float32);
      auto y = instruction("func.call @sigmoid({}) : (f32) -> (f32)", wide);
      return cast(y, float32, dtype);
    }
    if (typeid(op) == typeid(Power) && issubdtype(dtype, floating)) {
      uses_power_ = true;
      auto base = cast(x, dtype, float32);
      auto exp = cast(values[1], dtype, float32);
      auto y = instruction(
          "func.call @power({}, {}) : (f32, f32) -> (f32)", base, exp);
      return cast(y, float32, dtype);
    }
    if (typeid(op) == typeid(FloorDivide) && dtype == uint32) {
      // MLX defines integer division by zero to return zero.
      auto zero = instruction("scalar.constant 0 : i32");
      auto one = instruction("scalar.constant 1 : i32");
      auto is_zero =
          instruction("scalar.cmpi eq, {}, {} : i32", values[1], zero);
      auto divisor =
          instruction("scf.select {}, {}, {} : i32", is_zero, one, values[1]);
      auto quotient = instruction("scalar.divui {}, {} : i32", x, divisor);
      return instruction("scf.select {}, {}, {} : i32", is_zero, zero, quotient);
    }
    if (auto binary = binary_op(op, dtype)) {
      if (narrow_float(dtype)) {
        // Round at each MLX node, including intermediate tape values.
        auto left = cast(x, dtype, float32);
        auto right = cast(values[1], dtype, float32);
        auto y = instruction("scalar.{} {}, {} : f32", binary, left, right);
        auto rounded = cast(y, float32, dtype);
        if (dtype == bfloat16 && typeid(op) == typeid(Subtract)) {
          // BF16 MLX subtraction canonicalizes NaNs at this node.
          auto unordered = instruction("scalar.cmpf uno, {0}, {0} : f32", y);
          auto bits = instruction("scalar.constant 32704 : i16");
          auto quiet = instruction("scalar.bitcast {} : i16 to bf16", bits);
          return instruction(
              "scf.select {}, {}, {} : bf16", unordered, quiet, rounded);
        }
        return rounded;
      }
      return instruction("scalar.{} {}, {} : {}", binary, x, values[1], type);
    }
    if (auto predicate = comparison(op, dtypes[0])) {
      auto left = x;
      auto right = values[1];
      auto arg_type = dtypes[0];
      if (narrow_float(arg_type)) {
        left = cast(left, arg_type, float32);
        right = cast(right, arg_type, float32);
        arg_type = float32;
      }
      return instruction(
          "scalar.{}, {}, {} : {}",
          predicate,
          left,
          right,
          loom_type(arg_type));
    }
    if (typeid(op) == typeid(Select)) {
      return instruction(
          "scf.select {}, {}, {} : {}", x, values[1], values[2], type);
    }
    if (typeid(op) == typeid(Negative) && dtype != bool_) {
      if (int32_type(dtype)) {
        auto zero = instruction("scalar.constant 0 : i32");
        return instruction("scalar.subi {}, {} : i32", zero, x);
      }
      return instruction("scalar.negf {} : {}", x, type);
    }
    if (typeid(op) == typeid(LogicalNot)) {
      auto one = instruction("scalar.constant true : i1");
      return instruction("scalar.xori {}, {} : i1", x, one);
    }
    hrx::unsupported(op.name(), dtype, shape_);
  }

  std::string arange(uint32_t start, uint32_t step) {
    auto first = parameter(start);
    auto delta = parameter(step);
    auto i = instruction("index.cast %i : index to i32");
    auto offset = instruction("scalar.muli {}, {} : i32", i, delta);
    return instruction("scalar.addi {}, {} : i32", first, offset);
  }

  void output(array& out, std::string value, const char* type) {
    auto buffer = bind(out);
    if (std::string_view(type) == "i1") {
      value = instruction("scalar.extui {} : i1 to i8", value);
      type = "i8";
    }
    auto offset = byte_offset("%linear", out.itemsize());
    auto view = instruction(
        "buffer.view {}[{}] : buffer -> view<1x{}>", buffer, offset, type);
    body_ += fmt::format(
        "    view.store {}, {}[0] : {}, view<1x{}>\n", value, view, type, type);
    outputs_.push_back(&out);
  }

  void dispatch(Stream stream, const char* entry) {
    if (count_) {
      const auto source = fmt::format(
          R"({0}kernel.def export("{1}") @{1}(%groups: index) {{
  %one = index.constant 1 : index
  %width = index.constant {2} : index
  kernel.launch.config workgroups(%groups, %one, %one) workgroup_size(%width, %one, %one) : index
}} launch({3}%count: i32{4}) {{
  %zero = index.constant 0 : offset
  %first = kernel.workitem.dispatch.id<x> : index
  %groups = kernel.workgroup.count<x> : index
  %width = kernel.workgroup.size<x> : index
  %step = index.mul %groups, %width : index
  %wide_count = scalar.extui %count : i32 to i64
  %n = index.cast %wide_count : i64 to index
  scf.for %i = [%first to %n step %step] {{
    %linear = index.cast %i : index to i64
{5}  }}
  kernel.return
}}
)",
          std::string(uses_sigmoid_ ? sigmoid : "") +
              (uses_power_ ? power : ""),
          entry,
          workgroup_size,
          buffers_,
          parameters_,
          body_);
      const auto& kernel = hrx::resolve_loom(source, entry);
      allocate_outputs();
      hrx::dispatch_loom(
          stream,
          kernel,
          hrx::grid_stride_groups(count_, workgroup_size),
          workgroup_size,
          bindings_,
          constants_);
    } else {
      allocate_outputs();
    }
  }

 private:
  std::string next() {
    return fmt::format("%v{}", next_value_++);
  }

  template <typename... Ts>
  std::string instruction(fmt::format_string<Ts...> fmt, Ts&&... args) {
    auto value = next();
    body_ += fmt::format(
        "    {} = {}\n", value, fmt::format(fmt, std::forward<Ts>(args)...));
    return value;
  }

  std::string bind(const array& arr) {
    auto name = fmt::format("%buffer{}", bindings_.size());
    bindings_.push_back(&arr);
    buffers_ += fmt::format("{}: buffer, ", name);
    return name;
  }

  std::string parameter(uint32_t value) {
    auto name = fmt::format("%param{}", constants_.size());
    constants_.push_back(value);
    parameters_ += fmt::format(", {}: i32", name);
    return name;
  }

  std::string wide_parameter(int64_t value) {
    const auto bits = static_cast<uint64_t>(value);
    auto low = parameter(static_cast<uint32_t>(bits));
    auto high = parameter(static_cast<uint32_t>(bits >> 32));
    auto lo = instruction("scalar.extui {} : i32 to i64", low);
    auto hi = instruction("scalar.extui {} : i32 to i64", high);
    auto shift = instruction("scalar.constant 32 : i64");
    hi = instruction("scalar.shli {}, {} : i64", hi, shift);
    return instruction("scalar.ori {}, {} : i64", lo, hi);
  }

  void coordinates() {
    if (!coords_.empty()) {
      return;
    }
    coords_.resize(shape_.size());
    auto remaining = instruction("index.cast %i : index to i32");
    for (int d = static_cast<int>(shape_.size()) - 1; d > 0; --d) {
      auto dim = parameter(shape_[d]);
      auto coord = instruction("scalar.remui {}, {} : i32", remaining, dim);
      coords_[d] = instruction("scalar.extui {} : i32 to i64", coord);
      remaining = instruction("scalar.divui {}, {} : i32", remaining, dim);
    }
    coords_[0] = instruction("scalar.extui {} : i32 to i64", remaining);
  }

  std::string byte_offset(const std::string& element, size_t itemsize) {
    auto width = instruction("scalar.constant {} : i64", itemsize);
    auto bytes = instruction("scalar.muli {}, {} : i64", element, width);
    auto bound = instruction(
        "scalar.assume {0} [range({0}, 0, 9223372036854775807)] : i64", bytes);
    return instruction("index.cast {} : i64 to offset", bound);
  }

  std::string cast(std::string value, Dtype from, Dtype to) {
    if (from == to || (int32_type(from) && int32_type(to))) {
      return value;
    }
    if (to == bool_) {
      auto zero = instruction(
          "scalar.constant {} : {}",
          int32_type(from) ? "0" : "0.0",
          loom_type(from));
      return instruction(
          "scalar.{}, {}, {} : {}",
          int32_type(from) ? "cmpi ne" : "cmpf une",
          value,
          zero,
          loom_type(from));
    }
    if (narrow_float(from)) {
      value = instruction("scalar.extf {} : {} to f32", value, loom_type(from));
      from = float32;
      if (to == float32) {
        return value;
      }
    }
    if (narrow_float(to)) {
      auto wide = cast(std::move(value), from, float32);
      return instruction("scalar.fptrunc {} : f32 to {}", wide, loom_type(to));
    }
    const char* op;
    if (from == bool_) {
      op = int32_type(to) ? "extui" : "uitofp";
    } else if (int32_type(from)) {
      op = from == int32 ? "sitofp" : "uitofp";
    } else {
      op = to == int32 ? "fptosi" : "fptoui";
    }
    return instruction(
        "scalar.{} {} : {} to {}", op, value, loom_type(from), loom_type(to));
  }

  void allocate_outputs() {
    for (auto* out : outputs_) {
      out->set_data(allocator::malloc(out->nbytes()));
    }
  }

  const Shape& shape_;
  size_t count_;
  size_t next_value_ = 0;
  bool uses_sigmoid_ = false;
  bool uses_power_ = false;
  std::string buffers_;
  std::string parameters_;
  std::string body_;
  std::vector<std::string> coords_;
  std::vector<array> bases_;
  SmallVector<array*, 4> outputs_;
  SmallVector<const array*, 4> bindings_;
  SmallVector<uint32_t, 16> constants_;
};

} // namespace

void Compiled::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  const auto& out = outputs[0];
  Pointwise kernel(out.shape(), out.size(), inputs.size());
  std::unordered_map<uintptr_t, std::string> values;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& input = inputs[i];
    const auto* type = loom_type(input.dtype());
    if (!type) {
      hrx::unsupported("Compiled input", input.dtype(), input.shape());
    }
    values.emplace(
        inputs_[i].id(),
        is_constant_(i) ? kernel.literal(input, type)
                        : kernel.input(input, type));
  }
  for (const auto& node : tape_) {
    std::vector<std::string> operands;
    std::vector<Dtype> dtypes;
    for (const auto& operand : node.inputs()) {
      operands.push_back(values.at(operand.id()));
      dtypes.push_back(operand.dtype());
    }
    values.emplace(
        node.id(),
        kernel.eval(node.primitive(), operands, dtypes, node.dtype()));
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    kernel.output(
        outputs[i], values.at(outputs_[i].id()), loom_type(outputs[i].dtype()));
  }
  kernel.dispatch(stream(), "mlx_fused");
}

namespace hrx {

void eval_pointwise(
    Primitive& primitive,
    const std::vector<array>& inputs,
    array& out) {
  Pointwise kernel(out.shape(), out.size(), inputs.size());
  std::vector<std::string> values;
  std::vector<Dtype> dtypes;
  for (const auto& in : inputs) {
    const auto* type = loom_type(in.dtype());
    if (!type) {
      unsupported(primitive.name(), in.dtype(), out.shape());
    }
    values.push_back(kernel.input(in, type));
    dtypes.push_back(in.dtype());
  }
  auto value = kernel.eval(primitive, values, dtypes, out.dtype());
  kernel.output(out, value, loom_type(out.dtype()));
  kernel.dispatch(primitive.stream(), "mlx_elementwise");
}

void copy_contiguous(const array& in, array& out, Stream stream) {
  Pointwise kernel(in.shape(), in.size(), 1);
  const auto* bits = bits_type(in.itemsize());
  kernel.output(out, kernel.input(in, bits), bits);
  kernel.dispatch(stream, "mlx_contiguous_copy");
}

void eval_arange(Stream stream, double start, double step, array& out) {
  if (!int32_type(out.dtype())) {
    unsupported("Arange", out.dtype(), out.shape());
  }
  auto first = std::trunc(start);
  auto next = std::trunc(start + step);
  const auto min = out.dtype() == int32 ? double(INT32_MIN) : 0.0;
  const auto max =
      out.dtype() == int32 ? double(INT32_MAX) : double(UINT32_MAX);
  if (first < min || first > max || next < min || next > max ||
      !std::isfinite(first) || !std::isfinite(next)) {
    throw std::invalid_argument("[HRX] Arange start or step is out of range.");
  }
  Pointwise kernel(out.shape(), out.size(), 0);
  auto value = kernel.arange(
      static_cast<uint32_t>(static_cast<int64_t>(first)),
      static_cast<uint32_t>(static_cast<int64_t>(next - first)));
  kernel.output(out, value, "i32");
  kernel.dispatch(stream, "mlx_arange");
}

} // namespace hrx
} // namespace mlx::core
