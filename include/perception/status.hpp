#pragma once

#include <cstdint>
#include <string>

namespace perception {

enum class ErrorCode : std::int32_t {
    Ok = 0,
    InvalidArgument,
    InvalidConfig,
    UnsupportedFormat,
    ModelLoadFailed,
    OutOfMemory,
    CudaError,
    InferenceFailed,
    InvalidState,
    InternalError,
    NotSupported,
    DeviceLost
};

struct [[nodiscard]] Status {
    ErrorCode code{ErrorCode::Ok};
    std::string message;

    [[nodiscard]] bool ok() const noexcept { return code == ErrorCode::Ok; }
};

}  // namespace perception
