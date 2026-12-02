#pragma once

#include <perception/export.hpp>

namespace perception {
// Immutable strings from the loaded SDK library, valid for its lifetime.
[[nodiscard]] PERCEPTION_API const char* GetVersion() noexcept;
[[nodiscard]] PERCEPTION_API const char* GetBuildInfo() noexcept;
}  // namespace perception
