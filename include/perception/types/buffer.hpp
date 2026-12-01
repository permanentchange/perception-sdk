#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace perception {

enum class MemoryType : std::uint8_t { Host, HostPinned, CudaDevice };

// Borrowed, read-only bytes. Host and HostPinned use device_id = -1.
struct BufferView {
    const void* data{nullptr};
    std::size_t size_bytes{0};
    MemoryType memory_type{MemoryType::Host};
    std::int32_t device_id{-1};
};

// Shared ownership of immutable result bytes. The owner must release the
// allocation correctly (including the CUDA device, if applicable).
class Buffer {
public:
    Buffer() noexcept = default;
    Buffer(std::shared_ptr<const void> storage, std::size_t size_bytes,
           MemoryType memory_type = MemoryType::Host,
           std::int32_t device_id = -1) noexcept
        : storage_(std::move(storage)), size_bytes_(size_bytes),
          memory_type_(memory_type), device_id_(device_id) {}

    // The view is valid while an owning Buffer (or equivalent owner) lives.
    [[nodiscard]] BufferView view() const noexcept {
        if (!storage_) return {};
        return {storage_.get(), size_bytes_, memory_type_, device_id_};
    }

private:
    std::shared_ptr<const void> storage_;
    std::size_t size_bytes_{0};
    MemoryType memory_type_{MemoryType::Host};
    std::int32_t device_id_{-1};
};

}  // namespace perception
