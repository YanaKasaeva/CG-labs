#pragma once

#include "graphics_internal.hpp"
#include <functional>

namespace textures {

struct Image {
    VkImage handle{};
    VmaAllocation allocation{};
    VkImageView view{};
};

// Submit a small upload command and wait before releasing its staging buffer.
void transfer(const std::function<void(VkCommandBuffer)>& record);
void uploadBuffer(const void* data, VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuffer& buffer,
                  VmaAllocation& allocation);
Image load(const char* path, bool srgb);
Image solidPixel(unsigned char value);
void destroy(Image& image);

} // namespace textures
