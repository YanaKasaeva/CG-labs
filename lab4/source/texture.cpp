#include "texture.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace textures {
namespace {
void check(VkResult result, const char* message) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(message);
    }
}

struct Staging {
    VkBuffer buffer{};
    VmaAllocation allocation{};

    Staging(const void* data, VkDeviceSize bytes) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = bytes;
        info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VmaAllocationCreateInfo memory{};
        memory.usage = VMA_MEMORY_USAGE_AUTO;
        memory.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                       VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo mapped{};
        auto allocator = graphics::internal::context.allocator;
        check(vmaCreateBuffer(allocator, &info, &memory, &buffer, &allocation, &mapped),
              "Cannot create staging buffer");
        std::memcpy(mapped.pMappedData, data, size_t(bytes));
        auto result = vmaFlushAllocation(allocator, allocation, 0, bytes);
        if (result != VK_SUCCESS) {
            vmaDestroyBuffer(allocator, buffer, allocation);
            throw std::runtime_error("Cannot flush staging buffer");
        }
    }

    ~Staging() {
        vmaDestroyBuffer(graphics::internal::context.allocator, buffer, allocation);
    }
};

Image fromPixels(const unsigned char* pixels, uint32_t width, uint32_t height, bool srgb) {
    auto& context = graphics::internal::context;
    Staging staging(pixels, VkDeviceSize(width) * height * 4);
    Image image;
    try {
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
        info.extent = {width, height, 1};
        info.mipLevels = info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        VmaAllocationCreateInfo memory{};
        memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        memory.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        check(vmaCreateImage(context.allocator, &info, &memory, &image.handle, &image.allocation,
                             nullptr),
              "Cannot allocate texture image");
        transfer([&](VkCommandBuffer command) {
            VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = image.handle;
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                                 &barrier);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {width, height, 1};
            vkCmdCopyBufferToImage(command, staging.buffer, image.handle,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                                 1, &barrier);
        });
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = image.handle;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = info.format;
        view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        check(vkCreateImageView(context.device, &view, nullptr, &image.view),
              "Cannot create texture view");
    } catch (...) {
        destroy(image);
        throw;
    }
    return image;
}
} // namespace

void transfer(const std::function<void(VkCommandBuffer)>& record) {
    auto& context = graphics::internal::context;
    VkCommandPool pool{};
    VkCommandPoolCreateInfo info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    info.queueFamilyIndex = context.graphics_queue_index;
    info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    check(vkCreateCommandPool(context.device, &info, nullptr, &pool), "Cannot create upload pool");
    try {
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.commandPool = pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        VkCommandBuffer command{};
        check(vkAllocateCommandBuffers(context.device, &allocate, &command),
              "Cannot allocate upload command");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(command, &begin), "Cannot begin upload");
        record(command);
        check(vkEndCommandBuffer(command), "Cannot end upload");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        check(vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE),
              "Cannot submit upload");
        check(vkQueueWaitIdle(context.graphics_queue), "Cannot wait for upload");
    } catch (...) {
        vkDestroyCommandPool(context.device, pool, nullptr);
        throw;
    }
    vkDestroyCommandPool(context.device, pool, nullptr);
}

void uploadBuffer(const void* data, VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuffer& buffer,
                  VmaAllocation& allocation) {
    auto& context = graphics::internal::context;
    Staging staging(data, bytes);
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = bytes;
    info.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo memory{};
    memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    memory.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    check(vmaCreateBuffer(context.allocator, &info, &memory, &buffer, &allocation, nullptr),
          "Cannot create GPU buffer");
    try {
        transfer([&](VkCommandBuffer command) {
            VkBufferCopy copy{0, 0, bytes};
            vkCmdCopyBuffer(command, staging.buffer, buffer, 1, &copy);
            VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = (usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT)
                                        ? VK_ACCESS_INDEX_READ_BIT
                                        : VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = buffer;
            barrier.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, nullptr, 1, &barrier, 0,
                                 nullptr);
        });
    } catch (...) {
        vmaDestroyBuffer(context.allocator, buffer, allocation);
        buffer = VK_NULL_HANDLE;
        allocation = nullptr;
        throw;
    }
}

Image load(const char* path, bool srgb) {
    int width, height, channels;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load(path, &width, &height, &channels, STBI_rgb_alpha), stbi_image_free);
    if (!pixels) {
        throw std::runtime_error(std::string("Cannot load texture: ") + path);
    }
    return fromPixels(pixels.get(), uint32_t(width), uint32_t(height), srgb);
}

Image solidPixel(unsigned char value) {
    const unsigned char pixel[]{value, value, value, 255};
    return fromPixels(pixel, 1, 1, false);
}

void destroy(Image& image) {
    auto& context = graphics::internal::context;
    if (image.view) {
        vkDestroyImageView(context.device, image.view, nullptr);
    }
    if (image.handle) {
        vmaDestroyImage(context.allocator, image.handle, image.allocation);
    }
    image = {};
}
} // namespace textures
