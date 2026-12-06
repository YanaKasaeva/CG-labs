#include "shadows.hpp"

#include "texture.hpp"

#include <stdexcept>
#include <vector>
#include <algorithm>

namespace shadows {
namespace {
using graphics::internal::context;

constexpr VkExtent2D extent{2048, 2048};
constexpr VkImageSubresourceRange depthRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
constexpr VkPipelineStageFlags depthStages =
    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;

textures::Image maps[Count];
std::vector<VkImageView> spotViews;
VkFormat depthFormat{};
VkSampler sampler{};
VkPipelineLayout layout{};
VkPipeline pipeline{};

void check(VkResult result, const char* message) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(message);
    }
}

VkFormat chooseFormat() {
    for (auto format : {VK_FORMAT_D16_UNORM, VK_FORMAT_D32_SFLOAT}) {
        VkFormatProperties3 features{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
        VkFormatProperties2 properties{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &features};
        vkGetPhysicalDeviceFormatProperties2(context.physical_device, format, &properties);
        constexpr VkFormatFeatureFlags2 required =
            VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
        if ((features.optimalTilingFeatures & required) == required) {
            return format;
        }
    }
    throw std::runtime_error("No depth format supports shadow-map comparison");
}

void createMap(textures::Image& map, VkFormat format, uint32_t layers = 1, bool array = false) {
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {extent.width, extent.height, 1};
    info.mipLevels = 1;
    info.arrayLayers = layers;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    check(vmaCreateImage(context.allocator, &info, &allocation, &map.handle, &map.allocation,
                         nullptr),
          "Cannot create shadow map");

    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = map.handle;
    view.viewType = array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = depthRange;
    view.subresourceRange.layerCount = layers;
    check(vkCreateImageView(context.device, &view, nullptr, &map.view),
          "Cannot create shadow map view");
}

void createPipeline(VkShaderModule vertexShader, uint32_t stride, VkFormat format) {
    VkPushConstantRange transform{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(math::Mat4)};
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &transform;
    check(vkCreatePipelineLayout(context.device, &layoutInfo, nullptr, &layout),
          "Cannot create shadow pipeline layout");

    VkPipelineShaderStageCreateInfo shader{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    shader.stage = VK_SHADER_STAGE_VERTEX_BIT;
    shader.module = vertexShader;
    shader.pName = "main";

    VkVertexInputBindingDescription binding{0, stride, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription position{0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
    VkPipelineVertexInputStateCreateInfo input{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    input.vertexBindingDescriptionCount = input.vertexAttributeDescriptionCount = 1;
    input.pVertexBindingDescriptions = &binding;
    input.pVertexAttributeDescriptions = &position;
    VkPipelineInputAssemblyStateCreateInfo assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.depthBiasEnable = VK_TRUE;
    raster.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo samples{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendStateCreateInfo blend{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                               VK_DYNAMIC_STATE_DEPTH_BIAS};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 3;
    dynamic.pDynamicStates = states;

    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.depthAttachmentFormat = format;
    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.pNext = &rendering;
    info.stageCount = 1;
    info.pStages = &shader;
    info.pVertexInputState = &input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &samples;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = layout;
    check(vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline),
          "Cannot create dynamic rendering shadow pipeline");
}
} // namespace

void initialize(VkShaderModule vertexShader, uint32_t vertexStride) {
    VkFormat format = chooseFormat();
    depthFormat = format;
    createMap(maps[Sun], format);
    ensureSpotlightCapacity(1);
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = info.minFilter = VK_FILTER_NEAREST;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.compareEnable = VK_TRUE;
    info.compareOp = VK_COMPARE_OP_LESS;
    check(vkCreateSampler(context.device, &info, nullptr, &sampler),
          "Cannot create shadow comparison sampler");
    createPipeline(vertexShader, vertexStride, format);
}

void shutdown() {
    vkDestroyPipeline(context.device, pipeline, nullptr);
    vkDestroyPipelineLayout(context.device, layout, nullptr);
    vkDestroySampler(context.device, sampler, nullptr);
    for (auto view : spotViews) {
        vkDestroyImageView(context.device, view, nullptr);
    }
    spotViews.clear();
    for (auto& map : maps) {
        textures::destroy(map);
    }
}

bool ensureSpotlightCapacity(uint32_t count) {
    count = std::max(count, 1u);
    if (count <= spotViews.size()) {
        return false;
    }
    // Called after the previous frame fence, before recording the next frame.
    textures::Image replacement;
    std::vector<VkImageView> views;
    try {
        createMap(replacement, depthFormat, count, true);
        for (uint32_t layer = 0; layer < count; ++layer) {
            VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            info.image = replacement.handle;
            info.viewType = VK_IMAGE_VIEW_TYPE_2D;
            info.format = depthFormat;
            info.subresourceRange = depthRange;
            info.subresourceRange.baseArrayLayer = layer;
            VkImageView view{};
            check(vkCreateImageView(context.device, &info, nullptr, &view),
                  "Cannot create spotlight shadow layer");
            views.push_back(view);
        }
    } catch (...) {
        for (auto view : views) {
            vkDestroyImageView(context.device, view, nullptr);
        }
        textures::destroy(replacement);
        throw;
    }
    for (auto view : spotViews) {
        vkDestroyImageView(context.device, view, nullptr);
    }
    textures::destroy(maps[Spotlight]);
    maps[Spotlight] = replacement;
    spotViews = std::move(views);
    return true;
}

uint32_t spotlightCapacity() {
    return static_cast<uint32_t>(spotViews.size());
}

VkDescriptorImageInfo descriptor(Light light) {
    return {VK_NULL_HANDLE, maps[light].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
}

VkSampler comparisonSampler() {
    return sampler;
}

void begin(VkCommandBuffer command, Light light, float depthBias, uint32_t layer) {
    // Discard the previous depth contents and wait for any preceding shader reads.
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    barrier.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = maps[light].handle;
    barrier.subresourceRange = depthRange;
    barrier.subresourceRange.baseArrayLayer = layer;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, depthStages, 0, 0,
                         nullptr, 0, nullptr, 1, &barrier);

    VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depth.imageView = light == Sun ? maps[Sun].view : spotViews[layer];
    depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depth.clearValue.depthStencil = {1, 0};
    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea.extent = extent;
    rendering.layerCount = 1;
    rendering.pDepthAttachment = &depth;
    vkCmdBeginRendering(command, &rendering);

    VkViewport viewport{0, 0, float(extent.width), float(extent.height), 0, 1};
    VkRect2D scissor{{0, 0}, extent};
    vkCmdSetViewport(command, 0, 1, &viewport);
    vkCmdSetScissor(command, 0, 1, &scissor);
    vkCmdSetDepthBias(command, depthBias, 0, depthBias * 0.5f);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
}

void setTransform(VkCommandBuffer command, const math::Mat4& lightModelViewProjection) {
    vkCmdPushConstants(command, layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                       sizeof(lightModelViewProjection), lightModelViewProjection.data());
}

void end(VkCommandBuffer command, Light light, uint32_t layer) {
    vkCmdEndRendering(command);

    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = maps[light].handle;
    barrier.subresourceRange = depthRange;
    barrier.subresourceRange.baseArrayLayer = layer;
    vkCmdPipelineBarrier(command, depthStages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                         nullptr, 0, nullptr, 1, &barrier);
}
} // namespace shadows
