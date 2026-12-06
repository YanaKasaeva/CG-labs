#pragma once

#include "graphics_internal.hpp"
#include "math.hpp"

namespace shadows {

enum Light { Sun, Spotlight, Count };

void initialize(VkShaderModule vertexShader, uint32_t vertexStride);
void shutdown();
bool ensureSpotlightCapacity(uint32_t count);
uint32_t spotlightCapacity();
VkDescriptorImageInfo descriptor(Light light);
VkSampler comparisonSampler();
void begin(VkCommandBuffer command, Light light, float depthBias, uint32_t layer = 0);
void setTransform(VkCommandBuffer command, const math::Mat4& lightModelViewProjection);
void end(VkCommandBuffer command, Light light, uint32_t layer = 0);

} // namespace shadows
