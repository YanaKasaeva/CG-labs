#include "application.hpp"
#include "math.hpp"
#include "shadows.hpp"
#include "texture.hpp"

#include <imgui.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace application {
namespace {
using namespace math;

struct Vertex {
    Vec3 position, normal;
    float uv[2];
};

struct LightVertex {
    Vec3 position, color;
};

struct Camera {
    Vec3 position{-0.5f, 4.2f, 10.4f};
    float yaw = -90, pitch = -25, fov = 51, orthoHeight = 8;
    bool perspective = true;
};

struct Material {
    Vec3 albedo{1, 1, 1};
    Vec3 specular{1, 1, 1};
    float shininess = 64;
};

struct Model {
    Vec3 position{}, rotation{65, 0, 0}, scale{0.85f, 0.85f, 0.85f};
    Material material;
    int textureIndex = 0;
    bool animatedSampling = false;
    float samplingStrength = 0.3f;
};

struct TextureMaterial {
    const char* name;
    const char* albedoPath;
    const char* specularPath;
    const char* emissivePath;
    textures::Image albedo, specular, emissive;
    VkDescriptorSet descriptor{};
};

struct SamplingPush {
    float time;
    float strength;
    int enabled;
    float padding{};
};

static_assert(sizeof(SamplingPush) == 16);

struct PointLight {
    Vec3 position{-2, 2, 3}, color{1, 0.5f, 0.25f};
    float intensity = 4;
};

struct SpotLight {
    Vec3 position{2, 4, 2}, color{0.5f, 0.7f, 1}, direction{-1, -4, -2};
    float intensity = 36, innerAngle = 24, outerAngle = 33;
    bool castsShadow = true;
};

struct alignas(16) Float4 {
    float x{}, y{}, z{}, w{};
};

struct SceneUniform {
    Mat4 viewProjection;
    Float4 cameraPosition, ambient, directionalDirection, directionalColor;
    std::array<int32_t, 4> lightCounts{};
    Mat4 sunViewProjection;
};

struct ModelUniform {
    Mat4 transform;
    Float4 albedo, specular;
};

struct PointLightGPU {
    Float4 position, color;
};

struct SpotLightGPU {
    Float4 position, color, direction, angles;
    Mat4 viewProjection;
};

static_assert(sizeof(SceneUniform) == 208 && sizeof(ModelUniform) == 96);
static_assert(sizeof(PointLightGPU) == 32 && sizeof(SpotLightGPU) == 128);

struct Buffer {
    VkBuffer handle{};
    VmaAllocation allocation{};
    void* mapped{};
    VkDeviceSize size{};
};

Camera camera;
std::array<Model, 2> models;
std::vector<PointLight> pointLights{PointLight{}};
std::vector<SpotLight> spotLights{SpotLight{}};
Vec3 ambientColor{1, 1, 1}, directionalDirection{-1, -1, -1}, directionalColor{1, 1, 1};
float ambientIntensity = 0.16f, directionalIntensity = 0.95f;
bool showLights = true, animate = false;
bool sunShadows = true;
float shadowCoverage = 16, shadowBias = 2.5f;
float animationSpeed = 25, animationAngle = 0;
double previousTime = 0;

Buffer vertexBuffer, indexBuffer, floorBuffer, sceneBuffer, modelBuffer, pointBuffer, spotBuffer,
    markerBuffer, lineBuffer;
VkDeviceSize modelStride = 0;
uint32_t indexCount = 0, markerCount = 0, lineCount = 0;
float samplingTime = 0;
std::vector<LightVertex> cachedMarkers, cachedLines;
constexpr size_t floorMaterialIndex = 3;
std::array<TextureMaterial, 4> textureMaterials{
    {{"Tiles", "textures/tiles_albedo.png", "textures/tiles_specular.png", nullptr},
     {"Copper (albedo only)", "textures/copper_albedo.png", nullptr, nullptr},
     {"Neon", "textures/neon_albedo.png", "textures/neon_specular.png",
      "textures/neon_emissive.png"},
     {"Floor", nullptr, nullptr, nullptr}}};
textures::Image blackTexture;
VkSampler textureSampler{};
VkDescriptorSetLayout sceneLayout{}, modelLayout{};
VkDescriptorPool descriptorPool{};
VkDescriptorSet sceneSet{};
VkPipelineLayout pipelineLayout{};
VkPipeline torusPipeline{}, markerPipeline{}, linePipeline{};

Float4 pack(Vec3 v, float w = 0) {
    return {v.x, v.y, v.z, w};
}

void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(operation);
    }
}

void destroyBuffer(Buffer& buffer) {
    if (buffer.handle) {
        vmaDestroyBuffer(graphics::internal::context.allocator, buffer.handle, buffer.allocation);
    }
    buffer = {};
}

void createBuffer(Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage) {
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_AUTO;
    allocation.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo memory{};
    check(vmaCreateBuffer(graphics::internal::context.allocator, &info, &allocation, &buffer.handle,
                          &buffer.allocation, &memory),
          "Cannot create buffer");
    buffer.mapped = memory.pMappedData;
    buffer.size = size;
}

void upload(Buffer& buffer, const void* data, size_t bytes) {
    if (bytes == 0) {
        return;
    }
    std::memcpy(buffer.mapped, data, bytes);
    check(vmaFlushAllocation(graphics::internal::context.allocator, buffer.allocation, 0, bytes),
          "Cannot flush buffer");
}

void ensureCapacity(Buffer& buffer, VkDeviceSize needed, VkBufferUsageFlags usage) {
    if (buffer.size >= needed) {
        return;
    }
    VkDeviceSize size = std::max(needed, buffer.size * 2);
    if (usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
        if (needed > properties.limits.maxStorageBufferRange) {
            throw std::runtime_error("Light array exceeds this GPU's storage buffer limit");
        }
        size = std::min(size, VkDeviceSize(properties.limits.maxStorageBufferRange));
    }
    Buffer replacement;
    createBuffer(replacement, size, usage);
    destroyBuffer(buffer);
    buffer = replacement;
}

void bindBuffer(VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                const Buffer& buffer) {
    VkDescriptorBufferInfo info{buffer.handle, 0, buffer.size};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = type;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
}

void createTorus() {
    constexpr int rings = 96, sides = 32;
    constexpr float majorRadius = 1.45f, minorRadius = 0.48f;
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    // Duplicate the seam vertices: same position, but UV 0 on one side and 1 on the other.
    for (int i = 0; i <= rings; ++i) {
        for (int j = 0; j <= sides; ++j) {
            float u = i * 2 * pi / rings, v = j * 2 * pi / sides;
            float radius = majorRadius + minorRadius * std::cos(v);
            Vec3 position{radius * std::cos(u), minorRadius * std::sin(v), radius * std::sin(u)};
            Vec3 normal{std::cos(v) * std::cos(u), std::sin(v), std::cos(v) * std::sin(u)};
            vertices.push_back({position, normal, {float(i) / rings, float(j) / sides}});
        }
    }
    for (int i = 0; i < rings; ++i) {
        for (int j = 0; j < sides; ++j) {
            uint32_t a = i * (sides + 1) + j, b = a + sides + 1;
            indices.insert(indices.end(), {a, a + 1, b, b, a + 1, b + 1});
        }
    }
    indexCount = static_cast<uint32_t>(indices.size());
    textures::uploadBuffer(vertices.data(), vertices.size() * sizeof(Vertex),
                           VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertexBuffer.handle,
                           vertexBuffer.allocation);
    vertexBuffer.size = vertices.size() * sizeof(Vertex);
    textures::uploadBuffer(indices.data(), indices.size() * sizeof(uint32_t),
                           VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indexBuffer.handle,
                           indexBuffer.allocation);
    indexBuffer.size = indices.size() * sizeof(uint32_t);
}

void createFloor() {
    constexpr float edge = 7, y = -1.9f;
    constexpr Vec3 up{0, 1, 0};
    constexpr Vertex a{{-edge, y, -edge}, up, {0, 0}};
    constexpr Vertex b{{-edge, y, edge}, up, {0, 1}};
    constexpr Vertex c{{edge, y, -edge}, up, {1, 0}};
    constexpr Vertex d{{edge, y, edge}, up, {1, 1}};
    const Vertex vertices[]{a, b, c, c, b, d};
    textures::uploadBuffer(vertices, sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                           floorBuffer.handle, floorBuffer.allocation);
    floorBuffer.size = sizeof(vertices);
}

void createTextures() {
    blackTexture = textures::solidPixel(0);
    for (auto& material : textureMaterials) {
        material.albedo = material.albedoPath ? textures::load(material.albedoPath, true)
                                              : textures::solidPixel(255);
        if (material.specularPath) {
            material.specular = textures::load(material.specularPath, false);
        }
        if (material.emissivePath) {
            material.emissive = textures::load(material.emissivePath, true);
        }
    }
    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler.maxLod = 0;
    check(vkCreateSampler(graphics::internal::context.device, &sampler, nullptr, &textureSampler),
          "Cannot create texture sampler");
}

void createDescriptors() {
    auto device = graphics::internal::context.device;
    // MoltenVK requires the comparison sampler to be immutable.
    VkSampler shadowSampler = shadows::comparisonSampler();
    std::array<VkDescriptorSetLayoutBinding, 5> sceneBindings{
        {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
          VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
         {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
         {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
         {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
          &shadowSampler},
         {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
          &shadowSampler}}};
    VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout.bindingCount = static_cast<uint32_t>(sceneBindings.size());
    layout.pBindings = sceneBindings.data();
    check(vkCreateDescriptorSetLayout(device, &layout, nullptr, &sceneLayout),
          "Cannot create scene layout");
    VkDescriptorSetLayoutBinding materialBindings[] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
         VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    layout.bindingCount = 4;
    layout.pBindings = materialBindings;
    check(vkCreateDescriptorSetLayout(device, &layout, nullptr, &modelLayout),
          "Cannot create model layout");

    constexpr uint32_t materialCount = textureMaterials.size();
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                                    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
                                    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, materialCount},
                                    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     materialCount * 3 + shadows::Count}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 1 + materialCount;
    pool.poolSizeCount = 4;
    pool.pPoolSizes = sizes;
    check(vkCreateDescriptorPool(device, &pool, nullptr, &descriptorPool),
          "Cannot create descriptor pool");
    std::array<VkDescriptorSetLayout, 1 + materialCount> layouts;
    layouts.fill(modelLayout);
    layouts[0] = sceneLayout;
    std::array<VkDescriptorSet, layouts.size()> sets{};
    VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocation.descriptorPool = descriptorPool;
    allocation.descriptorSetCount = layouts.size();
    allocation.pSetLayouts = layouts.data();
    check(vkAllocateDescriptorSets(device, &allocation, sets.data()),
          "Cannot allocate descriptor sets");
    sceneSet = sets[0];

    createBuffer(sceneBuffer, sizeof(SceneUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    // Empty light lists still need valid descriptors. Counts in the UBO are zero.
    createBuffer(pointBuffer, sizeof(PointLightGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    createBuffer(spotBuffer, sizeof(SpotLightGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    bindBuffer(sceneSet, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, sceneBuffer);
    bindBuffer(sceneSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pointBuffer);
    bindBuffer(sceneSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, spotBuffer);
    for (auto light : {shadows::Sun, shadows::Spotlight}) {
        VkDescriptorImageInfo image = shadows::descriptor(light);
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = sceneSet;
        write.dstBinding = 3 + light;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &image;
        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
    }
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
    VkDeviceSize alignment =
        std::max(VkDeviceSize(1), properties.limits.minUniformBufferOffsetAlignment);
    modelStride = (sizeof(ModelUniform) + alignment - 1) / alignment * alignment;
    createBuffer(modelBuffer, modelStride * (models.size() + 1),
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    for (size_t i = 0; i < textureMaterials.size(); ++i) {
        auto& material = textureMaterials[i];
        material.descriptor = sets[i + 1];
        // Range is one model; the draw call selects its offset in the shared buffer.
        VkDescriptorBufferInfo bufferInfo{modelBuffer.handle, 0, sizeof(ModelUniform)};
        VkDescriptorImageInfo images[] = {
            {textureSampler, material.albedo.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {textureSampler, material.specular.view ? material.specular.view : blackTexture.view,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {textureSampler, material.emissive.view ? material.emissive.view : blackTexture.view,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
        VkWriteDescriptorSet writes[4]{};
        for (uint32_t binding = 0; binding < 4; ++binding) {
            writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[binding].dstSet = material.descriptor;
            writes[binding].dstBinding = binding;
            writes[binding].descriptorCount = 1;
            writes[binding].descriptorType = binding == 0
                                                 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                                                 : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            if (binding == 0) {
                writes[binding].pBufferInfo = &bufferInfo;
            } else {
                writes[binding].pImageInfo = &images[binding - 1];
            }
        }
        vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
    }
    VkDescriptorSetLayout pipelineSets[] = {sceneLayout, modelLayout};
    VkPipelineLayoutCreateInfo pipeline{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline.setLayoutCount = 2;
    pipeline.pSetLayouts = pipelineSets;
    VkPushConstantRange samplingRange{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SamplingPush)};
    pipeline.pushConstantRangeCount = 1;
    pipeline.pPushConstantRanges = &samplingRange;
    check(vkCreatePipelineLayout(device, &pipeline, nullptr, &pipelineLayout),
          "Cannot create pipeline layout");
}

VkShaderModule loadShader(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error(std::string("Cannot open shader: ") + path);
    }
    size_t size = static_cast<size_t>(file.tellg());
    if (size == 0 || size % 4 != 0) {
        throw std::runtime_error("Invalid SPIR-V file");
    }
    std::vector<uint32_t> code(size / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), size)) {
        throw std::runtime_error("Cannot read shader");
    }
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = size;
    info.pCode = code.data();
    VkShaderModule shader{};
    check(vkCreateShaderModule(graphics::internal::context.device, &info, nullptr, &shader),
          "Cannot create shader module");
    return shader;
}

VkPipeline createPipeline(VkShaderModule vertex, VkShaderModule fragment,
                          VkPrimitiveTopology topology, bool lit) {
    VkPipelineShaderStageCreateInfo stages[2]{};
    for (auto& stage : stages) {
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.pName = "main";
    }
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertex;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragment;
    VkVertexInputBindingDescription binding{0, uint32_t(lit ? sizeof(Vertex) : sizeof(LightVertex)),
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attributes[] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, sizeof(Vec3)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)}};
    VkPipelineVertexInputStateCreateInfo input{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    input.vertexBindingDescriptionCount = 1;
    input.pVertexBindingDescriptions = &binding;
    input.vertexAttributeDescriptionCount = lit ? 3 : 2;
    input.pVertexAttributeDescriptions = attributes;
    VkPipelineInputAssemblyStateCreateInfo assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = topology;
    VkPipelineViewportStateCreateInfo viewport{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = lit ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo samples{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ? VK_FALSE : VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendAttachmentState attachment{};
    attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blend{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1;
    blend.pAttachments = &attachment;
    VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = states;
    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &samples;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = pipelineLayout;
    info.renderPass = graphics::internal::context.render_pass;
    VkPipeline pipeline{};
    check(vkCreateGraphicsPipelines(graphics::internal::context.device, VK_NULL_HANDLE, 1, &info,
                                    nullptr, &pipeline),
          "Cannot create graphics pipeline");
    return pipeline;
}

void createPipelines() {
    std::array<VkShaderModule, 4> shaders{};
    auto device = graphics::internal::context.device;
    try {
        shaders[0] = loadShader("shaders/torus.vert.spv");
        shaders[1] = loadShader("shaders/torus.frag.spv");
        shaders[2] = loadShader("shaders/light.vert.spv");
        shaders[3] = loadShader("shaders/light.frag.spv");
        torusPipeline =
            createPipeline(shaders[0], shaders[1], VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true);
        markerPipeline =
            createPipeline(shaders[2], shaders[3], VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false);
        linePipeline =
            createPipeline(shaders[2], shaders[3], VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false);
    } catch (...) {
        for (auto shader : shaders) {
            if (shader) {
                vkDestroyShaderModule(device, shader, nullptr);
            }
        }
        throw;
    }
    for (auto shader : shaders) {
        vkDestroyShaderModule(device, shader, nullptr);
    }
}

void addCube(std::vector<LightVertex>& vertices, Vec3 center, Vec3 color) {
    constexpr float halfSize = 0.10f;
    const Vec3 corners[] = {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
                            {-1, -1, 1},  {1, -1, 1},  {1, 1, 1},  {-1, 1, 1}};
    const int indices[] = {0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
                           3, 7, 6, 3, 6, 2, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3};
    for (int index : indices) {
        vertices.push_back({center + corners[index] * halfSize, color});
    }
}

void addLine(std::vector<LightVertex>& vertices, Vec3 start, Vec3 end) {
    vertices.push_back({start, {1, 1, 1}});
    vertices.push_back({end, {1, 1, 1}});
}

void addCone(std::vector<LightVertex>& vertices, const SpotLight& light, float angle) {
    constexpr int segments = 32;
    constexpr float length = 2;
    Vec3 direction = normalize(light.direction);
    Vec3 reference = std::abs(direction.y) > 0.95f ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
    Vec3 right = normalize(cross(direction, reference));
    Vec3 up = cross(right, direction);
    Vec3 center = light.position + direction * length;
    float radius = length * std::tan(radians(angle));
    auto point = [&](int i) {
        float a = 2 * pi * i / segments;
        return center + (right * std::cos(a) + up * std::sin(a)) * radius;
    };
    for (int i = 0; i < segments; ++i) {
        addLine(vertices, point(i), point(i + 1));
        if (i % 8 == 0) {
            addLine(vertices, light.position, point(i));
        }
    }
}

void updateDeviceVertices(Buffer& buffer, const std::vector<LightVertex>& vertices,
                          std::vector<LightVertex>& cached) {
    size_t bytes = vertices.size() * sizeof(LightVertex);
    if (cached.size() == vertices.size() &&
        (bytes == 0 || std::memcmp(cached.data(), vertices.data(), bytes) == 0)) {
        return;
    }
    Buffer replacement;
    if (bytes != 0) {
        textures::uploadBuffer(vertices.data(), bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                               replacement.handle, replacement.allocation);
        replacement.size = bytes;
    }
    destroyBuffer(buffer);
    buffer = replacement;
    cached = vertices;
}

void updateMarkers() {
    std::vector<LightVertex> cubes, lines;
    if (showLights) {
        for (const auto& light : pointLights) {
            addCube(cubes, light.position, light.color);
        }
        for (const auto& light : spotLights) {
            addCube(cubes, light.position, light.color);
            addLine(lines, light.position, light.position + normalize(light.direction) * 2.5f);
            addCone(lines, light, light.innerAngle);
            addCone(lines, light, light.outerAngle);
        }
    }
    markerCount = static_cast<uint32_t>(cubes.size());
    lineCount = static_cast<uint32_t>(lines.size());
    updateDeviceVertices(markerBuffer, cubes, cachedMarkers);
    updateDeviceVertices(lineBuffer, lines, cachedLines);
}

Mat4 modelTransform(const Model& model) {
    return translation(model.position) * rotationZ(radians(model.rotation.z)) *
           rotationY(radians(model.rotation.y + animationAngle)) *
           rotationX(radians(model.rotation.x)) * scale(model.scale);
}

Mat4 sunMatrix() {
    Vec3 direction = normalize(directionalDirection);
    Vec3 center{0, -0.8f, 0};
    return orthographic(shadowCoverage, 1, 0.1f, 40) *
           lookAt(center - direction * 18, direction);
}

Mat4 spotlightMatrix(const SpotLight& light) {
    float fieldOfView = radians(2 * std::max(light.outerAngle, 0.5f));
    return perspective(fieldOfView, 1, 0.1f, 45) * lookAt(light.position, light.direction);
}

SceneUniform updateBuffers() {
    auto extent = graphics::internal::context.swapchain_extent;
    float aspect = float(extent.width) / std::max(extent.height, 1u);
    float yaw = radians(camera.yaw), pitch = radians(camera.pitch);
    Vec3 forward{std::cos(pitch) * std::cos(yaw), std::sin(pitch), std::cos(pitch) * std::sin(yaw)};
    Mat4 projection = camera.perspective ? perspective(radians(camera.fov), aspect, 0.1f, 100.0f)
                                         : orthographic(camera.orthoHeight, aspect, 0.1f, 100.0f);
    SceneUniform scene{};
    scene.viewProjection = projection * lookAt(camera.position, forward);
    scene.cameraPosition = pack(camera.position, 1);
    scene.ambient = pack(ambientColor, ambientIntensity);
    scene.directionalDirection = pack(normalize(directionalDirection));
    scene.directionalColor = pack(directionalColor, directionalIntensity);
    scene.lightCounts = {int32_t(pointLights.size()), int32_t(spotLights.size()), sunShadows, 0};
    scene.sunViewProjection = sunMatrix();
    upload(sceneBuffer, &scene, sizeof(scene));

    std::vector<PointLightGPU> points;
    for (const auto& light : pointLights) {
        points.push_back({pack(light.position, 1), pack(light.color, light.intensity)});
    }
    std::vector<SpotLightGPU> spots;
    for (const auto& light : spotLights) {
        spots.push_back(
            {pack(light.position, 1),
             pack(light.color, light.intensity),
             pack(normalize(light.direction)),
             {std::cos(radians(light.innerAngle)), std::cos(radians(light.outerAngle)),
              float(light.castsShadow), 0},
             spotlightMatrix(light)});
    }
    ensureCapacity(pointBuffer, points.size() * sizeof(PointLightGPU),
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    ensureCapacity(spotBuffer, spots.size() * sizeof(SpotLightGPU),
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    upload(pointBuffer, points.data(), points.size() * sizeof(PointLightGPU));
    upload(spotBuffer, spots.data(), spots.size() * sizeof(SpotLightGPU));
    bindBuffer(sceneSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pointBuffer);
    bindBuffer(sceneSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, spotBuffer);
    auto* modelData = static_cast<unsigned char*>(modelBuffer.mapped);
    for (size_t i = 0; i < models.size(); ++i) {
        const auto& model = models[i];
        ModelUniform data{modelTransform(model), pack(model.material.albedo, 1),
                          pack(model.material.specular, model.material.shininess)};
        std::memcpy(modelData + i * modelStride, &data, sizeof(data));
    }
    const ModelUniform floor{identity(), {0.27f, 0.30f, 0.34f, 1}, {0, 0, 0, 48}};
    std::memcpy(modelData + models.size() * modelStride, &floor, sizeof(floor));
    check(vmaFlushAllocation(graphics::internal::context.allocator, modelBuffer.allocation, 0,
                             VK_WHOLE_SIZE),
          "Cannot flush dynamic model buffer");
    updateMarkers();
    return scene;
}

bool editVector(const char* label, Vec3& value, float speed, float minimum = 0, float maximum = 0) {
    float data[] = {value.x, value.y, value.z};
    ImGuiSliderFlags flags =
        minimum < maximum ? ImGuiSliderFlags_AlwaysClamp : ImGuiSliderFlags_None;
    if (!ImGui::DragFloat3(label, data, speed, minimum, maximum, "%.2f", flags)) {
        return false;
    }
    value = {data[0], data[1], data[2]};
    return true;
}

void editColor(const char* label, Vec3& value) {
    float data[] = {value.x, value.y, value.z};
    if (ImGui::ColorEdit3(label, data)) {
        value = {data[0], data[1], data[2]};
    }
}

void editIntensity(float& value) {
    ImGui::DragFloat("Intensity", &value, 0.05f, 0, 1000, "%.2f", ImGuiSliderFlags_AlwaysClamp);
}

void cameraUI() {
    if (!ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }
    editVector("Camera position", camera.position, 0.05f);
    ImGui::SliderFloat("Yaw", &camera.yaw, -180, 180, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Pitch", &camera.pitch, -89, 89, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
    ImGui::Checkbox("Perspective", &camera.perspective);
    ImGui::SliderFloat("Field of view", &camera.fov, 15, 100, "%.1f deg",
                       ImGuiSliderFlags_AlwaysClamp);
    if (!camera.perspective) {
        ImGui::SliderFloat("View height", &camera.orthoHeight, 1, 20, "%.2f",
                           ImGuiSliderFlags_AlwaysClamp);
    }
    if (ImGui::Button("Reset camera")) {
        camera = Camera{};
    }
}

void modelsUI() {
    if (!ImGui::CollapsingHeader("Tori and materials", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }
    for (size_t i = 0; i < models.size(); ++i) {
        ImGui::PushID(int(i));
        ImGui::SetNextItemOpen(i == 0, ImGuiCond_Once);
        if (ImGui::TreeNode("Model", "Torus %zu", i + 1)) {
            auto& model = models[i];
            editVector("Position", model.position, 0.02f);
            editVector("Rotation", model.rotation, 0.5f, -180, 180);
            editVector("Scale", model.scale, 0.01f, 0.1f, 3);
            const char* textureNames[] = {"Tiles", "Copper (albedo only)", "Neon"};
            ImGui::Combo("Texture material", &model.textureIndex, textureNames, 3);
            editColor("Albedo tint", model.material.albedo);
            editColor("Specular color", model.material.specular);
            ImGui::SliderFloat("Shininess", &model.material.shininess, 1, 256, "%.0f",
                               ImGuiSliderFlags_AlwaysClamp);
            ImGui::Checkbox("Animated texture sampling", &model.animatedSampling);
            ImGui::SliderFloat("Sampling strength", &model.samplingStrength, 0, 1, "%.2f",
                               ImGuiSliderFlags_AlwaysClamp);
            ImGui::TreePop();
        }
        ImGui::PopID();
    }
    ImGui::Checkbox("Animate tori", &animate);
    ImGui::SliderFloat("Rotation speed", &animationSpeed, 0, 90, "%.0f deg/s",
                       ImGuiSliderFlags_AlwaysClamp);
}

void directionalUI() {
    if (!ImGui::CollapsingHeader("Ambient and directional light")) {
        return;
    }
    editColor("Ambient color", ambientColor);
    ImGui::SliderFloat("Ambient intensity", &ambientIntensity, 0, 1, "%.2f",
                       ImGuiSliderFlags_AlwaysClamp);
    editVector("Light direction", directionalDirection, 0.02f, -1, 1);
    editColor("Directional color", directionalColor);
    ImGui::SliderFloat("Directional intensity", &directionalIntensity, 0, 3, "%.2f",
                       ImGuiSliderFlags_AlwaysClamp);
    ImGui::TextWrapped(
        "Directions point from the source into the scene. A zero vector uses (0,-1,0).");
}

void pointLightsUI() {
    if (!ImGui::CollapsingHeader("Point lights", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }
    if (ImGui::Button("Add point light")) {
        pointLights.push_back(PointLight{});
    }
    ImGui::SameLine();
    ImGui::Text("Count: %zu", pointLights.size());
    for (size_t i = 0; i < pointLights.size();) {
        ImGui::PushID(int(i));
        bool remove = false;
        if (ImGui::TreeNode("Point", "Point %zu", i + 1)) {
            auto& light = pointLights[i];
            editVector("Position", light.position, 0.03f);
            editColor("Color", light.color);
            editIntensity(light.intensity);
            remove = ImGui::Button("Remove point light");
            ImGui::TreePop();
        }
        ImGui::PopID();
        if (remove) {
            pointLights.erase(pointLights.begin() + i);
        } else {
            ++i;
        }
    }
}

void spotLightsUI() {
    if (!ImGui::CollapsingHeader("Spotlights", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }
    if (ImGui::Button("Add spotlight")) {
        spotLights.push_back(SpotLight{});
    }
    ImGui::SameLine();
    ImGui::Text("Count: %zu", spotLights.size());
    for (size_t i = 0; i < spotLights.size();) {
        ImGui::PushID(int(i));
        bool remove = false;
        if (ImGui::TreeNode("Spot", "Spot %zu", i + 1)) {
            auto& light = spotLights[i];
            ImGui::Checkbox("Cast shadow", &light.castsShadow);
            editVector("Position", light.position, 0.03f);
            editVector("Direction", light.direction, 0.02f, -10, 10);
            editColor("Color", light.color);
            editIntensity(light.intensity);
            ImGui::SliderFloat("Inner half-angle", &light.innerAngle, 0, 85, "%.1f deg",
                               ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Outer half-angle", &light.outerAngle, 0, 85, "%.1f deg",
                               ImGuiSliderFlags_AlwaysClamp);
            light.innerAngle = std::min(light.innerAngle, light.outerAngle);
            remove = ImGui::Button("Remove spotlight");
            ImGui::TreePop();
        }
        ImGui::PopID();
        if (remove) {
            spotLights.erase(spotLights.begin() + i);
        } else {
            ++i;
        }
    }
}

void shadowsUI() {
    if (!ImGui::CollapsingHeader("Shadows", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }
    ImGui::Checkbox("Sun shadow", &sunShadows);
    ImGui::SliderFloat("Sun coverage (side)", &shadowCoverage, 4, 30, "%.1f",
                       ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Depth bias", &shadowBias, 0, 8, "%.2f", ImGuiSliderFlags_AlwaysClamp);
}

void bindTorusMesh(VkCommandBuffer command) {
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(command, 0, 1, &vertexBuffer.handle, &offset);
    vkCmdBindIndexBuffer(command, indexBuffer.handle, 0, VK_INDEX_TYPE_UINT32);
}

void drawFloor(VkCommandBuffer command) {
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(command, 0, 1, &floorBuffer.handle, &offset);
    vkCmdDraw(command, 6, 1, 0, 0);
}

void renderShadowMap(VkCommandBuffer command, shadows::Light light, const Mat4& viewProjection,
                     bool enabled, uint32_t layer = 0) {
    shadows::begin(command, light, shadowBias, layer);
    if (enabled) {
        bindTorusMesh(command);
        for (const auto& model : models) {
            shadows::setTransform(command, viewProjection * modelTransform(model));
            vkCmdDrawIndexed(command, indexCount, 1, 0, 0, 0);
        }
        // The floor vertices are already in world space.
        shadows::setTransform(command, viewProjection);
        drawFloor(command);
    }
    shadows::end(command, light, layer);
}

void initializeShadows() {
    auto shader = loadShader("shaders/shadow.vert.spv");
    auto device = graphics::internal::context.device;
    try {
        shadows::initialize(shader, sizeof(Vertex));
    } catch (...) {
        vkDestroyShaderModule(device, shader, nullptr);
        throw;
    }
    vkDestroyShaderModule(device, shader, nullptr);
}

void drawVertices(VkCommandBuffer command, VkPipeline pipeline, const Buffer& buffer,
                  uint32_t count) {
    if (count == 0) {
        return;
    }
    VkDeviceSize offset = 0;
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindVertexBuffers(command, 0, 1, &buffer.handle, &offset);
    vkCmdDraw(command, count, 1, 0, 0);
}
} // namespace

bool initialize() {
    models[0].position = {-1.4f, 0, 0};
    models[1].position = {2.0f, 0.1f, 0};
    models[1].scale = {0.65f, 0.65f, 0.65f};
    models[0].animatedSampling = true;
    models[1].textureIndex = 2;
    try {
        createTorus();
        createFloor();
        createTextures();
        initializeShadows();
        createDescriptors();
        createPipelines();
        return true;
    } catch (const std::exception& error) {
        std::cerr << "Application initialization: " << error.what() << '\n';
        shutdown();
        return false;
    }
}

void shutdown() {
    auto& context = graphics::internal::context;
    vkDeviceWaitIdle(context.device);
    for (auto pipeline : {torusPipeline, markerPipeline, linePipeline}) {
        if (pipeline) {
            vkDestroyPipeline(context.device, pipeline, nullptr);
        }
    }
    if (pipelineLayout) {
        vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
    }
    if (descriptorPool) {
        vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
    }
    if (sceneLayout) {
        vkDestroyDescriptorSetLayout(context.device, sceneLayout, nullptr);
    }
    if (modelLayout) {
        vkDestroyDescriptorSetLayout(context.device, modelLayout, nullptr);
    }
    shadows::shutdown();
    for (auto* buffer : {&vertexBuffer, &indexBuffer, &floorBuffer, &sceneBuffer, &modelBuffer,
                         &pointBuffer, &spotBuffer, &markerBuffer, &lineBuffer}) {
        destroyBuffer(*buffer);
    }
    for (auto& material : textureMaterials) {
        textures::destroy(material.albedo);
        textures::destroy(material.specular);
        textures::destroy(material.emissive);
    }
    textures::destroy(blackTexture);
    if (textureSampler) {
        vkDestroySampler(context.device, textureSampler, nullptr);
    }
}

void update(double time) {
    samplingTime = float(time);
    float delta = previousTime > 0 ? float(std::clamp(time - previousTime, 0.0, 0.1)) : 0;
    previousTime = time;
    if (animate) {
        animationAngle = std::fmod(animationAngle + delta * animationSpeed, 360.0f);
    }
    ImGui::SetNextWindowPos({12, 12}, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize({420, 650}, ImGuiCond_FirstUseEver);
    ImGui::Begin("Lab 4: Shadow mapping");
    ImGui::Text("Variant 7 - Two tori and a floor");
    ImGui::Checkbox("Show light markers and cones", &showLights);
    ImGui::PushItemWidth(200);
    shadowsUI();
    cameraUI();
    modelsUI();
    directionalUI();
    pointLightsUI();
    spotLightsUI();
    ImGui::PopItemWidth();
    ImGui::End();
}

void render(const graphics::internal::FrameData& frame) {
    if (shadows::ensureSpotlightCapacity(static_cast<uint32_t>(spotLights.size()))) {
        auto image = shadows::descriptor(shadows::Spotlight);
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = sceneSet;
        write.dstBinding = 4;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &image;
        vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
    }
    const auto scene = updateBuffers();
    auto& context = graphics::internal::context;
    auto command = frame.command_buffer;
    check(vkResetCommandBuffer(command, 0), "Cannot reset command buffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(command, &begin), "Cannot begin command buffer");
    renderShadowMap(command, shadows::Sun, scene.sunViewProjection, sunShadows);
    // Clear unused layers too, keeping the complete sampled array in a readable layout.
    for (uint32_t i = 0; i < shadows::spotlightCapacity(); ++i) {
        bool enabled = i < spotLights.size() && spotLights[i].castsShadow;
        Mat4 projection = enabled ? spotlightMatrix(spotLights[i]) : identity();
        renderShadowMap(command, shadows::Spotlight, projection, enabled, i);
    }
    VkClearValue clear[2]{};
    clear[0].color = {{0.018f, 0.025f, 0.045f, 1}};
    clear[1].depthStencil = {1, 0};
    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    pass.renderPass = context.render_pass;
    pass.framebuffer = frame.framebuffer;
    pass.renderArea.extent = context.swapchain_extent;
    pass.clearValueCount = 2;
    pass.pClearValues = clear;
    vkCmdBeginRenderPass(command, &pass, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport viewport{
        0, 0, float(context.swapchain_extent.width), float(context.swapchain_extent.height), 0, 1};
    VkRect2D scissor{{0, 0}, context.swapchain_extent};
    vkCmdSetViewport(command, 0, 1, &viewport);
    vkCmdSetScissor(command, 0, 1, &scissor);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1,
                            &sceneSet, 0, nullptr);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, torusPipeline);
    bindTorusMesh(command);
    for (size_t i = 0; i < models.size(); ++i) {
        const auto& model = models[i];
        uint32_t dynamicOffset = uint32_t(i * modelStride);
        auto materialSet = textureMaterials[model.textureIndex].descriptor;
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 1, 1,
                                &materialSet, 1, &dynamicOffset);
        SamplingPush sampling{samplingTime, model.samplingStrength, int(model.animatedSampling)};
        vkCmdPushConstants(command, pipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(sampling), &sampling);
        vkCmdDrawIndexed(command, indexCount, 1, 0, 0, 0);
    }
    uint32_t floorOffset = uint32_t(models.size() * modelStride);
    auto floorMaterial = textureMaterials[floorMaterialIndex].descriptor;
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 1, 1,
                            &floorMaterial, 1, &floorOffset);
    const SamplingPush floorSampling{};
    vkCmdPushConstants(command, pipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                       sizeof(floorSampling), &floorSampling);
    drawFloor(command);
    drawVertices(command, markerPipeline, markerBuffer, markerCount);
    drawVertices(command, linePipeline, lineBuffer, lineCount);
    vkCmdEndRenderPass(command);
    check(vkEndCommandBuffer(command), "Cannot end command buffer");
}
} // namespace application
