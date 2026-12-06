#include "application.hpp"
#include "math.hpp"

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
};

struct LightVertex {
    Vec3 position, color;
};

struct Camera {
    Vec3 position{0, 1, 10};
    float yaw = -90, pitch = -5, fov = 55, orthoHeight = 7;
    bool perspective = true;
};

struct Material {
    Vec3 albedo{0.3f, 0.7f, 0.9f};
    Vec3 specular{1, 1, 1};
    float shininess = 64;
};

struct Model {
    Vec3 position{}, rotation{65, 0, 0}, scale{0.85f, 0.85f, 0.85f};
    Material material;
};

struct PointLight {
    Vec3 position{-2, 2, 3}, color{1, 0.5f, 0.25f};
    float intensity = 12;
};

struct SpotLight {
    Vec3 position{3, 3, 4}, color{0.5f, 0.7f, 1}, direction{-2, -3, -4};
    float intensity = 28, innerAngle = 18, outerAngle = 28;
};

struct alignas(16) Float4 {
    float x{}, y{}, z{}, w{};
};

struct SceneUniform {
    Mat4 viewProjection;
    Float4 cameraPosition, ambient, directionalDirection, directionalColor;
    std::array<int32_t, 4> lightCounts{};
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
};

static_assert(sizeof(SceneUniform) == 144 && sizeof(ModelUniform) == 96);
static_assert(sizeof(PointLightGPU) == 32 && sizeof(SpotLightGPU) == 64);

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
float ambientIntensity = 0.08f, directionalIntensity = 0.45f;
bool showLights = true, animate = false;
float animationSpeed = 25, animationAngle = 0;
double previousTime = 0;

Buffer vertexBuffer, sceneBuffer, pointBuffer, spotBuffer, markerBuffer, lineBuffer;
std::array<Buffer, 2> modelBuffers;
uint32_t vertexCount = 0, markerCount = 0, lineCount = 0;
VkDescriptorSetLayout sceneLayout{}, modelLayout{};
VkDescriptorPool descriptorPool{};
VkDescriptorSet sceneSet{};
std::array<VkDescriptorSet, 2> modelSets{};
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
    vertices.reserve(rings * sides * 6);
    auto addVertex = [&](float u, float v) {
        float radius = majorRadius + minorRadius * std::cos(v);
        Vec3 position{radius * std::cos(u), minorRadius * std::sin(v), radius * std::sin(u)};
        Vec3 normal{std::cos(v) * std::cos(u), std::sin(v), std::cos(v) * std::sin(u)};
        vertices.push_back({position, normal});
    };
    for (int i = 0; i < rings; ++i) {
        for (int j = 0; j < sides; ++j) {
            float u = i * 2 * pi / rings, nextU = (i + 1) * 2 * pi / rings;
            float v = j * 2 * pi / sides, nextV = (j + 1) * 2 * pi / sides;
            // Outward-facing triangles: cross(dP/dv,dP/du) points along the normal.
            addVertex(u, v);
            addVertex(u, nextV);
            addVertex(nextU, v);
            addVertex(nextU, v);
            addVertex(u, nextV);
            addVertex(nextU, nextV);
        }
    }
    vertexCount = static_cast<uint32_t>(vertices.size());
    createBuffer(vertexBuffer, vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    upload(vertexBuffer, vertices.data(), vertices.size() * sizeof(Vertex));
}

void createDescriptors() {
    auto device = graphics::internal::context.device;
    std::array<VkDescriptorSetLayoutBinding, 3> sceneBindings{
        {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
          VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
         {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
         {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}}};
    VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout.bindingCount = static_cast<uint32_t>(sceneBindings.size());
    layout.pBindings = sceneBindings.data();
    check(vkCreateDescriptorSetLayout(device, &layout, nullptr, &sceneLayout),
          "Cannot create scene layout");
    VkDescriptorSetLayoutBinding modelBinding{
        0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    layout.bindingCount = 1;
    layout.pBindings = &modelBinding;
    check(vkCreateDescriptorSetLayout(device, &layout, nullptr, &modelLayout),
          "Cannot create model layout");

    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 3},
                                    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 3;
    pool.poolSizeCount = 2;
    pool.pPoolSizes = sizes;
    check(vkCreateDescriptorPool(device, &pool, nullptr, &descriptorPool),
          "Cannot create descriptor pool");
    VkDescriptorSetLayout layouts[] = {sceneLayout, modelLayout, modelLayout};
    VkDescriptorSet sets[3]{};
    VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocation.descriptorPool = descriptorPool;
    allocation.descriptorSetCount = 3;
    allocation.pSetLayouts = layouts;
    check(vkAllocateDescriptorSets(device, &allocation, sets), "Cannot allocate descriptor sets");
    sceneSet = sets[0];
    modelSets = {sets[1], sets[2]};

    createBuffer(sceneBuffer, sizeof(SceneUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    // Empty light lists still need valid descriptors. Counts in the UBO are zero.
    createBuffer(pointBuffer, sizeof(PointLightGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    createBuffer(spotBuffer, sizeof(SpotLightGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    bindBuffer(sceneSet, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, sceneBuffer);
    bindBuffer(sceneSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pointBuffer);
    bindBuffer(sceneSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, spotBuffer);
    for (size_t i = 0; i < models.size(); ++i) {
        createBuffer(modelBuffers[i], sizeof(ModelUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        bindBuffer(modelSets[i], 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, modelBuffers[i]);
    }
    VkDescriptorSetLayout pipelineSets[] = {sceneLayout, modelLayout};
    VkPipelineLayoutCreateInfo pipeline{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline.setLayoutCount = 2;
    pipeline.pSetLayouts = pipelineSets;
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
    static_assert(sizeof(Vertex) == sizeof(LightVertex));
    VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attributes[] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0}, {1, 0, VK_FORMAT_R32G32B32_SFLOAT, sizeof(Vec3)}};
    VkPipelineVertexInputStateCreateInfo input{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    input.vertexBindingDescriptionCount = 1;
    input.pVertexBindingDescriptions = &binding;
    input.vertexAttributeDescriptionCount = 2;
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
    ensureCapacity(markerBuffer, cubes.size() * sizeof(LightVertex),
                   VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    ensureCapacity(lineBuffer, lines.size() * sizeof(LightVertex),
                   VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    upload(markerBuffer, cubes.data(), cubes.size() * sizeof(LightVertex));
    upload(lineBuffer, lines.data(), lines.size() * sizeof(LightVertex));
}

Mat4 modelTransform(const Model& model) {
    return translation(model.position) * rotationZ(radians(model.rotation.z)) *
           rotationY(radians(model.rotation.y + animationAngle)) *
           rotationX(radians(model.rotation.x)) * scale(model.scale);
}

void updateBuffers() {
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
    scene.lightCounts = {int32_t(pointLights.size()), int32_t(spotLights.size()), 0, 0};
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
             {std::cos(radians(light.innerAngle)), std::cos(radians(light.outerAngle)), 0, 0}});
    }
    ensureCapacity(pointBuffer, points.size() * sizeof(PointLightGPU),
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    ensureCapacity(spotBuffer, spots.size() * sizeof(SpotLightGPU),
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    upload(pointBuffer, points.data(), points.size() * sizeof(PointLightGPU));
    upload(spotBuffer, spots.data(), spots.size() * sizeof(SpotLightGPU));
    bindBuffer(sceneSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pointBuffer);
    bindBuffer(sceneSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, spotBuffer);
    for (size_t i = 0; i < models.size(); ++i) {
        const auto& model = models[i];
        ModelUniform data{modelTransform(model), pack(model.material.albedo, 1),
                          pack(model.material.specular, model.material.shininess)};
        upload(modelBuffers[i], &data, sizeof(data));
    }
    updateMarkers();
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
    if (!ImGui::CollapsingHeader("Tori and materials")) {
        return;
    }
    for (size_t i = 0; i < models.size(); ++i) {
        ImGui::PushID(int(i));
        if (ImGui::TreeNode("Model", "Torus %zu", i + 1)) {
            auto& model = models[i];
            editVector("Position", model.position, 0.02f);
            editVector("Rotation", model.rotation, 0.5f, -180, 180);
            editVector("Scale", model.scale, 0.01f, 0.1f, 3);
            editColor("Albedo", model.material.albedo);
            editColor("Specular color", model.material.specular);
            ImGui::SliderFloat("Shininess", &model.material.shininess, 1, 256, "%.0f",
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
    models[1].material.albedo = {0.9f, 0.35f, 0.15f};
    try {
        createTorus();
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
    for (auto* buffer :
         {&vertexBuffer, &sceneBuffer, &pointBuffer, &spotBuffer, &markerBuffer, &lineBuffer}) {
        destroyBuffer(*buffer);
    }
    for (auto& buffer : modelBuffers) {
        destroyBuffer(buffer);
    }
}

void update(double time) {
    float delta = previousTime > 0 ? float(std::clamp(time - previousTime, 0.0, 0.1)) : 0;
    previousTime = time;
    if (animate) {
        animationAngle = std::fmod(animationAngle + delta * animationSpeed, 360.0f);
    }
    ImGui::SetNextWindowPos({12, 12}, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize({350, 650}, ImGuiCond_FirstUseEver);
    ImGui::Begin("Lab 2: Camera and lighting");
    ImGui::Text("Variant 7 - Torus / Blinn-Phong");
    ImGui::Checkbox("Show light markers and cones", &showLights);
    cameraUI();
    modelsUI();
    directionalUI();
    pointLightsUI();
    spotLightsUI();
    ImGui::End();
}

void render(const graphics::internal::FrameData& frame) {
    updateBuffers();
    auto& context = graphics::internal::context;
    auto command = frame.command_buffer;
    check(vkResetCommandBuffer(command, 0), "Cannot reset command buffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(command, &begin), "Cannot begin command buffer");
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
    for (size_t i = 0; i < models.size(); ++i) {
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 1, 1,
                                &modelSets[i], 0, nullptr);
        drawVertices(command, torusPipeline, vertexBuffer, vertexCount);
    }
    drawVertices(command, markerPipeline, markerBuffer, markerCount);
    drawVertices(command, linePipeline, lineBuffer, lineCount);
    vkCmdEndRenderPass(command);
    check(vkEndCommandBuffer(command), "Cannot end command buffer");
}
}
