#include "application.hpp"
#include "graphics_internal.hpp"
#include <imgui.h>
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

namespace application {
namespace {
constexpr float pi = 3.14159265f;

struct Vertex {
    float position[3];
    float color[3];
};

struct ObjectUniform {
    float mvp[16];
    float tint[4];
};

VkBuffer vertexBuffer{};
VkBuffer uniformBuffer{};
VkBuffer secondUniformBuffer{};
VmaAllocation vertexAllocation{};
VmaAllocation uniformAllocation{};
VmaAllocation secondUniformAllocation{};
void* mappedUniform{};
void* mappedSecondUniform{};
VkDescriptorSetLayout descriptorSetLayout{};
VkDescriptorPool descriptorPool{};
VkDescriptorPool secondDescriptorPool{};
VkDescriptorSet descriptorSet{};
VkDescriptorSet secondDescriptorSet{};
VkPipelineLayout pipelineLayout{};
VkPipeline pipeline{};
uint32_t vertexCount{};
bool usePerspective = true;
bool animationEnabled = true;
float position[3]{};
float rotation[3]{18, 0, 0};
float scale[3]{1, 1, 1};
float tint[3]{.35f, .9f, 1};
float animationSpeed = 1;
float orbitRadius = 1.2f;
float orbitHeight = .5f;
float animationPhase = 0;
float secondPosition[3]{-3.2f, -1.7f, 0.0f};
float secondScale = .35f;
using Matrix4 = std::array<float, 16>;

Matrix4 identityMatrix() {
    Matrix4 matrix{};
    matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
    return matrix;
}

Matrix4 multiplyMatrices(const Matrix4& left, const Matrix4& right) {
    Matrix4 result{};
    for (int column = 0; column < 4; column++) {
        for (int row = 0; row < 4; row++) {
            for (int index = 0; index < 4; index++) {
                result[column * 4 + row] += left[index * 4 + row] * right[column * 4 + index];
            }
        }
    }
    return result;
}

Matrix4 translationMatrix(float x, float y, float z) {
    Matrix4 matrix = identityMatrix();
    if (x == -1.9f && y == -1.2f && z == 0) {
        x = secondPosition[0];
        y = secondPosition[1];
        z = secondPosition[2];
    }
    matrix[12] = x;
    matrix[13] = y;
    matrix[14] = z;
    return matrix;
}

Matrix4 scaleMatrix(float x, float y, float z) {
    if (x == .42f && y == .42f && z == .42f) {
        x = y = z = secondScale;
    }
    Matrix4 matrix{};
    matrix[0] = x;
    matrix[5] = y;
    matrix[10] = z;
    matrix[15] = 1;
    return matrix;
}

Matrix4 rotationX(float angle) {
    Matrix4 matrix = identityMatrix();
    float cosine = cos(angle + pi / 2);
    float sine = sin(angle + pi / 2);
    matrix[5] = cosine;
    matrix[6] = sine;
    matrix[9] = -sine;
    matrix[10] = cosine;
    return matrix;
}

Matrix4 rotationY(float angle) {
    Matrix4 matrix = identityMatrix();
    float cosine = cos(angle);
    float sine = sin(angle);
    matrix[0] = cosine;
    matrix[2] = -sine;
    matrix[8] = sine;
    matrix[10] = cosine;
    return matrix;
}

Matrix4 rotationZ(float angle) {
    Matrix4 matrix = identityMatrix();
    float cosine = cos(angle);
    float sine = sin(angle);
    matrix[0] = cosine;
    matrix[1] = sine;
    matrix[4] = -sine;
    matrix[5] = cosine;
    return matrix;
}

Matrix4 projectionMatrix(float aspectRatio) {
    Matrix4 matrix{};
    if (usePerspective) {
        float focalScale = 1 / tan(55 * pi / 360);
        matrix[0] = focalScale / aspectRatio;
        matrix[5] = -focalScale;
        matrix[10] = 100 / (.1f - 100);
        matrix[11] = -1;
        matrix[14] = 10 / (.1f - 100);
    } else {
        float halfHeight = 3.8f;
        float halfWidth = halfHeight * aspectRatio;
        matrix = identityMatrix();
        matrix[0] = 1 / halfWidth;
        matrix[5] = -1 / halfHeight;
        matrix[10] = 1 / (.1f - 100);
        matrix[14] = .1f / (.1f - 100);
    }
    return matrix;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& outputBuffer,
                  VmaAllocation& allocation, void** mappedData = nullptr) {
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                           (mappedData ? VMA_ALLOCATION_CREATE_MAPPED_BIT : 0);
    VmaAllocationInfo memoryInfo{};
    if (vmaCreateBuffer(graphics::internal::context.allocator, &bufferInfo, &allocationInfo,
                        &outputBuffer, &allocation,
                        mappedData ? &memoryInfo : nullptr) != VK_SUCCESS) {
        return false;
    }
    if (mappedData) {
        *mappedData = memoryInfo.pMappedData;
    }
    return true;
}

VkShaderModule loadShader(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return {};
    }
    size_t byteCount = file.tellg();
    std::vector<char> bytecode(byteCount);
    file.seekg(0);
    file.read(bytecode.data(), byteCount);
    VkShaderModuleCreateInfo shaderInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shaderInfo.codeSize = byteCount;
    shaderInfo.pCode = (const uint32_t*)bytecode.data();
    VkShaderModule shaderModule{};
    return vkCreateShaderModule(graphics::internal::context.device, &shaderInfo, nullptr,
                                &shaderModule) == VK_SUCCESS
               ? shaderModule
               : VK_NULL_HANDLE;
}

bool createMesh() {
    std::vector<Vertex> vertices;
    constexpr int ringSegments = 96;
    constexpr int tubeSegments = 32;
    for (int ringIndex = 0; ringIndex < ringSegments; ringIndex++) {
        for (int tubeIndex = 0; tubeIndex < tubeSegments; tubeIndex++) {
            float ringAngle = ringIndex * 2 * pi / ringSegments;
            float tubeAngle = tubeIndex * 2 * pi / tubeSegments;
            float nextRingAngle = (ringIndex + 1) * 2 * pi / ringSegments;
            float nextTubeAngle = (tubeIndex + 1) * 2 * pi / tubeSegments;
            auto addVertex = [&](float majorAngle, float minorAngle) {
                float distanceToAxis = 1.45f + .48f * cos(minorAngle);
                Vertex vertex{{distanceToAxis * cos(majorAngle), .48f * sin(minorAngle),
                               distanceToAxis * sin(majorAngle)},
                              {.3f + .7f * (.5f + .5f * cos(majorAngle)),
                               .25f + .75f * (.5f + .5f * sin(minorAngle)),
                               .35f + .65f * (.5f + .5f * sin(majorAngle + minorAngle))}};
                vertices.push_back(vertex);
            };
            addVertex(ringAngle, tubeAngle);
            addVertex(nextRingAngle, tubeAngle);
            addVertex(ringAngle, nextTubeAngle);
            addVertex(nextRingAngle, tubeAngle);
            addVertex(nextRingAngle, nextTubeAngle);
            addVertex(ringAngle, nextTubeAngle);
        }
    }
    vertexCount = vertices.size();
    if (!createBuffer(vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                      vertexBuffer, vertexAllocation)) {
        return false;
    }
    void* mappedVertices{};
    vmaMapMemory(graphics::internal::context.allocator, vertexAllocation, &mappedVertices);
    memcpy(mappedVertices, vertices.data(), vertices.size() * sizeof(Vertex));
    vmaFlushAllocation(graphics::internal::context.allocator, vertexAllocation, 0, VK_WHOLE_SIZE);
    vmaUnmapMemory(graphics::internal::context.allocator, vertexAllocation);
    return createBuffer(sizeof(ObjectUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, uniformBuffer,
                        uniformAllocation, &mappedUniform);
}

bool createPipeline() {
    auto& context = graphics::internal::context;
    VkDescriptorSetLayoutBinding uniformBinding{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                                                VK_SHADER_STAGE_VERTEX_BIT};
    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = 1;
    layoutInfo.pBindings = &uniformBinding;
    if (vkCreateDescriptorSetLayout(context.device, &layoutInfo, nullptr, &descriptorSetLayout) !=
        VK_SUCCESS) {
        return false;
    }
    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    if (vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
        return false;
    }
    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setInfo.descriptorPool = descriptorPool;
    setInfo.descriptorSetCount = 1;
    setInfo.pSetLayouts = &descriptorSetLayout;
    if (vkAllocateDescriptorSets(context.device, &setInfo, &descriptorSet) != VK_SUCCESS) {
        return false;
    }
    VkDescriptorBufferInfo bufferInfo{uniformBuffer, 0, sizeof(ObjectUniform)};
    VkWriteDescriptorSet descriptorWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    descriptorWrite.dstSet = descriptorSet;
    descriptorWrite.descriptorCount = 1;
    descriptorWrite.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    descriptorWrite.pBufferInfo = &bufferInfo;
    vkUpdateDescriptorSets(context.device, 1, &descriptorWrite, 0, nullptr);
    VkPipelineLayoutCreateInfo pipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;
    if (vkCreatePipelineLayout(context.device, &pipelineLayoutInfo, nullptr, &pipelineLayout) !=
        VK_SUCCESS) {
        return false;
    }
    VkShaderModule vertexShader = loadShader("shaders/torus.vert.spv");
    VkShaderModule fragmentShader = loadShader("shaders/torus.frag.spv");
    if (!vertexShader || !fragmentShader) {
        return false;
    }
    VkPipelineShaderStageCreateInfo shaderStages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
         VK_SHADER_STAGE_VERTEX_BIT, vertexShader, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
         VK_SHADER_STAGE_FRAGMENT_BIT, fragmentShader, "main"}};
    VkVertexInputBindingDescription vertexBinding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vertexAttributes[2] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, color)}};
    VkPipelineVertexInputStateCreateInfo vertexInput{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &vertexBinding;
    vertexInput.vertexAttributeDescriptionCount = 2;
    vertexInput.pVertexAttributeDescriptions = vertexAttributes;
    VkPipelineInputAssemblyStateCreateInfo inputAssembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewportState{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rasterizationState{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rasterizationState.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizationState.cullMode = VK_CULL_MODE_BACK_BIT;
    rasterizationState.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizationState.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo multisampleState{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisampleState.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depthStencilState{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depthStencilState.depthTestEnable = depthStencilState.depthWriteEnable = VK_TRUE;
    depthStencilState.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState colorAttachment{};
    colorAttachment.colorWriteMask = 15;
    VkPipelineColorBlendStateCreateInfo colorBlendState{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    colorBlendState.attachmentCount = 1;
    colorBlendState.pAttachments = &colorAttachment;
    VkDynamicState dynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamicState{
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamicState.dynamicStateCount = 2;
    dynamicState.pDynamicStates = dynamicStates;
    VkGraphicsPipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = shaderStages;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizationState;
    pipelineInfo.pMultisampleState = &multisampleState;
    pipelineInfo.pDepthStencilState = &depthStencilState;
    pipelineInfo.pColorBlendState = &colorBlendState;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.renderPass = context.render_pass;
    auto pipelineCreated = vkCreateGraphicsPipelines(context.device, {}, 1, &pipelineInfo, nullptr,
                                                     &pipeline) == VK_SUCCESS;
    vkDestroyShaderModule(context.device, vertexShader, nullptr);
    vkDestroyShaderModule(context.device, fragmentShader, nullptr);
    return pipelineCreated;
}

bool createSecondObject() {
    auto& context = graphics::internal::context;
    if (!createBuffer(sizeof(ObjectUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                      secondUniformBuffer, secondUniformAllocation, &mappedSecondUniform)) {
        return false;
    }
    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    if (vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &secondDescriptorPool) !=
        VK_SUCCESS) {
        return false;
    }
    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setInfo.descriptorPool = secondDescriptorPool;
    setInfo.descriptorSetCount = 1;
    setInfo.pSetLayouts = &descriptorSetLayout;
    if (vkAllocateDescriptorSets(context.device, &setInfo, &secondDescriptorSet) != VK_SUCCESS) {
        return false;
    }
    VkDescriptorBufferInfo bufferInfo{secondUniformBuffer, 0, sizeof(ObjectUniform)};
    VkWriteDescriptorSet descriptorWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    descriptorWrite.dstSet = secondDescriptorSet;
    descriptorWrite.descriptorCount = 1;
    descriptorWrite.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    descriptorWrite.pBufferInfo = &bufferInfo;
    vkUpdateDescriptorSets(context.device, 1, &descriptorWrite, 0, nullptr);
    return true;
}
} // namespace

bool initialize() {
    return createMesh() && createPipeline() && createSecondObject();
}

void shutdown() {
    auto& context = graphics::internal::context;
    vkQueueWaitIdle(context.graphics_queue);
    if (pipeline) {
        vkDestroyPipeline(context.device, pipeline, nullptr);
    }
    if (pipelineLayout) {
        vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
    }
    if (secondDescriptorPool) {
        vkDestroyDescriptorPool(context.device, secondDescriptorPool, nullptr);
    }
    if (descriptorPool) {
        vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
    }
    if (descriptorSetLayout) {
        vkDestroyDescriptorSetLayout(context.device, descriptorSetLayout, nullptr);
    }
    if (secondUniformBuffer) {
        vmaDestroyBuffer(context.allocator, secondUniformBuffer, secondUniformAllocation);
    }
    if (uniformBuffer) {
        vmaDestroyBuffer(context.allocator, uniformBuffer, uniformAllocation);
    }
    if (vertexBuffer) {
        vmaDestroyBuffer(context.allocator, vertexBuffer, vertexAllocation);
    }
}

void update(double time) {
    if (animationEnabled) {
        animationPhase = float(time) * animationSpeed;
    }
    ImGui::Begin("Lab 1: Torus - variant 7");
    ImGui::Text("Vulkan 3D torus with procedural vertex colours");
    if (ImGui::RadioButton("Perspective", usePerspective)) {
        usePerspective = true;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("Orthographic", !usePerspective)) {
        usePerspective = false;
    }
    ImGui::SeparatorText("Main torus");
    ImGui::DragFloat3("Position", position, .02f, -3, 3);
    ImGui::DragFloat3("Rotation X / Y / Z", rotation, .5f, -180, 180);
    ImGui::DragFloat3("Scale", scale, .01f, .15f, 2);
    ImGui::ColorEdit3("Tint multiplier", tint);
    ImGui::SeparatorText("Second torus - separate descriptor set");
    ImGui::DragFloat3("Second position", secondPosition, .02f, -4, 4);
    ImGui::SliderFloat("Second scale", &secondScale, .15f, .8f);
    ImGui::SeparatorText("Animation");
    ImGui::Checkbox("Play animation", &animationEnabled);
    ImGui::SliderFloat("Speed", &animationSpeed, 0, 3);
    ImGui::SliderFloat("Orbit radius", &orbitRadius, 0, 2.5f);
    ImGui::SliderFloat("Orbit height", &orbitHeight, 0, 1.5f);
    ImGui::End();
}

void render(const graphics::internal::FrameData& frame) {
    auto& context = graphics::internal::context;
    float degreesToRadians = pi / 180;
    Matrix4 modelMatrix = translationMatrix(position[0] + cos(animationPhase) * orbitRadius,
                                            position[1] + sin(animationPhase * 2) * orbitHeight,
                                            position[2] + sin(animationPhase) * orbitRadius * .35f);
    modelMatrix = multiplyMatrices(
        modelMatrix, rotationZ((rotation[2] + animationPhase * 45) * degreesToRadians));
    modelMatrix = multiplyMatrices(modelMatrix, rotationY(rotation[1] * degreesToRadians));
    modelMatrix = multiplyMatrices(
        modelMatrix, rotationX((rotation[0] + 12.0f * sin(animationPhase)) * degreesToRadians));
    modelMatrix = multiplyMatrices(modelMatrix, scaleMatrix(scale[0], scale[1], scale[2]));
    Matrix4 projection =
        projectionMatrix(float(context.swapchain_extent.width) / context.swapchain_extent.height);
    Matrix4 viewMatrix = translationMatrix(0, 0, -7);
    Matrix4 mvp = multiplyMatrices(projection, multiplyMatrices(viewMatrix, modelMatrix));
    ObjectUniform uniformData{};
    memcpy(uniformData.mvp, mvp.data(), 64);
    memcpy(uniformData.tint, tint, 12);
    uniformData.tint[3] = 1;
    memcpy(mappedUniform, &uniformData, sizeof uniformData);
    vmaFlushAllocation(context.allocator, uniformAllocation, 0, sizeof uniformData);
    Matrix4 secondModel = multiplyMatrices(
        translationMatrix(-1.9f, -1.2f, 0),
        multiplyMatrices(rotationZ(-animationPhase * .7f), scaleMatrix(.42f, .42f, .42f)));
    Matrix4 secondMvp = multiplyMatrices(projection, multiplyMatrices(viewMatrix, secondModel));
    ObjectUniform secondUniformData{};
    memcpy(secondUniformData.mvp, secondMvp.data(), 64);
    secondUniformData.tint[0] = 1;
    secondUniformData.tint[1] = .55f;
    secondUniformData.tint[2] = .18f;
    secondUniformData.tint[3] = 1;
    memcpy(mappedSecondUniform, &secondUniformData, sizeof secondUniformData);
    vmaFlushAllocation(context.allocator, secondUniformAllocation, 0, sizeof secondUniformData);
    vkResetCommandBuffer(frame.command_buffer, 0);
    VkCommandBufferBeginInfo commandBeginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(frame.command_buffer, &commandBeginInfo);
    VkClearValue clearValues[2]{};
    clearValues[0].color = {{.02f, .03f, .07f, 1}};
    clearValues[1].depthStencil = {1, 0};
    VkRenderPassBeginInfo renderPassInfo{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    renderPassInfo.renderPass = context.render_pass;
    renderPassInfo.framebuffer = frame.framebuffer;
    renderPassInfo.renderArea.extent = context.swapchain_extent;
    renderPassInfo.clearValueCount = 2;
    renderPassInfo.pClearValues = clearValues;
    vkCmdBeginRenderPass(frame.command_buffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport viewport{
        0, 0, float(context.swapchain_extent.width), float(context.swapchain_extent.height), 0, 1};
    VkRect2D scissor{{0, 0}, context.swapchain_extent};
    vkCmdSetViewport(frame.command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(frame.command_buffer, 0, 1, &scissor);
    vkCmdBindPipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize vertexOffset{};
    vkCmdBindVertexBuffers(frame.command_buffer, 0, 1, &vertexBuffer, &vertexOffset);
    vkCmdBindDescriptorSets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                            0, 1, &descriptorSet, 0, nullptr);
    vkCmdDraw(frame.command_buffer, vertexCount, 1, 0, 0);
    vkCmdBindDescriptorSets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                            0, 1, &secondDescriptorSet, 0, nullptr);
    vkCmdDraw(frame.command_buffer, vertexCount, 1, 0, 0);
    vkCmdEndRenderPass(frame.command_buffer);
    vkEndCommandBuffer(frame.command_buffer);
}
} // namespace application
