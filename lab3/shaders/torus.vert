#version 450
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(set = 0, binding = 0, std140) uniform Scene {
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 ambient;
    vec4 directionalDirection;
    vec4 directionalColor;
    ivec4 lightCounts;
} scene;

layout(set = 1, binding = 0, std140) uniform Model {
    mat4 transform;
    vec4 albedo;
    vec4 specular;
} model;
layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 worldNormal;
layout(location = 2) out vec2 uv;

void main() {
    vec4 position = model.transform * vec4(inPosition, 1.0);
    worldPosition = position.xyz;
    worldNormal = transpose(inverse(mat3(model.transform))) * inNormal;
    uv = inUV;
    gl_Position = scene.viewProjection * position;
}
