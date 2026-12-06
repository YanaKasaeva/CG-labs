#version 450
layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 0) out vec4 outColor;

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
    vec4 specular; // RGB: highlight color, W: shininess.
} model;

struct PointLight {
    vec4 position;
    vec4 color; // RGB: color, W: intensity.
};

struct SpotLight {
    vec4 position;
    vec4 color;
    vec4 direction;
    vec4 angles; // cos(inner half-angle), cos(outer half-angle).
};

layout(set = 0, binding = 1, std430) readonly buffer PointLights {
    PointLight lights[];
} points;

layout(set = 0, binding = 2, std430) readonly buffer SpotLights {
    SpotLight lights[];
} spots;

vec3 safeNormalize(vec3 v) {
    return v * inversesqrt(max(dot(v, v), 0.000001));
}

vec3 blinnPhong(vec3 L, vec3 radiance, vec3 N, vec3 V) {
    float diffuse = max(dot(N, L), 0.0);
    vec3 H = safeNormalize(L + V);
    float highlight = diffuse > 0.0 ? pow(max(dot(N, H), 0.0), model.specular.w) : 0.0;
    return radiance * (model.albedo.rgb * diffuse + model.specular.rgb * highlight);
}

void main() {
    vec3 N = normalize(worldNormal);
    vec3 V = safeNormalize(scene.cameraPosition.xyz - worldPosition);
    vec3 color = scene.ambient.rgb * scene.ambient.w * model.albedo.rgb;
    color += blinnPhong(-scene.directionalDirection.xyz,
                        scene.directionalColor.rgb * scene.directionalColor.w, N, V);
    for (int i = 0; i < scene.lightCounts.x; ++i) {
        PointLight light = points.lights[i];
        vec3 delta = light.position.xyz - worldPosition;
        float distanceSquared = max(dot(delta, delta), 0.0001);
        color += blinnPhong(safeNormalize(delta), light.color.rgb * light.color.w / distanceSquared,
                            N, V);
    }
    for (int i = 0; i < scene.lightCounts.y; ++i) {
        SpotLight light = spots.lights[i];
        vec3 delta = light.position.xyz - worldPosition;
        float distanceSquared = max(dot(delta, delta), 0.0001);
        vec3 L = safeNormalize(delta);
        float cosine = dot(-L, light.direction.xyz);
        float inner = light.angles.x, outer = light.angles.y;
        float cone =
            inner > outer + 0.000001 ? smoothstep(outer, inner, cosine) : step(outer, cosine);
        color += blinnPhong(L, light.color.rgb * light.color.w * cone / distanceSquared, N, V);
    }
    outColor = vec4(color, 1.0);
}
