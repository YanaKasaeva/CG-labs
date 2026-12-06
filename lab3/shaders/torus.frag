#version 450
layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec2 uv;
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

layout(set = 1, binding = 1) uniform sampler2D albedoMap;
layout(set = 1, binding = 2) uniform sampler2D specularMap;
layout(set = 1, binding = 3) uniform sampler2D emissiveMap;
layout(push_constant) uniform Sampling {
    float time;
    float strength;
    int enabled;
    float padding;
} sampling;

vec3 surfaceAlbedo;
vec3 surfaceSpecular;

vec3 sampleMap(sampler2D image, vec2 coordinates) {
    if (sampling.enabled == 0) return texture(image, coordinates).rgb;
    float t = sampling.time;
    float s = sampling.strength;
    vec2 wave = vec2(sin(coordinates.y * 6.0 + t), cos(coordinates.x * 5.0 - t));
    vec2 firstUV = coordinates + s * (0.08 * wave + vec2(0.06 * t, 0.0));
    vec2 secondUV = coordinates * 1.8 + vec2(-0.04 * t, 0.05 * t);
    return mix(texture(image, firstUV).rgb, texture(image, secondUV).rgb, 0.35 * s);
}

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
    return radiance * (surfaceAlbedo * diffuse + surfaceSpecular * highlight);
}

void main() {
    vec2 coordinates = uv * vec2(4.0, 2.0);
    surfaceAlbedo = sampleMap(albedoMap, coordinates) * model.albedo.rgb;
    surfaceSpecular = sampleMap(specularMap, coordinates) * model.specular.rgb;
    if (sampling.enabled != 0) {
        vec3 modulation = 0.8 + 0.2 * cos(sampling.time + vec3(0.0, 2.0, 4.0));
        surfaceAlbedo *= mix(vec3(1.0), modulation, sampling.strength);
    }
    vec3 N = normalize(worldNormal);
    vec3 V = safeNormalize(scene.cameraPosition.xyz - worldPosition);
    vec3 color = scene.ambient.rgb * scene.ambient.w * surfaceAlbedo;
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
    // Emission bypasses lighting: these texels remain visible when every light is off.
    color += sampleMap(emissiveMap, coordinates);
    outColor = vec4(color, 1.0);
}
