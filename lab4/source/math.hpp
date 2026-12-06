#pragma once

#include <array>
#include <cmath>

namespace math {
constexpr float pi = 3.14159265358979323846f;

inline float radians(float degrees) {
    return degrees * pi / 180.0f;
}

struct Vec3 {
    float x{}, y{}, z{};
};

inline Vec3 operator+(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

inline Vec3 operator-(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline Vec3 operator*(Vec3 a, float s) {
    return {a.x * s, a.y * s, a.z * s};
}

inline float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline Vec3 normalize(Vec3 v) {
    float length = std::sqrt(dot(v, v));
    return length > 0.00001f ? v * (1.0f / length) : Vec3{0, -1, 0};
}

// Column-major matrices, matching GLSL. A * B applies B first.
using Mat4 = std::array<float, 16>;

inline Mat4 identity() {
    Mat4 m{};
    m[0] = m[5] = m[10] = m[15] = 1;
    return m;
}

inline Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 result{};
    for (int column = 0; column < 4; ++column) {
        for (int row = 0; row < 4; ++row) {
            for (int k = 0; k < 4; ++k) {
                result[column * 4 + row] += a[k * 4 + row] * b[column * 4 + k];
            }
        }
    }
    return result;
}

inline Mat4 translation(Vec3 v) {
    Mat4 m = identity();
    m[12] = v.x;
    m[13] = v.y;
    m[14] = v.z;
    return m;
}

inline Mat4 scale(Vec3 v) {
    Mat4 m = identity();
    m[0] = v.x;
    m[5] = v.y;
    m[10] = v.z;
    return m;
}

inline Mat4 rotationX(float angle) {
    Mat4 m = identity();
    float c = std::cos(angle), s = std::sin(angle);
    m[5] = c;
    m[6] = s;
    m[9] = -s;
    m[10] = c;
    return m;
}

inline Mat4 rotationY(float angle) {
    Mat4 m = identity();
    float c = std::cos(angle), s = std::sin(angle);
    m[0] = c;
    m[2] = -s;
    m[8] = s;
    m[10] = c;
    return m;
}

inline Mat4 rotationZ(float angle) {
    Mat4 m = identity();
    float c = std::cos(angle), s = std::sin(angle);
    m[0] = c;
    m[1] = s;
    m[4] = -s;
    m[5] = c;
    return m;
}

inline Mat4 lookAt(Vec3 eye, Vec3 forward) {
    Vec3 f = normalize(forward);
    Vec3 upAxis = std::abs(f.y) > 0.9999f ? Vec3{0, 0, 1} : Vec3{0, 1, 0};
    Vec3 right = normalize(cross(f, upAxis));
    Vec3 up = cross(right, f);
    Mat4 m = identity();
    m[0] = right.x;
    m[4] = right.y;
    m[8] = right.z;
    m[1] = up.x;
    m[5] = up.y;
    m[9] = up.z;
    m[2] = -f.x;
    m[6] = -f.y;
    m[10] = -f.z;
    m[12] = -dot(right, eye);
    m[13] = -dot(up, eye);
    m[14] = dot(f, eye);
    return m;
}

inline Mat4 perspective(float fov, float aspect, float nearPlane, float farPlane) {
    Mat4 m{};
    float f = 1.0f / std::tan(fov / 2);
    m[0] = f / aspect;
    m[5] = -f; // Vulkan viewport Y points down.
    m[10] = farPlane / (nearPlane - farPlane);
    m[11] = -1;
    m[14] = nearPlane * farPlane / (nearPlane - farPlane);
    return m; // Vulkan depth range: 0..1.
}

inline Mat4 orthographic(float height, float aspect, float nearPlane, float farPlane) {
    Mat4 m = identity();
    m[0] = 2 / (height * aspect);
    m[5] = -2 / height;
    m[10] = 1 / (nearPlane - farPlane);
    m[14] = nearPlane / (nearPlane - farPlane);
    return m;
}
} // namespace math
