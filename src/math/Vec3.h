#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace pathtracer {

class Vec3 {
public:
    Vec3() = default;
    Vec3(double x, double y, double z);

    [[nodiscard]] double x() const noexcept;
    [[nodiscard]] double y() const noexcept;
    [[nodiscard]] double z() const noexcept;

    [[nodiscard]] double operator[](std::size_t index) const noexcept;
    [[nodiscard]] double& operator[](std::size_t index) noexcept;

    [[nodiscard]] Vec3 operator-() const noexcept;

    Vec3& operator+=(const Vec3& other) noexcept;
    Vec3& operator-=(const Vec3& other) noexcept;
    Vec3& operator*=(double scalar) noexcept;
    Vec3& operator/=(double scalar);

    [[nodiscard]] double length_squared() const noexcept;
    [[nodiscard]] double length() const noexcept;
    [[nodiscard]] Vec3 normalized() const;

private:
    double values_[3]{0.0, 0.0, 0.0};
};

[[nodiscard]] Vec3 operator+(Vec3 lhs, const Vec3& rhs) noexcept;
[[nodiscard]] Vec3 operator-(Vec3 lhs, const Vec3& rhs) noexcept;
[[nodiscard]] Vec3 operator*(const Vec3& lhs, const Vec3& rhs) noexcept;
[[nodiscard]] Vec3 operator*(Vec3 vector, double scalar) noexcept;
[[nodiscard]] Vec3 operator*(double scalar, Vec3 vector) noexcept;
[[nodiscard]] Vec3 operator/(Vec3 vector, double scalar);
[[nodiscard]] bool operator==(const Vec3& lhs, const Vec3& rhs) noexcept;

[[nodiscard]] double dot(const Vec3& lhs, const Vec3& rhs) noexcept;
[[nodiscard]] Vec3 cross(const Vec3& lhs, const Vec3& rhs) noexcept;
[[nodiscard]] Vec3 normalize(const Vec3& vector);
[[nodiscard]] Vec3 reflect(
    const Vec3& direction, const Vec3& normal) noexcept;
[[nodiscard]] Vec3 refract(
    const Vec3& unit_direction,
    const Vec3& normal,
    double refraction_ratio) noexcept;

using Point3 = Vec3;

// Definitions are in the header so every translation unit can inline them.

inline Vec3::Vec3(double x, double y, double z) : values_{x, y, z} {}

inline double Vec3::x() const noexcept {
    return values_[0];
}

inline double Vec3::y() const noexcept {
    return values_[1];
}

inline double Vec3::z() const noexcept {
    return values_[2];
}

inline double Vec3::operator[](std::size_t index) const noexcept {
    return values_[index];
}

inline double& Vec3::operator[](std::size_t index) noexcept {
    return values_[index];
}

inline Vec3 Vec3::operator-() const noexcept {
    return {-values_[0], -values_[1], -values_[2]};
}

inline Vec3& Vec3::operator+=(const Vec3& other) noexcept {
    values_[0] += other.values_[0];
    values_[1] += other.values_[1];
    values_[2] += other.values_[2];
    return *this;
}

inline Vec3& Vec3::operator-=(const Vec3& other) noexcept {
    values_[0] -= other.values_[0];
    values_[1] -= other.values_[1];
    values_[2] -= other.values_[2];
    return *this;
}

inline Vec3& Vec3::operator*=(double scalar) noexcept {
    values_[0] *= scalar;
    values_[1] *= scalar;
    values_[2] *= scalar;
    return *this;
}

inline Vec3& Vec3::operator/=(double scalar) {
    if (scalar == 0.0) {
        throw std::domain_error("cannot divide a vector by zero");
    }
    return *this *= 1.0 / scalar;
}

inline double Vec3::length_squared() const noexcept {
    return values_[0] * values_[0]
         + values_[1] * values_[1]
         + values_[2] * values_[2];
}

inline double Vec3::length() const noexcept {
    return std::sqrt(length_squared());
}

inline Vec3 Vec3::normalized() const {
    const double vector_length = length();
    if (vector_length == 0.0) {
        throw std::domain_error("cannot normalize a zero-length vector");
    }
    return *this / vector_length;
}

inline Vec3 operator+(Vec3 lhs, const Vec3& rhs) noexcept {
    return lhs += rhs;
}

inline Vec3 operator-(Vec3 lhs, const Vec3& rhs) noexcept {
    return lhs -= rhs;
}

inline Vec3 operator*(const Vec3& lhs, const Vec3& rhs) noexcept {
    return {lhs.x() * rhs.x(), lhs.y() * rhs.y(), lhs.z() * rhs.z()};
}

inline Vec3 operator*(Vec3 vector, double scalar) noexcept {
    return vector *= scalar;
}

inline Vec3 operator*(double scalar, Vec3 vector) noexcept {
    return vector *= scalar;
}

inline Vec3 operator/(Vec3 vector, double scalar) {
    return vector /= scalar;
}

inline bool operator==(const Vec3& lhs, const Vec3& rhs) noexcept {
    return lhs.x() == rhs.x() && lhs.y() == rhs.y() && lhs.z() == rhs.z();
}

inline double dot(const Vec3& lhs, const Vec3& rhs) noexcept {
    return lhs.x() * rhs.x() + lhs.y() * rhs.y() + lhs.z() * rhs.z();
}

inline Vec3 cross(const Vec3& lhs, const Vec3& rhs) noexcept {
    return {
        lhs.y() * rhs.z() - lhs.z() * rhs.y(),
        lhs.z() * rhs.x() - lhs.x() * rhs.z(),
        lhs.x() * rhs.y() - lhs.y() * rhs.x(),
    };
}

inline Vec3 normalize(const Vec3& vector) {
    return vector.normalized();
}

inline Vec3 reflect(const Vec3& direction, const Vec3& normal) noexcept {
    return direction - 2.0 * dot(direction, normal) * normal;
}

inline Vec3 refract(
    const Vec3& unit_direction,
    const Vec3& normal,
    double refraction_ratio) noexcept {

    const double cos_theta =
        std::min(dot(-unit_direction, normal), 1.0);
    const Vec3 perpendicular =
        refraction_ratio * (unit_direction + cos_theta * normal);
    const Vec3 parallel =
        -std::sqrt(std::abs(1.0 - perpendicular.length_squared())) * normal;
    return perpendicular + parallel;
}

}  // namespace pathtracer
