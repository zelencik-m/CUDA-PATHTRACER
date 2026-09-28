#pragma once

#include <cstddef>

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

}  // namespace pathtracer
