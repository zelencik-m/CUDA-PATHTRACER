#pragma once

#include <cstddef>
#include <filesystem>
#include <vector>

#include "image/Color.h"

namespace pathtracer {

class Image {
public:
    Image(int width, int height);

    [[nodiscard]] int width() const noexcept;
    [[nodiscard]] int height() const noexcept;

    void set_pixel(int x, int y, const Color& color);
    [[nodiscard]] const Color& pixel(int x, int y) const;
    void write_ppm(const std::filesystem::path& path) const;

private:
    [[nodiscard]] std::size_t index(int x, int y) const;

    int width_;
    int height_;
    std::vector<Color> pixels_;
};

}  // namespace pathtracer
