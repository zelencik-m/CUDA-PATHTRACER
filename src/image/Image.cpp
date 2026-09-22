#include "image/Image.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace pathtracer {
namespace {

int color_channel_to_byte(double linear_channel) {
    const double nonnegative = std::max(linear_channel, 0.0);
    const double gamma_corrected = std::sqrt(nonnegative);
    const double clamped = std::clamp(gamma_corrected, 0.0, 1.0);
    return static_cast<int>(255.999 * clamped);
}

}  // namespace

Image::Image(int width, int height)
    : width_(width), height_(height) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("image dimensions must be positive");
    }

    pixels_.resize(
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
}

int Image::width() const noexcept {
    return width_;
}

int Image::height() const noexcept {
    return height_;
}

void Image::set_pixel(int x, int y, const Color& color) {
    pixels_[index(x, y)] = color;
}

const Color& Image::pixel(int x, int y) const {
    return pixels_[index(x, y)];
}

void Image::write_ppm(const std::filesystem::path& path) const {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("could not open output file: " + path.string());
    }

    output << "P3\n" << width_ << ' ' << height_ << "\n255\n";
    for (const Color& color : pixels_) {
        output << color_channel_to_byte(color.x()) << ' '
               << color_channel_to_byte(color.y()) << ' '
               << color_channel_to_byte(color.z()) << '\n';
    }

    if (!output) {
        throw std::runtime_error("failed while writing output file: " + path.string());
    }
}

std::size_t Image::index(int x, int y) const {
    if (x < 0 || x >= width_ || y < 0 || y >= height_) {
        throw std::out_of_range("pixel coordinates are outside the image");
    }

    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width_)
         + static_cast<std::size_t>(x);
}

}  // namespace pathtracer
