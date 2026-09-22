#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "image/Image.h"

namespace {
using namespace pathtracer;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void test_gamma_correction_only_at_output() {
    Image image{1, 1};
    const Color linear_color{0.25, 0.0, 1.0};
    image.set_pixel(0, 0, linear_color);
    check(image.pixel(0, 0) == linear_color, "image should store linear color");

    const std::filesystem::path output_path{"image_gamma_test.ppm"};
    image.write_ppm(output_path);

    std::ifstream input{output_path};
    std::string magic;
    int width = 0;
    int height = 0;
    int maximum = 0;
    int red = 0;
    int green = 0;
    int blue = 0;
    input >> magic >> width >> height >> maximum >> red >> green >> blue;
    std::filesystem::remove(output_path);

    check(magic == "P3" && width == 1 && height == 1 && maximum == 255,
          "unexpected PPM header");
    check(red == 127 && green == 0 && blue == 255,
          "PPM output should contain gamma-corrected channels");
}

}  // namespace

int main() {
    try {
        test_gamma_correction_only_at_output();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
