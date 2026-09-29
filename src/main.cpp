#include <exception>
#include <iomanip>
#include <iostream>

#include "rendering/Renderer.h"
#include "scene/SceneLoader.h"

namespace {

class RenderProgress {
public:
    void update(int completed_rows, int total_rows) {
        static constexpr char spinner_frames[] = {'|', '/', '-', '\\'};
        static constexpr int bar_width = 30;
        const int percentage = total_rows == 0 ? 100 : completed_rows * 100 / total_rows;
        const int filled = percentage * bar_width / 100;

        std::cerr << '\r' << '[' << spinner_frames[frame_++ % 4] << "] Rendering [";
        for (int position = 0; position < bar_width; ++position) {
            std::cerr << (position < filled ? '#' : '-');
        }
        std::cerr << "] " << std::setw(3) << percentage << "% ("
                  << completed_rows << '/' << total_rows << " rows)" << std::flush;
        if (completed_rows == total_rows) {
            std::cerr << '\n';
        }
    }

private:
    std::size_t frame_{0};
};

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const pathtracer::ParsedArguments arguments = pathtracer::parse_arguments(argc, argv);
        if (arguments.show_help) {
            pathtracer::print_usage(std::cout, argv[0]);
            return 0;
        }

        pathtracer::LoadedScene loaded = pathtracer::load_scene(arguments.scene_path);
        auto config = arguments.config;
        config.camera_position = loaded.camera.camera_position;
        config.camera_target = loaded.camera.camera_target;
        config.camera_up = loaded.camera.camera_up;
        config.vertical_fov_degrees = loaded.camera.vertical_fov_degrees;

        RenderProgress progress;
        pathtracer::Image image = pathtracer::render(
            loaded.scene, config,
            [&progress](int completed_rows, int total_rows) {
                progress.update(completed_rows, total_rows);
            });
        image.write_ppm(config.output_path);

        std::cout << "Wrote " << config.width << 'x' << config.height << " image to "
                  << config.output_path << " using scene " << arguments.scene_path << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n\n";
        pathtracer::print_usage(std::cerr, argv[0]);
        return 1;
    }
}
