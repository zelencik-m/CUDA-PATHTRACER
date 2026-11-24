#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

#include "rendering/RenderStats.h"

namespace pathtracer::cli {

// Text styling with ANSI escape codes. Styles are only emitted when the stream
// is an interactive terminal and NO_COLOR is unset, so redirected output and
// log files stay plain text.
class Style {
public:
    explicit Style(std::FILE* stream);

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    [[nodiscard]] std::string bold(std::string_view text) const;
    [[nodiscard]] std::string dim(std::string_view text) const;
    [[nodiscard]] std::string accent(std::string_view text) const;
    [[nodiscard]] std::string good(std::string_view text) const;
    [[nodiscard]] std::string warn(std::string_view text) const;
    [[nodiscard]] std::string bad(std::string_view text) const;

private:
    [[nodiscard]] std::string wrap(std::string_view code, std::string_view text) const;

    bool enabled_;
};

// "850 µs", "12.3 ms", "2.95 s", "1 m 05 s"
[[nodiscard]] std::string format_duration(double seconds);
// "512 B", "3.4 KiB", "12.1 MiB"
[[nodiscard]] std::string format_bytes(std::uint64_t bytes);
// "950", "12.4 k", "11.4 M"
[[nodiscard]] std::string format_count(double count);

// Single-line progress bar on stderr with elapsed time and an estimate of the
// remaining time. Draws only on an interactive terminal and redraws at most
// every 50 ms, so it adds negligible work to the render loop.
class ProgressBar {
public:
    ProgressBar();

    void update(int completed, int total);

private:
    void draw(int completed, int total, double elapsed);

    Style style_;
    bool interactive_;  // stderr is a terminal (independent of NO_COLOR)
    Stopwatch timer_;
    double last_draw_{-1.0};
    bool finished_{false};
};

}  // namespace pathtracer::cli
