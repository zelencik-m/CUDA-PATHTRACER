#include "cli/Console.h"

#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace pathtracer::cli {
namespace {

constexpr int bar_cells = 32;
constexpr double redraw_interval_s = 0.05;

std::string fixed(double value, int precision) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << value;
    return out.str();
}

}  // namespace

Style::Style(std::FILE* stream)
    : enabled_{::isatty(::fileno(stream)) != 0 && std::getenv("NO_COLOR") == nullptr} {}

std::string Style::wrap(std::string_view code, std::string_view text) const {
    if (!enabled_) {
        return std::string(text);
    }
    std::string result = "\x1b[";
    result += code;
    result += 'm';
    result += text;
    result += "\x1b[0m";
    return result;
}

std::string Style::bold(std::string_view text) const { return wrap("1", text); }
std::string Style::dim(std::string_view text) const { return wrap("2", text); }
std::string Style::accent(std::string_view text) const { return wrap("36", text); }
std::string Style::good(std::string_view text) const { return wrap("32", text); }
std::string Style::warn(std::string_view text) const { return wrap("33", text); }
std::string Style::bad(std::string_view text) const { return wrap("31", text); }

std::string format_duration(double seconds) {
    if (seconds < 1e-3) {
        return fixed(seconds * 1e6, 0) + " µs";
    }
    if (seconds < 1.0) {
        return fixed(seconds * 1e3, 1) + " ms";
    }
    if (seconds < 60.0) {
        return fixed(seconds, 2) + " s";
    }
    const int whole = static_cast<int>(seconds);
    std::ostringstream out;
    out << whole / 60 << " m " << std::setw(2) << std::setfill('0') << whole % 60 << " s";
    return out.str();
}

std::string format_bytes(std::uint64_t bytes) {
    const auto value = static_cast<double>(bytes);
    if (value >= 1024.0 * 1024.0 * 1024.0) return fixed(value / (1024.0 * 1024.0 * 1024.0), 2) + " GiB";
    if (value >= 1024.0 * 1024.0) return fixed(value / (1024.0 * 1024.0), 1) + " MiB";
    if (value >= 1024.0) return fixed(value / 1024.0, 1) + " KiB";
    return std::to_string(bytes) + " B";
}

std::string format_count(double count) {
    if (count >= 1e9) return fixed(count / 1e9, 2) + " G";
    if (count >= 1e6) return fixed(count / 1e6, 1) + " M";
    if (count >= 1e3) return fixed(count / 1e3, 1) + " k";
    return fixed(count, 0);
}

ProgressBar::ProgressBar() : style_{stderr}, interactive_{::isatty(::fileno(stderr)) != 0} {}

void ProgressBar::update(int completed, int total) {
    if (!interactive_ || finished_) {
        return;
    }
    const double elapsed = timer_.elapsed_seconds();
    const bool done = completed >= total;
    if (!done && elapsed - last_draw_ < redraw_interval_s) {
        return;
    }
    last_draw_ = elapsed;
    draw(completed, total, elapsed);
    if (done) {
        // Erase the bar; the caller prints a summary line in its place.
        std::cerr << "\r\x1b[2K" << std::flush;
        finished_ = true;
    }
}

void ProgressBar::draw(int completed, int total, double elapsed) {
    const double fraction = total > 0 ? static_cast<double>(completed) / total : 1.0;
    const int filled = static_cast<int>(std::lround(fraction * bar_cells));

    std::string bar;
    for (int cell = 0; cell < bar_cells; ++cell) {
        bar += cell < filled ? "━" : "─";
    }
    const std::string filled_part = bar.substr(0, static_cast<std::size_t>(filled) * 3);
    const std::string empty_part = bar.substr(static_cast<std::size_t>(filled) * 3);

    std::string eta = "";
    if (fraction > 0.02 && fraction < 1.0) {
        eta = "  ETA " + format_duration(elapsed / fraction - elapsed);
    }

    std::ostringstream percent;
    percent << std::setw(3) << static_cast<int>(fraction * 100.0) << '%';

    std::cerr << "\r\x1b[2K  " << style_.bold("Rendering") << "  "
              << style_.accent(filled_part) << style_.dim(empty_part) << "  "
              << style_.bold(percent.str()) << "  " << style_.dim(format_duration(elapsed) + eta)
              << std::flush;
}

}  // namespace pathtracer::cli
