#pragma once

#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string>

namespace cube {

// 配置与命令行都要求完整的数值，避免将 "0,85" 或 "10px" 静默截断。
template <class T>
T parse_number(const std::string& key, const std::string& text) {
    T value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value))
        throw std::invalid_argument(key + " 需要有效数字，收到 " + text);
    return value;
}

}  // namespace cube
