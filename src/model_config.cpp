#include "model_config.hpp"
#include "parse_number.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <stdexcept>

namespace cube {
namespace {

std::string trim(std::string value) {
    const auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), not_space));
    value.erase(std::find_if(value.rbegin(), value.rend(), not_space).base(), value.end());
    return value;
}

std::string unquote(std::string value) {
    value = trim(std::move(value));
    if (value.size() >= 2 && value.front() == value.back() &&
        (value.front() == '"' || value.front() == '\'')) {
        return value.substr(1, value.size() - 2);
    }
    return value;
}

bool is_number(const std::string& text) {
    return !text.empty() &&
           std::all_of(text.begin(), text.end(),
                       [](unsigned char ch) { return std::isdigit(ch); });
}

}  // namespace

ModelConfig load_model_config(const std::string& yaml_path) {
    std::ifstream input(yaml_path);
    if (!input) {
        throw std::runtime_error("无法打开 model.yaml: " + yaml_path);
    }

    ModelConfig config;
    std::string line;
    while (std::getline(input, line)) {
        line = trim(line.substr(0, line.find('#')));
        if (line.empty()) {
            continue;
        }

        const auto colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        const std::string key = trim(line.substr(0, colon));
        const std::string value = unquote(line.substr(colon + 1));

        if (is_number(key)) {
            const int id = parse_number<int>("class id", key);
            if (!config.classes.emplace(id, value).second)
                throw std::runtime_error("model.yaml 重复的类别编号 " + key);
        } else if (key == "imgsz") {
            config.imgsz = parse_number<int>(key, value);
        } else if (key == "conf") {
            config.conf = parse_number<float>(key, value);
        } else if (key == "iou") {
            config.iou = parse_number<float>(key, value);
        }
    }
    if (config.classes != std::map<int, std::string>{{0, "blue"}, {1, "red"}, {2, "sky"}})
        throw std::runtime_error("model.yaml 类别应为 0 blue、1 red、2 sky");
    if (config.imgsz <= 0 || !(config.conf >= 0 && config.conf <= 1) ||
        !(config.iou >= 0 && config.iou <= 1))
        throw std::runtime_error("model.yaml: imgsz 必须为正，conf 和 iou 必须在 [0,1]");
    return config;
}

const std::string& class_name(const ModelConfig& config, int class_id) {
    const auto it = config.classes.find(class_id);
    if (it == config.classes.end()) {
        throw std::runtime_error("未定义 class id=" + std::to_string(class_id));
    }
    return it->second;
}

}  // namespace cube
