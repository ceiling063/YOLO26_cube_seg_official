#pragma once

#include "deploy_types.hpp"

#include <string>

namespace cube {

ModelConfig load_model_config(const std::string& yaml_path);
const std::string& class_name(const ModelConfig& config, int class_id);

}  // namespace cube
