#pragma once

#include "deploy_types.hpp"
#include "model_config.hpp"
#include "tensorrt_engine.hpp"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace cube {

class YoloSegDetector {
public:
    YoloSegDetector(const std::string& engine_path, const std::string& manifest_path);

    std::vector<Detection> infer(const cv::Mat& bgr, float* inference_ms = nullptr);

private:
    ModelConfig config_;
    TensorRTEngine engine_;
};

cv::Mat draw_detections(const cv::Mat& bgr, const std::vector<Detection>& detections,
                         bool show_top_band = false);

}  // namespace cube
