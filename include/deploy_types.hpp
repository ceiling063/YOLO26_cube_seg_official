#pragma once

#include <opencv2/core.hpp>

#include <map>
#include <string>
#include <vector>

namespace cube {

struct ModelConfig {
    int imgsz = 640;
    float conf = 0.35F;
    float iou = 0.50F;
    std::map<int, std::string> classes;
};

struct LetterboxInfo {
    int input_w = 0;
    int input_h = 0;
    int pad_x = 0;
    int pad_y = 0;
    float gain = 1.0F;
};

struct TensorOutput {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

struct TopConfig {
    float top_band_ratio = 0.20F;
    float min_colored_coverage = 0.35F;
    float red_dominance = 0.62F;
    float blue_dominance = 0.38F;
    float split_dominance = 0.72F;
    float split_other_max = 0.28F;
    int split_min_pixels = 12;
    int min_object_area = 120;
    int morphology_kernel = 3;
};

struct TopResult {
    std::string state = "UNKNOWN";
    bool valid = false;
    float confidence = 0.0F;
    float red_ratio = 0.0F;
    float blue_ratio = 0.0F;
    float colored_coverage = 0.0F;
    int object_area_px = 0;
    int top_band_px = 0;
    int top_band_y1 = 0;
    int top_band_y2 = 0;
    float left_red_ratio = 0.0F;
    float right_red_ratio = 0.0F;
    std::string reason;
};

struct PositionEstimate {
    bool valid = false;
    float x = 0.0F;
    float y = 0.0F;
    float z = 0.0F;
    float distance_m = 0.0F;
    int valid_point_count = 0;
    std::string reason;
};

struct Detection {
    int class_id = -1;
    std::string class_name;
    float score = 0.0F;
    cv::Rect2f box_xyxy;
    bool has_mask = false;
    cv::Mat object_mask;
    TopResult top;
    PositionEstimate position;
};

}  // namespace cube
