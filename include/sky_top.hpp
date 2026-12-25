#pragma once

#include "deploy_types.hpp"

#include <opencv2/core.hpp>

namespace cube {

// 天空方块顶面颜色/朝向判定；实时链路默认启用。
TopResult estimate_sky_top(const cv::Mat& bgr, const cv::Mat& object_mask,
                           const TopConfig& config = {});

}  // namespace cube
