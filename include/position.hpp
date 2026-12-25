#pragma once

#include "deploy_types.hpp"

#include <opencv2/core.hpp>

namespace cube {

// 从 ZED XYZ 点云和实例 mask 估计目标可见表面的三维位置；实时链路默认启用。
PositionEstimate estimate_position_from_xyz(const cv::Mat& xyz_map, const cv::Mat& object_mask,
                                            float min_depth_m = 0.20F,
                                            float max_depth_m = 20.0F,
                                            float core_distance_ratio = 0.25F,
                                            int min_valid_points = 10);

}  // namespace cube
