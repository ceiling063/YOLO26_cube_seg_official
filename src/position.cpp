#include "position.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace cube {
namespace {

cv::Mat central_mask(const cv::Mat& binary, float distance_ratio) {
    if (distance_ratio <= 0.0F) {
        return binary;
    }

    cv::Mat distance;
    cv::distanceTransform(binary, distance, cv::DIST_L2, 5);
    double max_distance = 0.0;
    cv::minMaxLoc(distance, nullptr, &max_distance);
    if (max_distance <= 0.0) {
        return binary;
    }

    cv::Mat core;
    cv::compare(distance, max_distance * distance_ratio, core, cv::CMP_GE);
    if (cv::countNonZero(core) < 4) {
        return binary;
    }
    return core;
}

float median(std::vector<float>& values) {
    const size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    return values[middle];
}

}  // namespace

PositionEstimate estimate_position_from_xyz(const cv::Mat& xyz_map, const cv::Mat& object_mask,
                                            float min_depth_m, float max_depth_m,
                                            float core_distance_ratio, int min_valid_points) {
    const int channels = xyz_map.channels();
    if (xyz_map.depth() != CV_32F || (channels != 3 && channels != 4)) {
        throw std::runtime_error("XYZ 点云必须是 CV_32FC3 或 CV_32FC4");
    }
    if (object_mask.size() != xyz_map.size() || object_mask.type() != CV_8UC1) {
        throw std::runtime_error("实例 mask 必须是与 XYZ 同尺寸的 CV_8UC1");
    }

    PositionEstimate result;
    CV_Assert(min_valid_points > 0 && core_distance_ratio >= 0 && core_distance_ratio <= 1);
    cv::Rect roi = cv::boundingRect(object_mask);
    if (roi.empty()) {
        result.reason = "目标 mask 为空";
        return result;
    }
    // 留出原图的一圈背景，保持距离变换在贴边目标上的语义。
    roi = (roi + cv::Size(2, 2) - cv::Point(1, 1)) & cv::Rect(cv::Point(), xyz_map.size());
    const cv::Mat core = central_mask(object_mask(roi), core_distance_ratio);
    const cv::Mat xyz = xyz_map(roi);
    std::vector<cv::Vec3f> points;
    points.reserve(cv::countNonZero(core));
    for (int y = 0; y < core.rows; ++y) {
        const auto* mask_row = core.ptr<uchar>(y);
        const float* xyz_row = xyz.ptr<float>(y);
        for (int x = 0; x < core.cols; ++x) {
            if (mask_row[x] == 0) {
                continue;
            }
            const int offset = x * channels;
            const float px = xyz_row[offset + 0];
            const float py = xyz_row[offset + 1];
            const float pz = xyz_row[offset + 2];
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
                continue;
            }
            const float distance = std::sqrt(px * px + py * py + pz * pz);
            if (distance < min_depth_m || distance > max_depth_m) {
                continue;
            }
            points.push_back({px, py, pz});
        }
    }

    if (static_cast<int>(points.size()) < min_valid_points) {
        result.valid_point_count = static_cast<int>(points.size());
        result.reason =
            "有效深度点不足: " + std::to_string(points.size()) + " < " +
            std::to_string(min_valid_points);
        return result;
    }

    // 复用临时数组，不能直接对 radial 做 nth_element，否则点和半径会错位。
    std::vector<float> scratch(points.size());
    auto center_of = [&]() {
        cv::Vec3f center;
        scratch.resize(points.size());
        for (int axis = 0; axis < 3; ++axis) {
            for (size_t i = 0; i < points.size(); ++i) scratch[i] = points[i][axis];
            center[axis] = median(scratch);
        }
        return center;
    };
    auto center = center_of();
    std::vector<float> radial;
    radial.reserve(points.size());
    for (const auto& point : points) {
        const auto d = point - center;
        radial.push_back(std::sqrt(d.dot(d)));
    }
    scratch = radial;
    const float radius = median(scratch);
    for (float& v : scratch) v = std::abs(v - radius);
    const float cutoff = radius + 3.0F * 1.4826F * std::max(median(scratch), 1e-3F);
    size_t kept = 0;
    for (size_t i = 0; i < points.size(); ++i) {
        if (radial[i] <= cutoff) points[kept++] = points[i];
    }
    if (kept >= static_cast<size_t>(min_valid_points) && kept < points.size()) {
        points.resize(kept);
        center = center_of();
    }
    result.valid = true;
    result.x = center[0];
    result.y = center[1];
    result.z = center[2];
    result.distance_m =
        std::sqrt(result.x * result.x + result.y * result.y + result.z * result.z);
    result.valid_point_count = static_cast<int>(points.size());
    result.reason = "ok";
    return result;
}

}  // namespace cube
