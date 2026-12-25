#include "position.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace cube {
namespace {

cv::Mat central_mask(const cv::Mat& object_mask, float distance_ratio) {
    cv::Mat binary;
    cv::compare(object_mask, 0, binary, cv::CMP_GT);
    binary.convertTo(binary, CV_8U, 255.0);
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

float median(std::vector<float> values) {
    if (values.empty()) {
        return 0.0F;
    }
    const size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    return values[middle];
}

struct Point3f {
    float x;
    float y;
    float z;
};

}  // namespace

PositionEstimate estimate_position_from_xyz(const cv::Mat& xyz_map, const cv::Mat& object_mask,
                                            float min_depth_m, float max_depth_m,
                                            float core_distance_ratio, int min_valid_points) {
    const int channels = xyz_map.channels();
    if (xyz_map.depth() != CV_32F || (channels != 3 && channels != 4)) {
        throw std::runtime_error("XYZ 点云必须是 CV_32FC3 或 CV_32FC4");
    }
    if (object_mask.size() != xyz_map.size()) {
        throw std::runtime_error("实例 mask 尺寸与 XYZ 点云不一致");
    }

    PositionEstimate result;
    const cv::Mat core = central_mask(object_mask, core_distance_ratio);
    if (cv::countNonZero(core) == 0) {
        result.reason = "目标 mask 为空";
        return result;
    }

    std::vector<Point3f> points;
    points.reserve(static_cast<size_t>(cv::countNonZero(core)));
    for (int y = 0; y < core.rows; ++y) {
        const auto* mask_row = core.ptr<uchar>(y);
        const float* xyz_row = xyz_map.ptr<float>(y);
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

    std::vector<float> xs;
    std::vector<float> ys;
    std::vector<float> zs;
    xs.reserve(points.size());
    ys.reserve(points.size());
    zs.reserve(points.size());
    for (const Point3f& point : points) {
        xs.push_back(point.x);
        ys.push_back(point.y);
        zs.push_back(point.z);
    }
    const Point3f center{median(xs), median(ys), median(zs)};

    std::vector<float> radial;
    radial.reserve(points.size());
    for (const Point3f& point : points) {
        const float dx = point.x - center.x;
        const float dy = point.y - center.y;
        const float dz = point.z - center.z;
        radial.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
    }

    const float median_radial = median(radial);
    std::vector<float> deviations;
    deviations.reserve(radial.size());
    for (const float value : radial) {
        deviations.push_back(std::abs(value - median_radial));
    }
    const float mad = median(deviations);
    const float cutoff = median_radial + 3.0F * 1.4826F * std::max(mad, 1e-3F);

    std::vector<Point3f> filtered;
    filtered.reserve(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
        if (radial[i] <= cutoff) {
            filtered.push_back(points[i]);
        }
    }
    if (static_cast<int>(filtered.size()) >= min_valid_points) {
        points = std::move(filtered);
    }

    xs.clear();
    ys.clear();
    zs.clear();
    for (const Point3f& point : points) {
        xs.push_back(point.x);
        ys.push_back(point.y);
        zs.push_back(point.z);
    }
    result.valid = true;
    result.x = median(xs);
    result.y = median(ys);
    result.z = median(zs);
    result.distance_m =
        std::sqrt(result.x * result.x + result.y * result.y + result.z * result.z);
    result.valid_point_count = static_cast<int>(points.size());
    result.reason = "ok";
    return result;
}

}  // namespace cube
