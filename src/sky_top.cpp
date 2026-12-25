#include "sky_top.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace cube {
TopResult estimate_sky_top(const cv::Mat& bgr, const cv::Mat& mask, const TopConfig& cfg) {
    CV_Assert(!bgr.empty() && bgr.type() == CV_8UC3 && mask.type() == CV_8UC1 &&
              bgr.size() == mask.size() && cfg.top_band_ratio > 0 && cfg.top_band_ratio <= 1);
    TopResult r;
    cv::Rect band = cv::boundingRect(mask);
    r.object_area_px = band.empty() ? 0 : cv::countNonZero(mask(band));
    if (band.empty() || r.object_area_px < cfg.min_object_area) {
        r.reason = "方块掩膜过小: " + std::to_string(r.object_area_px) + "px";
        return r;
    }
    band.height = std::max(1, int(std::lround(band.height * cfg.top_band_ratio)));
    r.top_band_y1 = band.y;
    r.top_band_y2 = band.y + band.height;
    r.top_band_px = cv::countNonZero(mask(band));

    // 开运算先腐蚀再膨胀，保留两步所需的边缘像素。
    const int k = std::max(1, cfg.morphology_kernel);
    const int pad = k > 1 ? k : 0;
    const cv::Rect roi = (band + cv::Size(2*pad, 2*pad) - cv::Point(pad,pad)) &
                         cv::Rect(0, 0, bgr.cols, bgr.rows);
    cv::Mat hsv, lab, red, blue, tmp;
    cv::cvtColor(bgr(roi), hsv, cv::COLOR_BGR2HSV);
    cv::cvtColor(bgr(roi), lab, cv::COLOR_BGR2Lab);
    const cv::Scalar high(255,255,255);
    cv::inRange(hsv, cv::Scalar(0,70,35), cv::Scalar(13,255,255), red);
    cv::inRange(hsv, cv::Scalar(165,70,35), cv::Scalar(179,255,255), tmp);
    red |= tmp;
    cv::inRange(lab, cv::Scalar(0,138,0), high, tmp);
    red &= tmp;
    cv::inRange(hsv, cv::Scalar(95,65,30), cv::Scalar(145,255,255), blue);
    cv::inRange(lab, cv::Scalar(0,0,0), cv::Scalar(255,255,124), tmp);
    blue &= tmp;
    const auto kernel = cv::getStructuringElement(cv::MORPH_RECT, {k,k});
    auto count = [&](cv::Mat& color, int& left, int& right) {
        if (k > 1) cv::morphologyEx(color, color, cv::MORPH_OPEN, kernel);
        cv::Mat pixels;
        cv::bitwise_and(color(band - roi.tl()), mask(band), pixels);
        const int mid = band.width / 2;
        left = mid ? cv::countNonZero(pixels.colRange(0, mid)) : 0;
        right = cv::countNonZero(pixels.colRange(mid, band.width));
        return left + right;
    };
    int lr, rr, lb, rb;
    const int nr = count(red, lr, rr), nb = count(blue, lb, rb);
    const int total = nr + nb, left_count = lr + lb, right_count = rr + rb;
    auto ratio = [](int n, int d) { return float(n) / std::max(1, d); };
    r.colored_coverage = ratio(total, r.top_band_px);
    r.red_ratio = ratio(nr, total);
    r.blue_ratio = ratio(nb, total);
    if (total < 20 || r.colored_coverage < cfg.min_colored_coverage) {
        r.confidence = 0.5F * std::min(1.F, r.colored_coverage / std::max(cfg.min_colored_coverage, 1e-6F));
        r.reason = "顶面区域红蓝像素覆盖不足";
        return r;
    }
    r.left_red_ratio = ratio(lr, left_count);
    r.right_red_ratio = ratio(rr, right_count);
    if (std::min(left_count,right_count) >= cfg.split_min_pixels &&
        std::max(r.left_red_ratio,r.right_red_ratio) >= cfg.split_dominance &&
        std::min(r.left_red_ratio,r.right_red_ratio) <= cfg.split_other_max) {
        r.state = "SIDE_TOP";
        r.confidence = 0.7F * ratio(std::min(left_count,right_count), std::max(left_count,right_count));
        r.reason = "顶面左右半区红蓝明显相反，判为侧面朝上";
        return r;
    }
    const float margin = 2.F * std::abs(r.red_ratio - 0.5F);
    r.confidence = 0.2F + 0.8F * margin * std::min(1.F, r.colored_coverage / 0.7F);
    const bool is_red = r.red_ratio >= cfg.red_dominance;
    r.valid = is_red || r.red_ratio <= cfg.blue_dominance;
    r.state = is_red ? "RED_TOP" : r.valid ? "BLUE_TOP" : "SIDE_TOP";
    r.reason = is_red ? "顶面区域红色占主导" : r.valid ? "顶面区域蓝色占主导" : "顶面红蓝比例接近";
    if (!r.valid) r.confidence *= 0.75F;
    return r;
}
} // namespace cube
