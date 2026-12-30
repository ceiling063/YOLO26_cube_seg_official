#include "yolo_seg.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cube {
namespace {

struct Prepared {
    std::vector<float> tensor;
    LetterboxInfo box;
};

struct Candidate {
    int class_id = -1;
    float score = 0.0F;
    cv::Rect2f box;
    int index;
};

Prepared preprocess(const cv::Mat& bgr, int size) {
    const float gain =
        std::min(static_cast<float>(size) / bgr.cols, static_cast<float>(size) / bgr.rows);
    const int w = static_cast<int>(std::lround(bgr.cols * gain));
    const int h = static_cast<int>(std::lround(bgr.rows * gain));
    const int pad_x = (size - w) / 2;
    const int pad_y = (size - h) / 2;

    cv::Mat canvas(size, size, CV_8UC3, cv::Scalar::all(114));
    cv::resize(bgr, canvas(cv::Rect(pad_x, pad_y, w, h)), {w, h});
    cv::Mat normalized;
    canvas.convertTo(normalized, CV_32FC3, 1.0 / 255.0);
    const size_t plane = static_cast<size_t>(size) * size;
    std::vector<float> tensor(plane * 3);
    // BGR 三通道直接写到 RGB 的 CHW 缓冲区。
    cv::Mat channels[3];
    for (int i = 0; i < 3; ++i)
        channels[i] = cv::Mat(size, size, CV_32F, tensor.data() + (2 - i) * plane);
    cv::split(normalized, channels);
    return {std::move(tensor), {size, size, pad_x, pad_y, gain}};
}

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float x1 = std::max(a.x, b.x);
    const float y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.width, b.x + b.width);
    const float y2 = std::min(a.y + a.height, b.y + b.height);
    const float intersection = std::max(0.0F, x2 - x1) * std::max(0.0F, y2 - y1);
    const float area_a = a.width * a.height;
    const float area_b = b.width * b.height;
    const float uni = area_a + area_b - intersection;
    return uni > 0.0F ? intersection / uni : 0.0F;
}

const TensorOutput& find_output(const std::vector<TensorOutput>& outputs, size_t rank) {
    for (const TensorOutput& output : outputs) {
        if (output.shape.size() == rank) {
            return output;
        }
    }
    throw std::runtime_error("engine 输出 shape 不符合预期");
}

}  // namespace

YoloSegDetector::YoloSegDetector(const std::string& engine_path,
                                 const std::string& manifest_path)
    : config_(load_model_config(manifest_path)), engine_(engine_path) {
    if (config_.imgsz != engine_.input_width() || config_.imgsz != engine_.input_height()) {
        throw std::runtime_error("model.yaml 与 engine 输入不匹配");
    }
}

std::vector<Detection> YoloSegDetector::infer(const cv::Mat& bgr, float* inference_ms) {
    CV_Assert(!bgr.empty() && bgr.type() == CV_8UC3);
    const Prepared input = preprocess(bgr, config_.imgsz);
    const auto start = std::chrono::steady_clock::now();
    const std::vector<TensorOutput> outputs = engine_.infer(input.tensor);
    if (inference_ms) {
        *inference_ms =
            std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
    }

    const TensorOutput& pred = find_output(outputs, 3);
    const TensorOutput& proto = find_output(outputs, 4);
    if (pred.shape != std::vector<int64_t>{1, 39, 8400} ||
        proto.shape != std::vector<int64_t>{1, 32, 160, 160}) {
        throw std::runtime_error("只支持当前模型的 output0[1,39,8400] 和 output1[1,32,160,160]");
    }

    constexpr int kCandidates = 8400;
    constexpr int kClasses = 3;
    constexpr int kProtos = 32;
    const auto prediction = [&](int channel, int index) {
        return pred.data[static_cast<size_t>(channel) * kCandidates + index];
    };

    const cv::Rect2f image(input.box.pad_x, input.box.pad_y,
                           std::round(bgr.cols * input.box.gain),
                           std::round(bgr.rows * input.box.gain));
    std::vector<Candidate> candidates;
    for (int i = 0; i < kCandidates; ++i) {
        int class_id = 0;
        float score = prediction(4, i);
        for (int c = 1; c < kClasses; ++c) {
            const float current = prediction(4 + c, i);
            if (current > score) {
                score = current;
                class_id = c;
            }
        }
        if (!std::isfinite(score) || score < config_.conf) {
            continue;
        }

        const float cx = prediction(0, i);
        const float cy = prediction(1, i);
        const float w = prediction(2, i);
        const float h = prediction(3, i);
        if (!(w > 0 && h > 0) || !std::isfinite(cx) || !std::isfinite(cy) ||
            !std::isfinite(w) || !std::isfinite(h)) continue;
        const cv::Rect2f box(cx - w / 2, cy - h / 2, w, h);
        if (!(box & image).empty()) candidates.push_back({class_id, score, box, i});
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
    std::vector<Candidate> kept;
    for (const auto& box : candidates) {
        // 已被抑制的候选不能继续淘汰其他方块。
        if (std::none_of(kept.begin(), kept.end(), [&](const Candidate& other) {
                return box.class_id == other.class_id && iou(box.box, other.box) > config_.iou;
            })) kept.push_back(box);
    }

    // 与整图去补边、双线性上采样后按框裁剪使用同一套像素中心坐标。
    constexpr int side = 160;
    const float gain = float(side) / std::max(bgr.cols, bgr.rows);
    const int pw = std::max(1, cvRound(bgr.cols * gain));
    const int ph = std::max(1, cvRound(bgr.rows * gain));
    const int dx = bgr.cols / pw, dy = bgr.rows / ph;
    // 仅在缩放倍数为 2 的整数次幂时局部插值，避免坐标舍入改变临界像素。
    const bool aligned = dx * pw == bgr.cols && dy * ph == bgr.rows &&
                         (dx & (dx - 1)) == 0 && (dy & (dy - 1)) == 0;
    std::vector<Detection> result;
    result.reserve(kept.size());
    for (const Candidate& candidate : kept) {
        const auto box = candidate.box & image;
        const auto restore = [&](cv::Point2f p) {
            return (p - image.tl()) / input.box.gain;
        };
        const cv::Rect2f bounds = cv::Rect2f(restore(box.tl()), restore(box.br())) &
                                  cv::Rect2f(0, 0, bgr.cols, bgr.rows);
        const cv::Rect roi(cv::Point(cvCeil(bounds.x), cvCeil(bounds.y)),
                           cv::Point(std::min(bgr.cols, cvCeil(bounds.br().x)),
                                     std::min(bgr.rows, cvCeil(bounds.br().y))));
        if (roi.empty()) continue;

        // HD720 每个原型像素对应 8×8 原图像素，局部放大时保留插值所需的邻域。
        const int x0 = aligned ? std::max(0, roi.x / dx - 1) : 0;
        const int y0 = aligned ? std::max(0, roi.y / dy - 1) : 0;
        const int x1 = aligned ? std::min(pw, (roi.br().x - 1) / dx + 2) : pw;
        const int y1 = aligned ? std::min(ph, (roi.br().y - 1) / dy + 2) : ph;
        cv::Mat logits = cv::Mat::zeros(y1 - y0, x1 - x0, CV_32F);
        const int start = ((side - ph) / 2 + y0) * side + (side - pw) / 2 + x0;
        for (int c = 0; c < kProtos; ++c) {
            const float weight = prediction(4 + kClasses + c, candidate.index);
            const auto* plane = proto.data.data() + c * side * side + start;
            for (int y = 0; y < logits.rows; ++y) {
                auto* row = logits.ptr<float>(y);
                for (int x = 0; x < logits.cols; ++x) row[x] += weight * plane[y * side + x];
            }
        }
        cv::Mat resized;
        const cv::Size size = aligned ? cv::Size(logits.cols * dx, logits.rows * dy) : bgr.size();
        cv::resize(logits, resized, size);

        Detection detection;
        detection.class_id = candidate.class_id;
        detection.class_name = class_name(config_, candidate.class_id);
        detection.score = candidate.score;
        detection.box_xyxy = bounds;
        detection.object_mask = cv::Mat::zeros(bgr.size(), CV_8UC1);
        cv::Mat target = detection.object_mask(roi);
        cv::compare(resized(roi - cv::Point(x0 * dx, y0 * dy)), 0.0F, target, cv::CMP_GT);
        detection.has_mask = cv::countNonZero(target) > 0;
        result.push_back(std::move(detection));
    }
    return result;
}

cv::Mat draw_detections(const cv::Mat& bgr, const std::vector<Detection>& detections,
                         bool show_top_band) {
    cv::Mat output = bgr.clone();
    cv::Mat overlay = output.clone();

    const auto class_color = [](const std::string& class_name) {
        if (class_name == "red") {
            return cv::Scalar(0, 0, 255);
        }
        if (class_name == "blue") {
            return cv::Scalar(255, 0, 0);
        }
        if (class_name == "sky") {
            return cv::Scalar(0, 255, 0);
        }
        return cv::Scalar(0, 255, 0);
    };
    const auto top_color = [](const std::string& state) {
        if (state == "RED_TOP") {
            return cv::Scalar(0, 0, 255);
        }
        if (state == "BLUE_TOP") {
            return cv::Scalar(255, 0, 0);
        }
        if (state == "SIDE_TOP") {
            return cv::Scalar(0, 165, 255);
        }
        return cv::Scalar(128, 128, 128);
    };
    const auto detection_color = [&](const Detection& detection) {
        return detection.class_name == "sky" ? top_color(detection.top.state)
                                             : class_color(detection.class_name);
    };

    for (const Detection& detection : detections) {
        if (!detection.has_mask) {
            continue;
        }
        overlay.setTo(detection_color(detection), detection.object_mask);
    }
    cv::addWeighted(overlay, 0.2, output, 0.8, 0.0, output);

    for (const Detection& detection : detections) {
        const cv::Scalar color = detection_color(detection);
        const cv::Point p1(static_cast<int>(detection.box_xyxy.x),
                           static_cast<int>(detection.box_xyxy.y));
        const cv::Point p2(static_cast<int>(detection.box_xyxy.x + detection.box_xyxy.width),
                           static_cast<int>(detection.box_xyxy.y + detection.box_xyxy.height));
        cv::rectangle(output, p1, p2, color, 2);

        if (detection.class_name == "sky" && show_top_band &&
            detection.top.top_band_px > 0) {
            cv::line(output, cv::Point(p1.x, detection.top.top_band_y1),
                     cv::Point(p2.x, detection.top.top_band_y1), color, 2, cv::LINE_AA);
            cv::line(output, cv::Point(p1.x, detection.top.top_band_y2),
                     cv::Point(p2.x, detection.top.top_band_y2), color, 2, cv::LINE_AA);
        }

        std::ostringstream label_stream;
        label_stream << std::fixed << std::setprecision(2);
        if (detection.class_name == "sky") {
            label_stream << "sky " << detection.top.state << ' ' << detection.score
                         << " top=" << detection.top.confidence;
        } else {
            label_stream << detection.class_name << ' ' << detection.score;
        }
        const std::string label = label_stream.str();
        int baseline = 0;
        const cv::Size label_size =
            cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.48, 1, &baseline);
        const int label_x =
            std::clamp(p1.x, 0, std::max(0, output.cols - label_size.width - 8));
        const int label_y = std::max(p1.y - 8, label_size.height + 8);
        cv::rectangle(output,
                      cv::Rect(label_x, label_y - label_size.height - 6,
                               label_size.width + 8, label_size.height + 10),
                      color, cv::FILLED);
        cv::putText(output, label, cv::Point(label_x + 4, label_y),
                    cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(255, 255, 255), 1,
                    cv::LINE_AA);

        std::ostringstream position_stream;
        if (detection.position.valid) {
            position_stream << std::fixed << std::setprecision(3) << "XYZ "
                            << std::showpos << detection.position.x << ' '
                            << detection.position.y << ' ' << detection.position.z
                            << std::noshowpos << " m";
        } else {
            position_stream << "XYZ unavailable";
        }
        const std::string position_label = position_stream.str();
        const cv::Size position_size =
            cv::getTextSize(position_label, cv::FONT_HERSHEY_SIMPLEX, 0.42, 1, &baseline);
        const int position_x =
            std::clamp(p1.x, 0, std::max(0, output.cols - position_size.width - 6));
        const int position_y =
            std::min(std::max(p2.y + position_size.height + 8, position_size.height + 6),
                     output.rows - 4);
        cv::rectangle(output,
                      cv::Rect(position_x, position_y - position_size.height - 4,
                               position_size.width + 6, position_size.height + 8),
                      cv::Scalar(0, 0, 0), cv::FILLED);
        cv::putText(output, position_label, cv::Point(position_x + 3, position_y),
                    cv::FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv::LINE_AA);
    }
    return output;
}

}  // namespace cube
