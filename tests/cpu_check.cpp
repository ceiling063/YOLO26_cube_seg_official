// 用模拟引擎隔离 GPU，覆盖真实的预处理、NMS 和掩膜还原代码。
#include "yolo_seg.hpp"
#include "position.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <iostream>
#include <limits>

namespace cube {
struct TensorRTEngine::Impl {};
TensorRTEngine::TensorRTEngine(const std::string&) {}
TensorRTEngine::~TensorRTEngine() = default;
int TensorRTEngine::input_width() const { return 640; }
int TensorRTEngine::input_height() const { return 640; }
std::vector<TensorOutput> TensorRTEngine::infer(const std::vector<float>& input) {
    constexpr int plane = 640*640, start = 140*640;
    assert(input.size() == 3*plane && std::abs(input[0] - 114.f/255.f) < 1e-6f);
    assert(input[start] == 1 && input[plane+start] == 0 && input[2*plane+start] == 0);
    TensorOutput pred{"boxes", {1,39,8400}, std::vector<float>(39*8400)};
    TensorOutput proto{"proto", {1,32,160,160}, std::vector<float>(32*160*160, 1)};
    auto box = [&](int i, int x, int y, int label) {
        pred.data[i] = x;
        pred.data[8400+i] = y;
        pred.data[2*8400+i] = pred.data[3*8400+i] = 100;
        pred.data[(4+label)*8400+i] = .99f - i*.01f;
        pred.data[7*8400+i] = 1;
    };
    box(0,100,250,0); box(1,125,250,0); box(2,150,250,0); // A 压 B，B 不能再压 C
    box(3,100,250,1); // 跨类保留
    box(4,100,60,2);  // 完全位于补边
    box(5,400,140,2); // 顶部只剩一半
    return {pred, proto};
}
}

int main() {
    cube::YoloSegDetector detector("mock", "models/cube_v1/model.yaml");
    const auto det = detector.infer(cv::Mat(720,1280,CV_8UC3,cv::Scalar(0,0,255)));
    assert(det.size() == 4 && det[1].box_xyxy.x == 200 && det[2].class_id == 1);
    assert(det[3].box_xyxy.y == 0 && cv::countNonZero(det[3].object_mask) == 20000);
    for (int ch : {3,4}) {
        cv::Mat xyz(90,120,CV_MAKETYPE(CV_32F,ch),cv::Scalar(2,1,0));
        cv::Mat mask = cv::Mat::zeros(xyz.size(), CV_8U);
        auto locate = [&]{return cube::estimate_position_from_xyz(xyz,mask);};
        assert(!locate().valid);
        mask(cv::Rect(0,10,40,50)).setTo(255);
        xyz.row(30).setTo(cv::Scalar::all(std::numeric_limits<float>::quiet_NaN()));
        xyz.row(31).setTo(cv::Scalar(15,1,0));
        const auto r = locate();
        assert(r.valid && r.x == 2 && r.y == 1 && r.z == 0);
        xyz.setTo(cv::Scalar::all(0));
        assert(!locate().valid);
    }
    std::cout << "CPU checks passed\n";
}
