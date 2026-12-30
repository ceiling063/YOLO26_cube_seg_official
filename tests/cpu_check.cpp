// 用模拟引擎隔离 GPU，覆盖真实的预处理、NMS 和掩膜还原代码。
#include "yolo_seg.hpp"
#include "position.hpp"
#include "sky_top.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cassert>
#include <fstream>
#include <iostream>
#include <limits>

namespace cube {
// 12 倍插值时，部分像素刚好位于正负分界处。
cv::Mat stripes() {
    cv::Mat m(160,160,CV_32F,cv::Scalar(23));
    for (int x=0; x<m.cols; x+=2) m.col(x).setTo(-1);
    return m;
}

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
    pred.data[7*8400+3] = 0;
    pred.data[9*8400+3] = 1;
    stripes().copyTo(cv::Mat(160,160,CV_32F,proto.data.data()+2*160*160));
    box(4,100,60,2);  // 完全位于补边
    box(5,400,140,2); // 顶部只剩一半
    // 小数坐标、未对齐原型网格的框。第二个原型在第 68 行变为正值。
    box(6,300,300,1);
    pred.data[6] += .25f;
    pred.data[8400+6] += .25f;
    pred.data[7*8400+6] = 0;
    pred.data[8*8400+6] = 1;
    std::fill_n(proto.data.begin()+160*160, 68*160, -1.f);
    return {pred, proto};
}
}

int main(int argc, char** argv) {
    assert(argc == 2);
    for (const auto* bad : {"conf: 0,85", "iou: 1.5", "imgsz: 640px", "0: red", "3: unknown"}) {
        std::ofstream(argv[1]) << "classes:\n  0: blue\n  1: red\n  2: sky\n" << bad << '\n';
        try {
            cube::load_model_config(argv[1]);
            assert(false);
        } catch (const std::exception&) {}
    }
    cube::YoloSegDetector detector("mock", "models/cube_v3_yolo26s/model.yaml");
    const auto det = detector.infer(cv::Mat(720,1280,CV_8UC3,cv::Scalar(0,0,255)));
    assert(det.size() == 5 && det[1].box_xyxy.x == 200 && det[2].class_id == 1);
    assert(det[3].box_xyxy.y == 0 && cv::countNonZero(det[3].object_mask) == 20000);
    assert(cv::boundingRect(det[4].object_mask) == cv::Rect(501,264,200,157));
    assert(cv::countNonZero(det[4].object_mask) == 200*157);

    const auto hd = detector.infer(cv::Mat(1080,1920,CV_8UC3,cv::Scalar(0,0,255)));
    cv::Mat ref;
    cv::resize(cube::stripes().rowRange(35,125),ref,{1920,1080});
    const cv::Rect roi(150,180,300,300);
    assert(hd.size()==5 && cv::norm(hd[2].object_mask(roi),ref(roi)>0,cv::NORM_INF)==0);

    cv::Mat image(100,100,CV_8UC3,cv::Scalar(0,0,255));
    cv::Mat full(100,100,CV_8U,cv::Scalar(255));
    auto top = [&]{return cube::estimate_sky_top(image,full);};
    assert(top().state=="RED_TOP" && top().valid);
    image.colRange(50,100).setTo(cv::Scalar(255,0,0));
    assert(top().state=="SIDE_TOP" && !top().valid);
    image.setTo(cv::Scalar(255,0,0));
    assert(top().state=="BLUE_TOP" && top().valid);
    full.setTo(0);
    assert(top().state=="UNKNOWN" && !top().valid);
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
