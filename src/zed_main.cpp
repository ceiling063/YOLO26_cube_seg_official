#include "position.hpp"
#include "parse_number.hpp"
#include "sky_top.hpp"
#include "yolo_seg.hpp"

#ifdef CUBE_ENABLE_ROS2
#include "ros_publisher.hpp"
#endif

#include <NvInferVersion.h>
#include <sl/Camera.hpp>

#include <nlohmann/json.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string engine;
    std::string manifest;
    std::string output_dir = "runs";
    std::string depth_mode = "NEURAL";
    float min_depth_m = 0.20F;
    float max_depth_m = 20.0F;
    float core_distance_ratio = 0.25F;
    int min_depth_points = 10;
    cube::TopConfig top;
    bool show_top_band = false;
    bool check_only = false;
    bool no_jsonl = false;
    bool ros_publish = false;
    std::string ros_frame_id = "zed_left_camera_frame";
    std::string ros_pose_topic = "/sky_cube/poses";
    std::string ros_meta_topic = "/sky_cube/detections_json";
};

struct AnalysisTiming {
    double top_ms = 0.0;
    double position_ms = 0.0;
};

void usage(const char* program) {
    std::cout
        << "Usage: " << program << " --engine ENGINE --manifest model.yaml [options]\n"
        << "\nOptions:\n"
        << "  --output DIR              输出目录（默认 runs）\n"
        << "  --depth-mode MODE         默认 NEURAL；可选 NEURAL_LIGHT/NEURAL_PLUS/QUALITY/PERFORMANCE/ULTRA\n"
        << "                            NEURAL* 走 ZED AI 模块，需要与 ZED SDK 相同的 TensorRT 11\n"
        << "  --min-depth M             最小有效深度，默认 0.20 m\n"
        << "  --max-depth M             最大有效深度，默认 20.0 m\n"
        << "  --core-distance-ratio R   mask 中心区域比例，默认 0.25\n"
        << "  --min-depth-points N      最少有效深度点数，默认 10\n"
        << "  --top-band-ratio R        顶面统计带占方块高度比例，默认 0.20\n"
        << "  --red-dominance R         红色顶面阈值，默认 0.62\n"
        << "  --blue-dominance R        蓝顶允许的最大红色占比，默认 0.38\n"
        << "  --show-top-band           在画面中绘制顶面统计带\n"
        << "  --check                   加载模型并做一次测试推理，不打开相机或发布消息\n"
        << "  --no-jsonl                不写 predictions.jsonl\n"
        << "  --ros-publish             发布 ROS 2 PoseArray 和 JSON 元数据\n"
        << "  --ros-frame-id ID         ROS frame_id，默认 zed_left_camera_frame\n"
        << "  --ros-pose-topic TOPIC    PoseArray 话题，默认 /sky_cube/poses\n"
        << "  --ros-meta-topic TOPIC    JSON 元数据话题，默认 /sky_cube/detections_json\n"
        << "  --help, -h                显示帮助\n";
}

std::string upper(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::toupper(ch));
    });
    return value;
}

sl::DEPTH_MODE parse_depth_mode(const std::string& value) {
    const std::string mode = upper(value);
    if (mode == "NEURAL") {
        return sl::DEPTH_MODE::NEURAL;
    }
    if (mode == "NEURAL_LIGHT") {
        return sl::DEPTH_MODE::NEURAL_LIGHT;
    }
    if (mode == "NEURAL_PLUS") {
        return sl::DEPTH_MODE::NEURAL_PLUS;
    }
    if (mode == "QUALITY") {
        return sl::DEPTH_MODE::QUALITY;
    }
    if (mode == "PERFORMANCE") {
        return sl::DEPTH_MODE::PERFORMANCE;
    }
    if (mode == "ULTRA") {
        return sl::DEPTH_MODE::ULTRA;
    }
    throw std::runtime_error("不支持的 depth mode: " + value);
}

Options parse_args(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(arg + " 缺少参数值");
            }
            return argv[++i];
        };
        if (arg == "--engine") {
            options.engine = value();
        } else if (arg == "--manifest") {
            options.manifest = value();
        } else if (arg == "--output") {
            options.output_dir = value();
        } else if (arg == "--depth-mode") {
            options.depth_mode = value();
        } else if (arg == "--min-depth") {
            options.min_depth_m = cube::parse_number<float>(arg, value());
        } else if (arg == "--max-depth") {
            options.max_depth_m = cube::parse_number<float>(arg, value());
        } else if (arg == "--core-distance-ratio") {
            options.core_distance_ratio = cube::parse_number<float>(arg, value());
        } else if (arg == "--min-depth-points") {
            options.min_depth_points = cube::parse_number<int>(arg, value());
        } else if (arg == "--top-band-ratio") {
            options.top.top_band_ratio = cube::parse_number<float>(arg, value());
        } else if (arg == "--red-dominance") {
            options.top.red_dominance = cube::parse_number<float>(arg, value());
        } else if (arg == "--blue-dominance") {
            options.top.blue_dominance = cube::parse_number<float>(arg, value());
        } else if (arg == "--check") {
            options.check_only = true;
        } else if (arg == "--show-top-band") {
            options.show_top_band = true;
        } else if (arg == "--no-jsonl") {
            options.no_jsonl = true;
        } else if (arg == "--ros-publish") {
            options.ros_publish = true;
        } else if (arg == "--ros-frame-id") {
            options.ros_frame_id = value();
        } else if (arg == "--ros-pose-topic") {
            options.ros_pose_topic = value();
        } else if (arg == "--ros-meta-topic") {
            options.ros_meta_topic = value();
        } else if (arg == "--help" || arg == "-h") {
            usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("未知参数: " + arg);
        }
    }
    if (options.engine.empty() || options.manifest.empty()) {
        throw std::runtime_error("--engine 和 --manifest 为必填");
    }
    if (!(options.min_depth_m > 0 && options.max_depth_m > options.min_depth_m &&
          std::isfinite(options.max_depth_m))) {
        throw std::runtime_error("深度范围必须满足 0 < min-depth < max-depth");
    }
    if (!(options.core_distance_ratio >= 0 && options.core_distance_ratio <= 1)) {
        throw std::runtime_error("--core-distance-ratio 必须在 [0, 1] 范围内");
    }
    if (options.min_depth_points < 1) {
        throw std::runtime_error("--min-depth-points 必须大于 0");
    }
    if (!(0 <= options.top.blue_dominance && options.top.blue_dominance < options.top.red_dominance &&
          options.top.red_dominance <= 1))
        throw std::runtime_error("颜色阈值必须满足 0 <= blue < red <= 1");
    if (!(options.top.top_band_ratio > 0 && options.top.top_band_ratio <= 1)) {
        throw std::runtime_error("--top-band-ratio 必须在 (0, 1] 范围内");
    }
    return options;
}

AnalysisTiming analyze_detections(const cv::Mat& bgr,
                                  const cv::Mat& xyz_map,
                                  std::vector<cube::Detection>& detections,
                                  const Options& options) {
    AnalysisTiming timing;
    for (cube::Detection& detection : detections) {
        if (detection.class_name == "sky") {
            const auto top_start = std::chrono::steady_clock::now();
            if (detection.has_mask) {
                detection.top =
                    cube::estimate_sky_top(bgr, detection.object_mask, options.top);
            } else {
                detection.top.state = "UNKNOWN";
                detection.top.valid = false;
                detection.top.reason = "检测结果没有实例 mask；默认拒绝颜色判定";
            }
            timing.top_ms += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - top_start)
                                 .count();
        }

        if (detection.has_mask) {
            const auto position_start = std::chrono::steady_clock::now();
            detection.position = cube::estimate_position_from_xyz(
                xyz_map,
                detection.object_mask,
                options.min_depth_m,
                options.max_depth_m,
                options.core_distance_ratio,
                options.min_depth_points);
            timing.position_ms += std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - position_start)
                                      .count();
        } else {
            detection.position.valid = false;
            detection.position.reason = "无实例 mask";
        }
    }
    return timing;
}

nlohmann::json top_to_json(const cube::TopResult& top) {
    nlohmann::json item;
    item["state"] = top.state;
    item["valid"] = top.valid;
    item["confidence"] = top.confidence;
    item["red_ratio"] = top.red_ratio;
    item["blue_ratio"] = top.blue_ratio;
    item["colored_coverage"] = top.colored_coverage;
    item["object_area_px"] = top.object_area_px;
    item["top_band_px"] = top.top_band_px;
    item["top_band_y1"] = top.top_band_y1;
    item["top_band_y2"] = top.top_band_y2;
    item["left_red_ratio"] = top.left_red_ratio;
    item["right_red_ratio"] = top.right_red_ratio;
    item["reason"] = top.reason;
    return item;
}

nlohmann::json detection_to_json(const cube::Detection& detection,
                                  int image_width,
                                  int image_height) {
    const float x1 = detection.box_xyxy.x;
    const float y1 = detection.box_xyxy.y;
    const float x2 = x1 + detection.box_xyxy.width;
    const float y2 = y1 + detection.box_xyxy.height;

    nlohmann::json item;
    item["class_id"] = detection.class_id;
    item["class_name"] = detection.class_name;
    item["score"] = detection.score;
    item["bbox_xyxy"] = nlohmann::json::array({x1, y1, x2, y2});
    item["center_uv"] = nlohmann::json::array({(x1 + x2) * 0.5F, (y1 + y2) * 0.5F});
    item["has_mask"] = detection.has_mask;
    item["mask_source"] = detection.has_mask ? "segmentation" : "none";
    item["truncated"] = (x1 <= 1.0F || y1 <= 1.0F ||
                         x2 >= static_cast<float>(image_width - 2) ||
                         y2 >= static_cast<float>(image_height - 2));

    if (detection.class_name == "sky") {
        item["top_state"] = detection.top.state;
        item["top_state_valid"] = detection.top.valid;
        item["top_confidence"] = detection.top.confidence;
        item["top_metrics"] = top_to_json(detection.top);
    } else {
        item["top_state"] = nullptr;
        item["top_state_valid"] = nullptr;
        item["top_confidence"] = nullptr;
        item["top_metrics"] = nullptr;
    }

    item["position_valid"] = detection.position.valid;
    nlohmann::json position;
    position["valid"] = detection.position.valid;
    if (detection.position.valid) {
        position["x"] = detection.position.x;
        position["y"] = detection.position.y;
        position["z"] = detection.position.z;
        position["distance_m"] = detection.position.distance_m;
    } else {
        position["x"] = nullptr;
        position["y"] = nullptr;
        position["z"] = nullptr;
        position["distance_m"] = nullptr;
    }
    position["valid_point_count"] = detection.position.valid_point_count;
    position["reason"] = detection.position.reason;
    item["position_m"] = std::move(position);
    item["coordinate_frame"] = "zed_left_camera:right_handed_z_up_x_forward";
    return item;
}

nlohmann::json frame_to_json(const std::vector<cube::Detection>& detections,
                             int64_t frame_index,
                             uint64_t timestamp_ns,
                             double inference_ms,
                             double depth_ms,
                             const AnalysisTiming& timing,
                             double total_ms,
                             int image_width,
                             int image_height) {
    nlohmann::json record;
    record["frame_index"] = frame_index;
    record["timestamp_ns"] = timestamp_ns;
    record["inference_ms"] = inference_ms;
    record["depth_ms"] = depth_ms;
    record["top_ms"] = timing.top_ms;
    record["position_ms"] = timing.position_ms;
    record["total_ms"] = total_ms;
    record["coordinate_system"] = "right_handed_z_up_x_forward";
    record["detections"] = nlohmann::json::array();
    for (const cube::Detection& detection : detections) {
        record["detections"].push_back(
            detection_to_json(detection, image_width, image_height));
    }
    return record;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_args(argc, argv);
        const auto depth_mode = parse_depth_mode(options.depth_mode);
#ifndef CUBE_ENABLE_ROS2
        if (options.ros_publish)
            throw std::runtime_error("当前构建未启用 ROS 2 发布，请安装 Humble 开发包后重新编译");
#endif
#if NV_TENSORRT_MAJOR < 11 && ZED_SDK_MAJOR_VERSION == 5 && ZED_SDK_MINOR_VERSION >= 5
        if (upper(options.depth_mode).rfind("NEURAL", 0) == 0) {
            throw std::runtime_error("本机 ZED NEURAL 深度需要 TensorRT 11，请重新编译或用 --depth-mode QUALITY");
        }
#endif
        if (options.check_only) {
            cube::YoloSegDetector detector(options.engine, options.manifest);
            detector.infer(cv::Mat(720, 1280, CV_8UC3, cv::Scalar::all(114)));
            std::cout << "TensorRT " << NV_TENSORRT_MAJOR << " 测试推理通过，ZED SDK "
                      << sl::Camera::getSDKVersion() << "，未打开相机\n";
            return 0;
        }

        sl::Camera camera;
        sl::InitParameters init;
        init.camera_resolution = sl::RESOLUTION::HD720;
        init.camera_fps = 30;
        init.depth_mode = depth_mode;
        init.depth_minimum_distance = options.min_depth_m;
        init.depth_maximum_distance = options.max_depth_m;
        init.coordinate_units = sl::UNIT::METER;
        init.coordinate_system = sl::COORDINATE_SYSTEM::RIGHT_HANDED_Z_UP_X_FWD;
        init.sdk_verbose = 1;

        const sl::ERROR_CODE open_status = camera.open(init);
        if (open_status != sl::ERROR_CODE::SUCCESS) {
            throw std::runtime_error("ZED 打开失败: " + std::string(sl::toString(open_status)));
        }

        cube::YoloSegDetector detector(options.engine, options.manifest);
        sl::RuntimeParameters runtime;
        runtime.enable_depth = true;
        sl::Mat image_zed;
        sl::Mat xyz_zed;

        const std::filesystem::path output_dir =
            std::filesystem::absolute(std::filesystem::path(options.output_dir));
        std::filesystem::create_directories(output_dir);
        const std::filesystem::path video_path = output_dir / "realtime.avi";
        const std::filesystem::path jsonl_path = output_dir / "predictions.jsonl";

        std::ofstream jsonl_stream;
        if (!options.no_jsonl) {
            jsonl_stream.open(jsonl_path, std::ios::out | std::ios::trunc);
            if (!jsonl_stream) {
                throw std::runtime_error("无法创建 JSONL: " + jsonl_path.string());
            }
        }

#ifdef CUBE_ENABLE_ROS2
        std::unique_ptr<cube::RosPublisher> ros_publisher;
        if (options.ros_publish) {
            ros_publisher = std::make_unique<cube::RosPublisher>(
                options.ros_frame_id, options.ros_pose_topic, options.ros_meta_topic);
        }
#endif

        cv::VideoWriter writer;
        double real_fps = 0.0;
        uint64_t last_timestamp_ns = 0;
        int64_t frame_index = 0;

        while (true) {
            const auto frame_start = std::chrono::steady_clock::now();
            const sl::ERROR_CODE grab_status = camera.grab(runtime);
            if (grab_status != sl::ERROR_CODE::SUCCESS) {
                throw std::runtime_error("ZED grab 失败: " +
                                         std::string(sl::toString(grab_status)));
            }
            if (camera.retrieveImage(image_zed, sl::VIEW::LEFT, sl::MEM::CPU) !=
                sl::ERROR_CODE::SUCCESS) {
                throw std::runtime_error("ZED 左目取图失败");
            }

            const auto depth_start = std::chrono::steady_clock::now();
            const sl::ERROR_CODE xyz_status =
                camera.retrieveMeasure(xyz_zed, sl::MEASURE::XYZ, sl::MEM::CPU);
            if (xyz_status > sl::ERROR_CODE::SUCCESS) {
                throw std::runtime_error(
                    "ZED XYZ 点云读取失败: " + std::string(sl::toString(xyz_status)));
            }
            const double depth_ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - depth_start)
                    .count();

            const int width = static_cast<int>(image_zed.getWidth());
            const int height = static_cast<int>(image_zed.getHeight());
            if (static_cast<int>(xyz_zed.getWidth()) != width ||
                static_cast<int>(xyz_zed.getHeight()) != height) {
                throw std::runtime_error("ZED XYZ 点云与左目图像尺寸不一致");
            }
            static_assert(sizeof(sl::float4) == sizeof(cv::Vec4f),
                          "sl::float4 必须与 cv::Vec4f 内存布局一致");
            if (xyz_zed.getDataType() != sl::MAT_TYPE::F32_C4) {
                throw std::runtime_error("ZED XYZ 点云格式不是 F32_C4");
            }

            cv::Mat bgra(height, width, CV_8UC4, image_zed.getPtr<sl::uchar4>(),
                         image_zed.getStepBytes());
            cv::Mat bgr;
            cv::cvtColor(bgra, bgr, cv::COLOR_BGRA2BGR);

            cv::Mat xyz_map(height, width, CV_32FC4, xyz_zed.getPtr<sl::float4>(),
                            xyz_zed.getStepBytes());

            float inference_ms = 0.0F;
            std::vector<cube::Detection> detections =
                detector.infer(bgr, &inference_ms);
            const AnalysisTiming timing =
                analyze_detections(bgr, xyz_map, detections, options);
            cv::Mat annotated =
                cube::draw_detections(bgr, detections, options.show_top_band);

            const double total_ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - frame_start)
                    .count();
            const uint64_t timestamp_ns =
                camera.getTimestamp(sl::TIME_REFERENCE::IMAGE).getNanoseconds();
            if (last_timestamp_ns != 0 && timestamp_ns > last_timestamp_ns) {
                const double instant_fps =
                    1e9 / static_cast<double>(timestamp_ns - last_timestamp_ns);
                real_fps = real_fps <= 0.0 ? instant_fps
                                           : 0.90 * real_fps + 0.10 * instant_fps;
            }
            last_timestamp_ns = timestamp_ns;

            std::ostringstream hud;
            hud << std::fixed << std::setprecision(1)
                << "REAL " << real_fps << " FPS | PROC " << total_ms
                << " | INF " << inference_ms << " | DEPTH " << depth_ms
                << " | TOP " << timing.top_ms << " | POS " << timing.position_ms
                << " ms";
            cv::putText(annotated, hud.str(), cv::Point(10, 24),
                        cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 2,
                        cv::LINE_AA);

            if (!writer.isOpened()) {
                writer.open(video_path.string(),
                            cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 30.0,
                            annotated.size());
                if (!writer.isOpened()) {
                    throw std::runtime_error("无法创建录像: " + video_path.string());
                }
            }
            writer.write(annotated);

            if (!options.no_jsonl) {
                const nlohmann::json record =
                    frame_to_json(detections, frame_index, timestamp_ns, inference_ms,
                                  depth_ms, timing, total_ms, width, height);
                jsonl_stream << record.dump() << '\n';
                jsonl_stream.flush();
                if (!jsonl_stream) throw std::runtime_error("JSONL 写入失败，请检查剩余空间");
            }

#ifdef CUBE_ENABLE_ROS2
            if (ros_publisher) {
                ros_publisher->publish(detections, frame_index,
                                       static_cast<int64_t>(timestamp_ns), total_ms);
            }
#endif

            std::cout << "frame=" << frame_index << " detections=" << detections.size()
                      << " real_fps=" << real_fps << " proc_ms=" << total_ms
                      << " infer_ms=" << inference_ms << " depth_ms=" << depth_ms
                      << " top_ms=" << timing.top_ms
                      << " pos_ms=" << timing.position_ms << '\n';

            cv::imshow("YOLO26 cube realtime", annotated);
            const int key = cv::waitKey(1) & 0xFF;
            if (key == 27 || key == 'q' || key == 'Q') {
                break;
            }
            ++frame_index;
        }

        writer.release();
        jsonl_stream.close();
#ifdef CUBE_ENABLE_ROS2
        ros_publisher.reset();
#endif
        cv::destroyAllWindows();
        camera.close();
        std::cout << "video=" << video_path.string() << '\n';
        if (!options.no_jsonl) {
            std::cout << "jsonl=" << jsonl_path.string() << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        cv::destroyAllWindows();
        std::cerr << "[ERROR] " << error.what() << '\n';
        return 1;
    }
}
