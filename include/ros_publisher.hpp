#pragma once

#include "deploy_types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cube {

// 可选 ROS 2 发布器：发布有效目标的 PoseArray 和 JSON 元数据。
class RosPublisher {
public:
    RosPublisher(const std::string& frame_id,
                 const std::string& pose_topic,
                 const std::string& meta_topic);
    ~RosPublisher();

    RosPublisher(const RosPublisher&) = delete;
    RosPublisher& operator=(const RosPublisher&) = delete;

    void publish(const std::vector<Detection>& detections,
                 int64_t frame_index,
                 int64_t timestamp_ns,
                 double total_ms);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cube
