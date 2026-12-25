#include "ros_publisher.hpp"

#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <nlohmann/json.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include <utility>

namespace cube {

struct RosPublisher::Impl {
    std::string frame_id;
    std::shared_ptr<rclcpp::Node> node;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr pose_pub;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr meta_pub;
    bool owns_context = false;
};

RosPublisher::RosPublisher(const std::string& frame_id,
                           const std::string& pose_topic,
                           const std::string& meta_topic)
    : impl_(std::make_unique<Impl>()) {
    if (!rclcpp::ok()) {
        rclcpp::init(0, nullptr);
        impl_->owns_context = true;
    }
    impl_->frame_id = frame_id;
    impl_->node = rclcpp::Node::make_shared("zed_sky_cube_deploy");
    impl_->pose_pub =
        impl_->node->create_publisher<geometry_msgs::msg::PoseArray>(pose_topic, 10);
    impl_->meta_pub =
        impl_->node->create_publisher<std_msgs::msg::String>(meta_topic, 10);
    RCLCPP_INFO(impl_->node->get_logger(),
                "ROS publishing enabled: poses=%s, metadata=%s, frame_id=%s",
                pose_topic.c_str(), meta_topic.c_str(), frame_id.c_str());
}

RosPublisher::~RosPublisher() {
    if (!impl_) {
        return;
    }
    if (impl_->pose_pub) {
        impl_->pose_pub.reset();
    }
    if (impl_->meta_pub) {
        impl_->meta_pub.reset();
    }
    if (impl_->node) {
        impl_->node.reset();
    }
    if (impl_->owns_context && rclcpp::ok()) {
        rclcpp::shutdown();
    }
}

void RosPublisher::publish(const std::vector<Detection>& detections,
                           int64_t frame_index,
                           int64_t timestamp_ns,
                           double total_ms) {
    if (!impl_ || !impl_->node || !impl_->pose_pub || !impl_->meta_pub) {
        return;
    }

    geometry_msgs::msg::PoseArray poses;
    poses.header.stamp = impl_->node->now();
    poses.header.frame_id = impl_->frame_id;

    nlohmann::json metadata;
    metadata["frame_index"] = frame_index;
    metadata["timestamp_ns"] = timestamp_ns;
    metadata["total_ms"] = total_ms;
    metadata["frame_id"] = impl_->frame_id;
    metadata["coordinate_system"] = "right_handed_z_up_x_forward";
    metadata["detections"] = nlohmann::json::array();

    for (const Detection& detection : detections) {
        if (!detection.position.valid) {
            continue;
        }

        geometry_msgs::msg::Pose pose;
        pose.position.x = detection.position.x;
        pose.position.y = detection.position.y;
        pose.position.z = detection.position.z;
        pose.orientation.w = 1.0;
        poses.poses.push_back(pose);

        nlohmann::json item;
        item["class_name"] = detection.class_name;
        item["score"] = detection.score;
        if (detection.class_name == "sky") {
            item["top_state"] = detection.top.state;
            item["top_confidence"] = detection.top.confidence;
        } else {
            item["top_state"] = nullptr;
            item["top_confidence"] = nullptr;
        }
        nlohmann::json bbox = nlohmann::json::array();
        bbox.push_back(detection.box_xyxy.x);
        bbox.push_back(detection.box_xyxy.y);
        bbox.push_back(detection.box_xyxy.x + detection.box_xyxy.width);
        bbox.push_back(detection.box_xyxy.y + detection.box_xyxy.height);
        item["bbox_xyxy"] = std::move(bbox);
        item["position_m"] = {
            {"valid", true},
            {"x", detection.position.x},
            {"y", detection.position.y},
            {"z", detection.position.z},
            {"distance_m", detection.position.distance_m},
            {"valid_point_count", detection.position.valid_point_count},
            {"reason", detection.position.reason},
        };
        metadata["detections"].push_back(std::move(item));
    }

    std_msgs::msg::String payload;
    payload.data = metadata.dump();
    impl_->pose_pub->publish(poses);
    impl_->meta_pub->publish(payload);
}

}  // namespace cube
