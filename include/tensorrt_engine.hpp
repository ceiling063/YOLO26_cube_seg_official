#pragma once

#include "deploy_types.hpp"

#include <memory>
#include <string>
#include <vector>

namespace cube {

class TensorRTEngine {
public:
    explicit TensorRTEngine(const std::string& engine_path);
    ~TensorRTEngine();

    TensorRTEngine(const TensorRTEngine&) = delete;
    TensorRTEngine& operator=(const TensorRTEngine&) = delete;
    TensorRTEngine(TensorRTEngine&&) noexcept;
    TensorRTEngine& operator=(TensorRTEngine&&) noexcept;

    std::vector<TensorOutput> infer(const std::vector<float>& input_chw);
    int input_width() const;
    int input_height() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cube
