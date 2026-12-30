#include "parse_number.hpp"

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <NvInferVersion.h>
#include <NvOnnxParser.h>

#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TensorRT] " << message << '\n';
        }
    }
};

struct Options {
    std::string onnx;
    std::string engine;
    std::size_t workspace_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    bool fp16 = true;
};

void usage(const char* program) {
    std::cout << "Usage: " << program
              << " --onnx MODEL.onnx --engine MODEL.engine [--workspace-mb 2048] [--no-fp16]\n"
              << "  TensorRT 11 强类型网络：精度由 ONNX 张量类型决定，--no-fp16 仅对 TensorRT 10 生效\n";
}

Options parse_args(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string(name) + " 缺少参数值");
            }
            return argv[++i];
        };
        if (arg == "--onnx") {
            options.onnx = value("--onnx");
        } else if (arg == "--engine") {
            options.engine = value("--engine");
        } else if (arg == "--workspace-mb") {
            const auto mb = cube::parse_number<std::size_t>(arg, value("--workspace-mb"));
            if (!mb || mb > std::numeric_limits<std::size_t>::max() / 1048576)
                throw std::runtime_error("--workspace-mb 超出有效范围");
            options.workspace_bytes = mb * 1024ULL * 1024ULL;
        } else if (arg == "--no-fp16") {
            options.fp16 = false;
        } else if (arg == "--help" || arg == "-h") {
            usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("未知参数: " + arg);
        }
    }
    if (options.onnx.empty() || options.engine.empty()) {
        throw std::runtime_error("--onnx 和 --engine 为必填");
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_args(argc, argv);
        Logger logger;
        initLibNvInferPlugins(&logger, "");

        std::cout << "TensorRT " << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR << "."
                  << NV_TENSORRT_PATCH << "\n";
        std::cout << "ONNX:   " << options.onnx << "\n";
        std::cout << "Engine: " << options.engine << "\n";

        std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
        if (!builder) {
            throw std::runtime_error("createInferBuilder 失败");
        }

        // TensorRT 10 默认使用 explicit batch；kEXPLICIT_BATCH 标志已废弃。
        std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
        if (!network) {
            throw std::runtime_error("createNetworkV2 失败");
        }

        std::unique_ptr<nvonnxparser::IParser> parser(
            nvonnxparser::createParser(*network, logger));
        if (!parser) {
            throw std::runtime_error("createParser 失败");
        }
        if (!parser->parseFromFile(options.onnx.c_str(),
                                  static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
            for (int i = 0; i < parser->getNbErrors(); ++i) {
                std::cerr << "[ONNX Parser] " << parser->getError(i)->desc() << '\n';
            }
            throw std::runtime_error("ONNX 解析失败");
        }

        std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
        if (!config) {
            throw std::runtime_error("createBuilderConfig 失败");
        }
        config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE,
                                   options.workspace_bytes);
#if NV_TENSORRT_MAJOR >= 11
        // TensorRT 11 强类型网络：精度由 ONNX 张量类型决定，没有 kFP16 flag。
        // FP32 ONNX → FP32/TF32（默认允许 TF32）；FP16 ONNX → FP16。
        std::cout << "Precision: 由 ONNX 张量类型决定（TensorRT 11 强类型网络）\n";
        (void)options.fp16;
#else
        if (options.fp16) {
            if (builder->platformHasFastFp16()) {
                config->setFlag(nvinfer1::BuilderFlag::kFP16);
                std::cout << "Precision: FP16\n";
            } else {
                std::cerr << "[WARN] 当前 GPU 不支持快速 FP16，构建将使用默认精度\n";
            }
        } else {
            std::cout << "Precision: default\n";
        }
#endif

        std::unique_ptr<nvinfer1::IHostMemory> serialized(
            builder->buildSerializedNetwork(*network, *config));
        if (!serialized || serialized->size() == 0) {
            throw std::runtime_error("buildSerializedNetwork 失败");
        }

        std::ofstream output(options.engine, std::ios::binary);
        if (!output) {
            throw std::runtime_error("无法写入 engine: " + options.engine);
        }
        output.write(static_cast<const char*>(serialized->data()),
                     static_cast<std::streamsize>(serialized->size()));
        output.close();
        if (!output) {
            throw std::runtime_error("写入 engine 失败: " + options.engine);
        }

        std::cout << "Engine written: " << options.engine << " (" << serialized->size()
                  << " bytes)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ERROR] " << error.what() << '\n';
        return 1;
    }
}
