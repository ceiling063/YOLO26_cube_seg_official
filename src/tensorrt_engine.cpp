#include "tensorrt_engine.hpp"

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cube {
namespace {

class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TensorRT] " << message << '\n';
        }
    }
};

std::vector<char> read_engine(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() <= 0) {
        throw std::runtime_error("无法读取 engine: " + path);
    }
    const std::streamsize size = input.tellg();
    input.seekg(0);
    std::vector<char> data(static_cast<size_t>(size));
    if (!input.read(data.data(), size)) throw std::runtime_error("engine 文件读取不完整: " + path);
    return data;
}

size_t volume(const std::vector<int64_t>& shape) {
    size_t result = 1;
    for (const int64_t dim : shape) {
        if (dim <= 0) {
            throw std::runtime_error("engine 必须是静态 shape");
        }
        result *= static_cast<size_t>(dim);
    }
    return result;
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

}  // namespace

struct TensorRTEngine::Impl {
    struct Binding {
        std::string name;
        bool input = false;
        std::vector<int64_t> shape;
        size_t volume = 0;
        void* device = nullptr;
    };

    Logger logger;
    nvinfer1::IRuntime* runtime = nullptr;
    nvinfer1::ICudaEngine* engine = nullptr;
    nvinfer1::IExecutionContext* context = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<Binding> bindings;
    int width = 0;
    int height = 0;

    ~Impl() {
        for (Binding& binding : bindings) {
            cudaFree(binding.device);
        }
        if (stream) {
            cudaStreamDestroy(stream);
        }
        delete context;
        delete engine;
        delete runtime;
    }

    Binding& input() {
        for (Binding& binding : bindings) {
            if (binding.input) {
                return binding;
            }
        }
        throw std::runtime_error("engine 没有输入");
    }

    void initialize(const std::string& path) {
        const auto serialized = read_engine(path);
        initLibNvInferPlugins(&logger, "");
        runtime = nvinfer1::createInferRuntime(logger);
        if (!runtime) {
            throw std::runtime_error("createInferRuntime 失败");
        }
        engine = runtime->deserializeCudaEngine(serialized.data(), serialized.size());
        if (!engine) {
            throw std::runtime_error("engine 反序列化失败，请在当前机器重新构建 engine");
        }
        context = engine->createExecutionContext();
        if (!context) {
            throw std::runtime_error("createExecutionContext 失败");
        }
        check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");

        int inputs = 0;
        for (int i = 0; i < engine->getNbIOTensors(); ++i) {
            Binding& binding = bindings.emplace_back();
            const char* name = engine->getIOTensorName(i);
            binding.name = name;
            binding.input = engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
            if (engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT ||
                engine->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR ||
                engine->getTensorLocation(name) != nvinfer1::TensorLocation::kDEVICE) {
                throw std::runtime_error("仅支持 GPU 上线性布局的 float32 张量: " + binding.name);
            }

            const nvinfer1::Dims dims = engine->getTensorShape(name);
            for (int d = 0; d < dims.nbDims; ++d) {
                binding.shape.push_back(dims.d[d]);
            }
            binding.volume = volume(binding.shape);
            if (binding.input) {
                ++inputs;
                if (binding.shape != std::vector<int64_t>{1, 3, 640, 640}) {
                    throw std::runtime_error("engine 输入必须是 [1,3,640,640]");
                }
                width = 640;
                height = 640;
            }
            check_cuda(cudaMalloc(&binding.device, binding.volume * sizeof(float)), "cudaMalloc");
            if (!context->setTensorAddress(name, binding.device))
                throw std::runtime_error("绑定 tensor 失败: " + binding.name);
        }
        if (inputs != 1 || bindings.size() != 3)
            throw std::runtime_error("分割引擎必须有一个输入和两个输出");
    }

    std::vector<TensorOutput> run(const std::vector<float>& input_chw) {
        Binding& input_binding = input();
        if (input_chw.size() != input_binding.volume) throw std::runtime_error("输入张量长度不匹配");
        check_cuda(cudaMemcpyAsync(input_binding.device, input_chw.data(),
                                   input_binding.volume * sizeof(float),
                                   cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyAsync input");
        if (!context->enqueueV3(stream)) {
            throw std::runtime_error("enqueueV3 失败");
        }

        std::vector<TensorOutput> outputs;
        outputs.reserve(2);
        for (Binding& binding : bindings) {
            if (binding.input) {
                continue;
            }
            TensorOutput output;
            output.name = binding.name;
            output.shape = binding.shape;
            output.data.resize(binding.volume);
            check_cuda(cudaMemcpyAsync(output.data.data(), binding.device,
                                       binding.volume * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream),
                       "cudaMemcpyAsync output");
            outputs.push_back(std::move(output));
        }
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        return outputs;
    }
};

TensorRTEngine::TensorRTEngine(const std::string& path) : impl_(new Impl()) {
    impl_->initialize(path);
}

TensorRTEngine::~TensorRTEngine() = default;
TensorRTEngine::TensorRTEngine(TensorRTEngine&&) noexcept = default;
TensorRTEngine& TensorRTEngine::operator=(TensorRTEngine&&) noexcept = default;

std::vector<TensorOutput> TensorRTEngine::infer(const std::vector<float>& input_chw) {
    return impl_->run(input_chw);
}

int TensorRTEngine::input_width() const { return impl_->width; }
int TensorRTEngine::input_height() const { return impl_->height; }

}  // namespace cube
