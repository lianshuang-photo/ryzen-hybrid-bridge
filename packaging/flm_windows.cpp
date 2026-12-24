// Adapter for the unmodified FastFlowLM v1.0.15 Windows XRT DLLs only.
#include "models/qwen3_5vl/flm/aie2p/qwen3_5vl_npu.hpp"
#define RYZEN_BRIDGE_EMBEDDED
#include "flm_worker.cpp"
namespace utils {
std::string find_xclbin_path() {
    throw std::runtime_error("FastFlowLM asset directory required");
}
}
int wmain(int argc, wchar_t** argv) {
    try {
        if (argc < 3 || std::wstring(argv[1]) != L"serve") return 2;
        std::filesystem::path model_dir;
        std::string folder = "Qwen3.5-4B-NPU2";
        for (int i=2; i+1<argc; ++i) {
            if (std::wstring(argv[i]) == L"--model-dir") model_dir = argv[i+1];
            if (std::wstring(argv[i]) == L"--xclbin-folder") folder = std::filesystem::path(argv[i+1]).string();
        }
        if (model_dir.empty() || folder != "Qwen3.5-4B-NPU2") return 2;
        auto assets = std::filesystem::absolute(argv[0]).parent_path().string();
        auto device = flm_rt::device(0);
        npu_xclbin_manager manager(npu_device::device_npu2, &device, false);
        LM_Config config;
        config.from_pretrained(model_dir.string(), assets);
        config.model_name = folder;
        std::unique_ptr<qwen3_5vl_npu> model;
        {
            Q4NX weights(model_dir.string());
            model = std::make_unique<qwen3_5vl_npu>(config, &manager, 32768);
            model->load_weights(weights);
        }
        ryzen_bridge::attach(model.get(), qwen3_5vl_state_api(model.get()));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FastFlowLM: %s\n", e.what());
        return 1;
    }
}
