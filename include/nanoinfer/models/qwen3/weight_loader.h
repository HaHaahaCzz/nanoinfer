#pragma once

#include "nanoinfer/loader/weight_store.h"
#include "nanoinfer/models/qwen3/causal_lm.h"

namespace nanoinfer {

    Qwen3Config load_qwen3_config(const std::filesystem::path& file);

    // The store must outlive the model. Keep the checkpoint alive while using model().
    class Qwen3Checkpoint {
    public:
        Qwen3Checkpoint(const std::filesystem::path& directory, DeviceType device);
        const Qwen3Config& config() const { return config_; }
        const Qwen3ForCausalLM& model() const & { return model_; }
        const Qwen3ForCausalLM& model() const && = delete;
        size_t weight_count() const { return store_.size(); }

    private:
        Qwen3Config config_;
        WeightStore store_;
        Qwen3ForCausalLM model_;
    };

} // namespace nanoinfer
