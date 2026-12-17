#include "nanoinfer/models/qwen3/weight_loader.h"
#include "../../loader/checked_json.h"

#include <cmath>
#include <limits>

namespace nanoinfer {

    Qwen3Config load_qwen3_config(const std::filesystem::path& file) {
        std::ifstream stream(file, std::ios::binary | std::ios::ate);
        if (!stream) {
            const auto name = file.u8string();
            throw std::runtime_error("Cannot open Qwen3 config " + std::string(name.begin(), name.end()));
        }
        const std::streamoff size = stream.tellg();
        if (size <= 0 || size > 4 * 1024 * 1024) throw std::invalid_argument("Invalid config length");
        std::string text(static_cast<size_t>(size), ' ');
        stream.seekg(0);
        if (!stream.read(text.data(), size)) throw std::runtime_error("Cannot read Qwen3 config");
        const auto j = detail::parse_json(text);
        if (j.at("model_type") != "qwen3" || j.at("hidden_act") != "silu" ||
            j.value("attention_bias", false) || j.value("use_sliding_window", false) ||
            (j.contains("rope_scaling") && !j.at("rope_scaling").is_null()) ||
            j.contains("quantization_config")) {
            throw std::invalid_argument("Expected dense Qwen3 with full attention and standard RoPE");
        }
        auto positive = [&](const char* key) {
            auto n = detail::unsigned_integer(j.at(key));
            if (!n || n > std::numeric_limits<int>::max()) {
                throw std::invalid_argument(std::string("Invalid Qwen3 dimension: ") + key);
            }
            return static_cast<int>(n);
        };
        Qwen3Config c;
        c.vocab_size = positive("vocab_size");
        c.hidden_size = positive("hidden_size");
        c.num_hidden_layers = positive("num_hidden_layers");
        c.intermediate_size = positive("intermediate_size");
        c.num_attention_heads = positive("num_attention_heads");
        c.num_key_value_heads = positive("num_key_value_heads");
        c.head_dim = positive("head_dim");
        if (j.contains("max_position_embeddings")) {
            c.max_position_embeddings = positive("max_position_embeddings");
        }
        c.rms_norm_eps = j.at("rms_norm_eps").get<float>();
        c.rope_theta = j.at("rope_theta").get<float>();
        c.tie_word_embeddings = j.at("tie_word_embeddings").get<bool>();
        if (c.num_attention_heads % c.num_key_value_heads || c.head_dim % 2 ||
            c.num_attention_heads > std::numeric_limits<int>::max() / c.head_dim ||
            !std::isfinite(c.rms_norm_eps) || c.rms_norm_eps <= 0 ||
            !std::isfinite(c.rope_theta) || c.rope_theta <= 0) {
            throw std::invalid_argument("Invalid Qwen3 attention configuration");
        }
        return c;
    }

    static Qwen3ForCausalLM load_model(const std::filesystem::path& file,
                                      const Qwen3Config& c, WeightStore& store) {
        SafeTensorReader reader(file);
        const int h = c.hidden_size;
        const int q = c.num_attention_heads * c.head_dim;
        const int kv = c.num_key_value_heads * c.head_dim;
        const int mid = c.intermediate_size;
        const std::string embedding = "model.embed_tokens.weight";
        const std::string head = "lm_head.weight";
        if (c.tie_word_embeddings && reader.contains(head) && !reader.same_data(embedding, head)) {
            throw std::invalid_argument("Checkpoint LM head differs from the tied embedding");
        }
        Qwen3ModelWeights weights{
            store.load(reader, embedding, {c.vocab_size, h}), {},
            store.load(reader, "model.norm.weight", {h})
        };
        for (int i = 0; i < c.num_hidden_layers; ++i) {
            const auto prefix = "model.layers." + std::to_string(i) + ".";
            auto get = [&](const char* name, std::vector<int64_t> shape) -> const Tensor& {
                return store.load(reader, prefix + name + ".weight", shape);
            };
            weights.layers.push_back({
                get("input_layernorm", {h}),
                {get("self_attn.q_proj", {q, h}), get("self_attn.k_proj", {kv, h}),
                 get("self_attn.v_proj", {kv, h}), get("self_attn.o_proj", {h, q}),
                 get("self_attn.q_norm", {c.head_dim}), get("self_attn.k_norm", {c.head_dim})},
                get("post_attention_layernorm", {h}),
                {get("mlp.gate_proj", {mid, h}), get("mlp.up_proj", {mid, h}),
                 get("mlp.down_proj", {h, mid})}
            });
        }
        const Tensor* lm_head = c.tie_word_embeddings ? nullptr :
            &store.load(reader, head, {c.vocab_size, h});
        return Qwen3ForCausalLM(c, weights, lm_head);
    }

    Qwen3Checkpoint::Qwen3Checkpoint(const std::filesystem::path& directory, DeviceType device)
        : config_(load_qwen3_config(directory / "config.json")), store_(device),
          model_(load_model(directory / "model.safetensors", config_, store_)) {}

} // namespace nanoinfer
