#pragma once

namespace nanoinfer {

    // Dense Qwen3 with full causal attention. Defaults match Qwen3-0.6B.
    struct Qwen3Config {
        int vocab_size = 151936;
        int hidden_size = 1024;
        int intermediate_size = 3072;
        int num_hidden_layers = 28;
        int num_attention_heads = 16;
        int num_key_value_heads = 8;
        int head_dim = 128;
        float rms_norm_eps = 1e-6f;
        float rope_theta = 1000000.0f;
        bool tie_word_embeddings = true;
        int max_position_embeddings = 40960;
    };

} // namespace nanoinfer
