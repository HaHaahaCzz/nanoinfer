#include "nanoinfer/models/qwen3/causal_lm.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
    using namespace nanoinfer;

    // Synthetic checkpoint. Appending to a deque keeps tensor references stable.
    struct Fixture {
        DeviceType device;
        std::deque<Tensor> storage;

        Tensor& make(std::vector<int64_t> shape, unsigned seed, float scale, float offset = 0) {
            Tensor& t = storage.emplace_back(shape, DType::FP32, device);
            std::mt19937 rng(seed);
            std::vector<float> data(t.numel());
            for (auto& v : data) {
                v = offset + scale * (static_cast<float>(rng() >> 16) / 32768.0f - 1.0f);
            }
            t.copy_from_host(data.data(), t.nbytes());
            return t;
        }

        Qwen3ModelWeights weights(const Qwen3Config& c) {
            const int h = c.hidden_size;
            const int q = c.num_attention_heads * c.head_dim;
            const int kv = c.num_key_value_heads * c.head_dim;
            const int mid = c.intermediate_size;
            const float scale = h > 128 ? 0.03125f : 0.25f;
            Qwen3ModelWeights w{make({c.vocab_size, h}, 1, 1.0f), {}, make({h}, 2, 0.5f, 1)};
            for (int i = 1; i <= c.num_hidden_layers; ++i) {
                auto norm = [&](int width, int index) -> Tensor& {
                    return make({width}, 100 * i + index, 0.5f, 1);
                };
                auto proj = [&](int rows, int cols, int index) -> Tensor& {
                    return make({rows, cols}, 100 * i + index, scale);
                };
                w.layers.push_back({
                    norm(h, 1),
                    {proj(q, h, 2), proj(kv, h, 3), proj(kv, h, 4), proj(h, q, 5),
                     norm(c.head_dim, 6), norm(c.head_dim, 7)},
                    norm(h, 8),
                    {proj(mid, h, 9), proj(mid, h, 10), proj(h, mid, 11)}
                });
            }
            return w;
        }

        Tensor ids(const std::vector<int32_t>& data) const {
            Tensor t({static_cast<int64_t>(data.size())}, DType::INT32, device);
            t.copy_from_host(data.data(), t.nbytes());
            return t;
        }
    };

    std::vector<float> read_result(const Tensor& t, int rows, int cols) {
        if (t.shape() != std::vector<int64_t>{rows, cols} || t.dtype() != DType::FP32) {
            throw std::runtime_error("Wrong Qwen3 output shape or dtype");
        }
        std::vector<float> result(t.numel());
        t.copy_to_host(result.data(), t.nbytes());
        return result;
    }

    float compare(const std::vector<float>& actual, const std::vector<float>& expected,
                  float tolerance = 5e-6f) {
        if (actual.size() != expected.size()) throw std::runtime_error("Wrong output size");
        float maximum = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            const float error = std::abs(actual[i] - expected[i]);
            if (!std::isfinite(error) || error > tolerance * (1 + std::abs(expected[i]))) {
                std::cerr << "Qwen3 mismatch at " << i << ": " << actual[i]
                          << " vs " << expected[i] << std::endl;
                throw std::runtime_error("Qwen3 reference comparison failed");
            }
            maximum = std::max(maximum, error);
        }
        return maximum;
    }

    template<class Exception, class Fn>
    void expect_error(Fn fn) {
        try {
            fn();
        } catch (const Exception&) {
            return;
        }
        throw std::runtime_error("Qwen3 accepted invalid input");
    }

    // Fixed NumPy reference for the deterministic two-layer fixture.
    const std::vector<float> hidden_reference{
        -0.818148246f, -0.744396650f, 0.536550651f, 0.065373158f, -1.772937653f, 0.605033257f, -0.835072756f,
        -0.116085485f, 0.757901731f, 0.367351177f, 1.545545150f, -1.600694236f, -1.018868294f, -1.007645047f,
        -0.586441091f, 0.421708868f, 0.088118356f, -1.930232851f, -0.190806507f, 2.403031383f, -1.123868817f,
        -0.732487565f, -0.939380265f, 0.718967155f, -0.123145792f, -1.386119898f, 0.813413432f, -0.597764771f,
    };
    const std::vector<float> tied_reference{
        1.341290066f, -0.452882209f, 0.362593603f, 1.127219622f, 1.102616548f, 0.096670291f, -2.759005899f, -2.233199397f, 3.293146881f,
        5.028370426f, -0.909031939f, 0.896533816f, -0.615946466f, 1.800407717f, -3.078876742f, -2.456814135f, -0.185948742f, 1.468671695f,
        -2.266591038f, -0.572464183f, 0.455926106f, 3.967237750f, -1.290718635f, 1.874584787f, 0.413068472f, -0.266346482f, 0.201765521f,
        0.414935514f, -0.436178266f, 0.204051761f, 1.128874162f, 0.860371982f, 0.942269933f, -2.376397663f, -2.092852183f, 3.172728252f,
    };
    const std::vector<float> untied_reference{
        0.272240652f, 0.326626975f, 0.387699184f, 0.399574964f, 0.446351454f, -0.164525529f, 0.137233358f, -0.164197319f, -0.536069911f,
        0.490119493f, 1.246927664f, -0.290031519f, 0.524976991f, 0.538967449f, -0.036652903f, 0.111996642f, 0.137583566f, -0.486832768f,
        -0.865432307f, -0.468518726f, 0.909108873f, -0.208046067f, -0.116380756f, -0.268326494f, 0.129343961f, -0.347379912f, -0.010752017f,
        0.224595746f, 0.061593254f, 0.350204033f, 0.274838119f, 0.366559139f, -0.156997365f, 0.087047400f, -0.162489077f, -0.401885959f,
    };

    void test_tiny(CublasContext* context) {
        Qwen3Config c{9, 7, 11, 2, 4, 2, 4, 0.01f, 100.0f, true};
        Fixture fixture{context ? DeviceType::CUDA : DeviceType::CPU};
        auto weights = fixture.weights(c);
        auto& head = fixture.make({9, 7}, 3, 0.25f);
        auto tokens = fixture.ids({8, 0, 3, 8});
        auto pos = fixture.ids({0, 2, 5, 11});
        Qwen3Model model(c, weights);
        auto hidden = context ? model.forward(*context, tokens, pos) : model.forward_cpu(tokens, pos);
        float hidden_error = compare(read_result(hidden, 4, 7), hidden_reference);

        for (bool tied : {true, false}) {
            c.tie_word_embeddings = tied;
            Qwen3ForCausalLM lm(c, weights, tied ? nullptr : &head);
            const auto& expected = tied ? tied_reference : untied_reference;
            auto all = context ? lm.forward(*context, tokens, pos, LogitsMode::All)
                               : lm.forward_cpu(tokens, pos, LogitsMode::All);
            auto last = context ? lm.forward(*context, tokens, pos) : lm.forward_cpu(tokens, pos);
            const auto scores = read_result(all, 4, 9);
            float logits_error = compare(scores, expected);
            float last_error = compare(read_result(last, 1, 9),
                                       std::vector<float>(scores.end() - 9, scores.end()));

            auto first_token = fixture.ids({8});
            auto first_pos = fixture.ids({0});
            auto first = context ? lm.forward(*context, first_token, first_pos)
                                 : lm.forward_cpu(first_token, first_pos);
            compare(read_result(first, 1, 9), std::vector<float>(expected.begin(), expected.begin() + 9));
            std::cout << "Qwen3 " << (context ? "CUDA" : "CPU") << " tied=" << tied
                      << " PASSED max errors hidden=" << hidden_error << " logits=" << logits_error
                      << " last vs all=" << last_error << std::endl;
        }

        expect_error<std::invalid_argument>([&] { Qwen3ForCausalLM missing(c, weights); });
        c.tie_word_embeddings = true;
        expect_error<std::invalid_argument>([&] { Qwen3ForCausalLM extra(c, weights, &head); });
        ++c.num_hidden_layers;
        expect_error<std::invalid_argument>([&] { Qwen3Model bad(c, weights); });
        auto run = [&](const Tensor& ids, const Tensor& positions) {
            if (context) model.forward(*context, ids, positions);
            else model.forward_cpu(ids, positions);
        };
        expect_error<std::invalid_argument>([&] { run(fixture.ids({}), fixture.ids({})); });
        expect_error<std::invalid_argument>([&] { run(tokens, fixture.ids({0})); });
        expect_error<std::out_of_range>([&] { run(fixture.ids({8, -1, 3, 8}), pos); });
        expect_error<std::out_of_range>([&] { run(fixture.ids({8, 9, 3, 8}), pos); });
    }
}

void test_qwen3_model(bool full_size) {
    using namespace nanoinfer;
    test_tiny(nullptr);
    CublasContext context;
    test_tiny(&context);
    if (!full_size) return;

    // Opt in with --qwen3-06b-smoke. About 2.22 GiB of generated FP32 weights.
    const Qwen3Config c;
    Fixture fixture{DeviceType::CUDA};
    const auto weights = fixture.weights(c);
    Qwen3ForCausalLM lm(c, weights);
    auto ids = fixture.ids({0, 17, c.vocab_size - 1});
    auto pos = fixture.ids({0, 1, 2});
    auto all = read_result(lm.forward(context, ids, pos, LogitsMode::All), 3, c.vocab_size);
    auto last = read_result(lm.forward(context, ids, pos), 1, c.vocab_size);
    if (!std::all_of(all.begin(), all.end(), [](float x) { return std::isfinite(x); }) ||
        *std::min_element(last.begin(), last.end()) == *std::max_element(last.begin(), last.end())) {
        throw std::runtime_error("Invalid full-sized Qwen3 logits");
    }
    float error = compare(last, std::vector<float>(all.end() - c.vocab_size, all.end()), 1e-4f);
    std::cout << "Qwen3-0.6B synthetic CUDA PASSED layers=" << c.num_hidden_layers
              << " vocab=" << c.vocab_size << " last vs all max error=" << error << std::endl;
}
