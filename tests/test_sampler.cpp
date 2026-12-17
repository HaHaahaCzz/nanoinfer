#include "nanoinfer/generation/sampler.h"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace nanoinfer;

void test_sampler() {
    auto check = [](bool ok) {
        if (!ok) throw std::runtime_error("Sampler regression");
    };
    auto rejects = [](auto call) {
        try { call(); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("Sampler accepted invalid input");
    };
    const std::array ties{1.f, 3.f, 3.f, -10.f};
    check(Sampler().sample(ties) == 1);
    check(Sampler({1, 1}).sample(ties) == 1);
    const float inf = std::numeric_limits<float>::infinity();
    rejects([&] { Sampler().sample({}); });
    rejects([&] { Sampler().sample(std::array{0.f, inf}); });
    rejects([&] { Sampler().sample(std::array{NAN, 1.f}); });
    for (auto p : {SamplingParams{-1}, SamplingParams{inf}, SamplingParams{1, -1},
                   SamplingParams{1, 0, 0}, SamplingParams{1, 0, 1.1}, SamplingParams{1, 0, NAN}}) {
        rejects([&] { Sampler sampler(p); });
    }

    // At T=2, logits log(1), log(4), log(16) give weights 1:2:4.
    const std::array row{0.f, std::log(4.f), std::log(16.f)};
    auto distribution = [&](SamplingParams p, std::array<double, 3> expected) {
        Sampler first(p), replay(p);
        std::array<int, 3> count{};
        constexpr int draws = 20000;
        for (int i = 0; i < draws; ++i) {
            const auto id = first.sample(row);
            check(id == replay.sample(row));
            ++count.at(id);
        }
        for (int i = 0; i < 3; ++i) {
            if (expected[i] == 0) check(count[i] == 0);
            else check(std::abs(double(count[i]) / draws - expected[i]) < 0.015);
        }
    };
    distribution({2, 0, 1, 13}, {1./7, 2./7, 4./7});
    distribution({2, 2, 1, 27}, {0, 1./3, 2./3});
    distribution({2, 8, 0.60, 11}, {0, 1./3, 2./3});
    distribution({2, 2, 0.60, 11}, {0, 0, 1});
    Sampler boundary({1, 0, 0.5, 37});
    for (int i = 0; i < 100; ++i) check(boundary.sample(std::array{0.f, 0.f}) == 0);
    check(Sampler({1e-12}).sample(std::array{-1e30f, 1e30f}) == 1);
    std::cout << "Sampler PASSED greedy, temperature, top-k/p, replay, validation\n";
}
