#pragma once

#include "nanoinfer/loader/safetensors.h"

namespace nanoinfer {

    // Node storage keeps Tensor addresses stable as new weights are inserted.
    class WeightStore {
    public:
        explicit WeightStore(DeviceType device) : device_(device) {}
        WeightStore(const WeightStore&) = delete;
        WeightStore& operator=(const WeightStore&) = delete;

        const Tensor& load(SafeTensorReader& reader, const std::string& name,
                           const std::vector<int64_t>& expected_shape) {
            if (reader.info(name).shape != expected_shape) {
                throw std::invalid_argument("Wrong checkpoint shape: " + name);
            }
            if (weights_.contains(name)) throw std::invalid_argument("Duplicate weight: " + name);
            return weights_.emplace(name, reader.load_fp32(name, device_)).first->second;
        }

        size_t size() const { return weights_.size(); }

    private:
        DeviceType device_;
        std::unordered_map<std::string, Tensor> weights_;
    };

} // namespace nanoinfer
