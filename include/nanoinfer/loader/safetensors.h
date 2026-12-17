#pragma once

#include "nanoinfer/core/Tensor.h"
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>

namespace nanoinfer {

    struct TensorInfo {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t begin;
        uint64_t end;
    };

    // Single-file reader. Offsets are relative to the data section.
    class SafeTensorReader {
    public:
        explicit SafeTensorReader(const std::filesystem::path& path);
        bool contains(const std::string& name) const { return index_.contains(name); }
        const TensorInfo& info(const std::string& name) const;
        Tensor load_fp32(const std::string& name, DeviceType device);
        bool same_data(const std::string& left, const std::string& right);

    private:
        std::ifstream file_;
        uint64_t base_ = 0;
        std::unordered_map<std::string, TensorInfo> index_;
        void read(uint64_t offset, void* buffer, size_t bytes);
    };

} // namespace nanoinfer
