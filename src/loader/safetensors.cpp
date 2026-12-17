#include "nanoinfer/loader/safetensors.h"
#include "nanoinfer/core/cuda_check.h"
#include "checked_json.h"

#include <cuda_fp16.h>
#include <algorithm>
#include <bit>
#include <limits>

namespace nanoinfer {

    static_assert(std::endian::native == std::endian::little);
    constexpr size_t chunk_elements = 1 << 20;

    SafeTensorReader::SafeTensorReader(const std::filesystem::path& path)
        : file_(path, std::ios::binary | std::ios::ate) {
        if (!file_) {
            const auto name = path.u8string();
            throw std::runtime_error("Cannot open Safetensors file " + std::string(name.begin(), name.end()));
        }
        const std::streamoff length = file_.tellg();
        if (length < 8) throw std::invalid_argument("Truncated Safetensors file");
        uint64_t header_size;
        read(0, &header_size, sizeof(header_size));
        if (!header_size || header_size > 100000000 ||
            header_size > static_cast<uint64_t>(length - 8)) {
            throw std::invalid_argument("Invalid Safetensors header length");
        }
        std::string header(header_size, ' ');
        read(8, header.data(), header.size());
        if (header.front() != '{') throw std::invalid_argument("Invalid Safetensors header");
        const auto json = detail::parse_json(header);
        base_ = 8 + header_size;
        const uint64_t data_size = length - base_;
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        for (const auto& [name, entry] : json.items()) {
            if (name == "__metadata__") {
                if (!entry.is_object()) throw std::invalid_argument("Invalid Safetensors metadata");
                for (const auto& v : entry) {
                    if (!v.is_string()) throw std::invalid_argument("Invalid Safetensors metadata value");
                }
                continue;
            }
            const auto& offsets = entry.at("data_offsets");
            const auto& shape = entry.at("shape");
            if (!shape.is_array() || !offsets.is_array() || offsets.size() != 2) {
                throw std::invalid_argument("Invalid Safetensors descriptor: " + name);
            }
            TensorInfo t{entry.at("dtype").get<std::string>(), {},
                         detail::unsigned_integer(offsets[0]), detail::unsigned_integer(offsets[1])};
            if (t.dtype != "F32" && t.dtype != "BF16" && t.dtype != "F16") {
                throw std::invalid_argument("Unsupported checkpoint dtype " + t.dtype + ": " + name);
            }
            uint64_t bytes = t.dtype == "F32" ? 4 : 2;
            for (const auto& dim : shape) {
                const auto n = detail::unsigned_integer(dim);
                if (n > INT64_MAX || (n && bytes > UINT64_MAX / n)) {
                    throw std::overflow_error("Safetensors size overflow: " + name);
                }
                t.shape.push_back(static_cast<int64_t>(n));
                bytes *= n;
            }
            if (t.begin > t.end || t.end > data_size || t.end - t.begin != bytes) {
                throw std::invalid_argument("Invalid Safetensors byte range: " + name);
            }
            ranges.emplace_back(t.begin, t.end);
            index_.emplace(name, std::move(t));
        }

        std::sort(ranges.begin(), ranges.end());
        uint64_t cursor = 0;
        for (auto [begin, end] : ranges) {
            if (begin != cursor) throw std::invalid_argument("Gap or overlap in Safetensors data");
            cursor = end;
        }
        if (cursor != data_size) throw std::invalid_argument("Unindexed Safetensors data");
    }

    const TensorInfo& SafeTensorReader::info(const std::string& name) const {
        auto it = index_.find(name);
        if (it == index_.end()) throw std::invalid_argument("Missing checkpoint weight: " + name);
        return it->second;
    }

    void SafeTensorReader::read(uint64_t offset, void* buffer, size_t bytes) {
        file_.seekg(static_cast<std::streamoff>(base_ + offset));
        if (!file_.read(static_cast<char*>(buffer), static_cast<std::streamsize>(bytes))) {
            throw std::runtime_error("Short read in Safetensors file");
        }
    }

    bool SafeTensorReader::same_data(const std::string& left, const std::string& right) {
        const auto& a = info(left);
        const auto& b = info(right);
        if (a.shape != b.shape || a.dtype != b.dtype) return false;
        std::vector<char> x(chunk_elements), y(chunk_elements);
        for (uint64_t i = 0; i < a.end - a.begin; i += x.size()) {
            const size_t n = std::min<uint64_t>(x.size(), a.end - a.begin - i);
            read(a.begin + i, x.data(), n);
            read(b.begin + i, y.data(), n);
            if (!std::equal(x.begin(), x.begin() + n, y.begin())) return false;
        }
        return true;
    }

    Tensor SafeTensorReader::load_fp32(const std::string& name, DeviceType device) {
        const auto& t = info(name);
        Tensor result(t.shape, DType::FP32, device);
        const size_t capacity = std::min(chunk_elements, result.numel());
        std::vector<uint16_t> raw(t.dtype == "F32" ? 0 : capacity);
        std::vector<float> staging(device == DeviceType::CUDA ? capacity : 0);
        for (size_t i = 0; i < result.numel(); i += capacity) {
            const size_t n = std::min(capacity, result.numel() - i);
            float* dst = result.data_as<float>() + i;
            float* host = device == DeviceType::CUDA ? staging.data() : dst;
            if (t.dtype == "F32") {
                read(t.begin + 4 * i, host, n * 4);
            } else {
                read(t.begin + 2 * i, raw.data(), n * 2);
                if (t.dtype == "BF16") {
                    // A BF16 bit pattern is the upper half of the FP32 representation.
                    for (size_t j = 0; j < n; ++j)
                        host[j] = std::bit_cast<float>(uint32_t(raw[j]) << 16);
                } else {
                    for (size_t j = 0; j < n; ++j)
                        host[j] = __half2float(__half_raw{raw[j]});
                }
            }
            if (device == DeviceType::CUDA) {
                CUDA_CHECK(cudaMemcpy(dst, host, n * sizeof(float), cudaMemcpyHostToDevice));
            }
        }
        return result;
    }

} // namespace nanoinfer
