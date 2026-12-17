#pragma once

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_set>

namespace nanoinfer::detail {

    // Reject duplicate keys instead of silently replacing tensor offsets or config values.
    inline nlohmann::json parse_json(const std::string& text) {
        using Event = nlohmann::json::parse_event_t;
        std::vector<std::unordered_set<std::string>> objects;
        auto result = nlohmann::json::parse(text, [&](int depth, Event event, nlohmann::json& value) {
            if (depth > 64) throw std::invalid_argument("JSON nesting too deep");
            if (event == Event::object_start) objects.emplace_back();
            if (event == Event::key && !objects.back().insert(value.get<std::string>()).second) {
                throw std::invalid_argument("Duplicate JSON key: " + value.get<std::string>());
            }
            if (event == Event::object_end) objects.pop_back();
            return true;
        });
        if (!result.is_object()) throw std::invalid_argument("Expected a JSON object");
        return result;
    }

    inline uint64_t unsigned_integer(const nlohmann::json& value) {
        if (!value.is_number_unsigned()) throw std::invalid_argument("Expected unsigned integer");
        return value.get<uint64_t>();
    }
}
