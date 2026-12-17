#include "cli.h"
#include "nanoinfer/models/qwen3/tokenizer.h"

#include <nlohmann/json.hpp>
#include <iostream>

using namespace nanoinfer;
using Json = nlohmann::json;

// One JSON request per line reuses the vocabulary across inputs.
int run_tokenizer(int argc, ArgChar** argv) {
    if (argc != 3) throw std::invalid_argument("Expected --qwen3-tokenizer DIR");
    Qwen3Tokenizer tokenizer(argv[2]);
    std::string line;
    while (std::getline(std::cin, line)) {
        auto request = Json::parse(line);
        Json reply;
        std::vector<int32_t> ids;
        if (request.contains("ids")) {
            const auto& values = request.at("ids");
            if (!values.is_array()) throw std::invalid_argument("Expected a token ID array");
            for (const auto& value : values) {
                if (!value.is_number_unsigned() || value.get<uint64_t>() >= tokenizer.size()) {
                    throw std::out_of_range("Invalid Qwen3 token ID");
                }
                ids.push_back(value.get<int32_t>());
            }
        } else {
            std::string input;
            if (request.contains("messages")) {
                std::vector<Qwen3Message> messages;
                for (const auto& message : request.at("messages")) {
                    messages.push_back({message.at("role").get<std::string>(),
                                        message.at("content").get<std::string>()});
                }
                input = qwen3_chat_prompt(messages, request.value("enable_thinking", true));
                reply["prompt"] = input;
            } else {
                input = request.at("text").get<std::string>();
            }
            ids = tokenizer.encode(input);
        }
        reply["ids"] = ids;
        reply["decoded"] = tokenizer.decode(ids);
        reply["skipped"] = tokenizer.decode(ids, true);
        reply["eos_id"] = tokenizer.eos_id();
        reply["size"] = tokenizer.size();
        std::cout << reply.dump(-1, ' ', true) << std::endl;
    }
    return 0;
}
