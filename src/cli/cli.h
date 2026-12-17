#pragma once

#include <filesystem>
#include <string>
#include <string_view>

// Use native paths for files and UTF-8 for prompt text on both platforms.
using ArgChar = std::filesystem::path::value_type;
std::string utf8_argument(std::basic_string_view<ArgChar> value);
int run_checkpoint(int argc, ArgChar** argv);
int run_generate(int argc, ArgChar** argv);
int run_tokenizer(int argc, ArgChar** argv);
