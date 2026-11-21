#include "model.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr auto tensor_name = "model.embed_tokens.weight";

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Exception, typename Action>
void require_throws(Action action, const std::string& message) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

struct Fixture {
    std::filesystem::path directory;
    std::filesystem::path model_path;

    Fixture() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        directory = std::filesystem::temp_directory_path() /
                    ("tinyinfer_model_tests_" + std::to_string(stamp));
        std::filesystem::create_directory(directory);
        model_path = directory / "model.safetensors";
        std::ofstream(directory / "config.json") << R"({"vocab_size":3})";
    }

    ~Fixture() { std::filesystem::remove_all(directory); }

    void write(const nlohmann::json& header, const std::vector<std::byte>& data) const {
        const std::string text = header.dump();
        std::ofstream file(model_path, std::ios::binary);
        const auto length = static_cast<std::uint64_t>(text.size());
        for (unsigned i = 0; i < 8; ++i)
            file.put(static_cast<char>((length >> (8 * i)) & 0xff));
        file.write(text.data(), static_cast<std::streamsize>(text.size()));
        file.write(reinterpret_cast<const char*>(data.data()),
                   static_cast<std::streamsize>(data.size()));
    }
};

void test_model_loading() {
    Fixture fixture;
    const std::vector<std::byte> data{
        std::byte{0x01}, std::byte{0x02}, std::byte{0x03}, std::byte{0x04},
        std::byte{0x05}, std::byte{0x06}, std::byte{0x07}, std::byte{0x08},
        std::byte{0x09}, std::byte{0x0a}, std::byte{0x0b}, std::byte{0x0c}};
    fixture.write({{tensor_name, {{"dtype", "BF16"}, {"shape", {3, 2}},
                                 {"data_offsets", {0, 12}}}}}, data);

    Model model(fixture.model_path);
    require(model.config().at("vocab_size") == 3, "config was not loaded");
    require(model.header().contains(tensor_name), "tensor header was not loaded");

    const auto whole = model.load_tensor(tensor_name);
    require(whole.dtype == "BF16" && whole.shape == std::vector<std::size_t>{3, 2} &&
            whole.bytes == data, "full tensor differs from fixture");

    for (std::size_t row = 0; row < 3; ++row) {
        const auto embedding = model.load_row(tensor_name, row);
        const auto start = data.begin() + static_cast<std::ptrdiff_t>(row * 4);
        require(embedding.dtype == "BF16" &&
                embedding.shape == std::vector<std::size_t>{2} &&
                embedding.bytes == std::vector<std::byte>(start, start + 4),
                "embedding row differs from fixture: " + std::to_string(row));
    }

    require_throws<std::out_of_range>([&] { model.load_row(tensor_name, 3); },
                                      "out-of-range row was accepted");
    require_throws<std::out_of_range>([&] { model.load_tensor("missing"); },
                                      "missing tensor was accepted");
}

void test_invalid_offsets() {
    Fixture fixture;
    fixture.write({{tensor_name, {{"dtype", "BF16"}, {"shape", {1, 2}},
                                 {"data_offsets", {0, 100}}}}}, {});
    Model model(fixture.model_path);
    require_throws<std::runtime_error>([&] { model.load_tensor(tensor_name); },
                                       "offset beyond file was accepted");
}

void test_short_header() {
    Fixture fixture;
    std::ofstream file(fixture.model_path, std::ios::binary);
    file.put('\x01');
    file.close();
    require_throws<std::runtime_error>([&] { Model model(fixture.model_path); },
                                       "truncated file was accepted");
}
}

int main() {
    try {
        test_model_loading();
        test_invalid_offsets();
        test_short_header();
    } catch (const std::exception& error) {
        std::cerr << "model_tests: " << error.what() << '\n';
        return 1;
    }
    std::cout << "model_tests: passed\n";
}
