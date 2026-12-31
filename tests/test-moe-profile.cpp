#include "../src/llama-moe-profile.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <random>
#include <string>

namespace {

llama_moe_profile sample_profile() {
    llama_moe_profile profile;
    profile.arch = "deepseek2";
    profile.name = "test-model";
    profile.n_layer = 2;
    profile.n_expert = 3;
    profile.heat = { 0.0f, 2.5f, 1.0f, 4.0f, 0.5f, 0.0f };
    return profile;
}

std::string temp_path(const std::string & name) {
    return (std::filesystem::temp_directory_path() / ("llama-moe-profile-" + std::to_string(std::random_device{}()) + "-" + name)).string();
}

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename F>
void require_throw(F && fn, const std::string & message) {
    try {
        fn();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error(message);
}

void test_round_trip() {
    const std::string path = temp_path("round-trip.bin");
    const auto expected = sample_profile();
    expected.save(path);
    llama_moe_profile actual;
    actual.load(path);
    require(actual.arch == expected.arch && actual.name == expected.name, "identity mismatch");
    require(actual.n_layer == expected.n_layer && actual.n_expert == expected.n_expert, "dimension mismatch");
    require(actual.heat == expected.heat, "heat mismatch");
    std::filesystem::remove(path);
}

void test_invalid_files() {
    const std::string path = temp_path("invalid.bin");
    {
        std::ofstream out(path, std::ios::binary);
        out << "not a profile";
    }
    llama_moe_profile profile;
    require_throw([&] { profile.load(path); }, "accepted invalid magic");

    sample_profile().save(path);
    {
        std::ofstream out(path, std::ios::binary | std::ios::app);
        out << "trailing";
    }
    require_throw([&] { profile.load(path); }, "accepted trailing data");
    std::filesystem::remove(path);
}

void test_invalid_heat() {
    const std::string path = temp_path("invalid-heat.bin");
    auto profile = sample_profile();
    profile.heat[1] = -1.0f;
    require_throw([&] { profile.save(path); }, "accepted negative heat");
    profile.heat[1] = std::numeric_limits<float>::infinity();
    require_throw([&] { profile.save(path); }, "accepted non-finite heat");
    profile.heat[1] = std::numeric_limits<float>::quiet_NaN();
    require_throw([&] { profile.save(path); }, "accepted NaN heat");
}

void test_truncated_and_dimensions() {
    const std::string path = temp_path("truncated.bin");
    sample_profile().save(path);
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    llama_moe_profile profile;
    require_throw([&] { profile.load(path); }, "accepted truncated profile");
    std::filesystem::resize_file(path, 16);
    require_throw([&] { profile.load(path); }, "accepted truncated model name");

    auto invalid = sample_profile();
    invalid.n_layer = 0;
    require_throw([&] { invalid.save(path); }, "accepted zero layer profile");
    invalid.n_layer = 4096;
    invalid.n_expert = 4096;
    require_throw([&] { invalid.n_values(); }, "ignored metadata in the file size limit");
    std::filesystem::remove(path);
}

} // namespace

int main() {
    try {
        test_round_trip();
        test_invalid_files();
        test_invalid_heat();
        test_truncated_and_dimensions();
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    std::cout << "MoE profile tests passed\n";
    return 0;
}
