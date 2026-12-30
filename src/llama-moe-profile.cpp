#include "llama-moe-profile.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

namespace {

constexpr uint32_t profile_magic = 0x31455250;
constexpr uint32_t max_string_size = 4096;
constexpr uint64_t max_profile_size = 64ull*1024*1024;
constexpr uint32_t max_layers = 1048576;
constexpr uint32_t max_experts = 1048576;

std::runtime_error profile_error(const std::string & path, const std::string & why) {
    return std::runtime_error("invalid MoE cache profile " + path + ": " + why);
}

template <typename T>
void read_value(std::ifstream & in, T & value, const std::string & path) {
    in.read(reinterpret_cast<char *>(&value), sizeof(value));
    if (!in) {
        throw profile_error(path, "truncated header");
    }
}

std::string read_string(std::ifstream & in, const std::string & path) {
    uint32_t size;
    read_value<uint32_t>(in, size, path);
    if (size > max_string_size) {
        throw profile_error(path, "string is too long");
    }
    std::string value(size, '\0');
    in.read(value.data(), size);
    if (!in) {
        throw profile_error(path, "truncated string");
    }
    return value;
}

void validate_heat(const std::vector<float> & heat) {
    for (float value : heat) {
        if (!std::isfinite(value) || value < 0.0f) {
            throw std::runtime_error("invalid MoE cache profile heat value");
        }
    }
}

} // namespace

size_t llama_moe_profile::n_values() const {
    if (arch.size() > max_string_size || name.size() > max_string_size) {
        throw std::runtime_error("invalid MoE cache profile metadata");
    }
    const uint64_t header_size = 5*sizeof(uint32_t) + arch.size() + name.size();
    const uint64_t count = (uint64_t) n_layer*n_expert;
    if (n_layer == 0 || n_layer > max_layers || n_expert == 0 || n_expert > max_experts ||
            count > (max_profile_size - header_size)/sizeof(float)) {
        throw std::runtime_error("invalid MoE cache profile dimensions");
    }
    return (size_t) count;
}

void llama_moe_profile::load(const std::string & path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("failed to open MoE cache profile " + path);
    }
    const std::streamoff file_size = in.tellg();
    if (file_size < 0 || (uint64_t) file_size > max_profile_size) {
        throw profile_error(path, "file is too large");
    }
    in.seekg(0);

    uint32_t magic;
    read_value<uint32_t>(in, magic, path);
    if (magic != profile_magic) {
        throw profile_error(path, "unsupported format");
    }
    arch = read_string(in, path);
    name = read_string(in, path);
    read_value<uint32_t>(in, n_layer, path);
    read_value<uint32_t>(in, n_expert, path);
    const size_t count = n_values();
    if (file_size - in.tellg() != (std::streamoff) (count*sizeof(float))) {
        throw profile_error(path, "incorrect heat table length");
    }
    heat.resize(count);
    if (!in.read(reinterpret_cast<char *>(heat.data()), count*sizeof(float))) {
        throw profile_error(path, "truncated heat table");
    }
    validate_heat(heat);
}

void llama_moe_profile::save(const std::string & path) const {
    if (heat.size() != n_values()) {
        throw std::runtime_error("invalid MoE cache profile heat table");
    }
    validate_heat(heat);
    const std::string tmp = path + ".tmp." + std::to_string(std::random_device{}());
    FILE * out = std::fopen(tmp.c_str(), "wbx");
    if (!out) {
        throw std::runtime_error("failed to open MoE cache profile " + tmp);
    }
    auto write_string = [&](const std::string & value) {
        const uint32_t size = (uint32_t) value.size();
        return fwrite(&size, sizeof(size), 1, out) == 1 && fwrite(value.data(), 1, size, out) == size;
    };
    const bool ok = fwrite(&profile_magic, sizeof(profile_magic), 1, out) == 1 &&
        write_string(arch) && write_string(name) &&
        fwrite(&n_layer, sizeof(n_layer), 1, out) == 1 &&
        fwrite(&n_expert, sizeof(n_expert), 1, out) == 1 &&
        fwrite(heat.data(), sizeof(float), heat.size(), out) == heat.size();
    std::error_code ec;
    if (std::fclose(out) == 0 && ok) {
        std::filesystem::rename(tmp, path, ec);
        if (!ec) {
            return;
        }
    }
    std::remove(tmp.c_str());
    throw std::runtime_error("failed to write MoE cache profile " + path);
}
