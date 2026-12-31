#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct llama_moe_profile {
    std::string arch;
    std::string name;
    uint32_t n_layer = 0;
    uint32_t n_expert = 0;
    std::vector<float> heat; // [n_layer*n_expert], in layer order

    size_t n_values() const;
    void load(const std::string & path);
    void save(const std::string & path) const;
};
