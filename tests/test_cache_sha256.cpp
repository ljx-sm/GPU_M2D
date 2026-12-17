#include "gpu_m2d/cache_sha256.hpp"
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

std::string hex(const std::array<unsigned char, 32>& bytes) {
    const char* digits = "0123456789abcdef";
    std::string result;
    for (auto b : bytes) { result += digits[b >> 4]; result += digits[b & 15]; }
    return result;
}

int main() {
    gpu_m2d::CacheSha256 hash;
    if (hex(hash.digest()) != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") return 1;
    hash.reset();
    hash.update("a", 1); hash.update("bc", 2);
    if (hex(hash.digest()) != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") return 2;
    hash.reset();
    std::string block(1000, 'a');
    for (int i = 0; i < 1000; ++i) hash.update(block.data(), block.size());
    if (hex(hash.digest()) != "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") return 3;
    hash.reset(); hash.update("abd", 3);
    if (hex(hash.digest()) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") return 4;
    std::cout << "GPU_M2D_CACHE_SHA256_TEST_PASS\n";
}
