#ifndef GPU_M2D_CACHE_SHA256_HPP
#define GPU_M2D_CACHE_SHA256_HPP

#include <openssl/evp.h>
#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>

namespace gpu_m2d {

// Ordinary SHA-256 of EVERY cache payload byte, using EVP's optimized backend.
class CacheSha256 {
public:
    CacheSha256() : context_(EVP_MD_CTX_new(), &EVP_MD_CTX_free) { reset(); }
    void reset() {
        if (!context_ || EVP_DigestInit_ex(context_.get(), EVP_sha256(), nullptr) != 1) {
            throw std::runtime_error("initializing cache SHA-256 failed");
        }
    }
    void update(const void* data, std::size_t size) {
        if (EVP_DigestUpdate(context_.get(), data, size) != 1) {
            throw std::runtime_error("updating cache SHA-256 failed");
        }
    }
    std::array<unsigned char, 32> digest() {
        std::array<unsigned char, 32> result{};
        unsigned int size = 0;
        if (EVP_DigestFinal_ex(context_.get(), result.data(), &size) != 1 || size != result.size()) {
            throw std::runtime_error("finalizing cache SHA-256 failed");
        }
        return result;
    }
private:
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context_;
};

}  // namespace gpu_m2d
#endif
