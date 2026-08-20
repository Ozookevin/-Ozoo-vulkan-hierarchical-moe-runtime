#pragma once

#include "moe/storage_backend.h"

#include <cstdint>
#include <string>

namespace moe {

// Read-only, mmap-backed storage tier. The GGUF remains authoritative; this
// class only provides bounded views/copies for expert cache fills.
class MMapStorage final : public StorageBackend {
public:
    MMapStorage() = default;
    ~MMapStorage() override;

    MMapStorage(const MMapStorage &) = delete;
    MMapStorage & operator=(const MMapStorage &) = delete;

    bool open(const std::string & path, std::string * error = nullptr);
    void close();

    const char * name() const override { return "mmap"; }
    bool read(uint64_t offset, void * dst, uint64_t bytes) override;
    bool prefetch(uint64_t offset, uint64_t bytes);
    uint64_t size() const override { return size_; }

    // Returns a pointer into the mapped file. The pointer is valid until close.
    const void * view(uint64_t offset, uint64_t bytes) const;
    const std::string & path() const { return path_; }

private:
    std::string path_;
    uint64_t size_ = 0;
    const uint8_t * data_ = nullptr;
#ifdef _WIN32
    void * file_ = nullptr;
    void * mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
};

} // namespace moe
