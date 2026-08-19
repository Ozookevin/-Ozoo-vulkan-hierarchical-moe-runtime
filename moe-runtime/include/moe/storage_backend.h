#pragma once

#include <cstdint>

namespace moe {

// Storage-tier interface (blueprint section 19). Phase 9 starts with mmap;
// explicit async I/O (io_uring / pread) follows. The read() contract is
// synchronous for this first, correctness-focused pass.
class StorageBackend {
public:
    virtual ~StorageBackend() = default;
    virtual const char * name() const = 0;

    // Read `bytes` at `offset` into `dst`. Returns false on error.
    virtual bool read(uint64_t offset, void * dst, uint64_t bytes) = 0;

    virtual uint64_t size() const = 0;
};

} // namespace moe
