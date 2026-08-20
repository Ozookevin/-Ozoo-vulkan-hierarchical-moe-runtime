#include "moe/mmap_storage.h"

#include <algorithm>
#include <cstring>

#ifdef _WIN32
#  define NOMINMAX
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace moe {

MMapStorage::~MMapStorage() { close(); }

void MMapStorage::close() {
#ifdef _WIN32
    if (data_) UnmapViewOfFile(data_);
    if (mapping_) CloseHandle(static_cast<HANDLE>(mapping_));
    if (file_) CloseHandle(static_cast<HANDLE>(file_));
    file_ = nullptr;
    mapping_ = nullptr;
#else
    if (data_) munmap(const_cast<uint8_t *>(data_), static_cast<size_t>(size_));
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
#endif
    data_ = nullptr;
    size_ = 0;
    path_.clear();
}

bool MMapStorage::open(const std::string & path, std::string * error) {
    close();
#ifdef _WIN32
    HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        if (error) *error = "cannot open storage file: " + path;
        return false;
    }
    LARGE_INTEGER length{};
    if (!GetFileSizeEx(file, &length) || length.QuadPart < 0) {
        CloseHandle(file);
        if (error) *error = "cannot stat storage file: " + path;
        return false;
    }
    HANDLE mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping) {
        CloseHandle(file);
        if (error) *error = "cannot map storage file: " + path;
        return false;
    }
    const auto * data = static_cast<const uint8_t *>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
    if (!data && length.QuadPart != 0) {
        CloseHandle(mapping);
        CloseHandle(file);
        if (error) *error = "cannot create storage view: " + path;
        return false;
    }
    file_ = file;
    mapping_ = mapping;
    data_ = data;
    size_ = static_cast<uint64_t>(length.QuadPart);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        if (error) *error = "cannot open storage file: " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 0) {
        close();
        if (error) *error = "cannot stat storage file: " + path;
        return false;
    }
    size_ = static_cast<uint64_t>(st.st_size);
    if (size_ != 0) {
        data_ = static_cast<const uint8_t *>(mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_PRIVATE, fd_, 0));
        if (data_ == MAP_FAILED) {
            data_ = nullptr;
            close();
            if (error) *error = "cannot map storage file: " + path;
            return false;
        }
    }
#endif
    path_ = path;
    return true;
}

const void * MMapStorage::view(uint64_t offset, uint64_t bytes) const {
    if (offset > size_ || bytes > size_ - offset) return nullptr;
    return data_ ? data_ + offset : (bytes == 0 ? data_ : nullptr);
}

bool MMapStorage::read(uint64_t offset, void * dst, uint64_t bytes) {
    const void * src = view(offset, bytes);
    if (!src || (!dst && bytes != 0)) return false;
    if (bytes != 0) std::memcpy(dst, src, static_cast<size_t>(bytes));
    return true;
}

bool MMapStorage::prefetch(uint64_t offset, uint64_t bytes) {
    const void * src = view(offset, bytes);
    if (!src) return false;
    if (bytes == 0) return true;
#ifdef _WIN32
    // Touch one byte per allocation-granularity window. This is safe for any
    // read-only file mapping and asks the Windows pager to bring the range in
    // without relying on PrefetchVirtualMemory driver behavior.
    const auto * data = static_cast<const volatile uint8_t *>(src);
    volatile uint8_t sink = 0;
    constexpr uint64_t stride = 64 * 1024;
    for (uint64_t pos = 0; pos < bytes; pos += stride) sink ^= data[pos];
    sink ^= data[bytes - 1];
    (void) sink;
    return true;
#else
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) return false;
    const uintptr_t begin = reinterpret_cast<uintptr_t>(src);
    const uintptr_t aligned = begin & ~static_cast<uintptr_t>(page_size - 1);
    const size_t length = static_cast<size_t>((begin - aligned) + bytes);
    return madvise(reinterpret_cast<void *>(aligned), length, MADV_WILLNEED) == 0;
#endif
}

} // namespace moe
