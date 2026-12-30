// Cross-platform memory-mapped file RAII helper for the Windows port.
//
//   POSIX:   open(2) + fstat(2) + mmap(2, MAP_SHARED) + munmap(2)/close(2)
//   Windows: CreateFileW(2) + GetFileSizeEx(3) + CreateFileMappingW(3) +
//            MapViewOfFile(3) + UnmapViewOfFile(3)/CloseHandle(3)
//
// The POSIX fd is retained on Windows via _open_osfhandle(3) so pread/pwrite/
// posix_fadvise and the EXL3 scatter contract work unchanged across platforms:
// a genuine fd lets upload_stage_fd / release_exl3_page_cache keep using their
// existing ::pread(fd, ...) / posix_fadvise(sh.fd, ...) code paths.
//
// Usage: construct MappedFile(path); read base()/size(); the mapping is released
// automatically when the object goes out of scope. Non-copyable; move transfers
// ownership so it can be stored in a std::vector<MappedFile> (see shards_).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#  ifndef WIN_LEAN_AND_MEAN
#    define WIN_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include "posix_shim.hpp"   // genuine _open_osfhandle / _get_osfhandle / _close
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace eng {

class MappedFile {
public:
  explicit MappedFile(const std::filesystem::path &p);
  ~MappedFile();

  MappedFile(const MappedFile &) = delete;
  MappedFile &operator=(const MappedFile &) = delete;

  // Move: transfers ownership of the mapping. The moved-from object owns
  // nothing afterward, so its destructor is a no-op (no double free).
  MappedFile(MappedFile&& other) noexcept {
    fd_ = other.fd_;
    base_ = other.base_;
    size_ = other.size_;
#if defined(_WIN32)
    h_ = other.h_;
    m_ = other.m_;
#endif
    other.fd_ = -1;
    other.base_ = nullptr;
    other.size_ = 0;
#if defined(_WIN32)
    other.h_ = INVALID_HANDLE_VALUE;
    other.m_ = INVALID_HANDLE_VALUE;
#endif
  }

  // Zero-copy view of the mapped file. Valid for the lifetime of this object
  // (and of any copy that took ownership of the mapping).
  const uint8_t *base() const { return base_; }
  // Total file size (== mapping size).
  std::size_t size() const { return size_; }
  // POSIX fd for pread/pwrite/posix_fadvise. -1 if the fd was not retained.
  int fd() const { return fd_; }

private:
  int fd_ = -1;
  const uint8_t *base_ = nullptr;
  std::size_t size_ = 0;
#if defined(_WIN32)
  HANDLE h_ = INVALID_HANDLE_VALUE; // CreateFile handle (retained after _open_osfhandle)
  HANDLE m_ = INVALID_HANDLE_VALUE; // CreateFileMapping handle
#endif
};

#if defined(_WIN32)
inline MappedFile::MappedFile(const std::filesystem::path &p) {
  HANDLE h = CreateFileW(p.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE)
    throw std::runtime_error("cannot open " + p.string() + " on Windows");
  LARGE_INTEGER large{};
  if (!GetFileSizeEx(h, &large)) {
    CloseHandle(h);
    throw std::runtime_error("GetFileSizeEx failed for " + p.string());
  }
  size_ = static_cast<std::size_t>(large.QuadPart);
  HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (m == INVALID_HANDLE_VALUE) {
    CloseHandle(h);
    throw std::runtime_error("CreateFileMapping failed for " + p.string());
  }
  void *map = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
  if (map == nullptr) {
    CloseHandle(m);
    CloseHandle(h);
    throw std::runtime_error("MapViewOfFile failed for " + p.string());
  }
  base_ = static_cast<const uint8_t *>(map);
  // Convert the CreateFile handle to a POSIX fd so pread/pwrite/posix_fadvise
  // work unchanged. _open_osfhandle returns a genuine fd (HANDLE unchanged).
  int fd = _open_osfhandle((void*)h);
  fd_ = fd;
  h_ = h; // original CreateFile handle (still valid after _open_osfhandle)
  m_ = m;
}
#else
inline MappedFile::MappedFile(const std::filesystem::path &p) {
  int fd = ::open(p.c_str(), O_RDONLY);
  if (fd < 0)
    throw std::runtime_error("cannot open " + p.string());
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    throw std::runtime_error("fstat failed for " + p.string());
  }
  size_ = static_cast<std::size_t>(st.st_size);
  void *map = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
  if (map == MAP_FAILED) {
    ::close(fd);
    throw std::runtime_error("mmap failed for " + p.string());
  }
  base_ = static_cast<const uint8_t *>(map);
  fd_ = fd; // retained for pread/pwrite/posix_fadvise
}
#endif

#if defined(_WIN32)
inline MappedFile::~MappedFile() {
  if (base_) ::UnmapViewOfFile(const_cast<uint8_t *>(base_));
  if (m_ != INVALID_HANDLE_VALUE) ::CloseHandle(m_);
  if (h_ != INVALID_HANDLE_VALUE && h_ != NULL) ::CloseHandle(h_);
}
#else
inline MappedFile::~MappedFile() {
  if (base_) ::munmap(const_cast<uint8_t *>(base_), size_);
  if (fd_ >= 0) ::close(fd_);
}
#endif

} // namespace eng
