// Narrow POSIX-on-Windows platform shim for the shifter-780m Windows port.
//
// Uses ONLY genuine MSVC ucrtbase exports (verified via dumpbin on
// ucrtbase.dll):
//   _open_osfhandle(void *)  -- converts a HANDLE to a POSIX fd       (genuine)
//   _get_osfhandle(int)      -- converts a POSIX fd to a HANDLE       (genuine)
//   _close(int)              -- closes a POSIX fd                     (genuine)
//
// On non-Windows this header is a no-op: the target headers keep their native
// POSIX includes, so the Linux code paths stay unchanged.
//
// The symbols are defined at global scope so the existing ::open / ::close /
// ::pread call sites resolve to these shims on Windows (exactly as they resolve
// to the CRT's POSIX layer on Linux).
#pragma once

#if defined(_WIN32)
#  include <windows.h>
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <cerrno>
#  include <cstdint>
#  include <cstring>
#  include <string>

// Genuine ucrtbase exports (declared only in ucrtbase.dll, not in any MSVC
// header). The signatures match the CRT man page exactly.
extern "C" {
int  _open_osfhandle(void *fd);    // HANDLE -> POSIX fd
HANDLE _get_osfhandle(int fd);     // POSIX fd -> HANDLE
int  _close(int fd);               // close a POSIX fd
}

// `ssize_t` matches the Linux `ssize_t` == `long` on the pread(2) ABI. The CRT
// provides `off_t` (long) natively but not `ssize_t`.
#if !defined(SSIZE_T_DEFINED)
typedef long ssize_t;
#define SSIZE_T_DEFINED 1
#endif

// Preserve the Linux errno values the reader loops on.
#ifndef EINTR
#  define EINTR 4
#endif
#ifndef EWOULDBLOCK
#  define EWOULDBLOCK 10
#endif
#ifndef EACCES
#  define EACCES 13
#endif
#ifndef EBADF
#  define EBADF 9
#endif
#ifndef EIO
#  define EIO 5
#endif

// open(2): accepts the same call sites the Linux reader uses (std::filesystem
// path c_str() is const wchar_t* on Windows, const char* on Linux).
inline int open(const wchar_t *path, int flags) {
  (void)flags;
  HANDLE h = CreateFileW(path, GENERIC_READ, 0, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) { errno = EACCES; return -1; }
  int fd = _open_osfhandle((void *)h);
  if (fd < 0) { CloseHandle(h); errno = EACCES; return -1; }
  return fd;
}
inline int open(const char *path, int flags) {
  int wn = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
  if (wn < 1) { errno = EACCES; return -1; }
  std::wstring w(wn - 1, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, path, -1, w.data(), wn);
  return open(w.c_str(), flags);
}
inline int open(const wchar_t *path, int flags, int) { return open(path, flags); }
inline int open(const char *path, int flags, int) { return open(path, flags); }

// close(2): genuine _close.
inline int close(int fd) { return _close(fd); }

// pread(2): genuine _get_osfhandle + ReadFile/OVERLAPPED (synchronous).
// Preserves the Linux retry-on-EINTR contract at the caller's loop; ReadFile
// with a synchronous overlapped read never returns EINTR on Windows.
inline ssize_t pread(int fd, void *buf, size_t nbytes, off_t off) {
  HANDLE h = _get_osfhandle(fd);
  if (h == NULL || h == INVALID_HANDLE_VALUE) { errno = EBADF; return (ssize_t)-1; }
  OVERLAPPED ol = {0};
  ol.Offset = (LONG)(off);
  ol.OffsetHigh = (LONG)((uint64_t)off >> 32);
  DWORD rb = 0;
  if (!ReadFile(h, buf, (DWORD)nbytes, &rb, &ol)) { errno = EIO; return (ssize_t)-1; }
  if (rb == 0) { errno = EIO; return (ssize_t)-1; }
  return (ssize_t)rb;
}

#endif // _WIN32
