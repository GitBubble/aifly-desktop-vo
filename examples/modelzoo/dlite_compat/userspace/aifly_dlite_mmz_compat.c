/*
 * Copyright (c) 2026 aifly-desktop-vo contributors.
 * SPDX-License-Identifier: MIT
 *
 * Userspace ABI & runtime compatibility shim for running Hi3403V100 / SS928V100
 * DLite (NNN, libascendcl.so / libdrvdevdrv.so / libaicpu_processer.so)
 * on Orange Pi Ai Fly (Ubuntu 22.04, Linux 6.6.86-hi3403).
 *
 * Bridges two userspace deltas without modifying system libraries or /usr/lib64:
 *   1. /dev/mmz_userdev ioctl numbering (4.19.90 -> 6.6.86-hi3403):
 *        struct mmb_info (0x78 B user prefix) is byte-for-byte identical,
 *        only three 'm' (0x6d) ioctl command numbers shifted down by 5:
 *          0xC0786D14 -> 0xC0786D0F  (IOC_MMB_USER_REMAP)
 *          0xC0786D15 -> 0xC0786D10  (IOC_MMB_USER_REMAP_CACHED)
 *          0xC0786D16 -> 0xC0786D11  (IOC_MMB_USER_UNMAP)
 *   2. Hardcoded AICPU kernel path in libaicpu_processer.so:
 *        Redirects "/usr/lib64/aicpu_kernels/<lib>.so" (and nested paths)
 *        to "<NNN_LIB_DIR>/<lib>.so" in realpath/dlopen/access/__xstat/__xstat64,
 *        resolving NNN_LIB_DIR automatically from AIFLY_NNN_LIB_DIR env,
 *        loaded libascendcl.so path via dl_iterate_phdr, or compile-time default.
 *
 * Usage:
 *   - Linked directly ahead of libascendcl.so (-Wl,--no-as-needed -laifly_dlite_mmz_compat
 *     with -Wl,--disable-new-dtags DT_RPATH), requiring NO LD_PRELOAD and NO LD_LIBRARY_PATH.
 *   - Or via LD_PRELOAD=/path/to/libaifly_dlite_mmz_compat.so for standalone binaries.
 */

#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <link.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define A419_IOC_MMB_USER_REMAP        0xC0786D14UL
#define A419_IOC_MMB_USER_REMAP_CACHED 0xC0786D15UL
#define A419_IOC_MMB_USER_UNMAP        0xC0786D16UL

#define A66_IOC_MMB_USER_REMAP         0xC0786D0FUL
#define A66_IOC_MMB_USER_REMAP_CACHED  0xC0786D10UL
#define A66_IOC_MMB_USER_UNMAP         0xC0786D11UL

#define AICPU_DIR "/usr/lib64/aicpu_kernels"
#define AICPU_DIR_LEN (sizeof(AICPU_DIR) - 1)

static pthread_once_t g_dir_once = PTHREAD_ONCE_INIT;
static char g_nnn_lib_dir[PATH_MAX] = "";

static int find_ascendcl_dir_cb(struct dl_phdr_info *info, size_t size, void *data)
{
    (void)size;
    (void)data;
    if (!info || !info->dlpi_name || !info->dlpi_name[0])
        return 0;
    const char *hit = strstr(info->dlpi_name, "libascendcl.so");
    if (!hit)
        hit = strstr(info->dlpi_name, "libdrvdevdrv.so");
    if (!hit)
        return 0;
    const char *slash = strrchr(info->dlpi_name, '/');
    if (slash && slash > info->dlpi_name) {
        size_t n = (size_t)(slash - info->dlpi_name);
        if (n < sizeof(g_nnn_lib_dir)) {
            memcpy(g_nnn_lib_dir, info->dlpi_name, n);
            g_nnn_lib_dir[n] = '\0';
            return 1;
        }
    }
    return 0;
}

static void init_nnn_lib_dir(void)
{
    const char *env = getenv("AIFLY_NNN_LIB_DIR");
    if (env && env[0]) {
        snprintf(g_nnn_lib_dir, sizeof(g_nnn_lib_dir), "%s", env);
        return;
    }
    dl_iterate_phdr(find_ascendcl_dir_cb, NULL);
    if (g_nnn_lib_dir[0])
        return;
#ifdef AIFLY_DEFAULT_NNN_LIB_DIR
    snprintf(g_nnn_lib_dir, sizeof(g_nnn_lib_dir), "%s", AIFLY_DEFAULT_NNN_LIB_DIR);
#else
    snprintf(g_nnn_lib_dir, sizeof(g_nnn_lib_dir), "%s", "/opt/orangepi-dlite/eulerpi_lib_npu");
#endif
}

static const char *rewrite_aicpu_path(const char *path, char *buf, size_t buf_sz)
{
    if (!path || strncmp(path, AICPU_DIR, AICPU_DIR_LEN) != 0)
        return path;
    char next = path[AICPU_DIR_LEN];
    if (next != '\0' && next != '/')
        return path;

    pthread_once(&g_dir_once, init_nnn_lib_dir);
    if (!g_nnn_lib_dir[0])
        return path;

    if (next == '\0' || path[AICPU_DIR_LEN + 1] == '\0') {
        int n = snprintf(buf, buf_sz, "%s", g_nnn_lib_dir);
        return (n > 0 && (size_t)n < buf_sz) ? buf : path;
    }

    const char *base = strrchr(path, '/');
    if (!base || !base[1])
        return path;
    int n = snprintf(buf, buf_sz, "%s/%s", g_nnn_lib_dir, base + 1);
    if (n <= 0 || (size_t)n >= buf_sz)
        return path;
    return buf;
}

/* 1. /dev/mmz_userdev ioctl remapper */
int ioctl(int fd, unsigned long req, ...)
{
    static int (*real_ioctl)(int, unsigned long, ...) = NULL;
    if (!real_ioctl)
        real_ioctl = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");

    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);

    switch (req) {
    case A419_IOC_MMB_USER_REMAP:
        req = A66_IOC_MMB_USER_REMAP;
        break;
    case A419_IOC_MMB_USER_REMAP_CACHED:
        req = A66_IOC_MMB_USER_REMAP_CACHED;
        break;
    case A419_IOC_MMB_USER_UNMAP:
        req = A66_IOC_MMB_USER_UNMAP;
        break;
    default:
        break;
    }
    return real_ioctl(fd, req, arg);
}

/* 2. Hardcoded /usr/lib64/aicpu_kernels/*.so path redirectors */
char *realpath(const char *path, char *resolved_path)
{
    static char *(*real_realpath)(const char *, char *) = NULL;
    if (!real_realpath)
        real_realpath = (char *(*)(const char *, char *))dlsym(RTLD_NEXT, "realpath");
    char alt[PATH_MAX];
    const char *mapped = rewrite_aicpu_path(path, alt, sizeof(alt));
    if (mapped != path) {
        char tmp[PATH_MAX];
        if (!real_realpath(mapped, tmp))
            return NULL;
        /* Return the virtual /usr/lib64/aicpu_kernels/... path so
         * libaicpu_processer.so CheckSoFile() prefix validation passes;
         * our dlopen() hook then loads the real library from NNN_LIB_DIR. */
        if (resolved_path) {
            snprintf(resolved_path, PATH_MAX, "%s", path);
            return resolved_path;
        }
        return strdup(path);
    }
    return real_realpath(path, resolved_path);
}

void *dlopen(const char *filename, int flags)
{
    static void *(*real_dlopen)(const char *, int) = NULL;
    if (!real_dlopen)
        real_dlopen = (void *(*)(const char *, int))dlsym(RTLD_NEXT, "dlopen");
    char alt[PATH_MAX];
    return real_dlopen(rewrite_aicpu_path(filename, alt, sizeof(alt)), flags);
}

int access(const char *pathname, int mode)
{
    static int (*real_access)(const char *, int) = NULL;
    if (!real_access)
        real_access = (int (*)(const char *, int))dlsym(RTLD_NEXT, "access");
    char alt[PATH_MAX];
    return real_access(rewrite_aicpu_path(pathname, alt, sizeof(alt)), mode);
}

int __xstat(int ver, const char *path, struct stat *buf)
{
    static int (*real_xstat)(int, const char *, struct stat *) = NULL;
    if (!real_xstat)
        real_xstat = (int (*)(int, const char *, struct stat *))dlsym(RTLD_NEXT, "__xstat");
    char alt[PATH_MAX];
    return real_xstat(ver, rewrite_aicpu_path(path, alt, sizeof(alt)), buf);
}

int __xstat64(int ver, const char *path, struct stat64 *buf)
{
    static int (*real_xstat64)(int, const char *, struct stat64 *) = NULL;
    if (!real_xstat64)
        real_xstat64 = (int (*)(int, const char *, struct stat64 *))dlsym(RTLD_NEXT, "__xstat64");
    char alt[PATH_MAX];
    return real_xstat64(ver, rewrite_aicpu_path(path, alt, sizeof(alt)), buf);
}

DIR *opendir(const char *name)
{
    static DIR *(*real_opendir)(const char *) = NULL;
    if (!real_opendir)
        real_opendir = (DIR *(*)(const char *))dlsym(RTLD_NEXT, "opendir");
    char alt[PATH_MAX];
    return real_opendir(rewrite_aicpu_path(name, alt, sizeof(alt)));
}
