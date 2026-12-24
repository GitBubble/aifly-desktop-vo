// SPDX-License-Identifier: MIT
/*
 * libaifly_vo_guard.so: Prevents user-space libot_vo.so (invoked by SDK_init /
 * SDK_exit in unmodified Hi3403 MPP/NPU binaries) from issuing VDP hardware
 * bus resets (vo_lpw_bus_reset) and VO CRG clock shutdowns while kernel-mode
 * aifly-desktop-vo owns the desktop display.
 *
 * Behavior:
 *  - If AIFLY_ALLOW_USER_VO=1 is set in the environment, forwards calls to the
 *    real ot_vo_mod_init / ot_vo_mod_exit in libot_vo.so.
 *  - Otherwise, checks whether desktop VO is currently active (either
 *    AIFLY_VO_GUARD_FORCE=1, or /run/aifly-desktop-vo.lock is held by a live
 *    aifly-desktop-vo process, or /proc/umap/gfbg0 reports show_state: ON).
 *    When desktop VO is active, ot_vo_mod_init() and ot_vo_mod_exit() return 0
 *    without touching VDP/CRG hardware registers.
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <unistd.h>

#define LOCK_FILE_PATH "/run/aifly-desktop-vo.lock"

typedef int (*vo_mod_fn_t)(void);

static int g_vo_init_guarded = 0;

static int is_lock_held(void)
{
    int fd = open(LOCK_FILE_PATH, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return 0;
    }
    int held = 0;
    if (flock(fd, LOCK_EX | LOCK_NB) < 0) {
        if (errno == EWOULDBLOCK || errno == EAGAIN) {
            held = 1;
        }
    } else {
        (void)flock(fd, LOCK_UN);
    }
    close(fd);
    return held;
}

static int is_gfbg0_showing(void)
{
    FILE *fp = fopen("/proc/umap/gfbg0", "re");
    if (!fp) {
        return 0;
    }
    char line[256];
    int showing = 0;
    while (fgets(line, sizeof(line), fp) != NULL) {
        if (strstr(line, "show_state") != NULL && strstr(line, ":ON") != NULL) {
            showing = 1;
            break;
        }
    }
    fclose(fp);
    return showing;
}

static int should_guard_vo(void)
{
    const char *allow = getenv("AIFLY_ALLOW_USER_VO");
    if (allow != NULL && strcmp(allow, "1") == 0) {
        return 0;
    }
    const char *force = getenv("AIFLY_VO_GUARD_FORCE");
    if (force != NULL && strcmp(force, "1") == 0) {
        return 1;
    }
    if (is_lock_held()) {
        return 1;
    }
    return is_gfbg0_showing();
}

int ot_vo_mod_init(void)
{
    if (should_guard_vo()) {
        g_vo_init_guarded = 1;
        return 0;
    }
    g_vo_init_guarded = 0;
    vo_mod_fn_t real_fn = (vo_mod_fn_t)dlsym(RTLD_NEXT, "ot_vo_mod_init");
    if (!real_fn) {
        return -1;
    }
    return real_fn();
}

int ot_vo_mod_exit(void)
{
    if (g_vo_init_guarded) {
        g_vo_init_guarded = 0;
        return 0;
    }
    vo_mod_fn_t real_fn = (vo_mod_fn_t)dlsym(RTLD_NEXT, "ot_vo_mod_exit");
    if (!real_fn) {
        return 0;
    }
    return real_fn();
}
