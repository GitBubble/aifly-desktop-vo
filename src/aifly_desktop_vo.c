// SPDX-License-Identifier: MIT
/*
 * aifly-desktop-vo: Pure-kernel VO + HDMI + GFBG (/dev/fb0) desktop initializer
 * for Orange Pi Ai Fly (HiSilicon Hi3403 / SS928V100).
 *
 * Unlike sample_gfbg, this daemon NEVER calls user-space SDK_init() and links
 * ONLY libot_hdmi.so + libc. It never opens /dev/ot_proc, /dev/ot_irq, or
 * /dev/mmz_userdev, and never registers user-space vb_user/sys_user/svp_npu.
 * It also sets ot_vo.ko mod_param exit_dev_en=0 so external NPU/MPP processes
 * calling ss_mpi_sys_exit() do not disable VO dev 0 or shut down VO clocks.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/fb.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#define LOCK_FILE_PATH          "/run/aifly-desktop-vo.lock"

/* Kernel /dev/sys ioctl (ot_sys.ko) */
#define SYS_DEV_PATH            "/dev/sys"
#define SYS_IOC_INIT            0x5900UL

/* Kernel /dev/vo_dev ioctls (ot_vo.ko) */
#define VO_DEV_PATH             "/dev/vo_dev"
#define VO_IOC_ENABLE           0x40044f00UL
#define VO_IOC_DISABLE          0x40044f01UL
#define VO_IOC_SET_PUB_ATTR     0x40404f02UL
#define VO_IOC_SET_MOD_PARAM    0x40104f0aUL
#define VO_IOC_GET_MOD_PARAM    0x80104f0bUL

#define OT_VO_DEV_DHD0          0U
#define OT_VO_DEV_DHD1          1U
#define OT_VO_INTF_HDMI         0x10U
#define OT_VO_OUT_1080P60       23U

/* Kernel /dev/fb0 ioctls (gfbg.ko) */
#define FB0_DEV_PATH            "/dev/fb0"
#define FBIOPUT_SCREEN_ORIGIN_GFBG 0x4008465fUL
#define FBIOPUT_SHOW_GFBG       0x40044665UL

/* HDMI video format (libot_hdmi.so / ot_hdmi.ko) */
#define OT_HDMI_ID_0            0
#define OT_HDMI_FMT_1080P_60    0U

struct vo_mod_param {
    uint32_t exit_dev_en;
    uint32_t dev_clk_ext_en;
    uint32_t vga_detect_en;
    uint32_t vdac_detect_cycle;
};

struct vo_pub_attr {
    uint32_t bg_color;
    uint32_t intf_type;
    uint32_t intf_sync;
    uint8_t  sync_info[48];
};

struct vo_pub_attr_arg {
    uint32_t dev;
    struct vo_pub_attr attr;
};

struct gfbg_point {
    int32_t x;
    int32_t y;
};

union hdmi_attr_buf {
    struct {
        uint32_t hdmi_en;
        uint32_t video_format;
        uint32_t deep_color_mode;
        uint32_t audio_en;
        uint32_t sample_rate;
        uint32_t bit_depth;
        uint32_t auth_mode_en;
        uint32_t deep_color_adapt_en;
    } f;
    uint8_t raw[64];
};

_Static_assert(sizeof(struct vo_mod_param) == 16, "vo_mod_param size mismatch");
_Static_assert(sizeof(struct vo_pub_attr) == 60, "vo_pub_attr size mismatch");
_Static_assert(sizeof(struct vo_pub_attr_arg) == 64, "vo_pub_attr_arg size mismatch");
_Static_assert(sizeof(struct gfbg_point) == 8, "gfbg_point size mismatch");

/* libot_hdmi.so exports (pure libc + /dev/hdmi, zero user-space MPP deps) */
extern int ot_mpi_hdmi_init(void);
extern int ot_mpi_hdmi_deinit(void);
extern int ot_mpi_hdmi_open(int hdmi_id);
extern int ot_mpi_hdmi_close(int hdmi_id);
extern int ot_mpi_hdmi_get_attr(int hdmi_id, void *attr);
extern int ot_mpi_hdmi_set_attr(int hdmi_id, const void *attr);
extern int ot_mpi_hdmi_start(int hdmi_id);
extern int ot_mpi_hdmi_stop(int hdmi_id);

static volatile sig_atomic_t g_stop = 0;

static void handle_signal(int signo)
{
    (void)signo;
    g_stop = 1;
}

static void log_ioctl_err(const char *what, int ret)
{
    fprintf(stderr, "[aifly-desktop-vo] %s failed: ret=%d (0x%08x), errno=%d (%s)\n",
            what, ret, (unsigned int)ret, errno, strerror(errno));
}

static int init_kernel_sys(void)
{
    int fd = open(SYS_DEV_PATH, O_RDWR);
    if (fd < 0) {
        fprintf(stderr, "[aifly-desktop-vo] open(%s) failed: %s\n",
                SYS_DEV_PATH, strerror(errno));
        return -1;
    }

    int ret = ioctl(fd, SYS_IOC_INIT, NULL);
    close(fd);
    if (ret != 0) {
        log_ioctl_err("SYS_IOC_INIT", ret);
        return -1;
    }

    printf("[aifly-desktop-vo] kernel /dev/sys SYS_INIT ok\n");
    return 0;
}

static int init_kernel_vo(uint32_t bg_color, int set_exit_dev_zero)
{
    int fd = open(VO_DEV_PATH, O_RDWR);
    if (fd < 0) {
        fprintf(stderr, "[aifly-desktop-vo] open(%s) failed: %s\n",
                VO_DEV_PATH, strerror(errno));
        return -1;
    }

    uint32_t dev0 = OT_VO_DEV_DHD0;
    uint32_t dev1 = OT_VO_DEV_DHD1;

    /* Clear any leftover enabled state on DHD0 so mod_param/set_pub_attr succeed. */
    (void)ioctl(fd, VO_IOC_DISABLE, &dev0);

    if (set_exit_dev_zero) {
        struct vo_mod_param mp;
        memset(&mp, 0, sizeof(mp));
        int ret = ioctl(fd, VO_IOC_GET_MOD_PARAM, &mp);
        if (ret != 0) {
            log_ioctl_err("VO_IOC_GET_MOD_PARAM", ret);
            close(fd);
            return -1;
        }
        printf("[aifly-desktop-vo] vo mod_param before: exit_dev_en=%u dev_clk_ext_en=%u vga_detect_en=%u vdac_cycle=%u\n",
               mp.exit_dev_en, mp.dev_clk_ext_en, mp.vga_detect_en, mp.vdac_detect_cycle);

        if (mp.exit_dev_en != 0) {
            mp.exit_dev_en = 0;
            ret = ioctl(fd, VO_IOC_SET_MOD_PARAM, &mp);
            if (ret != 0) {
                /* vo_ioctl_mod_param rejects if DHD1 is also enabled; retry after disabling DHD1 */
                (void)ioctl(fd, VO_IOC_DISABLE, &dev1);
                ret = ioctl(fd, VO_IOC_SET_MOD_PARAM, &mp);
            }
            if (ret != 0) {
                log_ioctl_err("VO_IOC_SET_MOD_PARAM(exit_dev_en=0)", ret);
                close(fd);
                return -1;
            }
            printf("[aifly-desktop-vo] vo mod_param updated: exit_dev_en=0\n");
        }
    }

    struct vo_pub_attr_arg pub;
    memset(&pub, 0, sizeof(pub));
    pub.dev = OT_VO_DEV_DHD0;
    pub.attr.bg_color = bg_color;
    pub.attr.intf_type = OT_VO_INTF_HDMI;
    pub.attr.intf_sync = OT_VO_OUT_1080P60;

    int ret = ioctl(fd, VO_IOC_SET_PUB_ATTR, &pub);
    if (ret != 0) {
        log_ioctl_err("VO_IOC_SET_PUB_ATTR", ret);
        close(fd);
        return -1;
    }

    ret = ioctl(fd, VO_IOC_ENABLE, &dev0);
    if (ret != 0) {
        log_ioctl_err("VO_IOC_ENABLE(0)", ret);
        close(fd);
        return -1;
    }

    close(fd);
    printf("[aifly-desktop-vo] kernel /dev/vo_dev DHD0 HDMI 1080P60 enabled (bg=0x%06x)\n",
           bg_color);
    return 0;
}

static void shutdown_kernel_vo(void)
{
    int fd = open(VO_DEV_PATH, O_RDWR);
    if (fd >= 0) {
        uint32_t dev0 = OT_VO_DEV_DHD0;
        (void)ioctl(fd, VO_IOC_DISABLE, &dev0);
        close(fd);
    }
}

static int init_kernel_hdmi(void)
{
    int ret = ot_mpi_hdmi_init();
    if (ret != 0) {
        fprintf(stderr, "[aifly-desktop-vo] ot_mpi_hdmi_init failed: 0x%08x\n", (unsigned int)ret);
        return -1;
    }

    ret = ot_mpi_hdmi_open(OT_HDMI_ID_0);
    if (ret != 0) {
        fprintf(stderr, "[aifly-desktop-vo] ot_mpi_hdmi_open(0) failed: 0x%08x\n", (unsigned int)ret);
        (void)ot_mpi_hdmi_deinit();
        return -1;
    }

    union hdmi_attr_buf attr;
    memset(&attr, 0, sizeof(attr));
    ret = ot_mpi_hdmi_get_attr(OT_HDMI_ID_0, &attr);
    if (ret != 0) {
        fprintf(stderr, "[aifly-desktop-vo] ot_mpi_hdmi_get_attr failed: 0x%08x\n", (unsigned int)ret);
        (void)ot_mpi_hdmi_close(OT_HDMI_ID_0);
        (void)ot_mpi_hdmi_deinit();
        return -1;
    }

    attr.f.video_format = OT_HDMI_FMT_1080P_60;
    ret = ot_mpi_hdmi_set_attr(OT_HDMI_ID_0, &attr);
    if (ret != 0) {
        fprintf(stderr, "[aifly-desktop-vo] ot_mpi_hdmi_set_attr failed: 0x%08x\n", (unsigned int)ret);
        (void)ot_mpi_hdmi_close(OT_HDMI_ID_0);
        (void)ot_mpi_hdmi_deinit();
        return -1;
    }

    ret = ot_mpi_hdmi_start(OT_HDMI_ID_0);
    if (ret != 0) {
        fprintf(stderr, "[aifly-desktop-vo] ot_mpi_hdmi_start failed: 0x%08x\n", (unsigned int)ret);
        (void)ot_mpi_hdmi_close(OT_HDMI_ID_0);
        (void)ot_mpi_hdmi_deinit();
        return -1;
    }

    printf("[aifly-desktop-vo] kernel /dev/hdmi 1080P60 started (hdmi_en=%u audio_en=%u deep_color=%u)\n",
           attr.f.hdmi_en, attr.f.audio_en, attr.f.deep_color_mode);
    return 0;
}

static void shutdown_kernel_hdmi(void)
{
    (void)ot_mpi_hdmi_stop(OT_HDMI_ID_0);
    (void)ot_mpi_hdmi_close(OT_HDMI_ID_0);
    (void)ot_mpi_hdmi_deinit();
}

static int init_kernel_fb0(int clear_fb)
{
    int fd = open(FB0_DEV_PATH, O_RDWR);
    if (fd < 0) {
        fprintf(stderr, "[aifly-desktop-vo] open(%s) failed: %s\n",
                FB0_DEV_PATH, strerror(errno));
        return -1;
    }

    uint32_t show = 0;
    if (ioctl(fd, FBIOPUT_SHOW_GFBG, &show) < 0) {
        log_ioctl_err("FBIOPUT_SHOW_GFBG(0)", -1);
        close(fd);
        return -1;
    }

    struct gfbg_point origin = { 0, 0 };
    if (ioctl(fd, FBIOPUT_SCREEN_ORIGIN_GFBG, &origin) < 0) {
        log_ioctl_err("FBIOPUT_SCREEN_ORIGIN_GFBG", -1);
        close(fd);
        return -1;
    }

    struct fb_var_screeninfo var;
    memset(&var, 0, sizeof(var));
    if (ioctl(fd, FBIOGET_VSCREENINFO, &var) < 0) {
        log_ioctl_err("FBIOGET_VSCREENINFO", -1);
        close(fd);
        return -1;
    }

    var.xres = 1920;
    var.yres = 1080;
    var.xres_virtual = 1920;
    var.yres_virtual = 2160;
    var.xoffset = 0;
    var.yoffset = 0;
    var.bits_per_pixel = 32;
    var.transp.offset = 24; var.transp.length = 8; var.transp.msb_right = 0;
    var.red.offset    = 16; var.red.length    = 8; var.red.msb_right    = 0;
    var.green.offset  = 8;  var.green.length  = 8; var.green.msb_right  = 0;
    var.blue.offset   = 0;  var.blue.length   = 8; var.blue.msb_right   = 0;
    var.activate = FB_ACTIVATE_NOW;

    if (ioctl(fd, FBIOPUT_VSCREENINFO, &var) < 0) {
        log_ioctl_err("FBIOPUT_VSCREENINFO", -1);
        close(fd);
        return -1;
    }

    if (clear_fb) {
        struct fb_fix_screeninfo fix;
        memset(&fix, 0, sizeof(fix));
        if (ioctl(fd, FBIOGET_FSCREENINFO, &fix) == 0 && fix.smem_len > 0) {
            void *buf = mmap(NULL, fix.smem_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (buf != MAP_FAILED) {
                memset(buf, 0, fix.smem_len);
                munmap(buf, fix.smem_len);
                printf("[aifly-desktop-vo] cleared /dev/fb0 (%u bytes)\n", fix.smem_len);
            }
        }
    }

    show = 1;
    if (ioctl(fd, FBIOPUT_SHOW_GFBG, &show) < 0) {
        log_ioctl_err("FBIOPUT_SHOW_GFBG(1)", -1);
        close(fd);
        return -1;
    }

    if (ioctl(fd, FBIOGET_VSCREENINFO, &var) == 0) {
        var.xoffset = 0;
        var.yoffset = 0;
        (void)ioctl(fd, FBIOPAN_DISPLAY, &var);
    }

    printf("[aifly-desktop-vo] /dev/fb0 ready: %ux%u (virtual %ux%u) %ubpp ARGB8888 show=ON\n",
           var.xres, var.yres, var.xres_virtual, var.yres_virtual, var.bits_per_pixel);
    return fd;
}

static void print_usage(const char *prog)
{
    printf("Usage: %s [options]\n"
           "  --clear          Clear /dev/fb0 memory to black during init\n"
           "  --bg-color HEX   VO background RGB hex color (default: 0x000000)\n"
           "  --once           Initialize VO/HDMI/fb0 and exit immediately\n"
           "  --keep-exit-dev  Keep ot_vo exit_dev_en untouched (default: set to 0)\n"
           "  --shutdown-vo    Stop HDMI and disable VO dev 0 on SIGTERM/SIGINT\n"
           "  -h, --help       Show this help\n",
           prog);
}

int main(int argc, char *argv[])
{
    int clear_fb = 0;
    int run_once = 0;
    int set_exit_dev_zero = 1;
    int shutdown_vo = 0;
    uint32_t bg_color = 0x000000U;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--clear") == 0) {
            clear_fb = 1;
        } else if (strcmp(argv[i], "--once") == 0) {
            run_once = 1;
        } else if (strcmp(argv[i], "--keep-exit-dev") == 0) {
            set_exit_dev_zero = 0;
        } else if (strcmp(argv[i], "--shutdown-vo") == 0) {
            shutdown_vo = 1;
        } else if (strcmp(argv[i], "--bg-color") == 0 && i + 1 < argc) {
            bg_color = (uint32_t)strtoul(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGHUP, SIG_IGN);
    signal(SIGPIPE, SIG_IGN);

    int lock_fd = -1;
    if (!run_once) {
        lock_fd = open(LOCK_FILE_PATH, O_CREAT | O_RDWR | O_CLOEXEC, 0644);
        if (lock_fd >= 0) {
            if (flock(lock_fd, LOCK_EX | LOCK_NB) < 0) {
                fprintf(stderr, "[aifly-desktop-vo] another instance already holds %s\n",
                        LOCK_FILE_PATH);
                close(lock_fd);
                return 1;
            }
            if (ftruncate(lock_fd, 0) == 0) {
                char pidbuf[32];
                int n = snprintf(pidbuf, sizeof(pidbuf), "%d\n", (int)getpid());
                if (n > 0) {
                    ssize_t written = write(lock_fd, pidbuf, (size_t)n);
                    (void)written;
                }
            }
        }
    }

    if (init_kernel_sys() != 0) {
        if (lock_fd >= 0) close(lock_fd);
        return 1;
    }
    if (init_kernel_vo(bg_color, set_exit_dev_zero) != 0) {
        if (lock_fd >= 0) close(lock_fd);
        return 1;
    }
    if (init_kernel_hdmi() != 0) {
        if (lock_fd >= 0) close(lock_fd);
        return 1;
    }

    int fb_fd = init_kernel_fb0(clear_fb);
    if (fb_fd < 0) {
        if (lock_fd >= 0) close(lock_fd);
        return 1;
    }

    fflush(stdout);
    fflush(stderr);

    if (!run_once) {
        printf("[aifly-desktop-vo] resident (pid=%d); holding /dev/fb0 and /dev/hdmi open\n",
               (int)getpid());
        fflush(stdout);
        while (!g_stop) {
            pause();
        }
        printf("[aifly-desktop-vo] signal received, exiting cleanly\n");
    }

    close(fb_fd);
    if (shutdown_vo) {
        shutdown_kernel_hdmi();
        shutdown_kernel_vo();
    }
    if (lock_fd >= 0) {
        close(lock_fd);
    }
    return 0;
}
