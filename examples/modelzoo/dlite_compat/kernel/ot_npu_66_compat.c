// SPDX-License-Identifier: GPL-2.0-only
/*
 * Linux 6.6.86-hi3403 ABI compatibility bridge for Hi3403V100 DLite (NNN)
 * kernel modules (ot_npu_device, ot_npu_aicpu, ot_npu_dfx, ot_npu_tsfw).
 *
 * Bridges the verified 4.19.90 -> 6.6.86-hi3403 ABI deltas:
 *   1. Exports __stack_chk_guard (6.6 uses CONFIG_STACKPROTECTOR_PER_TASK=y).
 *   2. Translates osal_dev_t layout:
 *        4.19: name[48]@0x00, dev@0x30, minor@0x38, fops@0x40
 *        6.6 : rsvd[20]@0x00, name[48]@0x14, dev@0x48, minor@0x50, fops@0x58
 *      and trims osal_fileops_t to 6.6's 8-pointer (0x40-byte) table.
 *   3. Translates ot_sys.ko export function table (cmpi_get_module_func_by_id(2)):
 *        4.19 +0x78 (get_mmz_name)            -> 6.6 +0x70 (fallback to NULL zone)
 *        4.19 +0xc8 (sys_hal_get_efuse_addr)  -> 6.6 +0xc8 (sys_base @ 0x11020000)
 *        4.19 +0x138 (sys_drv_is_tee_enable)  -> 0 (REE non-TEE, enables SMMU power-on)
 *   4. Bridges 4.19 -> 6.6 MMZ kernel API deltas in ot_osal.ko:
 *        - cmpi_mmz_malloc_{nocache,cached}: 4.19 5-arg -> 6.6 6-arg (kernel_only=0)
 *        - cmpi_mmz_free: bypasses 6.6 ot_osal.ko's 32-bit phys truncation bug
 *          (`mov w0, w19` on >4GB MMZ) via 64-bit ot_mmb_getby_phys + ot_mmb_free.
 *   5. Wraps svm_smmu_power_on with svm_smmu_device_reset("svm_npu") under
 *      svm_smmu_device_reset_lock/unlock so 14040000.smmu_npu self-heals
 *      across rmmod/insmod and NPU power cycles.
 */

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/mutex.h>
#include <linux/spinlock.h>
#include <linux/sched.h>
#include <linux/io.h>
#include <asm/thread_info.h>
#include <asm/memory.h>

/* 1. Global stack canary expected by 4.19-built objects */
unsigned long __stack_chk_guard = 0x595e9fbd94fda766UL;
EXPORT_SYMBOL(__stack_chk_guard);

/* Real symbols from OrangePi 6.6.86 ot_osal.ko & ot_base.ko */
extern void *osal_createdev(const char *name);
extern int osal_registerdevice(void *osal_dev);
extern void osal_deregisterdevice(void *osal_dev);
extern int osal_destroydev(void *osal_dev);
extern void *cmpi_get_module_func_by_id(int mod_id);
extern int cmpi_mmz_malloc_nocache(const char *mmz_name, const char *buf_name,
				   unsigned long *phys_addr, void **virt_addr,
				   unsigned long len, unsigned int kernel_only);
extern int cmpi_mmz_malloc_cached(const char *mmz_name, const char *buf_name,
				  unsigned long *phys_addr, void **virt_addr,
				  unsigned long len, unsigned int kernel_only);
extern void *ot_mmb_getby_kvirt(void *virt);
extern int ot_mmb_unmap(void *mmb);
extern void *ot_mmb_getby_phys(unsigned long phys);
extern int ot_mmb_free(void *mmb);
extern int svm_smmu_power_on(void __iomem *base, unsigned int smmu_off, unsigned int svm_off);
extern void svm_smmu_device_reset_lock(void);
extern int svm_smmu_device_reset(const char *name);
extern void svm_smmu_device_reset_unlock(void);

/* 2. osal_dev_t 4.19 -> 6.6 bridge */
struct osal_fileops_66 {
	void *open;
	void *read;
	void *write;
	void *llseek;
	void *release;
	void *unlocked_ioctl;
	void *poll;
	void *mmap;
};

struct compat_osal_dev {
	/* Matches EulerPi 4.19.90 osal_dev_t header [0x00..0x48): */
	char name[48];      /* +0x00 */
	void *dev;          /* +0x30 */
	int minor;          /* +0x38 */
	int _pad;           /* +0x3c */
	void *fops;         /* +0x40 */
	/* Private 6.6 bridge fields (untouched by 4.19 callers): */
	void *real_dev66;
	struct osal_fileops_66 fops66;
};

void *compat_osal_createdev(const char *name)
{
	struct compat_osal_dev *d;
	void *real;

	if (!name)
		return NULL;

	real = osal_createdev(name);
	if (!real)
		return NULL;

	d = kzalloc(sizeof(*d), GFP_KERNEL);
	if (!d) {
		osal_destroydev(real);
		return NULL;
	}

	strscpy(d->name, name, sizeof(d->name));
	d->dev = d;
	d->real_dev66 = real;
	return d;
}
EXPORT_SYMBOL(compat_osal_createdev);

int compat_osal_registerdevice(void *arg)
{
	struct compat_osal_dev *d = (struct compat_osal_dev *)arg;
	u8 *dev66;

	if (!d || !d->real_dev66 || !d->fops)
		return -1;

	dev66 = (u8 *)d->real_dev66;

	/* Copy the 8 native aarch64 fileops pointers (+0x00..+0x38) */
	memcpy(&d->fops66, d->fops, sizeof(d->fops66));

	/* Verified 6.6.86 ot_osal.ko offsets: minor@+0x50, fops@+0x58 */
	*(int *)(dev66 + 0x50) = d->minor;
	*(void **)(dev66 + 0x58) = &d->fops66;

	pr_info("ot_npu_66_compat: registerdevice name='%s' minor=%d fops=%px\n",
		d->name, d->minor, d->fops);
	return osal_registerdevice(d->real_dev66);
}
EXPORT_SYMBOL(compat_osal_registerdevice);

void compat_osal_deregisterdevice(void *arg)
{
	struct compat_osal_dev *d = (struct compat_osal_dev *)arg;

	if (!d || !d->real_dev66)
		return;
	osal_deregisterdevice(d->real_dev66);
}
EXPORT_SYMBOL(compat_osal_deregisterdevice);

int compat_osal_destroydev(void *arg)
{
	struct compat_osal_dev *d = (struct compat_osal_dev *)arg;
	int ret = 0;

	if (!d)
		return -1;
	if (d->real_dev66)
		ret = osal_destroydev(d->real_dev66);
	kfree(d);
	return ret;
}
EXPORT_SYMBOL(compat_osal_destroydev);

/* 3. ot_sys.ko export table proxy (mod_id == 2) */
static void *g_compat_sys_tbl[64];

static int compat_sys_get_mmz_name(const void *chn, void **mmz_name)
{
	void **real_sys = (void **)cmpi_get_module_func_by_id(2);
	int (*real_fn)(const void *, void **);
	int rc = -1;

	if (real_sys && real_sys[0x70 / 8]) {
		real_fn = (int (*)(const void *, void **))real_sys[0x70 / 8];
		rc = real_fn(chn, mmz_name);
	}
	if (rc != 0) {
		/* Default anonymous MMZ zone if ot_sys has no slot for NPU mod_ids */
		if (mmz_name)
			*mmz_name = NULL;
		return 0;
	}
	return 0;
}

static void *compat_sys_get_efuse_addr(void)
{
	void **real_sys = (void **)cmpi_get_module_func_by_id(2);
	void *(*real_fn)(void);

	if (real_sys && real_sys[0xc8 / 8]) {
		real_fn = (void *(*)(void))real_sys[0xc8 / 8];
		return real_fn();
	}
	return NULL;
}

static int compat_sys_is_tee_enable_otp(void)
{
	/* Non-TEE REE Linux owns SMMU (14040000.smmu_npu) -> return 0 */
	return 0;
}

void *compat_cmpi_get_module_func_by_id(int mod_id)
{
	void *real = cmpi_get_module_func_by_id(mod_id);

	if (mod_id != 2)
		return real;
	if (!real)
		return NULL;
	return g_compat_sys_tbl;
}
EXPORT_SYMBOL(compat_cmpi_get_module_func_by_id);

/* 4. MMZ 4.19 (5-arg malloc) & 64-bit phys free bridge (fixes 6.6 ot_osal.ko >4GB leak) */
int compat_cmpi_mmz_malloc_nocache(const char *mmz_name, const char *buf_name,
				   unsigned long *phys_addr, void **virt_addr,
				   unsigned long len)
{
	return cmpi_mmz_malloc_nocache(mmz_name, buf_name, phys_addr, virt_addr, len, 0);
}
EXPORT_SYMBOL(compat_cmpi_mmz_malloc_nocache);

int compat_cmpi_mmz_malloc_cached(const char *mmz_name, const char *buf_name,
				  unsigned long *phys_addr, void **virt_addr,
				  unsigned long len)
{
	return cmpi_mmz_malloc_cached(mmz_name, buf_name, phys_addr, virt_addr, len, 0);
}
EXPORT_SYMBOL(compat_cmpi_mmz_malloc_cached);

void compat_cmpi_mmz_free(unsigned long phys_addr, void *kvirt)
{
	void *mmb;

	if (kvirt) {
		mmb = ot_mmb_getby_kvirt(kvirt);
		if (mmb)
			ot_mmb_unmap(mmb);
	}
	if (phys_addr) {
		mmb = ot_mmb_getby_phys(phys_addr);
		if (mmb)
			ot_mmb_free(mmb);
	}
}
EXPORT_SYMBOL(compat_cmpi_mmz_free);

/* 5. Self-healing SMMU power-on (re-initializes 14040000.smmu_npu after power-off/rmmod) */
int compat_svm_smmu_power_on(void __iomem *base, unsigned int smmu_off,
			     unsigned int svm_off)
{
	int ret, rst;

	svm_smmu_device_reset_lock();
	ret = svm_smmu_power_on(base, smmu_off, svm_off);
	rst = svm_smmu_device_reset("svm_npu");
	svm_smmu_device_reset_unlock();
	pr_info("ot_npu_66_compat: svm_smmu_power_on(base=%px, 0x%x, 0x%x) -> ret=%d reset(svm_npu)=%d\n",
		base, smmu_off, svm_off, ret, rst);
	return ret;
}
EXPORT_SYMBOL(compat_svm_smmu_power_on);

static int __init ot_npu_66_compat_init(void)
{
	void __iomem *sys_base;
	u32 reg_1400 = 0xdeadbeefU;

	/* Compile-time ABI safety gates: fail build if ANY assumption shifts */
	BUILD_BUG_ON(sizeof(struct mutex) != 0x20);
	BUILD_BUG_ON(sizeof(spinlock_t) != 0x04);
	BUILD_BUG_ON(offsetof(struct thread_info, preempt.count) != 0x08);
	BUILD_BUG_ON(sizeof(struct osal_fileops_66) != 0x40);
	BUILD_BUG_ON(offsetof(struct compat_osal_dev, minor) != 0x38);
	BUILD_BUG_ON(offsetof(struct compat_osal_dev, fops) != 0x40);
	BUILD_BUG_ON(PAGE_OFFSET != 0xffffff8000000000UL);

	memset(g_compat_sys_tbl, 0, sizeof(g_compat_sys_tbl));
	g_compat_sys_tbl[0x78 / 8] = compat_sys_get_mmz_name;
	g_compat_sys_tbl[0xc8 / 8] = compat_sys_get_efuse_addr;
	g_compat_sys_tbl[0x138 / 8] = compat_sys_is_tee_enable_otp;

	sys_base = compat_sys_get_efuse_addr();
	if (sys_base)
		reg_1400 = readl(sys_base + 0x1400);

	pr_info("ot_npu_66_compat: loaded | task_comm_off=0x%zx preempt_off=0x%zx sys_base=%px reg1400=0x%08x (byte=0x%02x)\n",
		offsetof(struct task_struct, comm),
		offsetof(struct thread_info, preempt.count),
		sys_base, reg_1400, reg_1400 & 0xff);
	return 0;
}

static void __exit ot_npu_66_compat_exit(void)
{
	pr_info("ot_npu_66_compat: unloaded\n");
}

module_init(ot_npu_66_compat_init);
module_exit(ot_npu_66_compat_exit);
MODULE_LICENSE("GPL v2");
MODULE_DESCRIPTION("Hi3403V100 Linux 6.6.86 ABI compatibility bridge for DLite NPU drivers");
