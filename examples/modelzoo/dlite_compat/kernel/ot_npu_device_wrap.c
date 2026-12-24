// SPDX-License-Identifier: GPL-2.0-only
/*
 * Native Linux 6.6.86-hi3403 platform_driver, phys_to_virt, and 12-byte
 * __ksymtab re-export wrapper for ot_npu_device.ko.
 */

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/platform_device.h>
#include <linux/of.h>
#include <linux/io.h>
#include <asm/memory.h>

extern void *osal_ioremap(unsigned long phys_addr, unsigned long size);
extern void osal_iounmap(void *addr);

/* Internal globals defined in ot_npu_device_payload.o */
extern int npudev_get_reg_num(void);
extern void npudev_set_npu_reg_addr(int idx, void *addr);
extern void *npudev_get_npu_reg_addr(int idx);
extern int npudev_get_irq_num(void);
extern void npudev_set_npu_irq_no(int idx, int irq);
extern int npudev_module_init(void);
extern void npudev_module_exit(void);

/* Native 6.6.86 VA_BITS=39 linear-map override (replaces 4.19 0xffffffc0...) */
void *drv_mm_phy_2_virt(unsigned long phys)
{
	return phys_to_virt(phys);
}
EXPORT_SYMBOL(drv_mm_phy_2_virt);

/* Re-export remaining 15 symbols in native 6.6 12-byte __ksymtab format */
extern void drv_mm_alloc(void);
extern void drv_mm_flush_cache(void);
extern void drv_mm_free(void);
extern void drv_mm_get_user_fd(void);
extern void drv_mm_invalidate_cache(void);
extern void ext_npu_recieve_msg(void);
extern void ext_npu_register_send_msg_func(void);
extern void ext_npu_unregister_send_msg_func(void);
extern void finish_npu_use(void);
extern void get_is_npu_power_on(void);
extern void npudev_hal_get_crg_value(void);
extern void npudev_power_on(void);
extern void drv_mm_kva_get_phys(void);
extern void drv_mm_kva_map(void);
extern void drv_mm_kva_unmap(void);

EXPORT_SYMBOL(drv_mm_alloc);
EXPORT_SYMBOL(drv_mm_flush_cache);
EXPORT_SYMBOL(drv_mm_free);
EXPORT_SYMBOL(drv_mm_get_user_fd);
EXPORT_SYMBOL(drv_mm_invalidate_cache);
EXPORT_SYMBOL(ext_npu_recieve_msg);
EXPORT_SYMBOL(ext_npu_register_send_msg_func);
EXPORT_SYMBOL(ext_npu_unregister_send_msg_func);
EXPORT_SYMBOL(finish_npu_use);
EXPORT_SYMBOL(get_is_npu_power_on);
EXPORT_SYMBOL(npudev_hal_get_crg_value);
EXPORT_SYMBOL(npudev_power_on);
EXPORT_SYMBOL_GPL(drv_mm_kva_get_phys);
EXPORT_SYMBOL_GPL(drv_mm_kva_map);
EXPORT_SYMBOL_GPL(drv_mm_kva_unmap);

static int npu_66_probe(struct platform_device *pdev)
{
	int i, reg_num, irq_num, irq, ret;
	struct resource *res;
	void *va;

	reg_num = npudev_get_reg_num();
	pr_info("ot_npu_device: probing vendor,npu (reg_num=%d)\n", reg_num);
	for (i = 0; i < reg_num; i++) {
		res = platform_get_resource(pdev, IORESOURCE_MEM, i);
		if (!res) {
			pr_err("ot_npu_device: missing MEM resource %d\n", i);
			ret = -EINVAL;
			goto err_unmap;
		}
		va = osal_ioremap(res->start, resource_size(res));
		if (IS_ERR_OR_NULL(va)) {
			pr_err("ot_npu_device: ioremap reg %d (%pa+%pa) failed\n",
			       i, &res->start, &res->end);
			ret = va ? PTR_ERR(va) : -ENOMEM;
			goto err_unmap;
		}
		npudev_set_npu_reg_addr(i, va);
		pr_info("ot_npu_device: reg[%d] %pa size=0x%llx -> %px\n",
			i, &res->start, (u64)resource_size(res), va);
	}

	irq_num = npudev_get_irq_num();
	pr_info("ot_npu_device: mapping %d IRQs\n", irq_num);
	for (i = 0; i < irq_num; i++) {
		irq = platform_get_irq(pdev, i);
		if (irq < 0) {
			pr_err("ot_npu_device: missing IRQ %d (rc=%d)\n", i, irq);
			ret = irq;
			goto err_unmap;
		}
		npudev_set_npu_irq_no(i, irq);
	}

	ret = npudev_module_init();
	if (ret != 0) {
		pr_err("ot_npu_device: npudev_module_init failed (rc=%d)\n", ret);
		goto err_unmap;
	}

	pr_info("ot_npu_device: probe OK!\n");
	return 0;

err_unmap:
	for (i = 0; i < reg_num; i++) {
		va = npudev_get_npu_reg_addr(i);
		if (va) {
			osal_iounmap(va);
			npudev_set_npu_reg_addr(i, NULL);
		}
	}
	return ret;
}

static int npu_66_remove(struct platform_device *pdev)
{
	int i, reg_num;
	void *va;

	npudev_module_exit();
	reg_num = npudev_get_reg_num();
	for (i = 0; i < reg_num; i++) {
		va = npudev_get_npu_reg_addr(i);
		if (va) {
			osal_iounmap(va);
			npudev_set_npu_reg_addr(i, NULL);
		}
	}
	pr_info("ot_npu_device: removed\n");
	return 0;
}

static const struct of_device_id npu_66_of_match[] = {
	{ .compatible = "vendor,npu" },
	{ /* sentinel */ }
};
MODULE_DEVICE_TABLE(of, npu_66_of_match);

static struct platform_driver npu_66_driver = {
	.probe = npu_66_probe,
	.remove = npu_66_remove,
	.driver = {
		.name = "npu",
		.of_match_table = npu_66_of_match,
	},
};

module_platform_driver(npu_66_driver);
MODULE_LICENSE("GPL v2");
MODULE_DESCRIPTION("Hi3403V100 DLite NPU device driver (Linux 6.6.86 wrapper)");
