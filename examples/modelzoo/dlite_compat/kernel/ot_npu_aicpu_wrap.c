// SPDX-License-Identifier: GPL-2.0-only
/* Native Linux 6.6.86 12-byte __ksymtab re-export wrapper for ot_npu_aicpu.ko */
#include <linux/module.h>

extern void aicpu_drv_recieve_msg(void);
extern void aicpu_drv_register_send_msg_func(void);
extern void aicpu_drv_unregister_send_msg_func(void);

EXPORT_SYMBOL(aicpu_drv_recieve_msg);
EXPORT_SYMBOL(aicpu_drv_register_send_msg_func);
EXPORT_SYMBOL(aicpu_drv_unregister_send_msg_func);

MODULE_LICENSE("GPL v2");
MODULE_DESCRIPTION("Hi3403V100 DLite NPU AICPU driver (Linux 6.6.86 wrapper)");
