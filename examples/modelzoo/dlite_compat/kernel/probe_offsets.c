// SPDX-License-Identifier: GPL-2.0-only
/* Compile-time offset probe for exact Linux 6.6.86-hi3403 struct layouts */
#include <linux/sched.h>
#include <linux/mutex.h>
#include <linux/spinlock.h>
#include <asm/thread_info.h>

void emit_abi_offsets(void)
{
	asm volatile("\n.ascii \"ABI_TASK_COMM=%c0\\n\"\n" : : "i"(offsetof(struct task_struct, comm)));
	asm volatile("\n.ascii \"ABI_THREAD_PREEMPT=%c0\\n\"\n" : : "i"(offsetof(struct thread_info, preempt.count)));
	asm volatile("\n.ascii \"ABI_SIZEOF_MUTEX=%c0\\n\"\n" : : "i"(sizeof(struct mutex)));
	asm volatile("\n.ascii \"ABI_SIZEOF_SPINLOCK=%c0\\n\"\n" : : "i"(sizeof(spinlock_t)));
}
