// SPDX-License-Identifier: MIT
/*
 * npu_pure_test: Standalone pure-SVP-ACL NPU smoke test with ZERO SDK_init(),
 * ZERO libot_vo.so, and ZERO LD_PRELOAD, demonstrating native coexistence with
 * the pure-kernel desktop (aifly-desktop-vo + lightdm/Xorg).
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef int32_t svp_acl_error;
typedef enum {
    SVP_ACL_MEM_MALLOC_NORMAL_ONLY = 2
} svp_acl_rt_mem_malloc_policy;

extern svp_acl_error svp_acl_init(const char *config_path);
extern svp_acl_error svp_acl_finalize(void);
extern svp_acl_error svp_acl_rt_set_device(int32_t device_id);
extern svp_acl_error svp_acl_rt_reset_device(int32_t device_id);
extern svp_acl_error svp_acl_rt_get_run_mode(int32_t *run_mode);
extern svp_acl_error svp_acl_rt_malloc(void **dev_ptr, size_t size, svp_acl_rt_mem_malloc_policy policy);
extern svp_acl_error svp_acl_rt_free(void *dev_ptr);
extern svp_acl_error svp_acl_mdl_load_from_mem(const void *model, size_t model_size, uint32_t *model_id);
extern svp_acl_error svp_acl_mdl_unload(uint32_t model_id);

int main(int argc, char *argv[])
{
    const char *model_path = (argc > 1) ? argv[1]
        : "/opt/hi3403_samples/svp/svp_npu/data/model/yolov8.om";

    printf("[npu-pure-test] calling svp_acl_init(NULL) directly (NO SDK_init, NO libot_vo, NO LD_PRELOAD)...\n");
    svp_acl_error ret = svp_acl_init(NULL);
    if (ret != 0) {
        fprintf(stderr, "[npu-pure-test] svp_acl_init failed: %d\n", ret);
        return 1;
    }

    ret = svp_acl_rt_set_device(0);
    if (ret != 0) {
        fprintf(stderr, "[npu-pure-test] svp_acl_rt_set_device(0) failed: %d\n", ret);
        (void)svp_acl_finalize();
        return 1;
    }

    int32_t run_mode = -1;
    ret = svp_acl_rt_get_run_mode(&run_mode);
    printf("[npu-pure-test] set_device(0) ok, run_mode=%d (ret=%d)\n", run_mode, ret);

    FILE *fp = fopen(model_path, "rb");
    if (!fp) {
        perror("fopen model");
        (void)svp_acl_rt_reset_device(0);
        (void)svp_acl_finalize();
        return 1;
    }
    fseek(fp, 0, SEEK_END);
    long fsize = ftell(fp);
    fseek(fp, 0, SEEK_SET);

    void *model_buf = NULL;
    ret = svp_acl_rt_malloc(&model_buf, (size_t)fsize, SVP_ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret != 0 || !model_buf) {
        fprintf(stderr, "[npu-pure-test] svp_acl_rt_malloc(%ld) failed: %d\n", fsize, ret);
        fclose(fp);
        (void)svp_acl_rt_reset_device(0);
        (void)svp_acl_finalize();
        return 1;
    }

    size_t nread = fread(model_buf, 1, (size_t)fsize, fp);
    fclose(fp);
    if (nread != (size_t)fsize) {
        fprintf(stderr, "[npu-pure-test] short read %zu/%ld\n", nread, fsize);
        (void)svp_acl_rt_free(model_buf);
        (void)svp_acl_rt_reset_device(0);
        (void)svp_acl_finalize();
        return 1;
    }

    uint32_t model_id = 0;
    ret = svp_acl_mdl_load_from_mem(model_buf, (size_t)fsize, &model_id);
    if (ret != 0) {
        fprintf(stderr, "[npu-pure-test] svp_acl_mdl_load_from_mem failed: %d\n", ret);
        (void)svp_acl_rt_free(model_buf);
        (void)svp_acl_rt_reset_device(0);
        (void)svp_acl_finalize();
        return 1;
    }

    printf("[npu-pure-test] loaded %s (%ld bytes) onto NPU! model_id=%u\n",
           model_path, fsize, model_id);

    (void)svp_acl_mdl_unload(model_id);
    (void)svp_acl_rt_free(model_buf);
    (void)svp_acl_rt_reset_device(0);
    (void)svp_acl_finalize();
    printf("[npu-pure-test] unloaded and finalized cleanly!\n");
    return 0;
}
