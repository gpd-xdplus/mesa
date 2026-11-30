/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_DEVICE_H
#define PVR_DEVICE_H

#include <xf86drm.h>

#include "vk_debug_utils.h"
#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_physical_device.h"
#include "vk_util.h"

#include "wsi_common.h"

#include "util/mesa-blake3.h"

#include "ds/pvr_driver_ds.h"
#include "pdsc/pdsc.h"
#include "pdsc/programs/pdsc_compute.h"
#include "pdsc/programs/pdsc_descriptor.h"
#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_common.h"
#include "pvr_macros.h"
#include "pvr_precomp.h"
#include "pvr_spm.h"
#include "pvr_usc.h"
#include "pvr_winsys.h"
#include "util/u_dynarray.h"

typedef struct _pco_ctx pco_ctx;
typedef struct _pdsc_program pdsc_program;

struct pvr_border_color_table;
struct pvr_device_static_clear_state;
struct pvr_instance;
struct pvr_queue;
struct pvr_render_target;

struct pvr_compute_query_shader {
   struct pvr_suballoc_bo *usc_bo;

   struct pvr_pds_upload pds_prim_code;
   uint32_t pds_code_offset;
   uint32_t primary_data_size_dw;
   uint32_t primary_num_temps;
};

#define PVR_RT_DATASET_POOL_SIZE 32
/* Datasets per render size shared by dynamic renders; PVR_RT_DATASET_WAYS
 * overrides it.
 */
#define PVR_RT_DATASET_WAYS 2

#define PVR_CACHE_DISABLE_PIPELINES 64

#define PVR_TESS_HEAP_POOL_MAX 4

struct pvr_fs_prologue {
   uint32_t size;
   uint32_t temps;
   uint8_t code[];
};

struct pvr_device {
   struct vk_device vk;
   struct pvr_instance *instance;
   struct pvr_physical_device *pdevice;

   struct pvr_winsys *ws;
   struct pvr_winsys_heaps heaps;

   struct pvr_free_list *global_free_list;

   struct pvr_queue *queues;
   uint32_t queue_count;
   /* Queues of the graphics family: render datasets are shared within one. */
   uint32_t gfx_queue_count;

   /* Running count of the number of job submissions across all queue. */
   uint32_t global_cmd_buffer_submit_count;

   /* Running count of the number of presentations across all queues. */
   uint32_t global_queue_present_count;

   uint64_t input_attachment_sampler;

   struct pvr_pds_upload pds_compute_fence_program;

   /* Compute shaders for queries. */
   struct pvr_compute_query_shader availability_shader;
   struct pvr_compute_query_shader reset_queries_shader;
   struct pvr_compute_query_shader copy_results_shader;

   struct pvr_suballocator suballoc_general;
   struct pvr_suballocator suballoc_pds;
   struct pvr_suballocator suballoc_transfer;
   struct pvr_suballocator suballoc_usc;
   struct pvr_suballocator suballoc_vis_test;

   struct {
      struct pvr_pds_upload pds;
      struct pvr_suballoc_bo *usc;
   } nop_program;

   /* Issue Data Fence, Wait for Data Fence state. */
   struct {
      uint32_t usc_shareds;
      struct pvr_suballoc_bo *usc;

      /* Buffer in which the IDF/WDF program performs store ops. */
      struct pvr_bo *store_bo;
      /* Contains the initialization values for the shared registers. */
      struct pvr_bo *shareds_bo;

      struct pvr_pds_upload pds;
   } idfwdf_state;

   struct pvr_device_static_clear_state *static_clear_state;

   /* SPM load programs, compiled and uploaded at first use. */
   struct {
      simple_mtx_t mtx;

      struct pvr_spm_per_load_program_state {
         struct pvr_suballoc_bo *usc_program;
         struct pvr_suballoc_bo *pds_programs;

         pvr_dev_addr_t pds_pixel_program_offset;
      } load_program[PVR_NUM_SPM_LOAD_SHADERS];
   } spm_load_state;

   struct pvr_device_tile_buffer_state {
      simple_mtx_t mtx;

#define PVR_MAX_TILE_BUFFER_COUNT 7U
      struct pvr_bo *buffers[PVR_MAX_TILE_BUFFER_COUNT];
      uint32_t buffer_count;
   } tile_buffer_state;

   struct pvr_spm_scratch_buffer_store spm_scratch_buffer_store;

   struct pvr_bo_store *bo_store;

   struct pvr_bo *robustness_buffer;

   /* Created with the first sparse resource. */
   struct {
      simple_mtx_t mtx;
      /* Backs unbound pages of residency resources. */
      struct pvr_winsys_bo *dummy_bo;
      /* Scratch page whose unmap flushes the MMU caches after binds. */
      struct pvr_winsys_vma *flush_vma;
   } sparse;

   struct vk_sync *presignaled_sync;

   struct {
      struct pvr_bo *zero_bo;
      struct pvr_bo *null_bo;

      /* Written for a null combined image sampler: samples read zeros. */
      struct pvr_image_descriptor null_image;

      /* Bound for a null index buffer (maintenance6): indices read zero. */
      struct pvr_buffer null_index_buffer;
   } null_state;

   struct pvr_border_color_table *border_color_table;

   /* Render target state for geometry-only kicks outside a render pass. */
   struct {
      struct pvr_rt_dataset *rt_dataset;
      struct pvr_suballoc_bo *ppp_state_bo;
      size_t ppp_state_size;
   } dummy_rt;

   struct {
      pdsc_program *compute_shader;
      struct pvr_pds_upload compute_shader_code;

      pdsc_program *descriptor;
      struct pvr_pds_upload descriptor_code;

      pdsc_program *draw_indirect[4];
      struct pvr_pds_upload draw_indirect_code[4];

      pdsc_program *draw_indexed_indirect[4];
      struct pvr_pds_upload draw_indexed_indirect_code[4];

      pdsc_program *fence;
      struct pvr_pds_upload fence_code;

      pdsc_program *fence_terminate;
      struct pvr_pds_upload fence_terminate_code;

      pdsc_program *kick_usc;
      struct pvr_pds_upload kick_usc_code;

      pdsc_program *pixel_event;
      struct pvr_pds_upload pixel_event_code;

      pdsc_program *pixel_event_eor;
      struct pvr_pds_upload pixel_event_eor_code;

      pdsc_program *pt_load;
      struct pvr_pds_upload pt_load_code;

      pdsc_program *pt_store;
      struct pvr_pds_upload pt_store_code;

      pdsc_program *set_view_index;
      struct pvr_pds_upload set_view_index_code;
      struct pvr_pds_upload set_view_index_data[PVR_MAX_MULTIVIEW];

      pdsc_program *shared_storing;
      struct pvr_pds_upload shared_storing_code;

      pdsc_program *texture_uniform;
      struct pvr_pds_upload texture_uniform_code;

      pdsc_program *vertex_shader;
      struct pvr_pds_upload vertex_shader_code;

      pdsc_program *vertex_shader_sa;
      struct pvr_pds_upload vertex_shader_sa_code;

      pdsc_program *xfb_init;
      pdsc_program *xfb_main;
      pdsc_program *xfb_end;
      pdsc_program *xfb_vertex_count;
      pdsc_program *xfb_query_begin;
      pdsc_program *xfb_query_end;
   } pdsc_precomp_programs;

   /* Straight-line descriptor programs by buffer count and secondary kick:
    * GX6250 does not run the branching one as a vertex or pixel secondary.
    */
   struct pvr_pds_descriptor_variant {
      pdsc_program *p;
      struct pvr_pds_upload code;
   } pds_descriptor_variants[PDSC_DESCRIPTOR_PROGRAM_MAX_BUFFERS + 1][2];

   /* Compute programs by the writes a dispatch issues, built at first use:
    * GX6250 does not finish a task that issued an empty DOUT.
    */
   struct {
      simple_mtx_t mtx;
      struct pvr_pds_compute_variant {
         pdsc_program *p;
         struct pvr_pds_upload code;
      } v[PDSC_COMPUTE_WRITES_COUNT];
   } pds_compute_variants;

   simple_mtx_t rs_mtx;
   struct list_head render_states;

   /* Data Source for GPU tracing */
   struct pvr_ds_device ds;
   /* Load-op shaders by shape; dynamic rendering would otherwise compile
    * one for every render.
    */
   simple_mtx_t load_op_cache_mtx;
   struct hash_table *load_op_cache;

   /* End-of-tile programs by content, for the same reason. */
   simple_mtx_t eot_cache_mtx;
   struct hash_table *eot_cache;

   /* PVR_CACHE_DISABLE bits: 1 RT dataset pool, 2 load-op, 4 EOT,
    * 8 check every EOT hit against a fresh compile, 16 BO cache,
    * 32 wait for the previous submit inside each submit (the old way),
    * 64 compiled pipelines (VkPipelineCache).
    */
   uint32_t cache_disable;

   /* Compiled pipelines by key, across VkPipelineCache objects: an
    * application (Zink) creating a fresh cache per program otherwise
    * recompiles every pipeline it re-creates. Strong references, so
    * destroyed pipelines stay; recreated past pcache_shared_max objects.
    */
   simple_mtx_t pcache_shared_mtx;
   struct vk_pipeline_cache *pcache_shared;
   uint32_t pcache_shared_count;
   uint32_t pcache_shared_max;

   /* Compiled pipeline slots by the hash of their NIR and the rest of the
    * state, so pipelines differing in one stage reuse the other stages;
    * gscache holds poly's geometry shader lowering the same way. Cleared
    * past scache_max (gscache: a quarter of it) entries; scache_verify
    * compiles anyway and compares.
    */
   /* Shader-object graphics pipelines, by bound shaders and baked state. */
   simple_mtx_t so_cache_mtx;
   struct hash_table *so_cache;

   simple_mtx_t scache_mtx;
   struct hash_table *scache;
   struct hash_table *gscache;
   uint32_t scache_max;
   bool scache_verify;

   /* Freed CPU-mapped BOs, kept with their mappings; command buffers
    * would otherwise create and map a fresh set for every frame.
    */
   simple_mtx_t bo_cache_mtx;
   struct list_head bo_cache;
   uint64_t bo_cache_size;

   /* Spill and scratch memory, indexed by hardware instance number, so one
    * buffer per device serves every draw; it grows only with the stride.
    */
   /* The current buffer is published as one block so a draw can read it
    * without the lock; superseded blocks and buffers live on until the
    * device goes.
    */
   struct pvr_local_arena {
      simple_mtx_t mtx;
      struct pvr_local_arena_cur {
         struct pvr_bo *bo;
         struct pvr_bo *info_bo;
         uint32_t stride;
         pvr_dev_addr_t info_addr;
      } *cur;
      struct util_dynarray retired; /* struct pvr_local_arena_cur * */
   } spill_arena, scratch_arena;

   /* RT datasets by size: dynamic renders share up to rt_pool_ways of a
    * size; at most PVR_RT_DATASET_POOL_SIZE idle ones are kept.
    */
   simple_mtx_t rt_pool_mtx;
   struct util_dynarray rt_pool; /* struct pvr_rt_dataset * */
   uint32_t rt_pool_idle;
   uint32_t rt_pool_ways;
   uint32_t rt_pool_warn;
   uint64_t rt_pool_stamp;

   /* Held across a submit: dataset scene state is not per queue. */
   simple_mtx_t rt_submit_mtx;

   struct pvr_precomp_state precomp;

   /* Fragment invocation-counting prologues, by the shared holding the
    * counter address; struct pvr_fs_prologue *, built on first use.
    */
   struct {
      simple_mtx_t mtx;
      struct util_dynarray progs;
   } fs_prologues;

   /* Bytes of the emulated-geometry heap given to each command buffer; grows
    * when a completed command buffer is found to have needed more.
    */
   uint32_t tess_heap_size;

   /* Heaps of reset command buffers, reused unzeroed: fresh ones cost a
    * kernel clear and cache clean of every page.
    */
   simple_mtx_t tess_heap_pool_mtx;
   struct pvr_bo *tess_heap_pool[PVR_TESS_HEAP_POOL_MAX];
   uint32_t tess_heap_pool_count;
};

struct pvr_device_memory {
   struct vk_device_memory vk;
   struct pvr_winsys_bo *bo;
   /* This object's host mapping; the bo's map may belong to another import. */
   void *map;

   /* Whole-allocation GPU mapping that buffers bind into, made on first use. */
   simple_mtx_t vma_mtx;
   struct pvr_winsys_vma *vma;
   pvr_dev_addr_t dev_addr;
};

VkResult pvr_device_memory_host_map(struct pvr_device *device,
                                    struct pvr_device_memory *mem,
                                    uint8_t **map);
void pvr_device_memory_host_unmap(struct pvr_device *device,
                                  struct pvr_device_memory *mem);
void pvr_device_memory_host_sync(struct pvr_device *device,
                                 struct pvr_device_memory *mem,
                                 VkDeviceSize offset,
                                 VkDeviceSize size,
                                 bool to_cpu);

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_device_memory,
                               vk.base,
                               VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)

VK_DEFINE_HANDLE_CASTS(pvr_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

static inline struct pvr_device *vk_to_pvr_device(struct vk_device *device)
{
   return container_of(device, struct pvr_device, vk);
}

VkResult pvr_device_tile_buffer_ensure_cap(struct pvr_device *device,
                                           uint32_t capacity);

static inline void pvr_device_free_tile_buffer_state(struct pvr_device *device)
{
   for (uint32_t i = 0; i < device->tile_buffer_state.buffer_count; i++)
      pvr_bo_free(device, device->tile_buffer_state.buffers[i]);
}

VkResult pvr_bind_memory(struct pvr_device *device,
                         struct pvr_device_memory *mem,
                         VkDeviceSize offset,
                         VkDeviceSize size,
                         VkDeviceSize alignment,
                         struct pvr_winsys_vma **const vma_out,
                         pvr_dev_addr_t *const dev_addr_out);
void pvr_unbind_memory(struct pvr_device *device, struct pvr_winsys_vma *vma);

VkResult pvr_gpu_upload(struct pvr_device *device,
                        struct pvr_winsys_heap *heap,
                        const void *data,
                        size_t size,
                        uint64_t alignment,
                        struct pvr_suballoc_bo **const pvr_bo_out);
VkResult pvr_gpu_upload_pds(struct pvr_device *device,
                            const uint32_t *data,
                            uint32_t data_size_dwords,
                            uint32_t data_alignment,
                            const uint32_t *code,
                            uint32_t code_size_dwords,
                            uint32_t code_alignment,
                            uint64_t min_alignment,
                            struct pvr_pds_upload *const pds_upload_out);
VkResult pvr_gpu_upload_usc(struct pvr_device *device,
                            const void *code,
                            size_t code_size,
                            uint64_t code_alignment,
                            struct pvr_suballoc_bo **const pvr_bo_out);

/* As above, but from a command buffer arena when one is given. */
VkResult pvr_gpu_upload_pds_arena(struct pvr_device *device,
                                  struct pvr_bo_arena *arena,
                                  const uint32_t *data,
                                  uint32_t data_size_dwords,
                                  uint32_t data_alignment,
                                  const uint32_t *code,
                                  uint32_t code_size_dwords,
                                  uint32_t code_alignment,
                                  uint64_t min_alignment,
                                  struct pvr_pds_upload *const pds_upload_out);
VkResult pvr_gpu_upload_usc_arena(struct pvr_device *device,
                                  struct pvr_bo_arena *arena,
                                  const void *code,
                                  size_t code_size,
                                  uint64_t code_alignment,
                                  struct pvr_suballoc_bo **const pvr_bo_out);

void pvr_rstate_entry_add(struct pvr_device *device,
                          struct pvr_render_state *rstate);

void pvr_rstate_entry_remove(struct pvr_device *device,
                             const struct pvr_render_state *rstate);

void pvr_render_targets_fini(struct pvr_render_target *render_targets,
                             uint32_t render_targets_count);

static inline void
pvr_address_binding_report(struct pvr_device *device,
                           struct vk_object_base *object,
                           uint64_t base,
                           uint64_t size,
                           VkDeviceAddressBindingTypeEXT type)
{
   vk_address_binding_report(device->vk.physical->instance,
                             object ? object : &device->vk.base,
                             base,
                             size,
                             type);
}

#ifdef PVR_PER_ARCH

const struct pvr_pds_compute_variant *
PVR_PER_ARCH(pds_compute_variant_get)(struct pvr_device *device,
                                      unsigned writes);

#   define pvr_arch_pds_compute_variant_get \
      PVR_PER_ARCH(pds_compute_variant_get)

VkResult PVR_PER_ARCH(create_device)(struct pvr_physical_device *pdevice,
                                     const VkDeviceCreateInfo *pCreateInfo,
                                     const VkAllocationCallbacks *pAllocator,
                                     VkDevice *pDevice);

void PVR_PER_ARCH(destroy_device)(struct pvr_device *device,
                                  const VkAllocationCallbacks *pAllocator);

uint32_t PVR_PER_ARCH(calc_fscommon_size_and_tiles_in_flight)(
   const struct pvr_device_info *dev_info,
   const struct pvr_device_runtime_info *dev_runtime_info,
   uint32_t fs_common_size,
   uint32_t min_tiles_in_flight);

#   define pvr_arch_calc_fscommon_size_and_tiles_in_flight \
      PVR_PER_ARCH(calc_fscommon_size_and_tiles_in_flight)

#endif /* PVR_PER_ARCH */

void pvr_local_arena_init(struct pvr_local_arena *arena);
void pvr_local_arena_finish(struct pvr_device *device,
                            struct pvr_local_arena *arena);
VkResult pvr_local_arena_get(struct pvr_device *device,
                             struct pvr_local_arena *arena,
                             uint32_t block_size,
                             pvr_dev_addr_t *info_addr_out);

/* VK_KHR_maintenance6: a bind reports its own result when asked. */
static inline void pvr_set_bind_status(const void *pNext, VkResult result)
{
   const VkBindMemoryStatus *status =
      vk_find_struct_const(pNext, BIND_MEMORY_STATUS);

   if (status)
      *status->pResult = result;
}

#endif /* PVR_DEVICE_H */
