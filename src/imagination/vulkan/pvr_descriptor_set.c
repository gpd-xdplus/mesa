/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "pvr_descriptor_set.h"

#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hwdef/rogue_hw_utils.h"
#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_debug.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "pvr_sampler.h"
#include "pvr_types.h"
#include "util/compiler.h"
#include "util/list.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/vma.h"
#include "vk_alloc.h"
#include "vk_descriptor_update_template.h"
#include "vk_descriptors.h"
#include "vk_descriptor_set_layout.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"
#include "vulkan/util/vk_enum_to_str.h"

static bool
binding_has_immutable_samplers(const VkDescriptorSetLayoutBinding *binding)
{
   switch (binding->descriptorType) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return binding->pImmutableSamplers != NULL;

   default:
      return false;
   }
}

static bool
binding_has_dynamic_buffers(const VkDescriptorSetLayoutBinding *binding)
{
   return vk_descriptor_type_is_dynamic(binding->descriptorType);
}

static bool
binding_has_combined_image_samplers(const VkDescriptorSetLayoutBinding *binding)
{
   return binding->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
}

static unsigned pvr_descriptor_size(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return sizeof(struct pvr_buffer_descriptor);

   case VK_DESCRIPTOR_TYPE_SAMPLER:
      return sizeof(struct pvr_sampler_descriptor);

   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return sizeof(struct pvr_combined_image_sampler_descriptor);

   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return sizeof(struct pvr_image_descriptor);

   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      return 1u;

   /* Without its type list: room for any type a mutable binding can hold. */
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
      return MAX2(MAX3(sizeof(struct pvr_buffer_descriptor),
                       sizeof(struct pvr_sampler_descriptor),
                       sizeof(struct pvr_image_descriptor)),
                  sizeof(struct pvr_combined_image_sampler_descriptor));

   default:
      mesa_loge("Unsupported descriptor type %s.\n",
                vk_DescriptorType_to_str(type));
      UNREACHABLE("");
   }
}

static unsigned
pvr_mutable_descriptor_size(const VkMutableDescriptorTypeListEXT *list)
{
   unsigned size = 0;

   if (!list || !list->descriptorTypeCount)
      return pvr_descriptor_size(VK_DESCRIPTOR_TYPE_MUTABLE_EXT);

   for (uint32_t t = 0; t < list->descriptorTypeCount; ++t)
      size = MAX2(size, pvr_descriptor_size(list->pDescriptorTypes[t]));

   return size;
}

/* The type list of a mutable binding, by its index in pBindings. */
static const VkMutableDescriptorTypeListEXT *
pvr_mutable_type_list(const VkDescriptorSetLayoutCreateInfo *info,
                      uint32_t binding)
{
   const VkMutableDescriptorTypeCreateInfoEXT *mutable_info =
      vk_find_struct_const(info->pNext, MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT);

   if (!mutable_info)
      return NULL;

   for (uint32_t i = 0; i < info->bindingCount; ++i) {
      if (info->pBindings[i].binding == binding)
         return i < mutable_info->mutableDescriptorTypeListCount
                   ? &mutable_info->pMutableDescriptorTypeLists[i]
                   : NULL;
   }

   return NULL;
}

void pvr_rogue_descriptor_set_layout_write_embedded(
   struct pvr_device *device,
   const struct pvr_descriptor_set_layout *layout,
   void *map);

static void
pvr_descriptor_set_layout_destroy(struct vk_device *vk_device,
                                  struct vk_descriptor_set_layout *vk_layout)
{
   struct pvr_descriptor_set_layout *layout =
      vk_to_pvr_descriptor_set_layout(vk_layout);

   if (layout->embedded_bo)
      pvr_bo_suballoc_free(layout->embedded_bo);

   vk_descriptor_set_layout_destroy(vk_device, vk_layout);
}

VkResult pvr_CreateDescriptorSetLayout(
   VkDevice _device,
   const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkDescriptorSetLayout *pSetLayout)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   uint32_t binding_count = 0;
   uint32_t immutable_sampler_count = 0;
   uint32_t dynamic_buffer_count = 0;
   uint32_t descriptor_count = 0;
   VkResult result = VK_SUCCESS;
   struct vk_sorted_bindings *sorted;

   for (unsigned u = 0; u < pCreateInfo->bindingCount; ++u) {
      const VkDescriptorSetLayoutBinding *binding = &pCreateInfo->pBindings[u];

      descriptor_count += binding->descriptorCount;

      if (binding_has_immutable_samplers(binding))
         immutable_sampler_count += binding->descriptorCount;
      else if (binding_has_dynamic_buffers(binding))
         dynamic_buffer_count += binding->descriptorCount;
   }

   result = vk_create_sorted_bindings(&device->vk, pCreateInfo, pAllocator, &sorted);

   if (result != VK_SUCCESS)
      return vk_error(device, result);

   const VkDescriptorSetLayoutBinding *bindings = sorted->bindings;
   if (bindings)
      binding_count = bindings[pCreateInfo->bindingCount - 1].binding + 1;

   VK_MULTIALLOC(ma);
   VK_MULTIALLOC_DECL(&ma, struct pvr_descriptor_set_layout, layout, 1);
   VK_MULTIALLOC_DECL(&ma,
                      struct pvr_descriptor_set_layout_binding,
                      layout_bindings,
                      binding_count);
   VK_MULTIALLOC_DECL(&ma,
                      struct pvr_sampler *,
                      immutable_samplers,
                      immutable_sampler_count);

   if (!vk_descriptor_set_layout_multizalloc(&device->vk, &ma, pCreateInfo)) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto err_free_bindings;
   }

   layout->flags = pCreateInfo->flags;

   layout->descriptor_count = descriptor_count;
   layout->dynamic_buffer_count = dynamic_buffer_count;

   layout->binding_count = binding_count;
   layout->bindings = layout_bindings;

   layout->immutable_sampler_count = immutable_sampler_count;
   layout->immutable_samplers = immutable_samplers;

   unsigned dynamic_buffer_idx = 0;
   for (unsigned b = 0; b < pCreateInfo->bindingCount; ++b) {
      const VkDescriptorSetLayoutBinding *binding = &bindings[b];

      if (!binding->descriptorCount)
         continue;

      struct pvr_descriptor_set_layout_binding *layout_binding =
         &layout_bindings[binding->binding];

      layout_binding->stride =
         binding->descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT
            ? pvr_mutable_descriptor_size(
                 pvr_mutable_type_list(pCreateInfo, binding->binding))
            : pvr_descriptor_size(binding->descriptorType);

      layout_binding->plane_count = 1;
      if (binding_has_immutable_samplers(binding) &&
          binding_has_combined_image_samplers(binding)) {
         for (unsigned s = 0; s < binding->descriptorCount; ++s) {
            VK_FROM_HANDLE(pvr_sampler,
                           sampler,
                           binding->pImmutableSamplers[s]);
            layout_binding->plane_count =
               MAX2(layout_binding->plane_count, sampler->plane_count);
         }
      }
      layout_binding->stride *= layout_binding->plane_count;

      if (vk_descriptor_type_is_dynamic(binding->descriptorType)) {
         layout_binding->offset = ~0;
         layout_binding->dynamic_buffer_idx = dynamic_buffer_idx;

         dynamic_buffer_idx += binding->descriptorCount;
      } else {
         layout_binding->dynamic_buffer_idx = ~0;
         layout_binding->offset = layout->size;

         layout->size += binding->descriptorCount * layout_binding->stride;
      }

      layout_binding->type = binding->descriptorType;

      layout_binding->flags = sorted->flags[b];

      layout_binding->descriptor_count = binding->descriptorCount;
      layout_binding->stage_flags = binding->stageFlags;
      layout->stage_flags |= binding->stageFlags;

      if (binding_has_immutable_samplers(binding)) {
         layout_binding->immutable_sampler_count = binding->descriptorCount;
         layout_binding->immutable_samplers = immutable_samplers;
         immutable_samplers += binding->descriptorCount;

         for (unsigned s = 0; s < layout_binding->immutable_sampler_count;
              ++s) {
            VK_FROM_HANDLE(pvr_sampler,
                           sampler,
                           binding->pImmutableSamplers[s]);
            layout_binding->immutable_samplers[s] = sampler;
         }
      }
   }

   assert(dynamic_buffer_count == dynamic_buffer_idx);

   /* Everything shader compilation reads from the layout, for pipeline
    * cache keys.
    */
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, &layout->flags, sizeof(layout->flags));
   _mesa_blake3_update(&ctx, &layout->size, sizeof(layout->size));
   _mesa_blake3_update(&ctx,
                       &layout->dynamic_buffer_count,
                       sizeof(layout->dynamic_buffer_count));
   _mesa_blake3_update(&ctx, &layout->stage_flags, sizeof(layout->stage_flags));
   _mesa_blake3_update(&ctx, &layout->binding_count, sizeof(layout->binding_count));
   for (unsigned b = 0; b < layout->binding_count; ++b) {
      const struct pvr_descriptor_set_layout_binding *lb = &layout->bindings[b];
      const uint32_t fields[] = {
         lb->type,           lb->flags,  lb->stage_flags,
         lb->descriptor_count, lb->offset, lb->dynamic_buffer_idx,
         lb->stride,         lb->immutable_sampler_count,
      };
      _mesa_blake3_update(&ctx, fields, sizeof(fields));

      for (unsigned s = 0; s < lb->immutable_sampler_count; ++s) {
         const struct vk_ycbcr_conversion *conv =
            lb->immutable_samplers[s]->vk.ycbcr_conversion;
         const struct vk_ycbcr_conversion_state none = { 0 };
         const struct vk_ycbcr_conversion_state *state =
            conv ? &conv->state : &none;
         _mesa_blake3_update(&ctx, state, sizeof(*state));
      }
   }
   _mesa_blake3_final(&ctx, layout->vk.blake3);

   vk_destroy_sorted_bindings(&device->vk, pAllocator, sorted);

   layout->vk.destroy = pvr_descriptor_set_layout_destroy;

   /* Embedded samplers have no application memory: the layout holds it. */
   if (layout->flags &
       VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT &&
       layout->size) {
      result = pvr_bo_suballoc(&device->suballoc_general,
                               layout->size,
                               PVR_DESCRIPTOR_BUFFER_ALIGNMENT,
                               true,
                               &layout->embedded_bo);
      if (result != VK_SUCCESS) {
         vk_descriptor_set_layout_unref(&device->vk, &layout->vk);
         return vk_error(device, result);
      }

      enum pvr_device_arch arch = device->pdevice->dev_info.ident.arch;
      PVR_ARCH_DISPATCH(descriptor_set_layout_write_embedded,
                        arch,
                        device,
                        layout,
                        pvr_bo_suballoc_get_map_addr(layout->embedded_bo));
   }

   *pSetLayout = pvr_descriptor_set_layout_to_handle(layout);

   return VK_SUCCESS;

err_free_bindings:
   vk_destroy_sorted_bindings(&device->vk, pAllocator, sorted);

   return result;
}

VkResult pvr_CreateDescriptorPool(VkDevice _device,
                                  const VkDescriptorPoolCreateInfo *pCreateInfo,
                                  const VkAllocationCallbacks *pAllocator,
                                  VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   struct pvr_descriptor_pool *pool;
   uint64_t bo_size = 0;
   VkResult result;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);

   pool = vk_object_alloc(&device->vk,
                          pAllocator,
                          sizeof(*pool),
                          VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (!pool)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (pAllocator)
      pool->alloc = *pAllocator;
   else
      pool->alloc = device->vk.alloc;

   pool->flags = pCreateInfo->flags;

   list_inithead(&pool->desc_sets);

   if (pCreateInfo->maxSets > 0) {
      for (uint32_t i = 0; i < pCreateInfo->poolSizeCount; i++) {
         const VkDescriptorType type = pCreateInfo->pPoolSizes[i].type;
         const uint32_t descriptor_count =
            pCreateInfo->pPoolSizes[i].descriptorCount;

         if (vk_descriptor_type_is_dynamic(type))
            continue;

         bo_size += descriptor_count * pvr_descriptor_size(type);
      }
   }

   /* A shader reads a variable-count binding's whole declared range: keep
    * that inside the pool's memory (no binding exceeds 128 descriptors).
    */
   const uint64_t tail =
      128 * sizeof(struct pvr_combined_image_sampler_descriptor);

   /* Sets never written in full still read as zero, as null descriptors. */
   result = pvr_bo_suballoc(&device->suballoc_general,
                            bo_size + tail,
                            cache_line_size,
                            true,
                            &pool->pvr_bo);

   if (result != VK_SUCCESS)
      goto err_free_pool;

   pool->mapping = pvr_bo_suballoc_get_map_addr(pool->pvr_bo);
   assert(pool->mapping);

   util_vma_heap_init(&pool->heap, pool->pvr_bo->dev_addr.addr, bo_size);

   pvr_address_binding_report(device,
                              &pool->base,
                              pool->pvr_bo->dev_addr.addr,
                              pool->pvr_bo->size,
                              VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);

   *pDescriptorPool = pvr_descriptor_pool_to_handle(pool);

   return VK_SUCCESS;

err_free_pool:
   vk_object_free(&device->vk, pAllocator, pool);

   return result;
}

static VkResult pvr_pool_alloc(struct pvr_descriptor_pool *pool,
                               unsigned size,
                               pvr_dev_addr_t *dev_addr,
                               void **mapping)
{
   uint64_t _dev_addr = util_vma_heap_alloc(&pool->heap, size, 1);
   if (!_dev_addr)
      return VK_ERROR_OUT_OF_POOL_MEMORY;

   *mapping =
      (uint8_t *)pool->mapping + (_dev_addr - pool->pvr_bo->dev_addr.addr);

   *dev_addr = PVR_DEV_ADDR(_dev_addr);

   return VK_SUCCESS;
}

static void pvr_pool_free(struct pvr_descriptor_pool *pool,
                          pvr_dev_addr_t *dev_addr,
                          unsigned size)
{
   util_vma_heap_free(&pool->heap, dev_addr->addr, size);
}

static void pvr_free_descriptor_set(struct pvr_device *device,
                                    struct pvr_descriptor_pool *pool,
                                    struct pvr_descriptor_set *set)
{
   list_del(&set->link);
   vk_descriptor_set_layout_unref(&device->vk, &set->layout->vk);
   if (set->dev_size > 0) {
      pvr_address_binding_report(device,
                                 &set->base,
                                 set->dev_addr.addr,
                                 set->dev_size,
                                 VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);
      pvr_pool_free(pool, &set->dev_addr, set->dev_size);
   }
   vk_object_free(&device->vk, &pool->alloc, set);
}

void pvr_DestroyDescriptorPool(VkDevice _device,
                               VkDescriptorPool _pool,
                               const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_descriptor_pool, pool, _pool);

   if (!pool)
      return;

   list_for_each_entry_safe (struct pvr_descriptor_set,
                             set,
                             &pool->desc_sets,
                             link) {
      pvr_free_descriptor_set(device, pool, set);
   }

   pvr_address_binding_report(device,
                              &pool->base,
                              pool->pvr_bo->dev_addr.addr,
                              pool->pvr_bo->size,
                              VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);

   util_vma_heap_finish(&pool->heap);
   pvr_bo_suballoc_free(pool->pvr_bo);

   vk_object_free(&device->vk, pAllocator, pool);
}

VkResult pvr_ResetDescriptorPool(VkDevice _device,
                                 VkDescriptorPool descriptorPool,
                                 VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(pvr_descriptor_pool, pool, descriptorPool);
   VK_FROM_HANDLE(pvr_device, device, _device);

   list_for_each_entry_safe (struct pvr_descriptor_set,
                             set,
                             &pool->desc_sets,
                             link) {
      pvr_free_descriptor_set(device, pool, set);
   }

   return VK_SUCCESS;
}

#define PER_ARCH_FUNCS(arch)                                  \
   void pvr_##arch##_descriptor_set_write_immutable_samplers( \
      struct pvr_descriptor_set_layout *layout,               \
      struct pvr_descriptor_set *set)

PER_ARCH_FUNCS(rogue);

static VkResult
pvr_descriptor_set_create(struct pvr_device *device,
                          struct pvr_descriptor_pool *pool,
                          struct pvr_descriptor_set_layout *layout,
                          const uint32_t *variable_count,
                          struct pvr_descriptor_set **const descriptor_set_out)
{
   struct pvr_descriptor_set *set;
   unsigned set_alloc_size;
   VkResult result;

   *descriptor_set_out = NULL;

   set_alloc_size = sizeof(*set);
   set_alloc_size +=
      layout->dynamic_buffer_count * sizeof(*set->dynamic_buffers);
   set_alloc_size += layout->size;

   set = vk_object_zalloc(&device->vk,
                          &pool->alloc,
                          set_alloc_size,
                          VK_OBJECT_TYPE_DESCRIPTOR_SET);
   if (!set)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   set->size = layout->size;
   set->dev_size = layout->size;
   set->host = &set->dynamic_buffers[layout->dynamic_buffer_count];

   /* Only the last binding can be variable; the pool's tail padding covers
    * the shader reading the whole declared range.
    */
   if (variable_count && layout->binding_count) {
      const struct pvr_descriptor_set_layout_binding *last =
         &layout->bindings[layout->binding_count - 1];

      if ((last->flags &
           VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) &&
          last->dynamic_buffer_idx == ~0 &&
          *variable_count < last->descriptor_count) {
         set->dev_size -=
            (last->descriptor_count - *variable_count) * last->stride;
      }
   }

   if (set->dev_size > 0) {
      result =
         pvr_pool_alloc(pool, set->dev_size, &set->dev_addr, &set->mapping);
      if (result != VK_SUCCESS)
         goto err_free_descriptor_set;
   }

   vk_descriptor_set_layout_ref(&layout->vk);
   set->layout = layout;
   set->pool = pool;

   list_addtail(&set->link, &pool->desc_sets);

   /* Setup immutable samplers. */
   enum pvr_device_arch arch = device->pdevice->dev_info.ident.arch;
   PVR_ARCH_DISPATCH(descriptor_set_write_immutable_samplers, arch, layout, set);

   if (set->dev_size > 0) {
      pvr_address_binding_report(device,
                                 &set->base,
                                 set->dev_addr.addr,
                                 set->dev_size,
                                 VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);
   }

   *descriptor_set_out = set;

   return VK_SUCCESS;

err_free_descriptor_set:
   vk_object_free(&device->vk, &pool->alloc, set);

   return result;
}

VkResult
pvr_AllocateDescriptorSets(VkDevice _device,
                           const VkDescriptorSetAllocateInfo *pAllocateInfo,
                           VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(pvr_descriptor_pool, pool, pAllocateInfo->descriptorPool);
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result;
   uint32_t i;

   const VkDescriptorSetVariableDescriptorCountAllocateInfo *variable_info =
      vk_find_struct_const(
         pAllocateInfo->pNext,
         DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO);

   for (i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(pvr_descriptor_set_layout,
                     layout,
                     pAllocateInfo->pSetLayouts[i]);
      struct pvr_descriptor_set *set;
      const uint32_t *variable_count =
         variable_info && i < variable_info->descriptorSetCount
            ? &variable_info->pDescriptorCounts[i]
            : NULL;

      result =
         pvr_descriptor_set_create(device, pool, layout, variable_count, &set);
      if (result != VK_SUCCESS)
         goto err_free_descriptor_sets;

      pDescriptorSets[i] = pvr_descriptor_set_to_handle(set);
   }

   return VK_SUCCESS;

err_free_descriptor_sets:
   pvr_FreeDescriptorSets(_device,
                          pAllocateInfo->descriptorPool,
                          i,
                          pDescriptorSets);

   for (i = 0; i < pAllocateInfo->descriptorSetCount; i++)
      pDescriptorSets[i] = VK_NULL_HANDLE;

   return result;
}

VkResult pvr_FreeDescriptorSets(VkDevice _device,
                                VkDescriptorPool descriptorPool,
                                uint32_t count,
                                const VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(pvr_descriptor_pool, pool, descriptorPool);
   VK_FROM_HANDLE(pvr_device, device, _device);

   for (uint32_t i = 0; i < count; i++) {
      struct pvr_descriptor_set *set;

      if (!pDescriptorSets[i])
         continue;

      set = pvr_descriptor_set_from_handle(pDescriptorSets[i]);
      pvr_free_descriptor_set(device, pool, set);
   }

   return VK_SUCCESS;
}

void pvr_GetDescriptorSetLayoutSupport(
   VkDevice _device,
   const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
   VkDescriptorSetLayoutSupport *pSupport)
{
   const VkDescriptorSetLayoutBindingFlagsCreateInfo *binding_flags =
      vk_find_struct_const(pCreateInfo->pNext,
                           DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
   VkDescriptorSetVariableDescriptorCountLayoutSupport *variable_count =
      vk_find_struct(pSupport->pNext,
                     DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT);
   const VkDescriptorSetLayoutBinding *variable_binding = NULL;
   uint32_t descriptor_count = 0;
   uint32_t fixed_count = 0;

   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *binding = &pCreateInfo->pBindings[i];

      descriptor_count += binding->descriptorCount;

      if (binding_flags && i < binding_flags->bindingCount &&
          (binding_flags->pBindingFlags[i] &
           VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT))
         variable_binding = binding;
      else
         fixed_count += binding->descriptorCount;
   }

   pSupport->supported = descriptor_count <= PVR_MAX_DESCRIPTORS_PER_SET;

   if (!variable_count)
      return;

   /* What the variable binding may hold beside the other bindings. */
   variable_count->maxVariableDescriptorCount = 0;
   if (variable_binding && fixed_count <= PVR_MAX_DESCRIPTORS_PER_SET) {
      uint32_t count = PVR_MAX_DESCRIPTORS_PER_SET - fixed_count;

      /* An inline uniform block counts bytes, in multiples of four. */
      if (variable_binding->descriptorType ==
          VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
         count = MIN2(count, PVR_MAX_INLINE_UNIFORM_BLOCK_SIZE) & ~3U;

      variable_count->maxVariableDescriptorCount = count;
   }
}

void pvr_GetDescriptorSetLayoutSizeEXT(VkDevice _device,
                                       VkDescriptorSetLayout _layout,
                                       VkDeviceSize *pLayoutSizeInBytes)
{
   VK_FROM_HANDLE(pvr_descriptor_set_layout, layout, _layout);

   *pLayoutSizeInBytes = layout->size;
}

void pvr_GetDescriptorSetLayoutBindingOffsetEXT(VkDevice _device,
                                                VkDescriptorSetLayout _layout,
                                                uint32_t binding,
                                                VkDeviceSize *pOffset)
{
   VK_FROM_HANDLE(pvr_descriptor_set_layout, layout, _layout);

   assert(binding < layout->binding_count);
   *pOffset = layout->bindings[binding].offset;
}

/* Buffer and image descriptors hold addresses inside capture-replay memory,
 * which replays at its address; a sampler's own state is its border entries.
 */
VkResult pvr_GetBufferOpaqueCaptureDescriptorDataEXT(
   VkDevice _device,
   const VkBufferCaptureDescriptorDataInfoEXT *pInfo,
   void *pData)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, pInfo->buffer);
   uint64_t addr = buffer->sparse ? buffer->dev_addr.addr : 0;

   memcpy(pData, &addr, sizeof(addr));
   return VK_SUCCESS;
}

VkResult pvr_GetImageOpaqueCaptureDescriptorDataEXT(
   VkDevice _device,
   const VkImageCaptureDescriptorDataInfoEXT *pInfo,
   void *pData)
{
   return VK_SUCCESS;
}

VkResult pvr_GetImageViewOpaqueCaptureDescriptorDataEXT(
   VkDevice _device,
   const VkImageViewCaptureDescriptorDataInfoEXT *pInfo,
   void *pData)
{
   return VK_SUCCESS;
}

VkResult pvr_GetSamplerOpaqueCaptureDescriptorDataEXT(
   VkDevice _device,
   const VkSamplerCaptureDescriptorDataInfoEXT *pInfo,
   void *pData)
{
   VK_FROM_HANDLE(pvr_sampler, sampler, pInfo->sampler);
   const uint32_t data[2] = {
      sampler->border_color_table_index,
      sampler->border0_table_index,
   };

   memcpy(pData, data, sizeof(data));
   return VK_SUCCESS;
}
