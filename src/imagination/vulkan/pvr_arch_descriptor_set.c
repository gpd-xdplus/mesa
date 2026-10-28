/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include <c99_alloca.h>
#include "pvr_descriptor_set.h"

#include "vk_descriptor_update_template.h"
#include "vk_log.h"
#include "vk_util.h"

#include "pvr_border.h"
#include "pvr_buffer.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "pvr_sampler.h"

/* Writes one descriptor to the set's host copy and its GPU memory. */
static void
desc_put(const struct pvr_descriptor_set *set,
         unsigned offset,
         const void *src,
         size_t size)
{
   void *host = (uint8_t *)set->host + offset;

   if (src)
      memcpy(host, src, size);
   else
      memset(host, 0, size);

   if (set->mapping != set->host)
      memcpy((uint8_t *)set->mapping + offset, host, size);
}

static struct pvr_buffer_descriptor
pvr_null_ubo_descriptor(const struct pvr_descriptor_set *set)
{
   const struct pvr_device *device =
      container_of(set->base.device, const struct pvr_device, vk);

   return (struct pvr_buffer_descriptor){
      .addr = device->null_state.zero_bo->vma->dev_addr.addr,
      .size = 0,
   };
}

static void
write_buffer(const struct pvr_descriptor_set *set,
             const VkDescriptorBufferInfo *buffer_info,
             const struct pvr_descriptor_set_layout_binding *binding,
             VkDescriptorType type,
             uint32_t elem)
{
   const unsigned desc_offset = binding->offset + (elem * binding->stride);

   if (buffer_info->buffer == VK_NULL_HANDLE) {
      if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
         /* Uniform loads read zeros from the zero page without a null test;
          * it covers the uniform buffer range limit. The size stays 0.
          */
         const struct pvr_buffer_descriptor null_desc =
            pvr_null_ubo_descriptor(set);

         desc_put(set, desc_offset, &null_desc, sizeof(null_desc));
      } else {
         desc_put(set, desc_offset, NULL, sizeof(struct pvr_buffer_descriptor));
      }
      return;
   }

   VK_FROM_HANDLE(pvr_buffer, buffer, buffer_info->buffer);

   const pvr_dev_addr_t buffer_addr =
      PVR_DEV_ADDR_OFFSET(buffer->dev_addr, buffer_info->offset);

   UNUSED uint32_t range =
      vk_buffer_range(&buffer->vk, buffer_info->offset, buffer_info->range);

   const struct pvr_buffer_descriptor buffer_desc = {
      .addr = buffer_addr.addr,
      .size = range,
   };

   desc_put(set, desc_offset, &buffer_desc, sizeof(buffer_desc));
}

static void
write_dynamic_buffer(struct pvr_descriptor_set *set,
                     const VkDescriptorBufferInfo *buffer_info,
                     const struct pvr_descriptor_set_layout_binding *binding,
                     uint32_t elem)
{
   assert(binding->dynamic_buffer_idx != ~0);
   const unsigned desc_offset = binding->dynamic_buffer_idx + elem;
   struct pvr_buffer_descriptor *desc_mapping =
      &set->dynamic_buffers[desc_offset];

   if (buffer_info->buffer == VK_NULL_HANDLE) {
      if (binding->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)
         *desc_mapping = pvr_null_ubo_descriptor(set);
      else
         memset(desc_mapping, 0, sizeof(*desc_mapping));
      return;
   }

   VK_FROM_HANDLE(pvr_buffer, buffer, buffer_info->buffer);

   const pvr_dev_addr_t buffer_addr =
      PVR_DEV_ADDR_OFFSET(buffer->dev_addr, buffer_info->offset);

   UNUSED uint32_t range =
      vk_buffer_range(&buffer->vk, buffer_info->offset, buffer_info->range);

   desc_mapping->addr = buffer_addr.addr;
   desc_mapping->size = range;
}

static void
write_sampler(const struct pvr_descriptor_set *set,
              const VkDescriptorImageInfo *image_info,
              const struct pvr_descriptor_set_layout_binding *binding,
              uint32_t elem)
{
   const unsigned desc_offset = binding->offset + (elem * binding->stride);
   struct pvr_sampler *sampler;

   if (binding->immutable_sampler_count) {
      sampler = binding->immutable_samplers[elem];
   } else {
      assert(image_info);
      VK_FROM_HANDLE(pvr_sampler, info_sampler, image_info->sampler);
      sampler = info_sampler;
   }

   pvr_arch_sampler_ensure_entry(
      container_of(set->base.device, struct pvr_device, vk),
      sampler);

   struct pvr_sampler_descriptor sampler_desc = sampler->descriptor;
   desc_put(set, desc_offset, &sampler_desc, sizeof(sampler_desc));
}

static void
write_image_sampler_plane(const struct pvr_descriptor_set *set,
                          const VkDescriptorImageInfo *image_info,
                          struct pvr_sampler *sampler,
                          unsigned plane,
                          unsigned desc_offset)
{
   struct pvr_combined_image_sampler_descriptor image_sampler_desc = { 0 };

   {
      VK_FROM_HANDLE(pvr_image_view, view, image_info->imageView);
      struct pvr_device *const device =
         container_of(set->base.device, struct pvr_device, vk);
      const VkFormat view_format = view && !view->plane_count
                                      ? view->vk.view_format
                                      : VK_FORMAT_UNDEFINED;

      sampler = pvr_arch_sampler_for_view(device, sampler, view_format);
   }

   image_sampler_desc.sampler = plane && sampler->plane_count > 1
                                   ? sampler->chroma_descriptor
                                   : sampler->descriptor;

   if (image_info->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(pvr_image_view, image_view, image_info->imageView);
      image_sampler_desc.image =
         image_view->plane_count
            ? image_view->plane_state[MIN2(plane, image_view->plane_count - 1)]
            : image_view->image_state[PVR_TEXTURE_STATE_SAMPLE];

      bool sampler_words_present = false;
      for (unsigned i = 0; i < ROGUE_NUM_TEXSTATE_SAMPLER_WORDS; i++) {
         if (image_view->sampler_words[i]) {
            sampler_words_present = true;
            break;
         }
      }

      if (sampler_words_present) {
         for (unsigned i = 0; i < ROGUE_NUM_TEXSTATE_SAMPLER_WORDS; i++) {
            image_sampler_desc.sampler.words[i] |= image_view->sampler_words[i];
            image_sampler_desc.sampler.gather_words[i] |=
               image_view->sampler_words[i];
            image_sampler_desc.sampler.border0_words[i] |=
               image_view->sampler_words[i];
            image_sampler_desc.sampler.border0_gather_words[i] |=
               image_view->sampler_words[i];
            image_sampler_desc.sampler.lod0_words[i] |=
               image_view->sampler_words[i];
            image_sampler_desc.sampler.fetch0_words[i] |=
               image_view->sampler_words[i];
            image_sampler_desc.sampler.fetch_words[i] |=
               image_view->sampler_words[i];
         }
      }

      /* Opaque black reads its alpha from another channel in this view. */
      if (image_view->border_alt && !sampler->vk.ycbcr_conversion &&
          sampler->border_alt_table_index != sampler->border_color_table_index) {
         const uint64_t mask = BITFIELD64_RANGE(50, 6);
         const uint64_t index = (uint64_t)sampler->border_alt_table_index << 50;
         uint64_t *const word0[] = {
            &image_sampler_desc.sampler.words[0],
            &image_sampler_desc.sampler.gather_words[0],
            &image_sampler_desc.sampler.lod0_words[0],
            &image_sampler_desc.sampler.fetch0_words[0],
            &image_sampler_desc.sampler.fetch_words[0],
         };
         for (unsigned i = 0; i < ARRAY_SIZE(word0); i++)
            *word0[i] = (*word0[i] & ~mask) | index;
      }
   } else {
      /* Samples need no null check: they read zeros through this state. */
      const struct pvr_device *device =
         container_of(set->base.device, struct pvr_device, vk);
      image_sampler_desc.image = device->null_state.null_image;
   }

   desc_put(set, desc_offset, &image_sampler_desc, sizeof(image_sampler_desc));
}

static void
write_image_sampler(const struct pvr_descriptor_set *set,
                    const VkDescriptorImageInfo *image_info,
                    const struct pvr_descriptor_set_layout_binding *binding,
                    uint32_t elem)
{
   const unsigned desc_offset = binding->offset + (elem * binding->stride);

   struct pvr_sampler *sampler;
   if (binding->immutable_sampler_count) {
      sampler = binding->immutable_samplers[elem];
   } else {
      VK_FROM_HANDLE(pvr_sampler, info_sampler, image_info->sampler);
      sampler = info_sampler;
   }

   for (unsigned p = 0; p < MAX2(binding->plane_count, 1); p++) {
      write_image_sampler_plane(
         set,
         image_info,
         sampler,
         p,
         desc_offset +
            p * sizeof(struct pvr_combined_image_sampler_descriptor));
   }
}

static void
write_input_attachment(const struct pvr_descriptor_set *set,
                       const VkDescriptorImageInfo *image_info,
                       const struct pvr_descriptor_set_layout_binding *binding,
                       uint32_t elem)
{
   const unsigned desc_offset = binding->offset + (elem * binding->stride);

   if (image_info->imageView == VK_NULL_HANDLE) {
      desc_put(set, desc_offset, NULL, sizeof(struct pvr_image_descriptor));
      return;
   }

   VK_FROM_HANDLE(pvr_image_view, image_view, image_info->imageView);

   struct pvr_image_descriptor image_desc =
      image_view->image_state[PVR_TEXTURE_STATE_ATTACHMENT];

   desc_put(set, desc_offset, &image_desc, sizeof(image_desc));
}

static void
write_sampled_image(const struct pvr_descriptor_set *set,
                    const VkDescriptorImageInfo *image_info,
                    const struct pvr_descriptor_set_layout_binding *binding,
                    uint32_t elem,
                    const struct pvr_device_info *dev_info)
{
   const unsigned desc_offset = binding->offset + (elem * binding->stride);

   if (image_info->imageView == VK_NULL_HANDLE) {
      const struct pvr_device *device =
         container_of(set->base.device, struct pvr_device, vk);
      desc_put(set, desc_offset, &device->null_state.null_image,
               sizeof(struct pvr_image_descriptor));
      return;
   }

   VK_FROM_HANDLE(pvr_image_view, image_view, image_info->imageView);

   struct pvr_image_descriptor sampled_image_desc =
      image_view->image_state[PVR_TEXTURE_STATE_SAMPLE];

   /* YCbCr must use combined image smapler */
   assert(!image_view->sampler_words[0] && !image_view->sampler_words[1]);

   desc_put(set, desc_offset, &sampled_image_desc, sizeof(sampled_image_desc));
}

static void
write_storage_image(const struct pvr_descriptor_set *set,
                    const VkDescriptorImageInfo *image_info,
                    const struct pvr_descriptor_set_layout_binding *binding,
                    uint32_t elem,
                    const struct pvr_device_info *dev_info)
{
   const unsigned desc_offset = binding->offset + (elem * binding->stride);

   if (image_info->imageView == VK_NULL_HANDLE) {
      desc_put(set, desc_offset, NULL, sizeof(struct pvr_image_descriptor));
      return;
   }

   VK_FROM_HANDLE(pvr_image_view, image_view, image_info->imageView);

   bool is_cube = image_view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
                  image_view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;

   struct pvr_image_descriptor storage_image_desc =
      image_view->image_state[is_cube ? PVR_TEXTURE_STATE_STORAGE
                                      : PVR_TEXTURE_STATE_SAMPLE];

   if (!PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)) {
      struct ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1 word1;
      ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_unpack(&storage_image_desc.words[1],
                                               &word1);

      word1.index_lookup = true;
      ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_pack(&storage_image_desc.words[1],
                                             &word1);
   }

   desc_put(set, desc_offset, &storage_image_desc, sizeof(storage_image_desc));
}

static void
write_buffer_view(const struct pvr_descriptor_set *set,
                  const VkBufferView _buffer_view,
                  const struct pvr_descriptor_set_layout_binding *binding,
                  uint32_t elem,
                  bool is_texel_buffer,
                  const struct pvr_device_info *dev_info)
{
   const unsigned desc_offset = binding->offset + (elem * binding->stride);

   if (_buffer_view == VK_NULL_HANDLE) {
      desc_put(set, desc_offset, NULL, sizeof(struct pvr_image_descriptor));
      return;
   }

   VK_FROM_HANDLE(pvr_buffer_view, buffer_view, _buffer_view);
   struct pvr_image_descriptor buffer_view_state = buffer_view->image_state;

   if (is_texel_buffer &&
       !PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)) {
      struct ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1 word1;
      ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_unpack(&buffer_view_state.words[1],
                                               &word1);

      word1.index_lookup = true;
      ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_pack(&buffer_view_state.words[1],
                                             &word1);
   }

   desc_put(set, desc_offset, &buffer_view_state, sizeof(buffer_view_state));
}

static void write_inline_uniform_block(
   const struct pvr_descriptor_set *set,
   const VkWriteDescriptorSetInlineUniformBlock *write_iub,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem)
{
   assert(binding->stride == 1);
   const unsigned desc_offset = binding->offset + (elem * binding->stride);

   desc_put(set, desc_offset, write_iub->pData, write_iub->dataSize);
}

void PVR_PER_ARCH(descriptor_set_write_immutable_samplers)(
   struct pvr_descriptor_set_layout *layout,
   struct pvr_descriptor_set *set)
{
   for (unsigned u = 0; u < layout->binding_count; ++u) {
      const struct pvr_descriptor_set_layout_binding *binding =
         &layout->bindings[u];

      if (binding->type == VK_DESCRIPTOR_TYPE_SAMPLER &&
          binding->immutable_samplers) {
         for (uint32_t j = 0; j < binding->descriptor_count; j++) {
            write_sampler(set, NULL, binding, j);
         }
      }
   }
}

void PVR_PER_ARCH(UpdateDescriptorSets)(
   VkDevice _device,
   uint32_t descriptorWriteCount,
   const VkWriteDescriptorSet *pDescriptorWrites,
   uint32_t descriptorCopyCount,
   const VkCopyDescriptorSet *pDescriptorCopies)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;

   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[i];
      VK_FROM_HANDLE(pvr_descriptor_set, set, write->dstSet);
      const struct pvr_descriptor_set_layout *layout = set->layout;
      const struct pvr_descriptor_set_layout_binding *binding;

      assert(write->dstBinding < layout->binding_count);
      binding = &layout->bindings[write->dstBinding];

      const VkWriteDescriptorSetInlineUniformBlock *write_iub = NULL;
      vk_foreach_struct_const (sType, ext, write->pNext) {
         switch (sType) {
         case VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK:
            write_iub = (const VkWriteDescriptorSetInlineUniformBlock *)ext;
            continue;

         default:
            break;
         }

         vk_debug_ignored_stype(sType);
      }

      if (!binding->stage_flags)
         continue;

      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_buffer(set,
                         &write->pBufferInfo[j],
                         binding,
                      write->descriptorType,
                         write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_dynamic_buffer(set,
                                 &write->pBufferInfo[j],
                                 binding,
                                 write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_sampler(set,
                          &write->pImageInfo[j],
                          binding,
                          write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_image_sampler(set,
                                &write->pImageInfo[j],
                                binding,
                                write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_sampled_image(set,
                                &write->pImageInfo[j],
                                binding,
                                write->dstArrayElement + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_storage_image(set,
                                &write->pImageInfo[j],
                                binding,
                                write->dstArrayElement + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_buffer_view(set,
                              write->pTexelBufferView[j],
                              binding,
                              write->dstArrayElement + j,
                              write->descriptorType ==
                                 VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                              dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_input_attachment(set,
                                   &write->pImageInfo[j],
                                   binding,
                                   write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
         assert(write_iub);
         write_inline_uniform_block(set,
                                    write_iub,
                                    binding,
                                    write->dstArrayElement);
         break;

      default:
         UNREACHABLE("");
      }
   }

   for (uint32_t i = 0; i < descriptorCopyCount; i++) {
      const VkCopyDescriptorSet *copy = &pDescriptorCopies[i];
      VK_FROM_HANDLE(pvr_descriptor_set, src_set, copy->srcSet);
      VK_FROM_HANDLE(pvr_descriptor_set, dst_set, copy->dstSet);

      const struct pvr_descriptor_set_layout *src_layout = src_set->layout;
      const struct pvr_descriptor_set_layout *dst_layout = dst_set->layout;
      const struct pvr_descriptor_set_layout_binding *src_binding;
      const struct pvr_descriptor_set_layout_binding *dst_binding;

      assert(copy->srcBinding < src_layout->binding_count);
      assert(copy->dstBinding < dst_layout->binding_count);
      src_binding = &src_layout->bindings[copy->srcBinding];
      dst_binding = &dst_layout->bindings[copy->dstBinding];

      vk_foreach_struct_const (sType, ext, copy->pNext) {
         vk_debug_ignored_stype(sType);
      }

      assert(src_binding->stage_flags == dst_binding->stage_flags);
      if (!src_binding->stage_flags)
         continue;

      /* A mutable binding is as wide as its widest type; what is copied is
       * the narrower of the two.
       */
      const unsigned copy_size = MIN2(src_binding->stride, dst_binding->stride);

      if (vk_descriptor_type_is_dynamic(src_binding->type)) {
         const unsigned src_desc_offset =
            src_binding->dynamic_buffer_idx + copy->srcArrayElement;
         const unsigned dst_desc_offset =
            dst_binding->dynamic_buffer_idx + copy->dstArrayElement;

         memcpy(&dst_set->dynamic_buffers[dst_desc_offset],
                &src_set->dynamic_buffers[src_desc_offset],
                sizeof(*src_set->dynamic_buffers) * copy->descriptorCount);

         continue;
      }

      if (copy_size > 0) {
         for (uint32_t j = 0; j < copy->descriptorCount; j++) {
            const unsigned src_desc_offset =
               src_binding->offset +
               ((copy->srcArrayElement + j) * src_binding->stride);
            const void *src_desc =
               (uint8_t *)src_set->host + src_desc_offset;

            const unsigned dst_desc_offset =
               dst_binding->offset +
               ((copy->dstArrayElement + j) * dst_binding->stride);

            desc_put(dst_set, dst_desc_offset, src_desc, copy_size);
         }
      }
   }
}

void PVR_PER_ARCH(UpdateDescriptorSetWithTemplate)(
   VkDevice _device,
   VkDescriptorSet descriptorSet,
   VkDescriptorUpdateTemplate descriptorUpdateTemplate,
   const void *pData)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(vk_descriptor_update_template,
                  template,
                  descriptorUpdateTemplate);
   VK_FROM_HANDLE(pvr_descriptor_set, set, descriptorSet);

   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;

   assert(template->type !=
          VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS);

   for (uint32_t i = 0; i < template->entry_count; i++) {
      const struct vk_descriptor_template_entry *entry = &template->entries[i];
      const struct pvr_descriptor_set_layout_binding *layout_binding =
         &set->layout->bindings[entry->binding];
      uint8_t *data = (uint8_t *)pData + entry->offset;

      switch (entry->type) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorBufferInfo *info =
               (const VkDescriptorBufferInfo *)(data + j * entry->stride);

            write_buffer(set,
                         info,
                         layout_binding,
                         entry->type,
                         entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorBufferInfo *info =
               (const VkDescriptorBufferInfo *)(data + j * entry->stride);

            write_dynamic_buffer(set,
                                 info,
                                 layout_binding,
                                 entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_sampler(set, info, layout_binding, entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_image_sampler(set,
                                info,
                                layout_binding,
                                entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_sampled_image(set,
                                info,
                                layout_binding,
                                entry->array_element + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_storage_image(set,
                                info,
                                layout_binding,
                                entry->array_element + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkBufferView *bview =
               (const VkBufferView *)(data + j * entry->stride);

            write_buffer_view(set,
                              *bview,
                              layout_binding,
                              entry->array_element + j,
                              entry->type ==
                                 VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                              dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_input_attachment(set,
                                   info,
                                   layout_binding,
                                   entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
         write_inline_uniform_block(
            set,
            &(const VkWriteDescriptorSetInlineUniformBlock){
               .pData = data,
               .dataSize = entry->array_count,
            },
            layout_binding,
            entry->array_element);
         break;

      default:
         UNREACHABLE("Unknown descriptor type");
      }
   }
}

void PVR_PER_ARCH(push_descriptor_set_update)(
   struct pvr_push_descriptor_set *push_set,
   struct pvr_descriptor_set_layout *layout,
   uint32_t descriptorWriteCount,
   const VkWriteDescriptorSet *pDescriptorWrites,
   struct pvr_device *device)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   push_set->layout = layout;
   size_t set_size = sizeof(struct pvr_descriptor_set) + sizeof(struct pvr_buffer_descriptor);
   struct pvr_descriptor_set *set = (struct pvr_descriptor_set *)alloca(set_size);

   memset(set, 0, set_size);
   set->layout = layout;
   set->size = layout->size;
   set->base.device = &device->vk;
   set->mapping = push_set->data;
   /* The pushed data is the host copy itself. */
   set->host = push_set->data;

   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[i];
      const struct pvr_descriptor_set_layout_binding *binding;

      assert(write->dstBinding < layout->binding_count);
      binding = &layout->bindings[write->dstBinding];

      vk_foreach_struct_const (sType, ext, write->pNext) {
         vk_debug_ignored_stype(sType);
      }

      if (!binding->stage_flags)
         continue;

      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_buffer(set,
                         &write->pBufferInfo[j],
                         binding,
                         write->descriptorType,
                         write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_dynamic_buffer(set,
                                 &write->pBufferInfo[j],
                                 binding,
                                 write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_sampler(set,
                          &write->pImageInfo[j],
                          binding,
                          write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_image_sampler(set,
                                &write->pImageInfo[j],
                                binding,
                                write->dstArrayElement + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_sampled_image(set,
                                &write->pImageInfo[j],
                                binding,
                                write->dstArrayElement + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_storage_image(set,
                                &write->pImageInfo[j],
                                binding,
                                write->dstArrayElement + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_buffer_view(set,
                              write->pTexelBufferView[j],
                              binding,
                              write->dstArrayElement + j,
                              write->descriptorType ==
                                 VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                              dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            write_input_attachment(set,
                                   &write->pImageInfo[j],
                                   binding,
                                   write->dstArrayElement + j);
         }
         break;

      default:
         UNREACHABLE("Unknown descriptor type");
      }
   }
}

void PVR_PER_ARCH(push_descriptor_set_update_template)(
   struct pvr_push_descriptor_set *push_set,
   struct pvr_descriptor_set_layout *layout,
   const VkPushDescriptorSetWithTemplateInfoKHR *info,
   struct pvr_device *device)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const void *pData = info->pData;
   VK_FROM_HANDLE(vk_descriptor_update_template,
                  template,
                  info->descriptorUpdateTemplate);

   push_set->layout = layout;
   size_t set_size = sizeof(struct pvr_descriptor_set) + sizeof(struct pvr_buffer_descriptor);
   struct pvr_descriptor_set *set = (struct pvr_descriptor_set *)alloca(set_size);

   memset(set, 0, set_size);
   set->layout = layout;
   set->size = layout->size;
   set->base.device = &device->vk;
   set->mapping = push_set->data;
   /* The pushed data is the host copy itself. */
   set->host = push_set->data;

   for (uint32_t i = 0; i < template->entry_count; i++) {
      const struct vk_descriptor_template_entry *entry = &template->entries[i];
      const struct pvr_descriptor_set_layout_binding *layout_binding =
         &set->layout->bindings[entry->binding];
      uint8_t *data = (uint8_t *)pData + entry->offset;

      switch (entry->type) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorBufferInfo *info =
               (const VkDescriptorBufferInfo *)(data + j * entry->stride);

            write_buffer(set,
                         info,
                         layout_binding,
                         entry->type,
                         entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorBufferInfo *info =
               (const VkDescriptorBufferInfo *)(data + j * entry->stride);

            write_dynamic_buffer(set,
                                 info,
                                 layout_binding,
                                 entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_sampler(set, info, layout_binding, entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_image_sampler(set,
                                info,
                                layout_binding,
                                entry->array_element + j);
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_sampled_image(set,
                                info,
                                layout_binding,
                                entry->array_element + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_storage_image(set,
                                info,
                                layout_binding,
                                entry->array_element + j,
                                dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkBufferView *bview =
               (const VkBufferView *)(data + j * entry->stride);

            write_buffer_view(set,
                              *bview,
                              layout_binding,
                              entry->array_element + j,
                              entry->type ==
                                 VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                              dev_info);
         }
         break;

      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         for (uint32_t j = 0; j < entry->array_count; j++) {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)(data + j * entry->stride);

            write_input_attachment(set,
                                   info,
                                   layout_binding,
                                   entry->array_element + j);
         }
         break;

      default:
         UNREACHABLE("Unknown descriptor type");
      }
   }
}

void PVR_PER_ARCH(descriptor_set_layout_write_embedded)(
   struct pvr_device *device,
   const struct pvr_descriptor_set_layout *layout,
   void *map)
{
   const struct pvr_descriptor_set set = {
      .base.device = &device->vk,
      .host = map,
      .mapping = map,
   };

   for (unsigned b = 0; b < layout->binding_count; ++b) {
      const struct pvr_descriptor_set_layout_binding *binding =
         &layout->bindings[b];

      for (uint32_t j = 0; j < binding->immutable_sampler_count; j++) {
         if (binding->type == VK_DESCRIPTOR_TYPE_SAMPLER)
            write_sampler(&set, NULL, binding, j);
      }
   }
}

/* A descriptor's bytes are what a set write puts in set memory: write one
 * element through a set whose memory is the caller's.
 */
void PVR_PER_ARCH(GetDescriptorEXT)(VkDevice _device,
                                    const VkDescriptorGetInfoEXT *pDescriptorInfo,
                                    size_t dataSize,
                                    void *pDescriptor)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const struct pvr_descriptor_set set = {
      .base.device = &device->vk,
      .host = pDescriptor,
      .mapping = pDescriptor,
   };
   struct pvr_descriptor_set_layout_binding binding = {
      .type = pDescriptorInfo->type,
      .descriptor_count = 1,
      .stride = dataSize,
      .plane_count = 1,
   };
   const VkDescriptorImageInfo null_image = { 0 };

   switch (pDescriptorInfo->type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER: {
      const VkDescriptorImageInfo info = {
         .sampler = *pDescriptorInfo->data.pSampler,
      };
      write_sampler(&set, &info, &binding, 0);
      break;
   }

   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
      const VkDescriptorImageInfo *info =
         pDescriptorInfo->data.pCombinedImageSampler;
      VK_FROM_HANDLE(pvr_sampler, sampler, info->sampler);
      binding.plane_count = MAX2(sampler->plane_count, 1);
      write_image_sampler(&set, info, &binding, 0);
      break;
   }

   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
      const VkDescriptorImageInfo *info =
         pDescriptorInfo->data.pInputAttachmentImage;
      write_input_attachment(&set, info ? info : &null_image, &binding, 0);
      break;
   }

   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: {
      const VkDescriptorImageInfo *info = pDescriptorInfo->data.pSampledImage;
      write_sampled_image(&set, info ? info : &null_image, &binding, 0,
                          dev_info);
      break;
   }

   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
      const VkDescriptorImageInfo *info = pDescriptorInfo->data.pStorageImage;
      write_storage_image(&set, info ? info : &null_image, &binding, 0,
                          dev_info);
      break;
   }

   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
      const VkDescriptorAddressInfoEXT *info =
         pDescriptorInfo->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
            ? pDescriptorInfo->data.pUniformTexelBuffer
            : pDescriptorInfo->data.pStorageTexelBuffer;
      struct pvr_image_descriptor state = { 0 };

      if (info && info->address) {
         pvr_arch_pack_buffer_view_state(device,
                                         PVR_DEV_ADDR(info->address),
                                         info->format,
                                         info->range,
                                         &state);

         if (pDescriptorInfo->type ==
                VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER &&
             !PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)) {
            struct ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1 word1;
            ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_unpack(&state.words[1], &word1);
            word1.index_lookup = true;
            ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_pack(&state.words[1], &word1);
         }
      }

      desc_put(&set, 0, &state, sizeof(state));
      break;
   }

   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
      const VkDescriptorAddressInfoEXT *info =
         pDescriptorInfo->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
            ? pDescriptorInfo->data.pUniformBuffer
            : pDescriptorInfo->data.pStorageBuffer;
      struct pvr_buffer_descriptor desc = { 0 };

      if (info && info->address) {
         desc.addr = info->address;
         desc.size = info->range;
      } else if (pDescriptorInfo->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
         desc = pvr_null_ubo_descriptor(&set);
      }

      desc_put(&set, 0, &desc, sizeof(desc));
      break;
   }

   default:
      UNREACHABLE("Unsupported descriptor type");
   }
}
