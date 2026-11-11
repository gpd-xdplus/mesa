/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on v3dv driver which is:
 * Copyright © 2019 Raspberry Pi
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_physical_device.h"
#include "pvr_precomp.h"

#include <sys/sysmacros.h>

#include "git_sha1.h"

#include "util/disk_cache.h"
#include "util/ralloc.h"
#include "util/os_misc.h"

#include "vk_util.h"
#include "vk_log.h"
#include "vk_memory.h"
#include "vk_shader_module.h"

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/rogue_hw_utils.h"

#include "pco/pco.h"
#include "pco_uscgen_programs.h"

#include "pvr_debug.h"
#include "pvr_device.h"
#include "pvr_buffer.h"
#include "pvr_dump_info.h"
#include "pvr_entrypoints.h"
#include "pvr_instance.h"
#include "pvr_macros.h"
#include "pvr_winsys.h"
#include "pvr_sparse.h"
#include "pvr_wsi.h"
#include "vk_android.h"

#define VK_VENDOR_ID_IMAGINATION 0x1010

void pvr_physical_device_dump_info(const struct pvr_physical_device *pdevice,
                                   char *const *comp_display,
                                   char *const *comp_render)
{
   drmVersionPtr version_display = NULL, version_render;
   struct pvr_device_dump_info info = { 0 };

   if (pdevice->ws->display_fd >= 0)
      version_display = drmGetVersion(pdevice->ws->display_fd);

   version_render = drmGetVersion(pdevice->ws->render_fd);
   if (!version_render) {
      drmFreeVersion(version_display);
      return;
   }

   info.device_info = &pdevice->dev_info;
   info.device_runtime_info = &pdevice->dev_runtime_info;
   if (version_display) {
      info.drm_display.patchlevel = version_display->version_patchlevel;
      info.drm_display.major = version_display->version_major;
      info.drm_display.minor = version_display->version_minor;
      info.drm_display.name = version_display->name;
      info.drm_display.date = version_display->date;
      info.drm_display.comp = comp_display;
   }
   info.drm_render.patchlevel = version_render->version_patchlevel;
   info.drm_render.major = version_render->version_major;
   info.drm_render.minor = version_render->version_minor;
   info.drm_render.name = version_render->name;
   info.drm_render.date = version_render->date;
   info.drm_render.comp = comp_render;

   pvr_dump_physical_device_info(&info);

   drmFreeVersion(version_display);
   drmFreeVersion(version_render);
}

void pvr_physical_device_destroy(struct vk_physical_device *vk_pdevice)
{
   struct pvr_physical_device *pdevice =
      container_of(vk_pdevice, struct pvr_physical_device, vk);

   /* Be careful here. The device might not have been initialized. This can
    * happen since initialization is done in vkEnumeratePhysicalDevices() but
    * finish is done in vkDestroyInstance(). Make sure that you check for NULL
    * before freeing or that the freeing functions accept NULL pointers.
    */

   ralloc_free(pdevice->pco_ctx);

   pvr_wsi_finish(pdevice);

   pvr_physical_device_free_pipeline_cache(pdevice);

   if (pdevice->ws)
      pvr_winsys_destroy(pdevice->ws);

   vk_free(&pdevice->vk.instance->alloc, pdevice->render_path);
   vk_free(&pdevice->vk.instance->alloc, pdevice->display_path);

   vk_physical_device_finish(&pdevice->vk);
   vk_memory_budget_release(pdevice->heaps_budget);

   vk_free(&pdevice->vk.instance->alloc, pdevice);
}

void pvr_physical_device_free_pipeline_cache(
   struct pvr_physical_device *const pdevice)
{
#ifdef ENABLE_SHADER_CACHE
   if (!pdevice->vk.disk_cache)
      return;

   disk_cache_destroy(pdevice->vk.disk_cache);
   pdevice->vk.disk_cache = NULL;
#else
   assert(pdevice->vk.disk_cache);
#endif /* ENABLE_SHADER_CACHE */
}

/* Emulated with the libpvr kernels, which exist per GPU. */
static bool pvr_xfb_supported(const struct pvr_device_info *dev_info)
{
   return pvr_precomp_supported(dev_info) && PVR_IS_DEBUG_SET(XFB);
}

static bool pvr_gs_supported(const struct pvr_device_info *dev_info)
{
   return pvr_precomp_supported(dev_info) && PVR_IS_DEBUG_SET(GS);
}

static void pvr_physical_device_get_supported_extensions(
   struct vk_device_extension_table *extensions,
   struct pvr_instance *instance,
   const struct pvr_device_info *dev_info)
{
   const bool xfb = pvr_xfb_supported(dev_info);

   *extensions = (struct vk_device_extension_table){
      .KHR_16bit_storage = true,
      .KHR_8bit_storage = true,
      .KHR_bind_memory2 = true,
      .KHR_buffer_device_address = true,
      .KHR_copy_commands2 = true,
      .KHR_copy_memory_indirect = pvr_precomp_supported(dev_info),
      .KHR_create_renderpass2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_draw_indirect_count = true,
      .KHR_depth_stencil_resolve = true,
      .KHR_descriptor_update_template = true,
      .KHR_device_group = true,
      .KHR_driver_properties = true,
      .KHR_dynamic_rendering = true,
      .KHR_dynamic_rendering_local_read = true,
      .KHR_external_fence = true,
      .KHR_external_fence_fd = true,
      .KHR_external_memory = true,
      .KHR_external_memory_fd = true,
      .KHR_external_semaphore = true,
      .KHR_external_semaphore_fd = true,
      .KHR_format_feature_flags2 = true,
      .KHR_fragment_shader_barycentric = xfb,
      .KHR_get_memory_requirements2 = true,
      .KHR_global_priority = true,
      .KHR_image_format_list = true,
      .KHR_imageless_framebuffer = true,
      .KHR_incremental_present = PVR_USE_WSI_PLATFORM,
      .KHR_index_type_uint8 = true,
      .KHR_internally_synchronized_queues = true,
      .KHR_line_rasterization = true,
      .KHR_load_store_op_none = true,
      .KHR_maintenance1 = true,
      .KHR_maintenance2 = true,
      .KHR_maintenance3 = true,
      .KHR_maintenance4 = true,
      .KHR_maintenance5 = true,
      .KHR_maintenance6 = true,
      .KHR_maintenance7 = true,
      .KHR_maintenance8 = true,
      .KHR_maintenance9 = true,
      .KHR_maintenance10 = true,
      .KHR_map_memory2 = true,
      .KHR_multiview = true,
      .KHR_pipeline_executable_properties = true,
      .KHR_pipeline_library = true,
      .KHR_present_id = PVR_USE_WSI_PLATFORM,
      .KHR_present_id2 = PVR_USE_WSI_PLATFORM,
      .KHR_present_wait = PVR_USE_WSI_PLATFORM,
      .KHR_present_wait2 = PVR_USE_WSI_PLATFORM,
      .KHR_push_descriptor = true,
      .KHR_relaxed_block_layout = true,
      .KHR_robustness2 = true,
      .KHR_sampler_mirror_clamp_to_edge = true,
      .KHR_sampler_ycbcr_conversion = true,
      .KHR_separate_depth_stencil_layouts = true,
      .KHR_shader_atomic_int64 = true,
      .KHR_shader_clock = true,
      .KHR_shader_draw_parameters = true,
      .KHR_shader_expect_assume = true,
      .KHR_shader_float16_int8 = true,
      .KHR_shader_float_controls = true,
      .KHR_shader_float_controls2 = true,
      .KHR_shader_fma = true,
      .KHR_shader_integer_dot_product = true,
      .KHR_shader_non_semantic_info = true,
      .KHR_shader_maximal_reconvergence = true,
      .KHR_shader_relaxed_extended_instruction = true,
      .KHR_shader_subgroup_extended_types = true,
      .KHR_shader_subgroup_rotate = true,
      .KHR_shader_subgroup_uniform_control_flow = true,
      .KHR_shader_terminate_invocation = true,
      .KHR_shader_untyped_pointers = true,
      .KHR_spirv_1_4 = true,
      .KHR_storage_buffer_storage_class = true,
      .KHR_swapchain = PVR_USE_WSI_PLATFORM,
      .KHR_swapchain_maintenance1 = PVR_USE_WSI_PLATFORM,
      .KHR_swapchain_mutable_format = PVR_USE_WSI_PLATFORM,
      .KHR_synchronization2 = true,
      .KHR_timeline_semaphore = true,
      .KHR_unified_image_layouts = true,
      .KHR_uniform_buffer_standard_layout = true,
      .KHR_variable_pointers = true,
      .KHR_vertex_attribute_divisor = true,
      .KHR_vulkan_memory_model = true,
      .KHR_workgroup_memory_explicit_layout = true,
      .KHR_zero_initialize_workgroup_memory = true,
      .EXT_4444_formats = true,
      .EXT_blend_operation_advanced = true,
      .EXT_border_color_swizzle = true,
      .EXT_host_image_copy = true,
      .EXT_image_robustness = true,
      .EXT_pipeline_creation_cache_control = true,
      .EXT_pipeline_creation_feedback = true,
      .EXT_pipeline_protected_access = true,
      .EXT_pipeline_robustness = true,
      /* Its dynamic state makes every fragment shader read the tile, so no
       * object is opaque to hidden surface removal.
       */
      .EXT_attachment_feedback_loop_dynamic_state = true,
      .EXT_attachment_feedback_loop_layout = true,
      .EXT_color_write_enable = true,
      .EXT_conditional_rendering = pvr_precomp_supported(dev_info),
      .EXT_custom_border_color = true,
      .EXT_debug_marker = true,
      .EXT_depth_bias_control = true,
      .EXT_depth_clamp_zero_one = true,
      .EXT_depth_clip_control = true,
      .EXT_depth_clip_enable = true,
      .EXT_descriptor_buffer = true,
      .EXT_descriptor_indexing = true,
      .EXT_device_address_binding_report = true,
      .EXT_device_memory_report = true,
      .EXT_dynamic_rendering_unused_attachments = true,
      .EXT_display_control = PVR_USE_WSI_PLATFORM_DISPLAY,
      .EXT_extended_dynamic_state = true,
      .EXT_extended_dynamic_state2 = true,
      .EXT_extended_dynamic_state3 = true,
      .EXT_external_memory_acquire_unmodified = true,
      .EXT_external_memory_dma_buf = true,
      .EXT_global_priority = true,
      .EXT_global_priority_query = true,
      .EXT_graphics_pipeline_library = true,
      .EXT_host_query_reset = true,
      .EXT_image_2d_view_of_3d = true,
      .EXT_image_drm_format_modifier = true,
      .EXT_image_sliced_view_of_3d = true,
      .EXT_image_compression_control = true,
      .EXT_image_compression_control_swapchain = PVR_USE_WSI_PLATFORM,
      .EXT_index_type_uint8 = true,
      .EXT_inline_uniform_block = true,
      .EXT_line_rasterization = true,
      .EXT_load_store_op_none = true,
      .EXT_map_memory_placed = true,
      .EXT_memory_budget = true,
      .EXT_multi_draw = true,
      .EXT_multisampled_render_to_single_sampled = true,
      .EXT_mutable_descriptor_type = true,
      .EXT_nested_command_buffer = true,
      .EXT_non_seamless_cube_map = true,
      .EXT_physical_device_drm = true,
      .EXT_primitive_topology_list_restart = true,
      .EXT_primitives_generated_query = xfb,
      .EXT_private_data = true,
      .EXT_provoking_vertex = true,
      .EXT_queue_family_foreign = true,
      .EXT_rasterization_order_attachment_access = true,
      .EXT_robustness2 = true,
      .EXT_scalar_block_layout = true,
      .EXT_separate_stencil_usage = true,
      .EXT_shader_atomic_float = true,
      .EXT_shader_atomic_float2 = true,
      .EXT_shader_demote_to_helper_invocation = true,
      .EXT_shader_object = true,
      .EXT_shader_module_identifier = true,
      .EXT_shader_replicated_composites = true,
      .EXT_shader_subgroup_ballot = true,
      .EXT_shader_subgroup_partitioned = true,
      .EXT_shader_subgroup_vote = true,
      .EXT_shader_tile_image = true,
      .EXT_subgroup_size_control = true,
      .EXT_texel_buffer_alignment = true,
      .EXT_tooling_info = true,
      .EXT_transform_feedback = true,
      .EXT_vertex_attribute_divisor = true,
      .EXT_vertex_input_dynamic_state = true,
      .EXT_ycbcr_2plane_444_formats = true,
      .EXT_zero_initialize_device_memory = true,
#ifdef VK_USE_PLATFORM_ANDROID_KHR
#   if ANDROID_API_LEVEL >= 26
      .ANDROID_external_memory_android_hardware_buffer =
         vk_android_get_ugralloc() != NULL,
#   endif
      /* The Android loader turns this into VK_KHR_swapchain. */
      .ANDROID_native_buffer = vk_android_get_ugralloc() != NULL,
#endif
#ifdef PVR_USE_WSI_PLATFORM
      .GOOGLE_display_timing =
         wsi_instance_supports_google_display_timing(&instance->vk,
                                                     &instance->drirc.options),
#endif
      .IMG_filter_linear_2d = true,
      .NV_shader_subgroup_partitioned = true,
      .VALVE_mutable_descriptor_type = true,
   };
}

static void pvr_physical_device_get_supported_features(
   const struct pvr_device_info *const dev_info,
   struct vk_features *const features)
{
   /* Emulated with the libpvr kernels, which exist per GPU. */
   const bool tess =
      pvr_precomp_supported(dev_info) && PVR_IS_DEBUG_SET(TESS);
   const bool xfb = pvr_xfb_supported(dev_info);
   const bool gs = pvr_gs_supported(dev_info);

   *features = (struct vk_features){
      /* Vulkan 1.0 */
      .robustBufferAccess = true,
      .fullDrawIndexUint32 = true,
      .imageCubeArray = true,
      .independentBlend = true,
      .geometryShader = gs,
      .tessellationShader = tess,
      .sampleRateShading = true,
      .dualSrcBlend = true,
      .logicOp = true,
      .multiDrawIndirect = true,
      .drawIndirectFirstInstance = true,
      .depthClamp = true,
      .depthBiasClamp = true,
      .fillModeNonSolid = true,
      .depthBounds = false,
      .wideLines = true,
      .largePoints = true,
      .alphaToOne = true,
      .multiViewport = false,
      .samplerAnisotropy = true,
      .textureCompressionETC2 = true,
      .textureCompressionASTC_LDR =
         PVR_HAS_FEATURE(dev_info, astc) && !PVR_IS_DEBUG_SET(NO_ASTC),
      .textureCompressionBC = false,
      .occlusionQueryPrecise = true,
      .pipelineStatisticsQuery = pvr_precomp_supported(dev_info),
      .vertexPipelineStoresAndAtomics = true,
      .fragmentStoresAndAtomics = true,
      .shaderTessellationAndGeometryPointSize = tess || gs,
      .shaderImageGatherExtended = true,
      .shaderStorageImageExtendedFormats = true,
      .shaderStorageImageMultisample = true,
      .shaderStorageImageReadWithoutFormat = true,
      .shaderStorageImageWriteWithoutFormat = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,
      .shaderClipDistance = true,
      .shaderCullDistance = true,
      .shaderFloat64 = true,
      .shaderInt64 = true,
      .shaderInt16 = true,
      .shaderResourceResidency = false,
      .shaderResourceMinLod = true,
      .sparseBinding = false,
      .sparseResidencyBuffer = false,
      .sparseResidencyImage2D = false,
      .sparseResidencyImage3D = false,
      .sparseResidency2Samples = false,
      .sparseResidency4Samples = false,
      .sparseResidency8Samples = false,
      .sparseResidency16Samples = false,
      .sparseResidencyAliased = false,
      .variableMultisampleRate = true,
      .inheritedQueries = pvr_precomp_supported(dev_info),

      /* Vulkan 1.1 */
      .storageBuffer16BitAccess = true,
      .uniformAndStorageBuffer16BitAccess = true,
      .storagePushConstant16 = true,
      .storageInputOutput16 = true,
      .variablePointersStorageBuffer = true,
      .variablePointers = true,
      .protectedMemory = false,
      .samplerYcbcrConversion = true,

      /* Vulkan 1.2 */
      .samplerMirrorClampToEdge = true,
      .drawIndirectCount = true,
      .storageBuffer8BitAccess = true,
      .uniformAndStorageBuffer8BitAccess = true,
      .storagePushConstant8 = true,
      .shaderBufferInt64Atomics = true,
      /* Shared 64-bit atomics hang in the global-shared path. */
      .shaderSharedInt64Atomics = false,
      .shaderFloat16 = true,
      .shaderInt8 = true,
      .descriptorIndexing = true,
      .shaderInputAttachmentArrayDynamicIndexing = true,
      .shaderUniformTexelBufferArrayDynamicIndexing = true,
      .shaderStorageTexelBufferArrayDynamicIndexing = true,
      .shaderUniformBufferArrayNonUniformIndexing = true,
      .shaderSampledImageArrayNonUniformIndexing = true,
      .shaderStorageBufferArrayNonUniformIndexing = true,
      .shaderStorageImageArrayNonUniformIndexing = true,
      .shaderInputAttachmentArrayNonUniformIndexing = true,
      .shaderUniformTexelBufferArrayNonUniformIndexing = true,
      .shaderStorageTexelBufferArrayNonUniformIndexing = true,
      .descriptorBindingUniformBufferUpdateAfterBind = false,
      .descriptorBindingSampledImageUpdateAfterBind = true,
      .descriptorBindingStorageImageUpdateAfterBind = true,
      .descriptorBindingStorageBufferUpdateAfterBind = true,
      .descriptorBindingUniformTexelBufferUpdateAfterBind = true,
      .descriptorBindingStorageTexelBufferUpdateAfterBind = true,
      .descriptorBindingUpdateUnusedWhilePending = true,
      .descriptorBindingPartiallyBound = true,
      .descriptorBindingVariableDescriptorCount = true,
      .runtimeDescriptorArray = true,
      .samplerFilterMinmax = false,
      .vulkanMemoryModel = true,
      .vulkanMemoryModelDeviceScope = true,
      .vulkanMemoryModelAvailabilityVisibilityChains = false,
      .shaderOutputViewportIndex = false,
      .shaderOutputLayer = true,
      .subgroupBroadcastDynamicId = true,

      /* VK_EXT_depth_clamp_zero_one */
      .depthClampZeroOne = true,

      /* VK_KHR_index_type_uint8 */
      .indexTypeUint8 = true,

      /* Vulkan 1.2 / VK_KHR_imageless_framebuffer */
      .imagelessFramebuffer = true,

      /* Vulkan 1.1 / VK_KHR_multiview */
      .multiview = true,
      .multiviewGeometryShader = true,
      .multiviewTessellationShader = true,

      /* Vulkan 1.3 / VK_KHR_maintenance4 */
      .maintenance4 = true,

      /* Vulkan 1.4 / VK_KHR_maintenance5 */
      .maintenance5 = true,

      /* VK_KHR_maintenance6 */
      .maintenance6 = true,

      /* VK_KHR_maintenance7 */
      .maintenance7 = true,

      /* VK_KHR_maintenance8 */
      .maintenance8 = true,

      /* VK_KHR_maintenance9 */
      .maintenance9 = true,

      /* VK_KHR_maintenance10 */
      .maintenance10 = true,

      /* VK_KHR_shader_clock */
      .shaderSubgroupClock = true,
      .shaderDeviceClock = false,

      /* Vulkan 1.1 / VK_KHR_shader_draw_parameters */
      .shaderDrawParameters = true,

      /* VK_KHR_shader_fma */
      .shaderFmaFloat16 = true,
      .shaderFmaFloat32 = true,
      .shaderFmaFloat64 = true,

      /* Vulkan 1.3 / VK_KHR_shader_integer_dot_product */
      .shaderIntegerDotProduct = true,

      /* Vulkan 1.2 / VK_KHR_timeline_semaphore */
      .timelineSemaphore = true,

      /* Vulkan 1.2 / VK_KHR_separate_depth_stencil_layouts */
      .separateDepthStencilLayouts = true,

      /* Vulkan 1.4 / VK_KHR_shader_float_controls2 */
      .shaderFloatControls2 = true,

      /* VK_KHR_shader_relaxed_extended_instruction */
      .shaderRelaxedExtendedInstruction = true,

      /* Vulkan 1.2 / VK_KHR_shader_subgroup_extended_types */
      .shaderSubgroupExtendedTypes = true,

      /* Vulkan 1.4 / VK_KHR_shader_subgroup_rotate */
      .shaderSubgroupRotate = true,

      /* VK_KHR_shader_maximal_reconvergence */
      .shaderMaximalReconvergence = true,

      /* VK_KHR_shader_untyped_pointers */
      .shaderUntypedPointers = true,

      /* VK_EXT_shader_module_identifier */
      .shaderModuleIdentifier = true,
      .shaderSubgroupRotateClustered = true,

      /* VK_KHR_shader_subgroup_uniform_control_flow */
      .shaderSubgroupUniformControlFlow = true,

      /* Vulkan 1.1 / VK_KHR_robustness2 */
      .robustBufferAccess2 = true,
      .robustImageAccess2 = true,

      /* Vulkan 1.4 / VK_EXT_host_image_copy */
      .hostImageCopy = true,

      /* VK_EXT_image_robustness */
      .robustImageAccess = true,

      /* VK_EXT_rasterization_order_attachment_access */
      .rasterizationOrderColorAttachmentAccess = true,
      .rasterizationOrderDepthAttachmentAccess = false,
      .rasterizationOrderStencilAttachmentAccess = false,

      /* VK_EXT_shader_tile_image */
      .shaderTileImageColorReadAccess = true,
      .shaderTileImageDepthReadAccess = false,
      .shaderTileImageStencilReadAccess = false,

      /* Vulkan 1.4 / VK_EXT_pipeline_protected_access */
      .pipelineProtectedAccess = true,

      /* VK_EXT_pipeline_robustness */
      .pipelineRobustness = true,
      .nullDescriptor = true,

      /* VK_EXT_depth_bias_control: a constant r takes the integer equation. */
      .depthBiasControl = true,
      .leastRepresentableValueForceUnormRepresentation =
         PVR_HAS_ENHANCEMENT(dev_info, 42307),
      .floatRepresentation = PVR_HAS_ENHANCEMENT(dev_info, 42307),
      .depthBiasExact = PVR_HAS_ENHANCEMENT(dev_info, 42307),

      /* VK_EXT_graphics_pipeline_library: linking compiles in full. */
      .graphicsPipelineLibrary = true,

      /* VK_EXT_multi_draw */
      .multiDraw = true,

      /* VK_EXT_multisampled_render_to_single_sampled */
      .multisampledRenderToSingleSampled = true,

      /* VK_EXT_nested_command_buffer */
      .nestedCommandBuffer = true,
      .nestedCommandBufferRendering = true,
      .nestedCommandBufferSimultaneousUse = true,

      /* VK_EXT_mutable_descriptor_type */
      .mutableDescriptorType = true,

      /* Vulkan 1.2 / VK_KHR_uniform_buffer_standard_layout */
      .uniformBufferStandardLayout = true,

      /* VK_EXT_color_write_enable */
      .colorWriteEnable = true,

      /* VK_EXT_conditional_rendering: discarded draws and dispatches run
       * with zeroed records.
       */
      .conditionalRendering = pvr_precomp_supported(dev_info),
      .inheritedConditionalRendering = pvr_precomp_supported(dev_info),

      /* VK_KHR_copy_memory_indirect: memory copies run as a compute kernel. */
      .indirectMemoryCopy = pvr_precomp_supported(dev_info),
      .indirectMemoryToImageCopy = false,

      /* VK_EXT_attachment_feedback_loop_layout */
      .attachmentFeedbackLoopLayout = true,

      /* VK_EXT_attachment_feedback_loop_dynamic_state */
      .attachmentFeedbackLoopDynamicState = true,

      /* VK_EXT_4444_formats */
      .formatA4R4G4B4 = true,
      .formatA4B4G4R4 = true,

      /* Vulkan 1.3 / VK_EXT_extended_dynamic_state */
      .extendedDynamicState = true,

      /* Vulkan 1.3 / VK_EXT_extended_dynamic_state2 */
      .extendedDynamicState2 = true,
      .extendedDynamicState2LogicOp = false,
      .extendedDynamicState2PatchControlPoints = false,

      /* VK_EXT_extended_dynamic_state3 */
      .extendedDynamicState3TessellationDomainOrigin = false,
      .extendedDynamicState3DepthClampEnable = true,
      .extendedDynamicState3PolygonMode = true,
      .extendedDynamicState3RasterizationSamples = true,
      .extendedDynamicState3SampleMask = true,
      .extendedDynamicState3AlphaToCoverageEnable = false,
      .extendedDynamicState3AlphaToOneEnable = true,
      .extendedDynamicState3LogicOpEnable = false,
      .extendedDynamicState3ColorBlendEnable = false,
      .extendedDynamicState3ColorBlendEquation = false,
      .extendedDynamicState3ColorWriteMask = false,
      .extendedDynamicState3RasterizationStream = false,
      .extendedDynamicState3ConservativeRasterizationMode = false,
      .extendedDynamicState3ExtraPrimitiveOverestimationSize = false,
      .extendedDynamicState3DepthClipEnable = true,
      .extendedDynamicState3SampleLocationsEnable = false,
      .extendedDynamicState3ColorBlendAdvanced = false,
      .extendedDynamicState3ProvokingVertexMode = true,
      .extendedDynamicState3LineRasterizationMode = true,
      .extendedDynamicState3LineStippleEnable = false,
      .extendedDynamicState3DepthClipNegativeOneToOne = false,
      .extendedDynamicState3ViewportWScalingEnable = false,
      .extendedDynamicState3ViewportSwizzle = false,
      .extendedDynamicState3CoverageToColorEnable = false,
      .extendedDynamicState3CoverageToColorLocation = false,
      .extendedDynamicState3CoverageModulationMode = false,
      .extendedDynamicState3CoverageModulationTableEnable = false,
      .extendedDynamicState3CoverageModulationTable = false,
      .extendedDynamicState3CoverageReductionMode = false,
      .extendedDynamicState3RepresentativeFragmentTestEnable = false,
      .extendedDynamicState3ShadingRateImageEnable = false,

      /* Vulkan 1.4 / VK_KHR_global_priority / VK_EXT_global_priority_query */
      .globalPriorityQuery = true,

      /* Vulkan 1.2 / VK_EXT_host_query_reset */
      .hostQueryReset = true,

      /* Vulkan 1.3 / VK_EXT_inline_uniform_block */
      .inlineUniformBlock = true,
      .descriptorBindingInlineUniformBlockUpdateAfterBind = true,

      /* VK_EXT_image_2d_view_of_3d */
      .image2DViewOf3D = true,
      /* Every 2D sample would become a 3D one with a per-pixel LOD. */
      .sampler2DViewOf3D = false,

      /* VK_EXT_image_sliced_view_of_3d */
      .imageSlicedViewOf3D = true,

      /* VK_EXT_image_compression_control(_swapchain): nothing is compressed. */
      .imageCompressionControl = true,
      .imageCompressionControlSwapchain = PVR_USE_WSI_PLATFORM,

      /* VK_EXT_map_memory_placed */
      .memoryMapPlaced = true,
      .memoryMapRangePlaced = false,
      .memoryUnmapReserve = true,

      /* VK_EXT_non_seamless_cube_map */
      .nonSeamlessCubeMap = true,

      /* Vulkan 1.3 / VK_EXT_pipeline_creation_cache_control */
      .pipelineCreationCacheControl = true,

      /* Vulkan 1.3 / VK_EXT_private_data */
      .privateData = true,

      /* VK_KHR_fragment_shader_barycentric */
      .fragmentShaderBarycentric = xfb,

      /* VK_EXT_provoking_vertex */
      .provokingVertexLast = true,
      .transformFeedbackPreservesProvokingVertex = false,

      /* Vulkan 1.4 / VK_KHR_push_descriptor */
      .pushDescriptor = true,

      /* VK_EXT_transform_feedback */
      .geometryStreams = xfb && gs,

      /* VK_EXT_primitives_generated_query */
      .primitivesGeneratedQuery = xfb,
      .primitivesGeneratedQueryWithRasterizerDiscard = xfb,
      .primitivesGeneratedQueryWithNonZeroStreams = xfb && gs,

      /* Vulkan 1.2 / VK_EXT_scalar_block_layout */
      .scalarBlockLayout = true,

      /* Vulkan 1.3 / VK_EXT_texel_buffer_alignment */
      .texelBufferAlignment = true,

      /* VK_EXT_transform_feedback */
      .transformFeedback = true,

      /* Vulkan 1.2 / VK_KHR_buffer_device_address */
      .bufferDeviceAddress = true,
      .bufferDeviceAddressCaptureReplay = true,
      .bufferDeviceAddressMultiDevice = false,

      /* VK_KHR_shader_expect_assume */
      .shaderExpectAssume = true,

      /* VK_EXT_shader_atomic_float(2): compare-and-swap loops */
      .shaderBufferFloat32Atomics = true,
      .shaderBufferFloat32AtomicAdd = true,
      .shaderSharedFloat32Atomics = true,
      .shaderSharedFloat32AtomicAdd = true,
      .shaderBufferFloat32AtomicMinMax = true,
      .shaderSharedFloat32AtomicMinMax = true,
      .shaderImageFloat32Atomics = true,
      .shaderImageFloat32AtomicAdd = true,
      .shaderImageFloat32AtomicMinMax = true,

      /* VK_EXT_shader_demote_to_helper_invocation */
      .shaderDemoteToHelperInvocation = true,

      /* VK_EXT_shader_replicated_composites */
      .shaderReplicatedComposites = true,

      /* VK_EXT_shader_subgroup_partitioned */
      .shaderSubgroupPartitioned = true,

      /* VK_KHR_shader_terminate_invocation */
      .shaderTerminateInvocation = true,

      /* VK_KHR_shader_untyped_pointers */
      .shaderUntypedPointers = true,

      /* Vulkan 1.3 / VK_EXT_subgroup_size_control */
      .subgroupSizeControl = true,
      .computeFullSubgroups = true,

      /* VK_KHR_present_id */
      .presentId = PVR_USE_WSI_PLATFORM,

      /* VK_KHR_present_wait */
      .presentWait = PVR_USE_WSI_PLATFORM,

      /* VK_KHR_present_id2 */
      .presentId2 = PVR_USE_WSI_PLATFORM,

      /* VK_KHR_present_wait2 */
      .presentWait2 = PVR_USE_WSI_PLATFORM,

      /* Vulkan 1.3 / VK_KHR_synchronization2 */
      .synchronization2 = true,

      /* Vulkan 1.4 / VK_EXT_vertex_attribute_divisor /
         VK_KHR_vertex_attribute_divisor */
      .vertexAttributeInstanceRateDivisor = true,
      .vertexAttributeInstanceRateZeroDivisor = true,

      /* VK_KHR_workgroup_memory_explicit_layout */
      .workgroupMemoryExplicitLayout = true,
      .workgroupMemoryExplicitLayoutScalarBlockLayout = true,
      .workgroupMemoryExplicitLayout8BitAccess = true,
      .workgroupMemoryExplicitLayout16BitAccess = true,

      /* Vulkan 1.3 / VK_KHR_zero_initialize_workgroup_memory */
      .shaderZeroInitializeWorkgroupMemory = true,

      /* VK_EXT_blend_operation_advanced */
      .advancedBlendCoherentOperations = true,

      /* VK_EXT_shader_object */
      .shaderObject = true,

      /* VK_EXT_vertex_input_dynamic_state */
      .vertexInputDynamicState = true,

      /* VK_EXT_ycbcr_2plane_444_formats */
      .ycbcr2plane444Formats = true,

      /* VK_EXT_border_color_swizzle */
      .borderColorSwizzle = true,
      .borderColorSwizzleFromImage = true,

      /* VK_EXT_primitive_topology_list_restart */
      .primitiveTopologyListRestart = true,

      /* VK_EXT_custom_border_color */
      .customBorderColors = true,
      .customBorderColorWithoutFormat = true,

      /* VK_EXT_descriptor_buffer */
      .descriptorBuffer = true,
      .descriptorBufferCaptureReplay = true,
      .descriptorBufferImageLayoutIgnored = true,
      .descriptorBufferPushDescriptors = true,

      /* VK_EXT_depth_clip_control */
      .depthClipControl = true,

      /* VK_EXT_depth_clip_enable */
      .depthClipEnable = true,

      /* VK_EXT_device_memory_report */
      .deviceMemoryReport = true,

      /* VK_EXT_device_address_binding_report */
      .reportAddressBinding = true,

      /* VK_KHR_line_rasterization */
      .bresenhamLines = true,

      /* VK_EXT_zero_initialize_device_memory */
      .zeroInitializeDeviceMemory = true,

      /* Vulkan 1.2 / VK_KHR_dynamic_rendering */
      .dynamicRendering = true,

      /* Vulkan 1.4 / VK_KHR_dynamic_rendering_local_read */
      .dynamicRenderingLocalRead = true,

      /* VK_EXT_dynamic_rendering_unused_attachments */
      .dynamicRenderingUnusedAttachments = true,

      /* VK_KHR_pipeline_executable_properties */
      .pipelineExecutableInfo = true,

      /* VK_EXT_swapchain_maintenance1 / VK_KHR_swapchain_maintenance1 */
      .swapchainMaintenance1 = PVR_USE_WSI_PLATFORM,

      /* KHR_unifiedImageLayouts */
      .unifiedImageLayouts = true,

      /* VK_KHR_internally_synchronized_queues */
      .internallySynchronizedQueues = true,
   };
}

static uint32_t get_api_version(void)
{
   const uint32_t version_override = vk_get_version_override();
   if (version_override)
      return version_override;

   return VK_MAKE_API_VERSION(0, 1, 3, VK_HEADER_VERSION);
}

static unsigned
get_custom_border_color_samplers(const struct pvr_device_info *dev_info);

static bool pvr_physical_device_get_properties(
   const struct pvr_physical_device *const pdevice,
   struct vk_properties *const properties)
{
   const struct pvr_device_info *const dev_info = &pdevice->dev_info;
   const struct pvr_device_runtime_info *dev_runtime_info =
      &pdevice->dev_runtime_info;

   /* Default value based on the minimum value found in all existing cores. */
   const uint32_t max_multisample =
      PVR_GET_FEATURE_VALUE(dev_info, max_multisample, 4);

   const bool tess =
      pvr_precomp_supported(dev_info) && PVR_IS_DEBUG_SET(TESS);
   const bool gs = pvr_gs_supported(dev_info);

   UNUSED const uint32_t sub_pixel_precision =
      PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format) ? 4U : 8U;

   const uint32_t max_render_size = rogue_get_render_size_max(dev_info);

   const uint32_t max_sample_bits = ((max_multisample << 1) - 1);

   UNUSED const uint32_t max_user_vertex_components =
      pvr_get_max_user_vertex_output_components(dev_info);

   const bool usc_alu_roundingmode_rne =
      PVR_HAS_FEATURE(dev_info, usc_alu_roundingmode_rne);

   /* The workgroup invocations are limited by the case where we have a compute
    * barrier - each slot has a fixed number of invocations, the whole workgroup
    * may need to span multiple slots. As each slot will WAIT at the barrier
    * until the last invocation completes, all have to be schedulable at the
    * same time.
    *
    * Typically all Rogue cores have 16 slots. Some of the smallest cores are
    * reduced to 14.
    *
    * The compute barrier slot exhaustion scenario can be tested with:
    * dEQP-VK.memory_model.message_passing*u32.coherent.fence_fence
    *    .atomicwrite*guard*comp
    */

   /* Default value based on the minimum value found in all existing cores. */
   const uint32_t usc_slots = PVR_GET_FEATURE_VALUE(dev_info, usc_slots, 14);

   /* Default value based on the minimum value found in all existing cores. */
   const uint32_t max_instances_per_pds_task =
      PVR_GET_FEATURE_VALUE(dev_info, max_instances_per_pds_task, 32U);

   UNUSED const uint32_t max_compute_work_group_invocations =
      (usc_slots * max_instances_per_pds_task >= 512U) ? 512U : 384U;

   assert(pdevice->memory.memoryHeapCount == 1);
   const VkDeviceSize max_memory_alloc_size =
      pdevice->memory.memoryHeaps[0].size;

   const uint32_t line_sub_pixel_precision_bits =
      PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format) ? 4U : 8U;

   *properties = (struct vk_properties){
      /* Vulkan 1.0 */
      .apiVersion = get_api_version(),
      .driverVersion = vk_get_driver_version(),
      .vendorID = pdevice->instance->drirc.debug.force_vk_vendor ?
                  pdevice->instance->drirc.debug.force_vk_vendor : VK_VENDOR_ID_IMAGINATION,
      .deviceID = dev_info->ident.device_id,
      .deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
      /* deviceName and pipelineCacheUUID are filled below .*/

      .maxImageDimension1D = max_render_size,
      .maxImageDimension2D = max_render_size,
      .maxImageDimension3D = pvr_get_texture_extent_max_z(dev_info),
      .maxImageDimensionCube = max_render_size,
      .maxImageArrayLayers = rogue_get_render_size_max_z(dev_info),
      /* Texel buffers are 2D textures PVR_BUFFER_VIEW_WIDTH wide. */
      .maxTexelBufferElements = PVR_BUFFER_VIEW_WIDTH * 8192U,
      .maxUniformBufferRange = 64U * 1024U,
      .maxStorageBufferRange = 128U * 1024U * 1024U,
      .maxPushConstantsSize = PVR_MAX_PUSH_CONSTANTS_SIZE,
      .maxMemoryAllocationCount = 4096U,
      .maxSamplerAllocationCount = 4000U,
      .bufferImageGranularity = 1U,
      /* A quarter of the 128 GiB general heap. */
      .sparseAddressSpaceSize = pvr_sparse_supported(pdevice) ? 1ULL << 35 : 0,
      .maxBoundDescriptorSets = PVR_MAX_DESCRIPTOR_SETS,
      .maxPerStageDescriptorSamplers = 16,
      .maxPerStageDescriptorUniformBuffers = 15,
      .maxPerStageDescriptorStorageBuffers = 16,
      .maxPerStageDescriptorSampledImages = 16,
      .maxPerStageDescriptorStorageImages = 8,
      .maxPerStageDescriptorInputAttachments = 8,
      .maxPerStageResources = 200,
      /* Per-set limits cover all six stages (tess and geometry exposed). */
      .maxDescriptorSetSamplers = 6U * 16U,
      .maxDescriptorSetUniformBuffers = 6U * 15U,
      .maxDescriptorSetUniformBuffersDynamic = 8U,
      .maxDescriptorSetStorageBuffers = 6U * 16U,
      .maxDescriptorSetStorageBuffersDynamic = 4U,
      .maxDescriptorSetSampledImages = 6U * 16U,
      .maxDescriptorSetStorageImages = 144U,
      .maxDescriptorSetInputAttachments = 8U,

      /* Vertex Shader Limits */
      .maxVertexInputAttributes = 16U,
      .maxVertexInputBindings = 16U,
      .maxVertexInputAttributeOffset = 2048U - 1U,
      .maxVertexInputBindingStride = 2048U,
      .maxVertexOutputComponents = 64U,

      /* Tessellation Limits */
      /* Requires tessellationShader; GL hard-codes 64, 32 and 4096. */
      .maxTessellationGenerationLevel = tess ? 64U : 0U,
      .maxTessellationPatchSize = tess ? 32U : 0U,
      .maxTessellationControlPerVertexInputComponents = tess ? 64U : 0U,
      .maxTessellationControlPerVertexOutputComponents = tess ? 64U : 0U,
      .maxTessellationControlPerPatchOutputComponents = tess ? 120U : 0U,
      .maxTessellationControlTotalOutputComponents = tess ? 4096U : 0U,
      .maxTessellationEvaluationInputComponents = tess ? 64U : 0U,
      .maxTessellationEvaluationOutputComponents = tess ? 64U : 0U,

      /* Geometry Shader Limits */
      /* Requires geometryShader; the spec minima, as the output buffers and
       * index stride scale with them.
       */
      .maxGeometryShaderInvocations = gs ? 32U : 0U,
      .maxGeometryInputComponents = gs ? 64U : 0U,
      .maxGeometryOutputComponents = gs ? 64U : 0U,
      .maxGeometryOutputVertices = gs ? 256U : 0U,
      .maxGeometryTotalOutputComponents = gs ? 1024U : 0U,

      /* Fragment Shader Limits */
      .maxFragmentInputComponents = 64U,
      .maxFragmentOutputAttachments = PVR_MAX_COLOR_ATTACHMENTS,
      .maxFragmentDualSrcAttachments = 1U,
      .maxFragmentCombinedOutputResources = PVR_MAX_COLOR_ATTACHMENTS + 8U + 16U,

      /* Compute Shader Limits */
      .maxComputeSharedMemorySize = 16U * 1024U,
      .maxComputeWorkGroupCount = {
         [0] = (64U * 1024U) - 1,
         [1] = (64U * 1024U) - 1,
         [2] = (64U * 1024U) - 1,
      },
      .maxComputeWorkGroupInvocations = 128U,
      .maxComputeWorkGroupSize = {
        [0] = 128U,
        [1] = 128U,
        [2] = 64U,
      },

      /* Rasterization Limits */
      /* The rasterizer snaps vertices to 1/256 pixel. */
      .subPixelPrecisionBits = 8U,
      .subTexelPrecisionBits = 8U,
      .mipmapPrecisionBits = 8U,

      .maxDrawIndexedIndexValue = UINT32_MAX,
      .maxDrawIndirectCount = 2U * 1024U * 1024U * 1024U,
      .maxSamplerLodBias = 16.0f,
      .maxSamplerAnisotropy = 16.0f, /* Requires samplerAnisotropy */
      .maxViewports = 1U, /* Requires multiViewport */

      .maxViewportDimensions[0] = max_render_size,
      .maxViewportDimensions[1] = max_render_size,
      .viewportBoundsRange[0] = -(int32_t)(2U * max_render_size),
      .viewportBoundsRange[1] = 2U * max_render_size,

      .viewportSubPixelBits = 0U,
      .minMemoryMapAlignment = pdevice->ws->page_size,
      .minTexelBufferOffsetAlignment = PVR_TEXEL_BUFFER_OFFSET_ALIGNMENT,
      .minUniformBufferOffsetAlignment = PVR_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
      .minStorageBufferOffsetAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,

      .minTexelOffset = -8,
      .maxTexelOffset = 7U,

      /* Requires shaderImageGatherExtended */
      .minTexelGatherOffset = -8,
      .maxTexelGatherOffset = 7U,

      /* Requires sampleRateShading */
      .minInterpolationOffset = -0.5f,
      .maxInterpolationOffset = 0.5f,
      .subPixelInterpolationOffsetBits = 4U,

      .maxFramebufferWidth = max_render_size,
      .maxFramebufferHeight = max_render_size,
      .maxFramebufferLayers = 256U,

      /* Note: update nir_shader_compiler_options.max_samples when changing this. */
      .framebufferColorSampleCounts = max_sample_bits,
      .framebufferDepthSampleCounts = max_sample_bits,
      .framebufferStencilSampleCounts = max_sample_bits,
      .framebufferNoAttachmentsSampleCounts = max_sample_bits,
      .maxColorAttachments = PVR_MAX_COLOR_ATTACHMENTS,
      .sampledImageColorSampleCounts = max_sample_bits,
      .sampledImageIntegerSampleCounts = max_sample_bits,
      .sampledImageDepthSampleCounts = max_sample_bits,
      .sampledImageStencilSampleCounts = max_sample_bits,
      .storageImageSampleCounts = max_sample_bits,
      .maxSampleMaskWords = 1U,
      .timestampComputeAndGraphics = false,
      .timestampPeriod = 0.0f,

      .maxClipDistances = PVR_MAX_USER_PLANES,
      .maxCullDistances = PVR_MAX_USER_PLANES,
      .maxCombinedClipAndCullDistances = PVR_MAX_USER_PLANES,

      .discreteQueuePriorities = 2U,

      .pointSizeRange[0] = PVR_POINT_SIZE_RANGE_MIN,
      .pointSizeRange[1] = PVR_POINT_SIZE_RANGE_MAX,
      .pointSizeGranularity = PVR_POINT_SIZE_GRANULARITY,

      .lineWidthRange[0] = PVR_LINE_WIDTH_MIN,
      .lineWidthRange[1] = PVR_LINE_WIDTH_MAX,
      .lineWidthGranularity = PVR_LINE_WIDTH_GRANULARITY,

      .strictLines = false,
      .standardSampleLocations = true,
      .optimalBufferCopyOffsetAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
      .optimalBufferCopyRowPitchAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
      .nonCoherentAtomSize = 64U,

      /* VK_EXT_pipeline_robustness */
      .defaultRobustnessStorageBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .defaultRobustnessUniformBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .defaultRobustnessVertexInputs =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .defaultRobustnessImages =
         VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,

      /* VK_EXT_blend_operation_advanced */
      .advancedBlendMaxColorAttachments = 4U,
      .advancedBlendIndependentBlend = true,
      .advancedBlendNonPremultipliedSrcColor = true,
      .advancedBlendNonPremultipliedDstColor = true,
      .advancedBlendCorrelatedOverlap = true,
      .advancedBlendAllOperations = true,

      /* Vulkan 1.1 */
      .subgroupSize = ROGUE_MAX_INSTANCES_PER_TASK,
      .subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT,
      .subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT |
                                     VK_SUBGROUP_FEATURE_VOTE_BIT |
                                     VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                     VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                     VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                                     VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
                                     VK_SUBGROUP_FEATURE_CLUSTERED_BIT |
                                     VK_SUBGROUP_FEATURE_ROTATE_BIT |
                                     VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT |
                                     VK_SUBGROUP_FEATURE_QUAD_BIT |
                                     VK_SUBGROUP_FEATURE_PARTITIONED_BIT_NV,
      .subgroupQuadOperationsInAllStages = false,
      .protectedNoFault = false,

      /* Vulkan 1.2 */
      .maxUpdateAfterBindDescriptorsInAllPools = PVR_MAX_DESCRIPTORS_PER_SET,
      .shaderUniformBufferArrayNonUniformIndexingNative = false,
      .shaderSampledImageArrayNonUniformIndexingNative = false,
      .shaderStorageBufferArrayNonUniformIndexingNative = false,
      .shaderStorageImageArrayNonUniformIndexingNative = false,
      .shaderInputAttachmentArrayNonUniformIndexingNative = false,
      .robustBufferAccessUpdateAfterBind = false,
      .quadDivergentImplicitLod = false,
      /* Update-after-bind limits may not be below the plain ones. */
      .maxPerStageDescriptorUpdateAfterBindSamplers = 16,
      .maxPerStageDescriptorUpdateAfterBindUniformBuffers = 15,
      .maxPerStageDescriptorUpdateAfterBindStorageBuffers = 16,
      .maxPerStageDescriptorUpdateAfterBindSampledImages = 16,
      .maxPerStageDescriptorUpdateAfterBindStorageImages = 8,
      .maxPerStageDescriptorUpdateAfterBindInputAttachments = 8,
      .maxPerStageUpdateAfterBindResources = 200,
      .maxDescriptorSetUpdateAfterBindSamplers = 6U * 16U,
      .maxDescriptorSetUpdateAfterBindUniformBuffers = 6U * 15U,
      .maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 8U,
      .maxDescriptorSetUpdateAfterBindStorageBuffers = 6U * 16U,
      .maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 4U,
      .maxDescriptorSetUpdateAfterBindSampledImages = 6U * 16U,
      .maxDescriptorSetUpdateAfterBindStorageImages = 144U,
      .maxDescriptorSetUpdateAfterBindInputAttachments = 8U,
      .filterMinmaxSingleComponentFormats = false,
      .filterMinmaxImageComponentMapping = false,
      .framebufferIntegerColorSampleCounts = max_sample_bits,

      /* Vulkan 1.0 / VK_KHR_maintenance2 */
      .pointClippingBehavior =
         VK_POINT_CLIPPING_BEHAVIOR_USER_CLIP_PLANES_ONLY,

      /* Vulkan 1.1 / VK_KHR_maintenance3 */
      .maxPerSetDescriptors = PVR_MAX_DESCRIPTORS_PER_SET,
      .maxMemoryAllocationSize = max_memory_alloc_size,

      /* Vulkan 1.1 / VK_KHR_multiview */
      .maxMultiviewViewCount = PVR_MAX_MULTIVIEW,
      .maxMultiviewInstanceIndex = (1 << 27) - 1,

      /* Vulkan 1.2 / VK_KHR_driver_properties */
      .driverID = VK_DRIVER_ID_IMAGINATION_OPEN_SOURCE_MESA,
      .driverName = "Imagination open-source Mesa driver",
      .driverInfo = "Mesa " PACKAGE_VERSION MESA_GIT_SHA1,
      .conformanceVersion = {
         .major = 1,
         .minor = 4,
         .subminor = 5,
         .patch = 3,
      },

      /* VK_EXT_extended_dynamic_state3 */
      .dynamicPrimitiveTopologyUnrestricted = false,

      /* Vulkan 1.3 / VK_EXT_inline_uniform_block */
      .maxInlineUniformBlockSize = PVR_MAX_INLINE_UNIFORM_BLOCK_SIZE,
      .maxPerStageDescriptorInlineUniformBlocks = 4U,
      .maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 4U,
      .maxDescriptorSetInlineUniformBlocks = 4U,
      .maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 4U,
      .maxInlineUniformTotalSize = 4U * 256U,

      /* VK_EXT_map_memory_placed */
      .minPlacedMemoryMapAlignment = pdevice->ws->page_size,

      /* VK_EXT_graphics_pipeline_library */
      .graphicsPipelineLibraryFastLinking = false,
      .graphicsPipelineLibraryIndependentInterpolationDecoration = false,

      /* VK_EXT_multi_draw */
      .maxMultiDrawCount = 2048,

      /* VK_KHR_copy_memory_indirect */
      .supportedQueues = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT,

      /* VK_EXT_nested_command_buffer */
      .maxCommandBufferNestingLevel = UINT32_MAX,

      /* VK_EXT_shader_tile_image */
      .shaderTileImageCoherentReadAccelerated = true,
      .shaderTileImageReadSampleFromPixelRateInvocation = false,
      .shaderTileImageReadFromHelperInvocation = false,

      /* VK_EXT_shader_object */
      .shaderBinaryVersion = 1,

      /* VK_KHR_fragment_shader_barycentric */
      .triStripVertexOrderIndependentOfProvokingVertex = false,

      /* VK_EXT_provoking_vertex */
      .provokingVertexModePerPipeline = true,
      .transformFeedbackPreservesTriangleFanProvokingVertex = false,

      /* Vulkan 1.1 / VK_KHR_robustness2 */
      .robustStorageBufferAccessSizeAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
      .robustUniformBufferAccessSizeAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,

      /* Vulkan 1.2 / VK_KHR_shader_float_controls */
      .denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
      .roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
      .shaderSignedZeroInfNanPreserveFloat16 = true,
      .shaderSignedZeroInfNanPreserveFloat32 = true,
      .shaderSignedZeroInfNanPreserveFloat64 = true,
      .shaderDenormPreserveFloat16 = true,
      .shaderDenormPreserveFloat32 = false,
      .shaderDenormPreserveFloat64 = true,
      /* Emulated by the compiler. */
      .shaderDenormFlushToZeroFloat16 = true,
      .shaderDenormFlushToZeroFloat32 = true,
      .shaderDenormFlushToZeroFloat64 = true,
      .shaderRoundingModeRTEFloat16 = usc_alu_roundingmode_rne,
      .shaderRoundingModeRTEFloat32 = usc_alu_roundingmode_rne,
      /* The soft-fp64 library always rounds to nearest even. */
      .shaderRoundingModeRTEFloat64 = false,
      .shaderRoundingModeRTZFloat16 = !usc_alu_roundingmode_rne,
      .shaderRoundingModeRTZFloat32 = !usc_alu_roundingmode_rne,
      .shaderRoundingModeRTZFloat64 = false,

      /* Vulkan 1.3 / VK_KHR_shader_integer_dot_product */
      .integerDotProduct8BitUnsignedAccelerated = false,
      .integerDotProduct8BitSignedAccelerated = false,
      .integerDotProduct8BitMixedSignednessAccelerated = false,
      .integerDotProduct4x8BitPackedUnsignedAccelerated = false,
      .integerDotProduct4x8BitPackedSignedAccelerated = false,
      .integerDotProduct4x8BitPackedMixedSignednessAccelerated = false,
      .integerDotProduct16BitUnsignedAccelerated = false,
      .integerDotProduct16BitSignedAccelerated = false,
      .integerDotProduct16BitMixedSignednessAccelerated = false,
      .integerDotProduct32BitUnsignedAccelerated = false,
      .integerDotProduct32BitSignedAccelerated = false,
      .integerDotProduct32BitMixedSignednessAccelerated = false,
      .integerDotProduct64BitUnsignedAccelerated = false,
      .integerDotProduct64BitSignedAccelerated = false,
      .integerDotProduct64BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating16BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating16BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated = false,

      /* Vulkan 1.3 / VK_EXT_subgroup_size_control */
      .minSubgroupSize = ROGUE_MAX_INSTANCES_PER_TASK,
      .maxSubgroupSize = ROGUE_MAX_INSTANCES_PER_TASK,
      .maxComputeWorkgroupSubgroups = 128U / ROGUE_MAX_INSTANCES_PER_TASK,
      .requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT,

      /* Vulkan 1.2 / VK_KHR_timeline_semaphore */
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,

      /* Vulkan 1.3 / VK_EXT_texel_buffer_alignment */
      .storageTexelBufferOffsetAlignmentBytes = PVR_TEXEL_BUFFER_OFFSET_ALIGNMENT,
      .storageTexelBufferOffsetSingleTexelAlignment = true,
      .uniformTexelBufferOffsetAlignmentBytes = PVR_TEXEL_BUFFER_OFFSET_ALIGNMENT,
      .uniformTexelBufferOffsetSingleTexelAlignment = false,

      /* Vulkan 1.3 / VK_KHR_maintenance4 */
      .maxBufferSize = max_memory_alloc_size,

      /* Vulkan 1.4 / VK_KHR_maintenance5 */
      .earlyFragmentMultisampleCoverageAfterSampleCounting = true,
      .earlyFragmentSampleMaskTestBeforeSampleCounting = false,
      .depthStencilSwizzleOneSupport = false,
      .polygonModePointSize = false,
      .nonStrictSinglePixelWideLinesUseParallelogram = false,
      .nonStrictWideLinesUseParallelogram = true,

      /* Vulkan 1.4 / VK_EXT_vertex_attribute_divisor / VK_KHR_vertex_attribute_divisor */
      .maxVertexAttribDivisor = UINT32_MAX,
      .supportsNonZeroFirstInstance = true,

      /* VK_EXT_descriptor_buffer: descriptors are the set memory's bytes. */
      .combinedImageSamplerDescriptorSingleArray = true,
      .bufferlessPushDescriptors = false,
      .allowSamplerImageViewPostSubmitCreation = false,
      .descriptorBufferOffsetAlignment = PVR_DESCRIPTOR_BUFFER_ALIGNMENT,
      .maxDescriptorBufferBindings = PVR_MAX_DESCRIPTOR_SETS,
      .maxResourceDescriptorBufferBindings = PVR_MAX_DESCRIPTOR_SETS,
      .maxSamplerDescriptorBufferBindings = PVR_MAX_DESCRIPTOR_SETS,
      .maxEmbeddedImmutableSamplerBindings = PVR_MAX_DESCRIPTOR_SETS,
      .maxEmbeddedImmutableSamplers = 4000U,
      .bufferCaptureReplayDescriptorDataSize = 8,
      .imageCaptureReplayDescriptorDataSize = 0,
      .imageViewCaptureReplayDescriptorDataSize = 0,
      .samplerCaptureReplayDescriptorDataSize = 2 * sizeof(uint32_t),
      .accelerationStructureCaptureReplayDescriptorDataSize = 0,
      .EDBsamplerDescriptorSize = sizeof(struct pvr_sampler_descriptor),
      .combinedImageSamplerDescriptorSize =
         sizeof(struct pvr_combined_image_sampler_descriptor),
      .sampledImageDescriptorSize = sizeof(struct pvr_image_descriptor),
      .storageImageDescriptorSize = sizeof(struct pvr_image_descriptor),
      .uniformTexelBufferDescriptorSize = sizeof(struct pvr_image_descriptor),
      .robustUniformTexelBufferDescriptorSize =
         sizeof(struct pvr_image_descriptor),
      .storageTexelBufferDescriptorSize = sizeof(struct pvr_image_descriptor),
      .robustStorageTexelBufferDescriptorSize =
         sizeof(struct pvr_image_descriptor),
      .uniformBufferDescriptorSize = sizeof(struct pvr_buffer_descriptor),
      .robustUniformBufferDescriptorSize = sizeof(struct pvr_buffer_descriptor),
      .storageBufferDescriptorSize = sizeof(struct pvr_buffer_descriptor),
      .robustStorageBufferDescriptorSize = sizeof(struct pvr_buffer_descriptor),
      .inputAttachmentDescriptorSize = sizeof(struct pvr_image_descriptor),
      .accelerationStructureDescriptorSize = 0,
      .maxSamplerDescriptorBufferRange = UINT32_MAX,
      .maxResourceDescriptorBufferRange = UINT32_MAX,
      .samplerDescriptorBufferAddressSpaceSize = UINT32_MAX,
      .resourceDescriptorBufferAddressSpaceSize = UINT32_MAX,
      .descriptorBufferAddressSpaceSize = UINT32_MAX,

      /* VK_EXT_custom_border_color */
      .maxCustomBorderColorSamplers =
         get_custom_border_color_samplers(&pdevice->dev_info),

      /* EXT_transform_feedback */
      /* Streams other than 0 are geometry shader captures. */
      .maxTransformFeedbackStreams = gs ? PVR_MAX_XFB_STREAMS
                                        : PVR_XFB_MAX_STREAMS,
      .maxTransformFeedbackBuffers = PVR_XFB_MAX_BUFFERS,
      .maxTransformFeedbackBufferSize = UINT32_MAX,
      .maxTransformFeedbackStreamDataSize = PVR_XFB_MAX_DATA_SIZE,
      .maxTransformFeedbackBufferDataSize = PVR_XFB_MAX_DATA_SIZE,
      .maxTransformFeedbackBufferDataStride = PVR_XFB_MAX_DATA_STRIDE,
      .transformFeedbackQueries = true,
      .transformFeedbackStreamsLinesTriangles = false,
      .transformFeedbackRasterizationStreamSelect = gs,
      /* The byte-count draw reads hardware capture state that poly lacks. */
      .transformFeedbackDraw = false,

      /* VK_EXT_physical_device_drm */
      .drmHasPrimary = pdevice->has_primary,
      .drmPrimaryMajor = (int64_t) major(pdevice->primary_devid),
      .drmPrimaryMinor = (int64_t) minor(pdevice->primary_devid),
      .drmHasRender = true,
      .drmRenderMajor = (int64_t) major(pdevice->render_devid),
      .drmRenderMinor = (int64_t) minor(pdevice->render_devid),

      /* Vulkan 1.2 / VK_KHR_depth_stencil_resolve */
      .supportedDepthResolveModes =
         VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_AVERAGE_BIT |
         VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT,
      .supportedStencilResolveModes =
         VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_MIN_BIT |
         VK_RESOLVE_MODE_MAX_BIT,
      .independentResolveNone = true,
      .independentResolve = true,

      /* VK_KHR_push_descriptor */
      .maxPushDescriptors = PVR_MAX_PUSH_DESCRIPTORS,

      /* VK_KHR_line_rasterization */
      .lineSubPixelPrecisionBits = line_sub_pixel_precision_bits,

      /* VK_KHR_maintenance6 */
      .blockTexelViewCompatibleMultipleLayers = true,
      .maxCombinedImageSamplerDescriptorCount = 3,
      .fragmentShadingRateClampCombinerInputs = false,

      /* VK_KHR_maintenance7 */
      .robustFragmentShadingRateAttachmentAccess = false,
      .separateDepthStencilAttachmentAccess = false,
      .maxDescriptorSetTotalUniformBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_UNIFORM_DYNAMIC_BUFFERS,
      .maxDescriptorSetTotalStorageBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_STORAGE_DYNAMIC_BUFFERS,
      .maxDescriptorSetTotalBuffersDynamic = PVR_MAX_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_UNIFORM_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_STORAGE_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = PVR_MAX_DYNAMIC_BUFFERS,

      /* VK_KHR_maintenance9 */
      .image2DViewOf3DSparse = false,
      .defaultVertexAttributeValue =
         VK_DEFAULT_VERTEX_ATTRIBUTE_VALUE_ZERO_ZERO_ZERO_ZERO_KHR,

      /* VK_KHR_maintenance10 */
      .rgba4OpaqueBlackSwizzled = false,
      .resolveSrgbFormatAppliesTransferFunction = true,
      .resolveSrgbFormatSupportsTransferFunctionControl = false,
   };

   /* VK_EXT_shader_module_identifier */
   STATIC_ASSERT(sizeof(vk_shaderModuleIdentifierAlgorithmUUID) ==
                 sizeof(properties->shaderModuleIdentifierAlgorithmUUID));
   memcpy(properties->shaderModuleIdentifierAlgorithmUUID,
          vk_shaderModuleIdentifierAlgorithmUUID,
          sizeof(properties->shaderModuleIdentifierAlgorithmUUID));

   if (strlen(pdevice->instance->drirc.debug.force_vk_devicename) > 0) {
      snprintf(properties->deviceName,
               sizeof(properties->deviceName),
               "%s",
               pdevice->instance->drirc.debug.force_vk_devicename);
   } else if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support)) {
      snprintf(properties->deviceName,
               sizeof(properties->deviceName),
               "PowerVR %s %s MC%u",
               dev_info->ident.series_name,
               dev_info->ident.public_name,
               dev_runtime_info->core_count);
   } else {
      snprintf(properties->deviceName,
               sizeof(properties->deviceName),
               "PowerVR %s %s",
               dev_info->ident.series_name,
               dev_info->ident.public_name);
   }

   /* Layouts change nothing in memory, so every one allows host copies. */
   static const VkImageLayout host_copy_layouts[] = {
      VK_IMAGE_LAYOUT_GENERAL,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      VK_IMAGE_LAYOUT_PREINITIALIZED,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
      VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
   };
   properties->pCopySrcLayouts = (VkImageLayout *)host_copy_layouts;
   properties->copySrcLayoutCount = ARRAY_SIZE(host_copy_layouts);
   properties->pCopyDstLayouts = (VkImageLayout *)host_copy_layouts;
   properties->copyDstLayoutCount = ARRAY_SIZE(host_copy_layouts);
   properties->identicalMemoryTypeRequirements = true;

   return true;
}

static bool pvr_physical_device_setup_pipeline_cache(
   struct pvr_physical_device *const pdevice)
{
#ifdef ENABLE_SHADER_CACHE
   char device_id[BLAKE3_KEY_LEN * 2 + 1];
   char driver_id[BLAKE3_KEY_LEN * 2 + 1];

   _mesa_blake3_format(device_id, pdevice->device_uuid);
   /* The cache UUID: the build plus the settings that change codegen. */
   _mesa_blake3_format(driver_id, pdevice->cache_uuid);

   pdevice->vk.disk_cache = disk_cache_create(device_id, driver_id, 0U);
   return !!pdevice->vk.disk_cache;
#else
   return true;
#endif /* ENABLE_SHADER_CACHE */
}

static void
pvr_get_device_uuid(const struct pvr_device_info *dev_info,
                    uint8_t uuid_out[const static BLAKE3_KEY_LEN])
{
   uint64_t bvnc = pvr_get_packed_bvnc(dev_info);
   static const char *device_str = "pvr";
   blake3_hasher blake3_ctx;

   _mesa_blake3_init(&blake3_ctx);
   _mesa_blake3_update(&blake3_ctx, device_str, strlen(device_str));
   _mesa_blake3_update(&blake3_ctx, &bvnc, sizeof(bvnc));
   _mesa_blake3_final(&blake3_ctx, uuid_out);
}

static void
pvr_get_cache_uuid(const struct pvr_physical_device *const pdevice,
                   uint8_t uuid_out[const static BLAKE3_KEY_LEN])
{
   const struct pvr_instance *instance = pdevice->instance;
   static const char *cache_str = "cache";
   blake3_hasher blake3_ctx;

   _mesa_blake3_init(&blake3_ctx);
   _mesa_blake3_update(&blake3_ctx, cache_str, strlen(cache_str));
   _mesa_blake3_update(&blake3_ctx,
                     pdevice->device_uuid,
                     sizeof(pdevice->device_uuid));
   _mesa_blake3_update(&blake3_ctx,
                     instance->driver_build_sha,
                     sizeof(instance->driver_build_sha));

   /* Shaders embed the lock words' address. */
   _mesa_blake3_update(&blake3_ctx,
                       &pdevice->ws->cas_lock_addr,
                       sizeof(pdevice->ws->cas_lock_addr));

   /* Settings that change the generated code invalidate cached pipelines. */
   const uint32_t pvr_debug = PVR_DEBUG & ~PVR_DEBUG_PCACHE;
   _mesa_blake3_update(&blake3_ctx, &pvr_debug, sizeof(pvr_debug));
   const char *const codegen_env[] = { "PCO_DEBUG", "PCO_SKIP_PASSES",
                                      "PCO_RA_TEMPS" };
   for (unsigned i = 0; i < ARRAY_SIZE(codegen_env); i++) {
      const char *value = os_get_option(codegen_env[i]);
      if (value)
         _mesa_blake3_update(&blake3_ctx, value, strlen(value));
      _mesa_blake3_update(&blake3_ctx, "", 1);
   }

   _mesa_blake3_final(&blake3_ctx, uuid_out);
}

static void
pvr_physical_device_setup_uuids(struct pvr_physical_device *const pdevice)
{
   const struct pvr_instance *instance = pdevice->instance;

   pvr_get_device_uuid(&pdevice->dev_info, pdevice->device_uuid);
   pvr_get_cache_uuid(pdevice, pdevice->cache_uuid);

   memcpy(pdevice->vk.properties.driverUUID,
          instance->driver_build_sha,
          sizeof(pdevice->vk.properties.driverUUID));

   memcpy(pdevice->vk.properties.deviceUUID,
          pdevice->device_uuid,
          sizeof(pdevice->vk.properties.deviceUUID));

   memcpy(pdevice->vk.properties.pipelineCacheUUID,
          pdevice->cache_uuid,
          sizeof(pdevice->vk.properties.pipelineCacheUUID));

   memcpy(pdevice->vk.properties.shaderBinaryUUID,
          pdevice->cache_uuid,
          sizeof(pdevice->vk.properties.shaderBinaryUUID));

   /* Twiddling follows the core, like the device UUID. */
   memcpy(pdevice->vk.properties.optimalTilingLayoutUUID,
          pdevice->device_uuid,
          sizeof(pdevice->vk.properties.optimalTilingLayoutUUID));
}

static bool pvr_device_is_conformant(const struct pvr_device_info *info)
{
   const uint64_t bvnc = pvr_get_packed_bvnc(info);
   switch (bvnc) {
   case PVR_BVNC_PACK(36, 52, 104, 182):
   case PVR_BVNC_PACK(36, 53, 104, 796):
      return true;

   default:
      break;
   }

   return false;
}

/* Minimum required by the Vulkan spec Limits (maxMemoryAllocationSize) */
#define PVR_MAX_MEMORY_ALLOCATION_SIZE (1ull << 30)

static inline uint64_t pvr_compute_heap_size(struct pvr_instance *instance)
{
   uint64_t available_ram =
      os_get_gpu_heap_size(instance->drirc.misc.heap_memory_percent, NULL);
   return MAX2(available_ram, PVR_MAX_MEMORY_ALLOCATION_SIZE);
}

static void
pvr_physical_device_setup_formats(struct pvr_physical_device *const pdevice);

static void pvr_physical_device_init_pdsc(struct pvr_physical_device *pdevice)
{
   pdevice->pdsc_features = 0;
   if (PVR_HAS_FEATURE(&pdevice->dev_info, pds_ddmadt))
      pdevice->pdsc_features |= PDSC_FEATURE_DDMADT;

   pdsc_init();
}

VkResult pvr_physical_device_init(struct pvr_physical_device *pdevice,
                                  struct pvr_instance *instance,
                                  drmDevicePtr drm_render_device,
                                  drmDevicePtr drm_display_device)
{
   struct vk_physical_device_dispatch_table dispatch_table;
   struct vk_device_extension_table supported_extensions;
   struct vk_properties supported_properties;
   struct vk_features supported_features;
   struct pvr_winsys *ws;
   struct stat primary_stat = { 0 }, render_stat = { 0 };
   char *primary_path;
   char *display_path;
   char *render_path;
   VkResult result;

   render_path = vk_strdup(&instance->vk.alloc,
                           drm_render_device->nodes[DRM_NODE_RENDER],
                           VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!render_path) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto err_out;
   }

   if (instance->vk.enabled_extensions.KHR_display && drm_display_device) {
      display_path = vk_strdup(&instance->vk.alloc,
                               drm_display_device->nodes[DRM_NODE_PRIMARY],
                               VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
      if (!display_path) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto err_vk_free_render_path;
      }
   } else {
      display_path = NULL;
   }

   primary_path = drm_render_device->nodes[DRM_NODE_PRIMARY];
   pdevice->has_primary = false;
   pdevice->primary_devid = 0;
   if (!stat(primary_path, &primary_stat)) {
      pdevice->has_primary = true;
      pdevice->primary_devid = primary_stat.st_rdev;
   }

   if (stat(render_path, &render_stat) != 0) {
      result = vk_errorf(instance,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "failed to stat DRM render node %s",
                         render_path);
      goto err_vk_free_display_path;
   }
   pdevice->render_devid = render_stat.st_rdev;

   result =
      pvr_winsys_create(render_path, display_path, true,
                        &instance->vk.alloc, &ws);
   if (result != VK_SUCCESS)
      goto err_vk_free_display_path;

   pdevice->instance = instance;
   pdevice->render_path = render_path;
   pdevice->display_path = display_path;
   pdevice->ws = ws;

   result = ws->ops->device_info_init(ws,
                                      &pdevice->dev_info,
                                      &pdevice->dev_runtime_info);
   if (result != VK_SUCCESS)
      goto err_pvr_winsys_destroy;

   if (!pvr_device_is_conformant(&pdevice->dev_info)) {
      if (!os_get_option("PVR_I_WANT_A_BROKEN_VULKAN_DRIVER")) {
         result = vk_errorf(instance,
                            VK_ERROR_INCOMPATIBLE_DRIVER,
                            "WARNING: powervr is not a conformant Vulkan "
                            "implementation for %s. Pass "
                            "PVR_I_WANT_A_BROKEN_VULKAN_DRIVER=1 if you know "
                            "what you're doing.",
                            pdevice->dev_info.ident.public_name);
         goto err_pvr_winsys_destroy;
      }

      vk_warn_non_conformant_implementation("powervr");
   }

   /* Setup available memory heaps and types */
   pdevice->memory.memoryHeapCount = 1;
   pdevice->memory.memoryHeaps[0].size = pvr_compute_heap_size(instance);
   pdevice->memory.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;

   pdevice->memory.memoryTypeCount = 1;
   pdevice->memory.memoryTypes[0].propertyFlags =
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   pdevice->memory.memoryTypes[0].heapIndex = 0;

   /* Readback memory: CPU-cached, so not coherent with the GPU. */
   if (pdevice->ws->features.supports_cpu_cached_bo) {
      pdevice->memory.memoryTypes[1].propertyFlags =
         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
         VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
      pdevice->memory.memoryTypes[1].heapIndex = 0;
      pdevice->memory.memoryTypeCount = 2;
   }

   /* Transient attachments: backed on allocation like any other memory. */
   const uint32_t lazy = pdevice->memory.memoryTypeCount++;
   pdevice->memory.memoryTypes[lazy].propertyFlags =
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
      VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT;
   pdevice->memory.memoryTypes[lazy].heapIndex = 0;

   pdevice->heaps_budget = vk_memory_budget_acquire(pdevice->render_devid);
   if (!pdevice->heaps_budget) {
      result = vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_pvr_winsys_destroy;
   }

   pvr_physical_device_get_supported_extensions(&supported_extensions,
                                                instance,
                                                &pdevice->dev_info);
   pvr_physical_device_get_supported_features(&pdevice->dev_info,
                                              &supported_features);
   /* 64-bit atomics run under the compare-and-swap lock words. */
   if (!pdevice->ws->cas_lock_addr.addr) {
      supported_extensions.KHR_shader_atomic_int64 = false;
      supported_features.shaderBufferInt64Atomics = false;
      supported_features.shaderSharedInt64Atomics = false;
   }
   /* Residency buffers read a shared dummy page where unbound. */
   if (pvr_sparse_supported(pdevice)) {
      supported_features.sparseBinding = true;
      supported_features.sparseResidencyBuffer = true;
   }
   if (!pvr_physical_device_get_properties(pdevice, &supported_properties)) {
      result = vk_errorf(instance,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to collect physical device properties");
      goto err_vk_memory_budget_release;
   }

   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table,
      &pvr_physical_device_entrypoints,
      true);

   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table,
      &wsi_physical_device_entrypoints,
      false);

   result = vk_physical_device_init(&pdevice->vk,
                                    &instance->vk,
                                    &supported_extensions,
                                    &supported_features,
                                    &supported_properties,
                                    &dispatch_table);
   if (result != VK_SUCCESS)
      goto err_vk_memory_budget_release;

   pvr_physical_device_setup_formats(pdevice);

   pvr_physical_device_setup_uuids(pdevice);

   if (!pvr_physical_device_setup_pipeline_cache(pdevice)) {
      result = vk_errorf(NULL,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to get driver build sha.");
      goto err_vk_physical_device_finish;
   }

   pdevice->vk.supported_sync_types = ws->sync_types;

   pvr_physical_device_init_pdsc(pdevice);

   pdevice->pco_ctx =
      pco_ctx_create(&pdevice->dev_info, &pdevice->dev_runtime_info, NULL);
   if (!pdevice->pco_ctx) {
      result = vk_errorf(instance,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to initialize PCO compiler context");
      goto err_free_pipeline_cache;
   }
   pco_ctx_setup_usclib(pdevice->pco_ctx,
                        pco_usclib_0_nir,
                        sizeof(pco_usclib_0_nir));

   static_assert(PVR_CAS_LOCK_SIZE >= PCO_CAS_LOCK_COUNT * sizeof(uint32_t),
                 "lock words exceed the lock page");
   pco_ctx_set_cas_lock_addr(pdevice->pco_ctx, ws->cas_lock_addr.addr);

   result = pvr_wsi_init(pdevice);
   if (result != VK_SUCCESS) {
      vk_error(instance, result);
      goto err_free_pco_ctx;
   }

   return VK_SUCCESS;

err_free_pco_ctx:
   ralloc_free(pdevice->pco_ctx);

err_free_pipeline_cache:
   pvr_physical_device_free_pipeline_cache(pdevice);

err_vk_physical_device_finish:
   vk_physical_device_finish(&pdevice->vk);

err_vk_memory_budget_release:
   vk_memory_budget_release(pdevice->heaps_budget);

err_pvr_winsys_destroy:
   pvr_winsys_destroy(ws);

err_vk_free_display_path:
   vk_free(&instance->vk.alloc, display_path);

err_vk_free_render_path:
   vk_free(&instance->vk.alloc, render_path);

err_out:
   return result;
}

/* Family 1 is compute and transfer only, family 2 transfer only, for
 * applications that look for a queue without graphics or compute.
 */
const static VkQueueFamilyProperties
   pvr_queue_family_properties[PVR_QUEUE_FAMILY_COUNT] = {
      {
         .queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT |
                       VK_QUEUE_TRANSFER_BIT,
         .queueCount = PVR_MAX_QUEUES,
         .timestampValidBits = 0,
         .minImageTransferGranularity = { 1, 1, 1 },
      },
      {
         .queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
         .queueCount = 1,
         .timestampValidBits = 0,
         .minImageTransferGranularity = { 1, 1, 1 },
      },
      {
         .queueFlags = VK_QUEUE_TRANSFER_BIT,
         .queueCount = 1,
         .timestampValidBits = 0,
         .minImageTransferGranularity = { 1, 1, 1 },
      },
   };

void pvr_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice,
   uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2,
                          out,
                          pQueueFamilyProperties,
                          pQueueFamilyPropertyCount);

   for (uint32_t f = 0; f < PVR_QUEUE_FAMILY_COUNT; f++) {
      vk_outarray_append_typed (VkQueueFamilyProperties2, &out, p) {
         p->queueFamilyProperties = pvr_queue_family_properties[f];
         if (pvr_sparse_supported(pdevice))
            p->queueFamilyProperties.queueFlags |= VK_QUEUE_SPARSE_BINDING_BIT;

         vk_foreach_struct (sType, ext, p->pNext) {
            switch (sType) {
            case VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES: {
               VkQueueFamilyGlobalPriorityProperties
                  *pvr_queue_global_family_properties =
                     (VkQueueFamilyGlobalPriorityProperties *)ext;
               uint32_t priority_index = 0;

               pvr_queue_global_family_properties->priorities[priority_index++] =
                  VK_QUEUE_GLOBAL_PRIORITY_LOW;
               pvr_queue_global_family_properties->priorities[priority_index++] =
                  VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
               /* Granted when the kernel allows it, medium otherwise. */
               pvr_queue_global_family_properties->priorities[priority_index++] =
                  VK_QUEUE_GLOBAL_PRIORITY_HIGH;
               pvr_queue_global_family_properties->priorityCount = priority_index;
               break;
            }
            case VK_STRUCTURE_TYPE_QUEUE_FAMILY_OWNERSHIP_TRANSFER_PROPERTIES_KHR: {
               /* One queue family: no transfers to optimise. */
               VkQueueFamilyOwnershipTransferPropertiesKHR *props = (void *)ext;
               props->optimalImageTransferToQueueFamilies = 0;
               break;
            }
            default:
               vk_debug_ignored_stype(sType);
               break;
            }
         }
      }
   }
}

void pvr_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   pMemoryProperties->memoryProperties = pdevice->memory;

   vk_foreach_struct (sType, ext, pMemoryProperties->pNext) {
         switch (sType) {
         case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT: {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT *pMemoryBudget =
               (VkPhysicalDeviceMemoryBudgetPropertiesEXT *)ext;
            const uint64_t heap_size = pdevice->memory.memoryHeaps[0].size;
            const uint64_t heap_used = vk_memory_budget_used(pdevice->heaps_budget, 0);
            const float percent = 0.9f;

            pMemoryBudget->heapBudget[0] =
               vk_physical_device_heap_budget_from_system(&pdevice->vk,
                                                          percent,
                                                          heap_size,
                                                          heap_used);
            /* From the Vulkan 1.3.278 spec:
             *
             *    "heapUsage is an array of VK_MAX_MEMORY_HEAPS VkDeviceSize
             *    values in which memory usages are returned, with one element
             *    for each memory heap. A heap’s usage is an estimate of how
             *    much memory the process is currently using in that heap."
             */
            pMemoryBudget->heapUsage[0] = heap_used;

            /* From the Vulkan 1.3.278 spec:
             *
             *    "The heapBudget and heapUsage values must be zero for array
             *    elements greater than or equal to
             *    VkPhysicalDeviceMemoryProperties::memoryHeapCount. The
             *    heapBudget value must be non-zero for array elements less than
             *    VkPhysicalDeviceMemoryProperties::memoryHeapCount."
             */
            for (uint32_t i = 1; i < ARRAY_SIZE(pMemoryBudget->heapBudget); i++) {
               pMemoryBudget->heapBudget[i] = 0u;
               pMemoryBudget->heapUsage[i] = 0u;
            }
            break;
         }
         default:
            vk_debug_ignored_stype(sType);
            break;
         }
   }
}

#define PER_ARCH_FUNCS(arch)                                                  \
   VkResult pvr_##arch##_create_device(                                       \
      struct pvr_physical_device *physical_device,                            \
      const VkDeviceCreateInfo *pCreateInfo,                                  \
      const VkAllocationCallbacks *pAllocator,                                \
      VkDevice *pDevice);                                                     \
                                                                              \
   void pvr_##arch##_destroy_device(struct pvr_device *device,                \
                                    const VkAllocationCallbacks *pAllocator); \
                                                                              \
   struct pvr_format_table pvr_##arch##_get_format_table(void)

PER_ARCH_FUNCS(rogue);

VkResult pvr_CreateDevice(VkPhysicalDevice physicalDevice,
                          const VkDeviceCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkDevice *pDevice)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   enum pvr_device_arch arch = pdevice->dev_info.ident.arch;
   VkResult result = VK_ERROR_INITIALIZATION_FAILED;
   PVR_ARCH_DISPATCH_RET(create_device,
                         arch,
                         result,
                         pdevice,
                         pCreateInfo,
                         pAllocator,
                         pDevice);

   return result;
}

void pvr_DestroyDevice(VkDevice _device,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);

   enum pvr_device_arch arch = device->pdevice->dev_info.ident.arch;
   PVR_ARCH_DISPATCH(destroy_device, arch, device, pAllocator);
}

static void
pvr_physical_device_setup_formats(struct pvr_physical_device *const pdevice)
{
   enum pvr_device_arch arch = pdevice->dev_info.ident.arch;
   PVR_ARCH_DISPATCH_RET(get_format_table, arch, pdevice->formats);
}

/* Leave this at the very end, to avoid leakage of HW-defs here */
#define PVR_BUILD_ARCH_ROGUE
#include "pvr_border.h"

static unsigned
get_custom_border_color_samplers(const struct pvr_device_info *dev_info)
{
   assert(dev_info->ident.arch == PVR_DEVICE_ARCH_ROGUE);
   return PVR_BORDER_COLOR_TABLE_NR_CUSTOM_ENTRIES;
}
