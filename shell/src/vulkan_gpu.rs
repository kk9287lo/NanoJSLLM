//! Zero-Crate Native Vulkan 1.1 Compute Backend (`vulkan-1.dll` / `libvulkan.so.1` / `libMoltenVK.dylib`)
//! with Programmatic SPIR-V 1.3 Compute Shader Assembler (ZERO external crates, ZERO Vulkan SDK required).
//!
//! Enables GPU compute acceleration on AMD Radeon, Intel Arc/UHD, Apple MoltenVK, Qualcomm Adreno,
//! and NVIDIA GPUs across Windows, Linux, and macOS.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

type VkResult = i32;
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandPool = u64;
type VkCommandBuffer = *mut c_void;
type VkDeviceMemory = u64;
type VkBuffer = u64;
type VkShaderModule = u64;
type VkDescriptorSetLayout = u64;
type VkPipelineLayout = u64;
type VkPipeline = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkFence = u64;

const VK_SUCCESS: VkResult = 0;

// Structure type constants (Vulkan 1.1 spec)
const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;

const VK_ACCESS_SHADER_WRITE_BIT: u32 = 0x40;
const VK_ACCESS_HOST_READ_BIT: u32 = 0x2000;
const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: u32 = 0x800;
const VK_PIPELINE_STAGE_HOST_BIT: u32 = 0x4000;

const VK_QUEUE_COMPUTE_BIT: u32 = 0x2;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x20;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x2;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x4;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x2;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x1;

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_app_name: *const u8,
    app_ver: u32,
    p_engine_name: *const u8,
    engine_ver: u32,
    api_ver: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_app_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const u8,
    enabled_ext_count: u32,
    pp_enabled_ext_names: *const *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkQueueFamilyProperties {
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
struct VkPhysicalDeviceLimitsPrefix {
    max_image_dims_and_allocs: [u32; 11],
    buffer_image_granularity: u64,
    sparse_address_space_size: u64,
    descriptor_and_stage_caps: [u32; 39],
    max_compute_work_group_count: [u32; 3],
    _tail: [u8; 360],
}

#[repr(C)]
struct VkPhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [u8; 256],
    pipeline_cache_uuid: [u8; 16],
    limits: VkPhysicalDeviceLimitsPrefix,
}

#[repr(C)]
struct VkPhysicalDeviceProperties2 {
    s_type: u32,
    _pad0: u32,
    p_next: *mut c_void,
    properties: VkPhysicalDeviceProperties,
}

#[repr(C)]
struct VkPhysicalDeviceSubgroupProperties {
    s_type: u32,
    _pad0: u32,
    p_next: *mut c_void,
    subgroup_size: u32,
    supported_stages: u32,
    supported_operations: u32,
    quad_operations_in_all_stages: u32,
}

const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1000059001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1000094000;
const VK_SUBGROUP_FEATURE_ARITHMETIC_BIT: u32 = 0x0000_0004;
const VK_ERROR_DEVICE_LOST: VkResult = -4;

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryType {
    property_flags: u32,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryHeap {
    size: u64,
    flags: u32,
    _pad: u32,
}

#[repr(C)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const u8,
    enabled_ext_count: u32,
    pp_enabled_ext_names: *const *const u8,
    p_enabled_features: *const c_void,
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
struct VkMemoryRequirements {
    size: u64,
    alignment: u64,
    memory_type_bits: u32,
    _pad: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: u64,
    memory_type_index: u32,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: u32,
    p_immutable_samplers: *const c_void,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: u32,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    set_layout_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: VkShaderModule,
    p_name: *const u8,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    ty: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: VkDescriptorPool,
    descriptor_set_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: u64,
    range: u64,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const c_void,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    p_wait_dst_stage_mask: *const u32,
    command_buffer_count: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const u64,
}

#[repr(C)]
struct VkFenceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
}

#[repr(C)]
struct VkMemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access_mask: u32,
    dst_access_mask: u32,
}

struct VkFns {
    create_instance: unsafe extern "system" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult,
    destroy_instance: unsafe extern "system" fn(VkInstance, *const c_void),
    enum_phys: unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult,
    get_phys_props: unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties),
    get_phys_props2: Option<unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2)>,
    get_phys_mem_props: unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties),
    get_queue_fam_props: unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties),
    create_device: unsafe extern "system" fn(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult,
    destroy_device: unsafe extern "system" fn(VkDevice, *const c_void),
    get_device_queue: unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue),
    create_buffer: unsafe extern "system" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult,
    destroy_buffer: unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void),
    get_buf_mem_req: unsafe extern "system" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements),
    alloc_mem: unsafe extern "system" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult,
    free_mem: unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void),
    bind_buf_mem: unsafe extern "system" fn(VkDevice, VkBuffer, VkDeviceMemory, u64) -> VkResult,
    map_mem: unsafe extern "system" fn(VkDevice, VkDeviceMemory, u64, u64, u32, *mut *mut c_void) -> VkResult,
    unmap_mem: unsafe extern "system" fn(VkDevice, VkDeviceMemory),
    create_shader: unsafe extern "system" fn(VkDevice, *const VkShaderModuleCreateInfo, *const c_void, *mut VkShaderModule) -> VkResult,
    destroy_shader: unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void),
    create_dsl: unsafe extern "system" fn(VkDevice, *const VkDescriptorSetLayoutCreateInfo, *const c_void, *mut VkDescriptorSetLayout) -> VkResult,
    destroy_dsl: unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void),
    create_pl: unsafe extern "system" fn(VkDevice, *const VkPipelineLayoutCreateInfo, *const c_void, *mut VkPipelineLayout) -> VkResult,
    destroy_pl: unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void),
    create_cp: unsafe extern "system" fn(VkDevice, u64, u32, *const VkComputePipelineCreateInfo, *const c_void, *mut VkPipeline) -> VkResult,
    destroy_pipe: unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void),
    create_dp: unsafe extern "system" fn(VkDevice, *const VkDescriptorPoolCreateInfo, *const c_void, *mut VkDescriptorPool) -> VkResult,
    destroy_dp: unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void),
    alloc_ds: unsafe extern "system" fn(VkDevice, *const VkDescriptorSetAllocateInfo, *mut VkDescriptorSet) -> VkResult,
    update_ds: unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void),
    create_cmd_pool: unsafe extern "system" fn(VkDevice, *const VkCommandPoolCreateInfo, *const c_void, *mut VkCommandPool) -> VkResult,
    destroy_cmd_pool: unsafe extern "system" fn(VkDevice, VkCommandPool, *const c_void),
    alloc_cmd_buf: unsafe extern "system" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult,
    begin_cmd: unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult,
    end_cmd: unsafe extern "system" fn(VkCommandBuffer) -> VkResult,
    cmd_bind_pipe: unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline),
    cmd_bind_ds: unsafe extern "system" fn(VkCommandBuffer, u32, VkPipelineLayout, u32, u32, *const VkDescriptorSet, u32, *const u32),
    cmd_push_const: unsafe extern "system" fn(VkCommandBuffer, VkPipelineLayout, u32, u32, u32, *const c_void),
    cmd_dispatch: unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32),
    cmd_pipeline_barrier: unsafe extern "system" fn(
        VkCommandBuffer,
        u32,
        u32,
        u32,
        u32,
        *const VkMemoryBarrier,
        u32,
        *const c_void,
        u32,
        *const c_void,
    ),
    create_fence: unsafe extern "system" fn(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> VkResult,
    destroy_fence: unsafe extern "system" fn(VkDevice, VkFence, *const c_void),
    wait_fences: unsafe extern "system" fn(VkDevice, u32, *const VkFence, u32, u64) -> VkResult,
    reset_fences: unsafe extern "system" fn(VkDevice, u32, *const VkFence) -> VkResult,
    queue_submit: unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult,
    device_wait_idle: unsafe extern "system" fn(VkDevice) -> VkResult,
}

unsafe impl Send for VkFns {}
unsafe impl Sync for VkFns {}

impl VkFns {
    #[cfg(windows)]
    fn load() -> Result<Self, String> {
        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryA(name: *const u8) -> *mut c_void;
            fn GetProcAddress(h: *mut c_void, name: *const u8) -> *const c_void;
        }
        unsafe {
            let h = LoadLibraryA(b"vulkan-1.dll\0".as_ptr());
            if h.is_null() {
                return Err("vulkan-1.dll not found".to_string());
            }
            Self::load_with(|name| {
                let p = GetProcAddress(h, name.as_ptr());
                if p.is_null() { Err(format!("missing {}", String::from_utf8_lossy(name))) } else { Ok(p) }
            })
        }
    }

    #[cfg(unix)]
    fn load() -> Result<Self, String> {
        use core::ffi::c_char;
        extern "C" {
            fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *const c_void;
        }
        unsafe {
            let mut h: *mut c_void = std::ptr::null_mut();
            for cand in [
                b"libvulkan.so.1\0".as_slice(),
                b"libvulkan.so\0",
                b"libMoltenVK.dylib\0",
                b"libvulkan.1.dylib\0",
            ] {
                h = dlopen(cand.as_ptr() as *const c_char, 1);
                if !h.is_null() { break; }
            }
            if h.is_null() {
                return Err("libvulkan not found".to_string());
            }
            Self::load_with(|name| {
                let p = dlsym(h, name.as_ptr() as *const c_char);
                if p.is_null() { Err(format!("missing {}", String::from_utf8_lossy(name))) } else { Ok(p) }
            })
        }
    }

    #[cfg(not(any(windows, unix)))]
    fn load() -> Result<Self, String> {
        Err("Vulkan unsupported on this OS".to_string())
    }

    unsafe fn load_with(mut sym: impl FnMut(&[u8]) -> Result<*const c_void, String>) -> Result<Self, String> {
        Ok(Self {
            create_instance: std::mem::transmute(sym(b"vkCreateInstance\0")?),
            destroy_instance: std::mem::transmute(sym(b"vkDestroyInstance\0")?),
            enum_phys: std::mem::transmute(sym(b"vkEnumeratePhysicalDevices\0")?),
            get_phys_props: std::mem::transmute(sym(b"vkGetPhysicalDeviceProperties\0")?),
            get_phys_props2: sym(b"vkGetPhysicalDeviceProperties2\0").ok().map(|p| std::mem::transmute(p)),
            get_phys_mem_props: std::mem::transmute(sym(b"vkGetPhysicalDeviceMemoryProperties\0")?),
            get_queue_fam_props: std::mem::transmute(sym(b"vkGetPhysicalDeviceQueueFamilyProperties\0")?),
            create_device: std::mem::transmute(sym(b"vkCreateDevice\0")?),
            destroy_device: std::mem::transmute(sym(b"vkDestroyDevice\0")?),
            get_device_queue: std::mem::transmute(sym(b"vkGetDeviceQueue\0")?),
            create_buffer: std::mem::transmute(sym(b"vkCreateBuffer\0")?),
            destroy_buffer: std::mem::transmute(sym(b"vkDestroyBuffer\0")?),
            get_buf_mem_req: std::mem::transmute(sym(b"vkGetBufferMemoryRequirements\0")?),
            alloc_mem: std::mem::transmute(sym(b"vkAllocateMemory\0")?),
            free_mem: std::mem::transmute(sym(b"vkFreeMemory\0")?),
            bind_buf_mem: std::mem::transmute(sym(b"vkBindBufferMemory\0")?),
            map_mem: std::mem::transmute(sym(b"vkMapMemory\0")?),
            unmap_mem: std::mem::transmute(sym(b"vkUnmapMemory\0")?),
            create_shader: std::mem::transmute(sym(b"vkCreateShaderModule\0")?),
            destroy_shader: std::mem::transmute(sym(b"vkDestroyShaderModule\0")?),
            create_dsl: std::mem::transmute(sym(b"vkCreateDescriptorSetLayout\0")?),
            destroy_dsl: std::mem::transmute(sym(b"vkDestroyDescriptorSetLayout\0")?),
            create_pl: std::mem::transmute(sym(b"vkCreatePipelineLayout\0")?),
            destroy_pl: std::mem::transmute(sym(b"vkDestroyPipelineLayout\0")?),
            create_cp: std::mem::transmute(sym(b"vkCreateComputePipelines\0")?),
            destroy_pipe: std::mem::transmute(sym(b"vkDestroyPipeline\0")?),
            create_dp: std::mem::transmute(sym(b"vkCreateDescriptorPool\0")?),
            destroy_dp: std::mem::transmute(sym(b"vkDestroyDescriptorPool\0")?),
            alloc_ds: std::mem::transmute(sym(b"vkAllocateDescriptorSets\0")?),
            update_ds: std::mem::transmute(sym(b"vkUpdateDescriptorSets\0")?),
            create_cmd_pool: std::mem::transmute(sym(b"vkCreateCommandPool\0")?),
            destroy_cmd_pool: std::mem::transmute(sym(b"vkDestroyCommandPool\0")?),
            alloc_cmd_buf: std::mem::transmute(sym(b"vkAllocateCommandBuffers\0")?),
            begin_cmd: std::mem::transmute(sym(b"vkBeginCommandBuffer\0")?),
            end_cmd: std::mem::transmute(sym(b"vkEndCommandBuffer\0")?),
            cmd_bind_pipe: std::mem::transmute(sym(b"vkCmdBindPipeline\0")?),
            cmd_bind_ds: std::mem::transmute(sym(b"vkCmdBindDescriptorSets\0")?),
            cmd_push_const: std::mem::transmute(sym(b"vkCmdPushConstants\0")?),
            cmd_dispatch: std::mem::transmute(sym(b"vkCmdDispatch\0")?),
            cmd_pipeline_barrier: std::mem::transmute(sym(b"vkCmdPipelineBarrier\0")?),
            create_fence: std::mem::transmute(sym(b"vkCreateFence\0")?),
            destroy_fence: std::mem::transmute(sym(b"vkDestroyFence\0")?),
            wait_fences: std::mem::transmute(sym(b"vkWaitForFences\0")?),
            reset_fences: std::mem::transmute(sym(b"vkResetFences\0")?),
            queue_submit: std::mem::transmute(sym(b"vkQueueSubmit\0")?),
            device_wait_idle: std::mem::transmute(sym(b"vkDeviceWaitIdle\0")?),
        })
    }
}

// ============================================================================
// Programmatic SPIR-V 1.3 Compute Shader Assembler (Zero External Tools!)
// ============================================================================

struct SpirvAsm {
    words: Vec<u32>,
    next_id: u32,
}

impl SpirvAsm {
    fn new() -> Self {
        Self { words: Vec::with_capacity(512), next_id: 1 }
    }
    fn id(&mut self) -> u32 {
        let v = self.next_id;
        self.next_id += 1;
        v
    }
    fn op(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | (opcode as u32));
        self.words.extend_from_slice(operands);
    }
    fn op_str(&mut self, opcode: u16, prefix: &[u32], s: &str, suffix: &[u32]) {
        let sb = s.as_bytes();
        let sw = (sb.len() + 4) / 4; // includes NUL
        let wc = (1 + prefix.len() + sw + suffix.len()) as u32;
        self.words.push((wc << 16) | (opcode as u32));
        self.words.extend_from_slice(prefix);
        for chunk_i in 0..sw {
            let mut w = 0u32;
            for b in 0..4 {
                let idx = chunk_i * 4 + b;
                if idx < sb.len() {
                    w |= (sb[idx] as u32) << (b * 8);
                }
            }
            self.words.push(w);
        }
        self.words.extend_from_slice(suffix);
    }
    fn finish(self, bound: u32) -> Vec<u32> {
        let mut out = Vec::with_capacity(5 + self.words.len());
        out.push(0x0723_0203); // SPIR-V magic
        out.push(0x0001_0300); // SPIR-V 1.3
        out.push(0);           // generator
        out.push(bound.max(self.next_id)); // id bound
        out.push(0);           // reserved
        out.extend_from_slice(&self.words);
        out
    }
}

/// Assemble a 100% spec-compliant SPIR-V 1.3 compute shader:
/// `layout(local_size_x = 64) in;`
/// `layout(set=0, binding=0) buffer W { float w[]; };`
/// `layout(set=0, binding=1) buffer X { float x[]; };`
/// `layout(set=0, binding=2) buffer Y { float y[]; };`
/// `layout(push_constant) uniform PC { uint rows; uint cols; } pc;`
/// `void main() { uint r = gl_GlobalInvocationID.x; if (r >= pc.rows) return; float acc = 0.0; for (uint c = 0; c < pc.cols; ++c) acc += w[r*pc.cols + c] * x[c]; y[r] = acc; }`
pub fn build_spirv_gemv_f32() -> Vec<u32> {
    // IDs:
    // Types:
    //  1 = void, 2 = fn()void, 3 = uint(u32), 4 = float(f32), 5 = bool, 6 = v3uint
    //  7 = ptr Input v3uint, 8 = var gl_GlobalInvocationID
    //  9 = RuntimeArray<f32>, 10 = Struct{RuntimeArray<f32>} (SSBO)
    // 11 = ptr StorageBuffer Struct10, 12 = var W (b0), 13 = var X (b1), 14 = var Y (b2)
    // 15 = Struct{u32, u32} (PushConstant), 16 = ptr PushConstant Struct15, 17 = var PC
    // 18 = ptr PushConstant u32, 19 = ptr StorageBuffer f32, 20 = ptr Input u32
    // 21 = ptr Function u32, 22 = ptr Function f32
    // Constants: 23 = u32(0), 24 = u32(1), 25 = f32(0.0)
    // Function IDs: 30 = main, 31 = entry_lbl, 32 = body_lbl, 33 = loop_hdr, 34 = loop_body,
    //   35 = loop_cont, 36 = loop_exit, 37 = ret_lbl
    // Temps: 40..65
    let mut a = SpirvAsm::new();
    a.op(17, &[1]); // OpCapability Shader
    a.op(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    a.op_str(15, &[5, 30], "main", &[8]); // OpEntryPoint GLCompute %30 "main" %8
    a.op(16, &[30, 17, 64, 1, 1]); // OpExecutionMode %30 LocalSize 64 1 1

    // Decorations
    a.op(71, &[8, 11, 28]); // OpDecorate %8 BuiltIn GlobalInvocationId
    a.op(71, &[9, 6, 4]);   // OpDecorate %9 ArrayStride 4
    a.op(71, &[10, 2]);     // OpDecorate %10 Block
    a.op(72, &[10, 0, 35, 0]); // OpMemberDecorate %10 0 Offset 0
    a.op(71, &[12, 34, 0]); // DescriptorSet 0
    a.op(71, &[12, 33, 0]); // Binding 0 (W)
    a.op(71, &[13, 34, 0]);
    a.op(71, &[13, 33, 1]); // Binding 1 (X)
    a.op(71, &[14, 34, 0]);
    a.op(71, &[14, 33, 2]); // Binding 2 (Y)
    a.op(71, &[15, 2]);     // OpDecorate %15 Block (PushConstant)
    a.op(72, &[15, 0, 35, 0]); // rows offset 0
    a.op(72, &[15, 1, 35, 4]); // cols offset 4

    // Types & Constants
    a.op(19, &[1]);             // OpTypeVoid
    a.op(33, &[2, 1]);          // OpTypeFunction %1
    a.op(21, &[3, 32, 0]);      // OpTypeInt 32 0 (u32)
    a.op(22, &[4, 32]);         // OpTypeFloat 32 (f32)
    a.op(20, &[5]);             // OpTypeBool
    a.op(23, &[6, 3, 3]);       // OpTypeVector u32 3
    a.op(32, &[7, 1, 6]);       // OpTypePointer Input %6
    a.op(59, &[7, 8, 1]);       // OpVariable Input %8
    a.op(29, &[9, 4]);          // OpTypeRuntimeArray f32
    a.op(30, &[10, 9]);         // OpTypeStruct %9
    a.op(32, &[11, 12, 10]);    // OpTypePointer StorageBuffer(12) %10
    a.op(59, &[11, 12, 12]);    // var W
    a.op(59, &[11, 13, 12]);    // var X
    a.op(59, &[11, 14, 12]);    // var Y
    a.op(30, &[15, 3, 3]);      // OpTypeStruct {u32, u32}
    a.op(32, &[16, 9, 15]);     // OpTypePointer PushConstant(9) %15
    a.op(59, &[16, 17, 9]);     // var PC
    a.op(32, &[18, 9, 3]);      // OpTypePointer PushConstant u32
    a.op(32, &[19, 12, 4]);     // OpTypePointer StorageBuffer f32
    a.op(32, &[20, 1, 3]);      // OpTypePointer Input u32
    a.op(32, &[21, 7, 3]);      // OpTypePointer Function u32
    a.op(32, &[22, 7, 4]);      // OpTypePointer Function f32
    a.op(43, &[3, 23, 0]);      // u32(0)
    a.op(43, &[3, 24, 1]);      // u32(1)
    a.op(43, &[4, 25, 0]);      // f32(0.0)

    // Function main()
    a.op(54, &[1, 30, 0, 2]);   // OpFunction %1 %30 None %2
    a.op(248, &[31]);           // OpLabel %31
    a.op(59, &[21, 40, 7]);     // var c : u32
    a.op(59, &[22, 41, 7]);     // var acc : f32
    // r = gl_GlobalInvocationID.x
    a.op(65, &[20, 42, 8, 23]); // OpAccessChain %42 = &gl_GlobalInvocationID.x
    a.op(61, &[3, 43, 42]);     // %43 = r
    // rows = pc.rows, cols = pc.cols
    a.op(65, &[18, 44, 17, 23]);
    a.op(61, &[3, 45, 44]);     // %45 = rows
    a.op(65, &[18, 46, 17, 24]);
    a.op(61, &[3, 47, 46]);     // %47 = cols
    // if (r >= rows) goto ret_lbl else body_lbl
    a.op(175, &[5, 48, 43, 45]); // OpUGreaterThanEqual %48 = (r >= rows)
    a.op(247, &[37, 0]);         // OpSelectionMerge %37 None
    a.op(250, &[48, 37, 32]);    // OpBranchConditional %48 %37 %32

    // body_lbl:
    a.op(248, &[32]);
    a.op(132, &[3, 49, 43, 47]); // %49 = r * cols
    a.op(62, &[40, 23]);         // c = 0
    a.op(62, &[41, 25]);         // acc = 0.0
    a.op(249, &[33]);            // OpBranch %33 (loop_hdr)

    // loop_hdr:
    a.op(248, &[33]);
    a.op(61, &[3, 50, 40]);      // %50 = c
    a.op(177, &[5, 51, 50, 47]); // OpULessThan %51 = (c < cols)
    a.op(246, &[36, 35, 0]);     // OpLoopMerge %36 %35 None
    a.op(250, &[51, 34, 36]);    // OpBranchConditional %51 %34 %36

    // loop_body:
    a.op(248, &[34]);
    a.op(128, &[3, 52, 49, 50]); // %52 = r * cols + c
    a.op(65, &[19, 53, 12, 23, 52]); // &W[r*cols + c]
    a.op(61, &[4, 54, 53]);      // %54 = W[...]
    a.op(65, &[19, 55, 13, 23, 50]); // &X[c]
    a.op(61, &[4, 56, 55]);      // %56 = X[c]
    a.op(133, &[4, 57, 54, 56]); // OpFMul %57 = W * X
    a.op(61, &[4, 58, 41]);      // %58 = acc
    a.op(129, &[4, 59, 58, 57]); // OpFAdd %59 = acc + W*X
    a.op(62, &[41, 59]);         // acc = %59
    a.op(249, &[35]);            // OpBranch %35

    // loop_cont:
    a.op(248, &[35]);
    a.op(128, &[3, 60, 50, 24]); // %60 = c + 1
    a.op(62, &[40, 60]);         // c = %60
    a.op(249, &[33]);            // OpBranch %33

    // loop_exit:
    a.op(248, &[36]);
    a.op(61, &[4, 61, 41]);      // %61 = acc
    a.op(65, &[19, 62, 14, 23, 43]); // &Y[r]
    a.op(62, &[62, 61]);         // Y[r] = acc
    a.op(249, &[37]);            // OpBranch %37

    // ret_lbl:
    a.op(248, &[37]);
    a.op(253, &[]);              // OpReturn
    a.op(56, &[]);               // OpFunctionEnd

    a.finish(64)
}

/// Assemble a SPIR-V 1.3 Subgroup (`OpGroupNonUniformFAdd`) F32 GEMV shader
/// parameterized by hardware `sg_size` (`8`, `16`, `32`, `64` — Intel SIMD8/16, Mesa llvmpipe, NVIDIA/Apple 32, AMD Wave64).
pub fn build_spirv_gemv_f32_subgroup() -> Vec<u32> {
    build_spirv_gemv_f32_subgroup_for(32)
}

pub fn build_spirv_gemv_f32_subgroup_for(sg_size: u32) -> Vec<u32> {
    let sg = sg_size.clamp(4, 64);
    let mut a = SpirvAsm::new();
    let t_void = a.id(); let t_fn = a.id(); let t_u32 = a.id(); let t_f32 = a.id();
    let t_bool = a.id(); let t_v3u = a.id();
    let p_in_v3u = a.id(); let v_wgid = a.id(); let v_lid = a.id();
    let t_arr_f32 = a.id(); let t_ssbo_f32 = a.id(); let p_ssbo = a.id();
    let v_w = a.id(); let v_x = a.id(); let v_y = a.id();
    let t_pc = a.id(); let p_pc = a.id(); let v_pc = a.id();
    let p_pc_u32 = a.id(); let p_ssbo_f32 = a.id(); let p_in_u32 = a.id();
    let p_fn_u32 = a.id(); let p_fn_f32 = a.id();
    let c_u0 = a.id(); let c_u1 = a.id(); let c_u3 = a.id(); let c_sg = a.id(); let c_f0 = a.id();
    let f_main = a.id();
    let l_entry = a.id(); let l_body = a.id(); let l_lhdr = a.id(); let l_lbody = a.id();
    let l_lcont = a.id(); let l_lexit = a.id(); let l_store = a.id(); let l_after = a.id(); let l_ret = a.id();

    a.op(17, &[1]);  // OpCapability Shader
    a.op(17, &[61]); // OpCapability GroupNonUniform
    a.op(17, &[63]); // OpCapability GroupNonUniformArithmetic
    a.op(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    a.op_str(15, &[5, f_main], "main", &[v_wgid, v_lid]);
    a.op(16, &[f_main, 17, sg, 1, 1]); // LocalSize sg 1 1

    a.op(71, &[v_wgid, 11, 26]); // BuiltIn WorkgroupId
    a.op(71, &[v_lid, 11, 27]);  // BuiltIn LocalInvocationId
    a.op(71, &[t_arr_f32, 6, 4]);
    a.op(71, &[t_ssbo_f32, 2]);
    a.op(72, &[t_ssbo_f32, 0, 35, 0]);
    a.op(71, &[v_w, 34, 0]); a.op(71, &[v_w, 33, 0]);
    a.op(71, &[v_x, 34, 0]); a.op(71, &[v_x, 33, 1]);
    a.op(71, &[v_y, 34, 0]); a.op(71, &[v_y, 33, 2]);
    a.op(71, &[t_pc, 2]);
    a.op(72, &[t_pc, 0, 35, 0]);
    a.op(72, &[t_pc, 1, 35, 4]);

    a.op(19, &[t_void]);
    a.op(33, &[t_fn, t_void]);
    a.op(21, &[t_u32, 32, 0]);
    a.op(22, &[t_f32, 32]);
    a.op(20, &[t_bool]);
    a.op(23, &[t_v3u, t_u32, 3]);
    a.op(32, &[p_in_v3u, 1, t_v3u]);
    a.op(59, &[p_in_v3u, v_wgid, 1]);
    a.op(59, &[p_in_v3u, v_lid, 1]);
    a.op(29, &[t_arr_f32, t_f32]);
    a.op(30, &[t_ssbo_f32, t_arr_f32]);
    a.op(32, &[p_ssbo, 12, t_ssbo_f32]);
    a.op(59, &[p_ssbo, v_w, 12]);
    a.op(59, &[p_ssbo, v_x, 12]);
    a.op(59, &[p_ssbo, v_y, 12]);
    a.op(30, &[t_pc, t_u32, t_u32]);
    a.op(32, &[p_pc, 9, t_pc]);
    a.op(59, &[p_pc, v_pc, 9]);
    a.op(32, &[p_pc_u32, 9, t_u32]);
    a.op(32, &[p_ssbo_f32, 12, t_f32]);
    a.op(32, &[p_in_u32, 1, t_u32]);
    a.op(32, &[p_fn_u32, 7, t_u32]);
    a.op(32, &[p_fn_f32, 7, t_f32]);
    a.op(43, &[t_u32, c_u0, 0]);
    a.op(43, &[t_u32, c_u1, 1]);
    a.op(43, &[t_u32, c_u3, 3]);   // Scope::Subgroup = 3
    a.op(43, &[t_u32, c_sg, sg]);
    a.op(43, &[t_f32, c_f0, 0]);

    a.op(54, &[t_void, f_main, 0, t_fn]);
    a.op(248, &[l_entry]);
    let var_c = a.id(); a.op(59, &[p_fn_u32, var_c, 7]);
    let var_acc = a.id(); a.op(59, &[p_fn_f32, var_acc, 7]);
    let p_r = a.id(); a.op(65, &[p_in_u32, p_r, v_wgid, c_u0]);
    let r = a.id(); a.op(61, &[t_u32, r, p_r]);
    let p_l = a.id(); a.op(65, &[p_in_u32, p_l, v_lid, c_u0]);
    let lane = a.id(); a.op(61, &[t_u32, lane, p_l]);
    let p_rows = a.id(); a.op(65, &[p_pc_u32, p_rows, v_pc, c_u0]);
    let rows = a.id(); a.op(61, &[t_u32, rows, p_rows]);
    let p_cols = a.id(); a.op(65, &[p_pc_u32, p_cols, v_pc, c_u1]);
    let cols = a.id(); a.op(61, &[t_u32, cols, p_cols]);
    let oob = a.id(); a.op(175, &[t_bool, oob, r, rows]);
    a.op(247, &[l_ret, 0]);
    a.op(250, &[oob, l_ret, l_body]);

    a.op(248, &[l_body]);
    let rbase = a.id(); a.op(132, &[t_u32, rbase, r, cols]);
    a.op(62, &[var_c, lane]);
    a.op(62, &[var_acc, c_f0]);
    a.op(249, &[l_lhdr]);

    a.op(248, &[l_lhdr]);
    let cv = a.id(); a.op(61, &[t_u32, cv, var_c]);
    let cond = a.id(); a.op(177, &[t_bool, cond, cv, cols]);
    a.op(246, &[l_lexit, l_lcont, 0]);
    a.op(250, &[cond, l_lbody, l_lexit]);

    a.op(248, &[l_lbody]);
    let widx = a.id(); a.op(128, &[t_u32, widx, rbase, cv]);
    let pw = a.id(); a.op(65, &[p_ssbo_f32, pw, v_w, c_u0, widx]);
    let wv = a.id(); a.op(61, &[t_f32, wv, pw]);
    let px = a.id(); a.op(65, &[p_ssbo_f32, px, v_x, c_u0, cv]);
    let xv = a.id(); a.op(61, &[t_f32, xv, px]);
    let prod = a.id(); a.op(133, &[t_f32, prod, wv, xv]);
    let acc0 = a.id(); a.op(61, &[t_f32, acc0, var_acc]);
    let acc1 = a.id(); a.op(129, &[t_f32, acc1, acc0, prod]);
    a.op(62, &[var_acc, acc1]);
    a.op(249, &[l_lcont]);

    a.op(248, &[l_lcont]);
    let cnext = a.id(); a.op(128, &[t_u32, cnext, cv, c_sg]);
    a.op(62, &[var_c, cnext]);
    a.op(249, &[l_lhdr]);

    a.op(248, &[l_lexit]);
    let fin_acc = a.id(); a.op(61, &[t_f32, fin_acc, var_acc]);
    // OpGroupNonUniformFAdd (350): ResultType, ResultId, Scope(Subgroup=3), GroupOp(Reduce=0), Value
    let sg_sum = a.id(); a.op(350, &[t_f32, sg_sum, c_u3, 0, fin_acc]);
    let is_l0 = a.id(); a.op(170, &[t_bool, is_l0, lane, c_u0]);
    a.op(247, &[l_after, 0]);
    a.op(250, &[is_l0, l_store, l_after]);

    a.op(248, &[l_store]);
    let py = a.id(); a.op(65, &[p_ssbo_f32, py, v_y, c_u0, r]);
    a.op(62, &[py, sg_sum]);
    a.op(249, &[l_after]);

    a.op(248, &[l_after]);
    a.op(249, &[l_ret]);

    a.op(248, &[l_ret]);
    a.op(253, &[]);
    a.op(56, &[]);

    a.finish(0)
}

/// Helper: emit SPIR-V unaligned byte load `uint b = (W[byte_off >> 2] >> ((byte_off & 3) * 8)) & 0xFF`
#[allow(clippy::too_many_arguments)]
fn emit_read_u8(
    a: &mut SpirvAsm,
    t_u32: u32,
    p_ssbo_u32: u32,
    v_w: u32,
    c_u0: u32,
    c_u2: u32,
    c_u3: u32,
    c_u8: u32,
    c_ff: u32,
    byte_off: u32,
) -> u32 {
    let widx = a.id(); a.op(194, &[t_u32, widx, byte_off, c_u2]); // ShiftRightLogical >> 2
    let rem = a.id(); a.op(199, &[t_u32, rem, byte_off, c_u3]);   // BitwiseAnd & 3
    let sh = a.id(); a.op(132, &[t_u32, sh, rem, c_u8]);          // IMul * 8
    let ptr = a.id(); a.op(65, &[p_ssbo_u32, ptr, v_w, c_u0, widx]);
    let word = a.id(); a.op(61, &[t_u32, word, ptr]);
    let shifted = a.id(); a.op(194, &[t_u32, shifted, word, sh]);
    let byte = a.id(); a.op(199, &[t_u32, byte, shifted, c_ff]);
    byte
}

/// Helper: emit SPIR-V unaligned little-endian `u16` -> `f32` via `GLSL.std.450 UnpackHalf2x16`.
#[allow(clippy::too_many_arguments)]
fn emit_read_f16(
    a: &mut SpirvAsm,
    ext_glsl: u32,
    t_u32: u32,
    t_f32: u32,
    t_v2f: u32,
    p_ssbo_u32: u32,
    v_w: u32,
    c_u0: u32,
    c_u1: u32,
    c_u2: u32,
    c_u3: u32,
    c_u8: u32,
    c_ff: u32,
    byte_off: u32,
) -> u32 {
    let b0 = emit_read_u8(a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, byte_off);
    let off1 = a.id(); a.op(128, &[t_u32, off1, byte_off, c_u1]);
    let b1 = emit_read_u8(a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, off1);
    let b1_hi = a.id(); a.op(196, &[t_u32, b1_hi, b1, c_u8]); // ShiftLeftLogical << 8
    let h16 = a.id(); a.op(197, &[t_u32, h16, b0, b1_hi]);    // BitwiseOr
    // GLSL.std.450 UnpackHalf2x16 = opcode 62
    let v2 = a.id(); a.op(12, &[t_v2f, v2, ext_glsl, 62, h16]);
    let f = a.id(); a.op(81, &[t_f32, f, v2, 0]);             // CompositeExtract .x
    f
}

/// Assemble a SPIR-V 1.3 Subgroup (`OpGroupNonUniformFAdd`) Q4_0 GEMV compute shader!
/// `binding 0 = uint[] raw Q4_0 bytes (18B/32w)`, `binding 1 = float[] X`, `binding 2 = float[] Y`.
pub fn build_spirv_gemv_q4_0_subgroup() -> Vec<u32> {
    build_spirv_gemv_q4_0_subgroup_for(32)
}

pub fn build_spirv_gemv_q4_0_subgroup_for(sg_size: u32) -> Vec<u32> {
    let sg = sg_size.clamp(4, 64);
    let mut a = SpirvAsm::new();
    let ext_glsl = a.id();
    let t_void = a.id(); let t_fn = a.id(); let t_u32 = a.id(); let t_i32 = a.id();
    let t_f32 = a.id(); let t_bool = a.id(); let t_v3u = a.id(); let t_v2f = a.id();
    let p_in_v3u = a.id(); let v_wgid = a.id(); let v_lid = a.id();
    let t_arr_u32 = a.id(); let t_ssbo_u32 = a.id(); let p_ssbo_u = a.id();
    let t_arr_f32 = a.id(); let t_ssbo_f32 = a.id(); let p_ssbo_f = a.id();
    let v_w = a.id(); let v_x = a.id(); let v_y = a.id();
    let t_pc = a.id(); let p_pc = a.id(); let v_pc = a.id();
    let p_pc_u32 = a.id(); let p_ssbo_u32 = a.id(); let p_ssbo_f32 = a.id(); let p_in_u32 = a.id();
    let p_fn_u32 = a.id(); let p_fn_f32 = a.id();
    let c_u0 = a.id(); let c_u1 = a.id(); let c_u2 = a.id(); let c_u3 = a.id();
    let c_u4 = a.id(); let c_u5 = a.id(); let c_u8 = a.id(); let c_u15 = a.id();
    let c_u16 = a.id(); let c_u18 = a.id(); let c_u32 = a.id(); let c_ff = a.id();
    let c_f0 = a.id(); let c_f8 = a.id();
    let f_main = a.id();
    let l_entry = a.id(); let l_body = a.id(); let l_bhdr = a.id(); let l_bbody = a.id();
    let l_jhdr = a.id(); let l_jbody = a.id(); let l_jcont = a.id(); let l_jexit = a.id();
    let l_bcont = a.id(); let l_bexit = a.id(); let l_store = a.id(); let l_after = a.id(); let l_ret = a.id();

    a.op(17, &[1]);  // Shader
    a.op(17, &[61]); // GroupNonUniform
    a.op(17, &[63]); // GroupNonUniformArithmetic
    a.op_str(11, &[ext_glsl], "GLSL.std.450", &[]);
    a.op(14, &[0, 1]);
    a.op_str(15, &[5, f_main], "main", &[v_wgid, v_lid]);
    a.op(16, &[f_main, 17, sg, 1, 1]);

    a.op(71, &[v_wgid, 11, 26]);
    a.op(71, &[v_lid, 11, 27]);
    a.op(71, &[t_arr_u32, 6, 4]);
    a.op(71, &[t_ssbo_u32, 2]); a.op(72, &[t_ssbo_u32, 0, 35, 0]);
    a.op(71, &[t_arr_f32, 6, 4]);
    a.op(71, &[t_ssbo_f32, 2]); a.op(72, &[t_ssbo_f32, 0, 35, 0]);
    a.op(71, &[v_w, 34, 0]); a.op(71, &[v_w, 33, 0]);
    a.op(71, &[v_x, 34, 0]); a.op(71, &[v_x, 33, 1]);
    a.op(71, &[v_y, 34, 0]); a.op(71, &[v_y, 33, 2]);
    a.op(71, &[t_pc, 2]); a.op(72, &[t_pc, 0, 35, 0]); a.op(72, &[t_pc, 1, 35, 4]);

    a.op(19, &[t_void]);
    a.op(33, &[t_fn, t_void]);
    a.op(21, &[t_u32, 32, 0]);
    a.op(21, &[t_i32, 32, 1]);
    a.op(22, &[t_f32, 32]);
    a.op(20, &[t_bool]);
    a.op(23, &[t_v3u, t_u32, 3]);
    a.op(23, &[t_v2f, t_f32, 2]);
    a.op(32, &[p_in_v3u, 1, t_v3u]);
    a.op(59, &[p_in_v3u, v_wgid, 1]);
    a.op(59, &[p_in_v3u, v_lid, 1]);
    a.op(29, &[t_arr_u32, t_u32]); a.op(30, &[t_ssbo_u32, t_arr_u32]); a.op(32, &[p_ssbo_u, 12, t_ssbo_u32]);
    a.op(29, &[t_arr_f32, t_f32]); a.op(30, &[t_ssbo_f32, t_arr_f32]); a.op(32, &[p_ssbo_f, 12, t_ssbo_f32]);
    a.op(59, &[p_ssbo_u, v_w, 12]);
    a.op(59, &[p_ssbo_f, v_x, 12]);
    a.op(59, &[p_ssbo_f, v_y, 12]);
    a.op(30, &[t_pc, t_u32, t_u32]); a.op(32, &[p_pc, 9, t_pc]); a.op(59, &[p_pc, v_pc, 9]);
    a.op(32, &[p_pc_u32, 9, t_u32]);
    a.op(32, &[p_ssbo_u32, 12, t_u32]);
    a.op(32, &[p_ssbo_f32, 12, t_f32]);
    a.op(32, &[p_in_u32, 1, t_u32]);
    a.op(32, &[p_fn_u32, 7, t_u32]);
    a.op(32, &[p_fn_f32, 7, t_f32]);
    a.op(43, &[t_u32, c_u0, 0]); a.op(43, &[t_u32, c_u1, 1]); a.op(43, &[t_u32, c_u2, 2]);
    a.op(43, &[t_u32, c_u3, 3]); a.op(43, &[t_u32, c_u4, 4]); a.op(43, &[t_u32, c_u5, 5]);
    a.op(43, &[t_u32, c_u8, 8]); a.op(43, &[t_u32, c_u15, 15]); a.op(43, &[t_u32, c_u16, 16]);
    a.op(43, &[t_u32, c_u18, 18]); a.op(43, &[t_u32, c_u32, 32]); a.op(43, &[t_u32, c_ff, 255]);
    a.op(43, &[t_f32, c_f0, 0]);
    a.op(43, &[t_f32, c_f8, 8.0f32.to_bits()]);
    let c_sg = match sg {
        4 => c_u4,
        8 => c_u8,
        16 => c_u16,
        32 => c_u32,
        _ => {
            let id = a.id();
            a.op(43, &[t_u32, id, sg]);
            id
        }
    };

    a.op(54, &[t_void, f_main, 0, t_fn]);
    a.op(248, &[l_entry]);
    let var_b = a.id(); a.op(59, &[p_fn_u32, var_b, 7]);
    let var_j = a.id(); a.op(59, &[p_fn_u32, var_j, 7]);
    let var_acc = a.id(); a.op(59, &[p_fn_f32, var_acc, 7]);
    let var_s = a.id(); a.op(59, &[p_fn_f32, var_s, 7]);
    let p_r = a.id(); a.op(65, &[p_in_u32, p_r, v_wgid, c_u0]);
    let r = a.id(); a.op(61, &[t_u32, r, p_r]);
    let p_l = a.id(); a.op(65, &[p_in_u32, p_l, v_lid, c_u0]);
    let lane = a.id(); a.op(61, &[t_u32, lane, p_l]);
    let p_rows = a.id(); a.op(65, &[p_pc_u32, p_rows, v_pc, c_u0]);
    let rows = a.id(); a.op(61, &[t_u32, rows, p_rows]);
    let p_cols = a.id(); a.op(65, &[p_pc_u32, p_cols, v_pc, c_u1]);
    let cols = a.id(); a.op(61, &[t_u32, cols, p_cols]);
    let oob = a.id(); a.op(175, &[t_bool, oob, r, rows]);
    a.op(247, &[l_ret, 0]);
    a.op(250, &[oob, l_ret, l_body]);

    a.op(248, &[l_body]);
    let nb = a.id(); a.op(194, &[t_u32, nb, cols, c_u5]); // cols >> 5
    let r_nb = a.id(); a.op(132, &[t_u32, r_nb, r, nb]);
    let r_off = a.id(); a.op(132, &[t_u32, r_off, r_nb, c_u18]); // r * nb * 18
    a.op(62, &[var_b, lane]);
    a.op(62, &[var_acc, c_f0]);
    a.op(249, &[l_bhdr]);

    a.op(248, &[l_bhdr]);
    let bv = a.id(); a.op(61, &[t_u32, bv, var_b]);
    let bcond = a.id(); a.op(177, &[t_bool, bcond, bv, nb]);
    a.op(246, &[l_bexit, l_bcont, 0]);
    a.op(250, &[bcond, l_bbody, l_bexit]);

    a.op(248, &[l_bbody]);
    let boff0 = a.id(); a.op(132, &[t_u32, boff0, bv, c_u18]);
    let p = a.id(); a.op(128, &[t_u32, p, r_off, boff0]);
    let d_scale = emit_read_f16(&mut a, ext_glsl, t_u32, t_f32, t_v2f, p_ssbo_u32, v_w, c_u0, c_u1, c_u2, c_u3, c_u8, c_ff, p);
    let xb = a.id(); a.op(196, &[t_u32, xb, bv, c_u5]);
    a.op(62, &[var_j, c_u0]);
    a.op(62, &[var_s, c_f0]);
    a.op(249, &[l_jhdr]);

    a.op(248, &[l_jhdr]);
    let jv = a.id(); a.op(61, &[t_u32, jv, var_j]);
    let jcond = a.id(); a.op(177, &[t_bool, jcond, jv, c_u16]);
    a.op(246, &[l_jexit, l_jcont, 0]);
    a.op(250, &[jcond, l_jbody, l_jexit]);

    a.op(248, &[l_jbody]);
    let p2 = a.id(); a.op(128, &[t_u32, p2, p, c_u2]);
    let qoff = a.id(); a.op(128, &[t_u32, qoff, p2, jv]);
    let qbyte = emit_read_u8(&mut a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, qoff);
    let lo_u = a.id(); a.op(199, &[t_u32, lo_u, qbyte, c_u15]);
    let hi_u = a.id(); a.op(194, &[t_u32, hi_u, qbyte, c_u4]);
    let lo_f0 = a.id(); a.op(112, &[t_f32, lo_f0, lo_u]); // ConvertUToF
    let hi_f0 = a.id(); a.op(112, &[t_f32, hi_f0, hi_u]);
    let w0 = a.id(); a.op(131, &[t_f32, w0, lo_f0, c_f8]); // FSub - 8.0
    let w1 = a.id(); a.op(131, &[t_f32, w1, hi_f0, c_f8]);
    let x0_idx = a.id(); a.op(128, &[t_u32, x0_idx, xb, jv]);
    let x1_idx = a.id(); a.op(128, &[t_u32, x1_idx, x0_idx, c_u16]);
    let px0 = a.id(); a.op(65, &[p_ssbo_f32, px0, v_x, c_u0, x0_idx]);
    let xv0 = a.id(); a.op(61, &[t_f32, xv0, px0]);
    let px1 = a.id(); a.op(65, &[p_ssbo_f32, px1, v_x, c_u0, x1_idx]);
    let xv1 = a.id(); a.op(61, &[t_f32, xv1, px1]);
    let pr0 = a.id(); a.op(133, &[t_f32, pr0, w0, xv0]);
    let pr1 = a.id(); a.op(133, &[t_f32, pr1, w1, xv1]);
    let pr01 = a.id(); a.op(129, &[t_f32, pr01, pr0, pr1]);
    let s0 = a.id(); a.op(61, &[t_f32, s0, var_s]);
    let s1 = a.id(); a.op(129, &[t_f32, s1, s0, pr01]);
    a.op(62, &[var_s, s1]);
    a.op(249, &[l_jcont]);

    a.op(248, &[l_jcont]);
    let jn = a.id(); a.op(128, &[t_u32, jn, jv, c_u1]);
    a.op(62, &[var_j, jn]);
    a.op(249, &[l_jhdr]);

    a.op(248, &[l_jexit]);
    let sfin = a.id(); a.op(61, &[t_f32, sfin, var_s]);
    let dterm = a.id(); a.op(133, &[t_f32, dterm, d_scale, sfin]);
    let a0 = a.id(); a.op(61, &[t_f32, a0, var_acc]);
    let a1 = a.id(); a.op(129, &[t_f32, a1, a0, dterm]);
    a.op(62, &[var_acc, a1]);
    a.op(249, &[l_bcont]);

    a.op(248, &[l_bcont]);
    let bn = a.id(); a.op(128, &[t_u32, bn, bv, c_sg]);
    a.op(62, &[var_b, bn]);
    a.op(249, &[l_bhdr]);

    a.op(248, &[l_bexit]);
    let fin_acc = a.id(); a.op(61, &[t_f32, fin_acc, var_acc]);
    let sg_sum = a.id(); a.op(350, &[t_f32, sg_sum, c_u3, 0, fin_acc]);
    let is_l0 = a.id(); a.op(170, &[t_bool, is_l0, lane, c_u0]);
    a.op(247, &[l_after, 0]);
    a.op(250, &[is_l0, l_store, l_after]);

    a.op(248, &[l_store]);
    let py = a.id(); a.op(65, &[p_ssbo_f32, py, v_y, c_u0, r]);
    a.op(62, &[py, sg_sum]);
    a.op(249, &[l_after]);

    a.op(248, &[l_after]);
    a.op(249, &[l_ret]);

    a.op(248, &[l_ret]);
    a.op(253, &[]);
    a.op(56, &[]);

    a.finish(0)
}

/// Assemble a SPIR-V 1.3 Subgroup (`OpGroupNonUniformFAdd`) Q8_0 GEMV compute shader!
/// `binding 0 = uint[] raw Q8_0 bytes (34B/32w)`, `binding 1 = float[] X`, `binding 2 = float[] Y`.
pub fn build_spirv_gemv_q8_0_subgroup() -> Vec<u32> {
    build_spirv_gemv_q8_0_subgroup_for(32)
}

pub fn build_spirv_gemv_q8_0_subgroup_for(sg_size: u32) -> Vec<u32> {
    let sg = sg_size.clamp(4, 64);
    let mut a = SpirvAsm::new();
    let ext_glsl = a.id();
    let t_void = a.id(); let t_fn = a.id(); let t_u32 = a.id(); let t_i32 = a.id();
    let t_f32 = a.id(); let t_bool = a.id(); let t_v3u = a.id(); let t_v2f = a.id();
    let p_in_v3u = a.id(); let v_wgid = a.id(); let v_lid = a.id();
    let t_arr_u32 = a.id(); let t_ssbo_u32 = a.id(); let p_ssbo_u = a.id();
    let t_arr_f32 = a.id(); let t_ssbo_f32 = a.id(); let p_ssbo_f = a.id();
    let v_w = a.id(); let v_x = a.id(); let v_y = a.id();
    let t_pc = a.id(); let p_pc = a.id(); let v_pc = a.id();
    let p_pc_u32 = a.id(); let p_ssbo_u32 = a.id(); let p_ssbo_f32 = a.id(); let p_in_u32 = a.id();
    let p_fn_u32 = a.id(); let p_fn_f32 = a.id();
    let c_u0 = a.id(); let c_u1 = a.id(); let c_u2 = a.id(); let c_u3 = a.id();
    let c_u5 = a.id(); let c_u8 = a.id(); let c_u32 = a.id(); let c_u34 = a.id(); let c_ff = a.id();
    let c_f0 = a.id();
    let f_main = a.id();
    let l_entry = a.id(); let l_body = a.id(); let l_bhdr = a.id(); let l_bbody = a.id();
    let l_jhdr = a.id(); let l_jbody = a.id(); let l_jcont = a.id(); let l_jexit = a.id();
    let l_bcont = a.id(); let l_bexit = a.id(); let l_store = a.id(); let l_after = a.id(); let l_ret = a.id();

    a.op(17, &[1]); a.op(17, &[61]); a.op(17, &[63]);
    a.op_str(11, &[ext_glsl], "GLSL.std.450", &[]);
    a.op(14, &[0, 1]);
    a.op_str(15, &[5, f_main], "main", &[v_wgid, v_lid]);
    a.op(16, &[f_main, 17, sg, 1, 1]);

    a.op(71, &[v_wgid, 11, 26]); a.op(71, &[v_lid, 11, 27]);
    a.op(71, &[t_arr_u32, 6, 4]); a.op(71, &[t_ssbo_u32, 2]); a.op(72, &[t_ssbo_u32, 0, 35, 0]);
    a.op(71, &[t_arr_f32, 6, 4]); a.op(71, &[t_ssbo_f32, 2]); a.op(72, &[t_ssbo_f32, 0, 35, 0]);
    a.op(71, &[v_w, 34, 0]); a.op(71, &[v_w, 33, 0]);
    a.op(71, &[v_x, 34, 0]); a.op(71, &[v_x, 33, 1]);
    a.op(71, &[v_y, 34, 0]); a.op(71, &[v_y, 33, 2]);
    a.op(71, &[t_pc, 2]); a.op(72, &[t_pc, 0, 35, 0]); a.op(72, &[t_pc, 1, 35, 4]);

    a.op(19, &[t_void]); a.op(33, &[t_fn, t_void]);
    a.op(21, &[t_u32, 32, 0]); a.op(21, &[t_i32, 32, 1]);
    a.op(22, &[t_f32, 32]); a.op(20, &[t_bool]);
    a.op(23, &[t_v3u, t_u32, 3]); a.op(23, &[t_v2f, t_f32, 2]);
    a.op(32, &[p_in_v3u, 1, t_v3u]);
    a.op(59, &[p_in_v3u, v_wgid, 1]); a.op(59, &[p_in_v3u, v_lid, 1]);
    a.op(29, &[t_arr_u32, t_u32]); a.op(30, &[t_ssbo_u32, t_arr_u32]); a.op(32, &[p_ssbo_u, 12, t_ssbo_u32]);
    a.op(29, &[t_arr_f32, t_f32]); a.op(30, &[t_ssbo_f32, t_arr_f32]); a.op(32, &[p_ssbo_f, 12, t_ssbo_f32]);
    a.op(59, &[p_ssbo_u, v_w, 12]); a.op(59, &[p_ssbo_f, v_x, 12]); a.op(59, &[p_ssbo_f, v_y, 12]);
    a.op(30, &[t_pc, t_u32, t_u32]); a.op(32, &[p_pc, 9, t_pc]); a.op(59, &[p_pc, v_pc, 9]);
    a.op(32, &[p_pc_u32, 9, t_u32]); a.op(32, &[p_ssbo_u32, 12, t_u32]);
    a.op(32, &[p_ssbo_f32, 12, t_f32]); a.op(32, &[p_in_u32, 1, t_u32]);
    a.op(32, &[p_fn_u32, 7, t_u32]); a.op(32, &[p_fn_f32, 7, t_f32]);
    a.op(43, &[t_u32, c_u0, 0]); a.op(43, &[t_u32, c_u1, 1]); a.op(43, &[t_u32, c_u2, 2]);
    a.op(43, &[t_u32, c_u3, 3]); a.op(43, &[t_u32, c_u5, 5]); a.op(43, &[t_u32, c_u8, 8]);
    a.op(43, &[t_u32, c_u32, 32]); a.op(43, &[t_u32, c_u34, 34]); a.op(43, &[t_u32, c_ff, 255]);
    a.op(43, &[t_f32, c_f0, 0]);
    let c_sg = match sg {
        8 => c_u8,
        32 => c_u32,
        _ => {
            let id = a.id();
            a.op(43, &[t_u32, id, sg]);
            id
        }
    };

    a.op(54, &[t_void, f_main, 0, t_fn]);
    a.op(248, &[l_entry]);
    let var_b = a.id(); a.op(59, &[p_fn_u32, var_b, 7]);
    let var_j = a.id(); a.op(59, &[p_fn_u32, var_j, 7]);
    let var_acc = a.id(); a.op(59, &[p_fn_f32, var_acc, 7]);
    let var_s = a.id(); a.op(59, &[p_fn_f32, var_s, 7]);
    let p_r = a.id(); a.op(65, &[p_in_u32, p_r, v_wgid, c_u0]);
    let r = a.id(); a.op(61, &[t_u32, r, p_r]);
    let p_l = a.id(); a.op(65, &[p_in_u32, p_l, v_lid, c_u0]);
    let lane = a.id(); a.op(61, &[t_u32, lane, p_l]);
    let p_rows = a.id(); a.op(65, &[p_pc_u32, p_rows, v_pc, c_u0]);
    let rows = a.id(); a.op(61, &[t_u32, rows, p_rows]);
    let p_cols = a.id(); a.op(65, &[p_pc_u32, p_cols, v_pc, c_u1]);
    let cols = a.id(); a.op(61, &[t_u32, cols, p_cols]);
    let oob = a.id(); a.op(175, &[t_bool, oob, r, rows]);
    a.op(247, &[l_ret, 0]);
    a.op(250, &[oob, l_ret, l_body]);

    a.op(248, &[l_body]);
    let nb = a.id(); a.op(194, &[t_u32, nb, cols, c_u5]);
    let r_nb = a.id(); a.op(132, &[t_u32, r_nb, r, nb]);
    let r_off = a.id(); a.op(132, &[t_u32, r_off, r_nb, c_u34]);
    a.op(62, &[var_b, lane]);
    a.op(62, &[var_acc, c_f0]);
    a.op(249, &[l_bhdr]);

    a.op(248, &[l_bhdr]);
    let bv = a.id(); a.op(61, &[t_u32, bv, var_b]);
    let bcond = a.id(); a.op(177, &[t_bool, bcond, bv, nb]);
    a.op(246, &[l_bexit, l_bcont, 0]);
    a.op(250, &[bcond, l_bbody, l_bexit]);

    a.op(248, &[l_bbody]);
    let boff0 = a.id(); a.op(132, &[t_u32, boff0, bv, c_u34]);
    let p = a.id(); a.op(128, &[t_u32, p, r_off, boff0]);
    let d_scale = emit_read_f16(&mut a, ext_glsl, t_u32, t_f32, t_v2f, p_ssbo_u32, v_w, c_u0, c_u1, c_u2, c_u3, c_u8, c_ff, p);
    let xb = a.id(); a.op(196, &[t_u32, xb, bv, c_u5]);
    a.op(62, &[var_j, c_u0]);
    a.op(62, &[var_s, c_f0]);
    a.op(249, &[l_jhdr]);

    a.op(248, &[l_jhdr]);
    let jv = a.id(); a.op(61, &[t_u32, jv, var_j]);
    let jcond = a.id(); a.op(177, &[t_bool, jcond, jv, c_u32]);
    a.op(246, &[l_jexit, l_jcont, 0]);
    a.op(250, &[jcond, l_jbody, l_jexit]);

    a.op(248, &[l_jbody]);
    let p2 = a.id(); a.op(128, &[t_u32, p2, p, c_u2]);
    let qoff = a.id(); a.op(128, &[t_u32, qoff, p2, jv]);
    let qbyte = emit_read_u8(&mut a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, qoff);
    // OpBitcast u32->i32, then OpBitFieldSExtract (202) offset=0 count=8 -> signed int8 in i32
    let qi_raw = a.id(); a.op(124, &[t_i32, qi_raw, qbyte]);
    let qi = a.id(); a.op(202, &[t_i32, qi, qi_raw, c_u0, c_u8]);
    let wf = a.id(); a.op(111, &[t_f32, wf, qi]); // ConvertSToF
    let xidx = a.id(); a.op(128, &[t_u32, xidx, xb, jv]);
    let px = a.id(); a.op(65, &[p_ssbo_f32, px, v_x, c_u0, xidx]);
    let xv = a.id(); a.op(61, &[t_f32, xv, px]);
    let pr = a.id(); a.op(133, &[t_f32, pr, wf, xv]);
    let s0 = a.id(); a.op(61, &[t_f32, s0, var_s]);
    let s1 = a.id(); a.op(129, &[t_f32, s1, s0, pr]);
    a.op(62, &[var_s, s1]);
    a.op(249, &[l_jcont]);

    a.op(248, &[l_jcont]);
    let jn = a.id(); a.op(128, &[t_u32, jn, jv, c_u1]);
    a.op(62, &[var_j, jn]);
    a.op(249, &[l_jhdr]);

    a.op(248, &[l_jexit]);
    let sfin = a.id(); a.op(61, &[t_f32, sfin, var_s]);
    let dterm = a.id(); a.op(133, &[t_f32, dterm, d_scale, sfin]);
    let a0 = a.id(); a.op(61, &[t_f32, a0, var_acc]);
    let a1 = a.id(); a.op(129, &[t_f32, a1, a0, dterm]);
    a.op(62, &[var_acc, a1]);
    a.op(249, &[l_bcont]);

    a.op(248, &[l_bcont]);
    let bn = a.id(); a.op(128, &[t_u32, bn, bv, c_sg]);
    a.op(62, &[var_b, bn]);
    a.op(249, &[l_bhdr]);

    a.op(248, &[l_bexit]);
    let fin_acc = a.id(); a.op(61, &[t_f32, fin_acc, var_acc]);
    let sg_sum = a.id(); a.op(350, &[t_f32, sg_sum, c_u3, 0, fin_acc]);
    let is_l0 = a.id(); a.op(170, &[t_bool, is_l0, lane, c_u0]);
    a.op(247, &[l_after, 0]);
    a.op(250, &[is_l0, l_store, l_after]);

    a.op(248, &[l_store]);
    let py = a.id(); a.op(65, &[p_ssbo_f32, py, v_y, c_u0, r]);
    a.op(62, &[py, sg_sum]);
    a.op(249, &[l_after]);

    a.op(248, &[l_after]);
    a.op(249, &[l_ret]);

    a.op(248, &[l_ret]);
    a.op(253, &[]);
    a.op(56, &[]);

    a.finish(0)
}

/// Assemble a SPIR-V 1.3 Subgroup (`OpGroupNonUniformFAdd`) Q4_K GEMV compute shader!
/// `binding 0 = uint[] raw Q4_K superblocks (144B/256w)`, `binding 1 = float[] X`, `binding 2 = float[] Y`.
pub fn build_spirv_gemv_q4_k_subgroup() -> Vec<u32> {
    build_spirv_gemv_q4_k_subgroup_for(32)
}

pub fn build_spirv_gemv_q4_k_subgroup_for(sg_size: u32) -> Vec<u32> {
    let sg = sg_size.clamp(4, 64);
    let mut a = SpirvAsm::new();
    let ext_glsl = a.id();
    let t_void = a.id(); let t_fn = a.id(); let t_u32 = a.id(); let t_f32 = a.id();
    let t_bool = a.id(); let t_v3u = a.id(); let t_v2f = a.id();
    let p_in_v3u = a.id(); let v_wgid = a.id(); let v_lid = a.id();
    let t_arr_u32 = a.id(); let t_ssbo_u32 = a.id(); let p_ssbo_u = a.id();
    let t_arr_f32 = a.id(); let t_ssbo_f32 = a.id(); let p_ssbo_f = a.id();
    let v_w = a.id(); let v_x = a.id(); let v_y = a.id();
    let t_pc = a.id(); let p_pc = a.id(); let v_pc = a.id();
    let p_pc_u32 = a.id(); let p_ssbo_u32 = a.id(); let p_ssbo_f32 = a.id(); let p_in_u32 = a.id();
    let p_fn_u32 = a.id(); let p_fn_f32 = a.id();
    let c_u0 = a.id(); let c_u1 = a.id(); let c_u2 = a.id(); let c_u3 = a.id();
    let c_u4 = a.id(); let c_u6 = a.id(); let c_u8 = a.id(); let c_u15 = a.id();
    let c_u16 = a.id(); let c_u32 = a.id(); let c_u63 = a.id(); let c_u64 = a.id();
    let c_u144 = a.id(); let c_ff = a.id(); let c_f0 = a.id();
    let f_main = a.id();
    let l_entry = a.id(); let l_body = a.id(); let l_bhdr = a.id(); let l_bbody = a.id();
    let l_jhdr = a.id(); let l_jbody = a.id(); let l_sc_lo = a.id(); let l_sc_hi = a.id(); let l_sc_merge = a.id();
    let l_lhdr = a.id(); let l_lbody = a.id(); let l_lcont = a.id(); let l_lexit = a.id();
    let l_jcont = a.id(); let l_jexit = a.id();
    let l_bcont = a.id(); let l_bexit = a.id(); let l_store = a.id(); let l_after = a.id(); let l_ret = a.id();

    a.op(17, &[1]); a.op(17, &[61]); a.op(17, &[63]);
    a.op_str(11, &[ext_glsl], "GLSL.std.450", &[]);
    a.op(14, &[0, 1]);
    a.op_str(15, &[5, f_main], "main", &[v_wgid, v_lid]);
    a.op(16, &[f_main, 17, sg, 1, 1]);

    a.op(71, &[v_wgid, 11, 26]); a.op(71, &[v_lid, 11, 27]);
    a.op(71, &[t_arr_u32, 6, 4]); a.op(71, &[t_ssbo_u32, 2]); a.op(72, &[t_ssbo_u32, 0, 35, 0]);
    a.op(71, &[t_arr_f32, 6, 4]); a.op(71, &[t_ssbo_f32, 2]); a.op(72, &[t_ssbo_f32, 0, 35, 0]);
    a.op(71, &[v_w, 34, 0]); a.op(71, &[v_w, 33, 0]);
    a.op(71, &[v_x, 34, 0]); a.op(71, &[v_x, 33, 1]);
    a.op(71, &[v_y, 34, 0]); a.op(71, &[v_y, 33, 2]);
    a.op(71, &[t_pc, 2]); a.op(72, &[t_pc, 0, 35, 0]); a.op(72, &[t_pc, 1, 35, 4]);

    a.op(19, &[t_void]); a.op(33, &[t_fn, t_void]);
    a.op(21, &[t_u32, 32, 0]); a.op(22, &[t_f32, 32]); a.op(20, &[t_bool]);
    a.op(23, &[t_v3u, t_u32, 3]); a.op(23, &[t_v2f, t_f32, 2]);
    a.op(32, &[p_in_v3u, 1, t_v3u]);
    a.op(59, &[p_in_v3u, v_wgid, 1]); a.op(59, &[p_in_v3u, v_lid, 1]);
    a.op(29, &[t_arr_u32, t_u32]); a.op(30, &[t_ssbo_u32, t_arr_u32]); a.op(32, &[p_ssbo_u, 12, t_ssbo_u32]);
    a.op(29, &[t_arr_f32, t_f32]); a.op(30, &[t_ssbo_f32, t_arr_f32]); a.op(32, &[p_ssbo_f, 12, t_ssbo_f32]);
    a.op(59, &[p_ssbo_u, v_w, 12]); a.op(59, &[p_ssbo_f, v_x, 12]); a.op(59, &[p_ssbo_f, v_y, 12]);
    a.op(30, &[t_pc, t_u32, t_u32]); a.op(32, &[p_pc, 9, t_pc]); a.op(59, &[p_pc, v_pc, 9]);
    a.op(32, &[p_pc_u32, 9, t_u32]); a.op(32, &[p_ssbo_u32, 12, t_u32]);
    a.op(32, &[p_ssbo_f32, 12, t_f32]); a.op(32, &[p_in_u32, 1, t_u32]);
    a.op(32, &[p_fn_u32, 7, t_u32]); a.op(32, &[p_fn_f32, 7, t_f32]);
    a.op(43, &[t_u32, c_u0, 0]); a.op(43, &[t_u32, c_u1, 1]); a.op(43, &[t_u32, c_u2, 2]);
    a.op(43, &[t_u32, c_u3, 3]); a.op(43, &[t_u32, c_u4, 4]); a.op(43, &[t_u32, c_u6, 6]);
    a.op(43, &[t_u32, c_u8, 8]); a.op(43, &[t_u32, c_u15, 15]); a.op(43, &[t_u32, c_u16, 16]);
    a.op(43, &[t_u32, c_u32, 32]); a.op(43, &[t_u32, c_u63, 63]); a.op(43, &[t_u32, c_u64, 64]);
    a.op(43, &[t_u32, c_u144, 144]); a.op(43, &[t_u32, c_ff, 255]); a.op(43, &[t_f32, c_f0, 0]);
    let c_sg = match sg {
        4 => c_u4,
        8 => c_u8,
        16 => c_u16,
        32 => c_u32,
        64 => c_u64,
        _ => {
            let id = a.id();
            a.op(43, &[t_u32, id, sg]);
            id
        }
    };

    a.op(54, &[t_void, f_main, 0, t_fn]);
    a.op(248, &[l_entry]);
    let var_b = a.id(); a.op(59, &[p_fn_u32, var_b, 7]);
    let var_j = a.id(); a.op(59, &[p_fn_u32, var_j, 7]);
    let var_l = a.id(); a.op(59, &[p_fn_u32, var_l, 7]);
    let var_sc0 = a.id(); a.op(59, &[p_fn_u32, var_sc0, 7]);
    let var_mn0 = a.id(); a.op(59, &[p_fn_u32, var_mn0, 7]);
    let var_sc1 = a.id(); a.op(59, &[p_fn_u32, var_sc1, 7]);
    let var_mn1 = a.id(); a.op(59, &[p_fn_u32, var_mn1, 7]);
    let var_acc = a.id(); a.op(59, &[p_fn_f32, var_acc, 7]);
    let var_s0 = a.id(); a.op(59, &[p_fn_f32, var_s0, 7]);
    let var_s1 = a.id(); a.op(59, &[p_fn_f32, var_s1, 7]);
    let var_x0 = a.id(); a.op(59, &[p_fn_f32, var_x0, 7]);
    let var_x1 = a.id(); a.op(59, &[p_fn_f32, var_x1, 7]);

    let p_r = a.id(); a.op(65, &[p_in_u32, p_r, v_wgid, c_u0]);
    let r = a.id(); a.op(61, &[t_u32, r, p_r]);
    let p_l = a.id(); a.op(65, &[p_in_u32, p_l, v_lid, c_u0]);
    let lane = a.id(); a.op(61, &[t_u32, lane, p_l]);
    let p_rows = a.id(); a.op(65, &[p_pc_u32, p_rows, v_pc, c_u0]);
    let rows = a.id(); a.op(61, &[t_u32, rows, p_rows]);
    let p_cols = a.id(); a.op(65, &[p_pc_u32, p_cols, v_pc, c_u1]);
    let cols = a.id(); a.op(61, &[t_u32, cols, p_cols]);
    let oob = a.id(); a.op(175, &[t_bool, oob, r, rows]);
    a.op(247, &[l_ret, 0]);
    a.op(250, &[oob, l_ret, l_body]);

    a.op(248, &[l_body]);
    let nb = a.id(); a.op(194, &[t_u32, nb, cols, c_u8]); // cols >> 8
    let r_nb = a.id(); a.op(132, &[t_u32, r_nb, r, nb]);
    let r_off = a.id(); a.op(132, &[t_u32, r_off, r_nb, c_u144]);
    a.op(62, &[var_b, lane]);
    a.op(62, &[var_acc, c_f0]);
    a.op(249, &[l_bhdr]);

    a.op(248, &[l_bhdr]);
    let bv = a.id(); a.op(61, &[t_u32, bv, var_b]);
    let bcond = a.id(); a.op(177, &[t_bool, bcond, bv, nb]);
    a.op(246, &[l_bexit, l_bcont, 0]);
    a.op(250, &[bcond, l_bbody, l_bexit]);

    a.op(248, &[l_bbody]);
    let boff0 = a.id(); a.op(132, &[t_u32, boff0, bv, c_u144]);
    let p = a.id(); a.op(128, &[t_u32, p, r_off, boff0]);
    let d_sc = emit_read_f16(&mut a, ext_glsl, t_u32, t_f32, t_v2f, p_ssbo_u32, v_w, c_u0, c_u1, c_u2, c_u3, c_u8, c_ff, p);
    let p2 = a.id(); a.op(128, &[t_u32, p2, p, c_u2]);
    let d_mn = emit_read_f16(&mut a, ext_glsl, t_u32, t_f32, t_v2f, p_ssbo_u32, v_w, c_u0, c_u1, c_u2, c_u3, c_u8, c_ff, p2);
    let sc_base = a.id(); a.op(128, &[t_u32, sc_base, p, c_u4]);
    let qs_base = a.id(); a.op(128, &[t_u32, qs_base, p, c_u16]);
    let xb = a.id(); a.op(196, &[t_u32, xb, bv, c_u8]);
    a.op(62, &[var_j, c_u0]);
    a.op(249, &[l_jhdr]);

    // Loop j in 0..4 (each j covers 2 sub-blocks of 32 weights = 64 weights)
    a.op(248, &[l_jhdr]);
    let jv = a.id(); a.op(61, &[t_u32, jv, var_j]);
    let jcond = a.id(); a.op(177, &[t_bool, jcond, jv, c_u4]);
    a.op(246, &[l_jexit, l_jcont, 0]);
    a.op(250, &[jcond, l_jbody, l_jexit]);

    a.op(248, &[l_jbody]);
    let is_lo = a.id(); a.op(177, &[t_bool, is_lo, jv, c_u2]); // j < 2 => sub-blocks 0..3
    a.op(247, &[l_sc_merge, 0]);
    a.op(250, &[is_lo, l_sc_lo, l_sc_hi]);

    // j < 2: k0 = j*2, k1 = j*2+1
    a.op(248, &[l_sc_lo]);
    let k0_lo = a.id(); a.op(132, &[t_u32, k0_lo, jv, c_u2]);
    let k1_lo = a.id(); a.op(128, &[t_u32, k1_lo, k0_lo, c_u1]);
    let o_s0 = a.id(); a.op(128, &[t_u32, o_s0, sc_base, k0_lo]);
    let o_m0 = a.id(); a.op(128, &[t_u32, o_m0, o_s0, c_u4]);
    let o_s1 = a.id(); a.op(128, &[t_u32, o_s1, sc_base, k1_lo]);
    let o_m1 = a.id(); a.op(128, &[t_u32, o_m1, o_s1, c_u4]);
    let b_s0 = emit_read_u8(&mut a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, o_s0);
    let b_m0 = emit_read_u8(&mut a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, o_m0);
    let b_s1 = emit_read_u8(&mut a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, o_s1);
    let b_m1 = emit_read_u8(&mut a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, o_m1);
    let v_s0_lo = a.id(); a.op(199, &[t_u32, v_s0_lo, b_s0, c_u63]);
    let v_m0_lo = a.id(); a.op(199, &[t_u32, v_m0_lo, b_m0, c_u63]);
    let v_s1_lo = a.id(); a.op(199, &[t_u32, v_s1_lo, b_s1, c_u63]);
    let v_m1_lo = a.id(); a.op(199, &[t_u32, v_m1_lo, b_m1, c_u63]);
    a.op(62, &[var_sc0, v_s0_lo]); a.op(62, &[var_mn0, v_m0_lo]);
    a.op(62, &[var_sc1, v_s1_lo]); a.op(62, &[var_mn1, v_m1_lo]);
    a.op(249, &[l_sc_merge]);

    // j >= 2: k0 = j*2 (4 or 6), k1 = j*2+1 (5 or 7)
    a.op(248, &[l_sc_hi]);
    let k0_hi = a.id(); a.op(132, &[t_u32, k0_hi, jv, c_u2]);
    let k1_hi = a.id(); a.op(128, &[t_u32, k1_hi, k0_hi, c_u1]);
    // For k >= 4: sc = (sc[k+4] & 0xF) | ((sc[k-4] >> 6) << 4); mn = (sc[k+4] >> 4) | ((sc[k] >> 6) << 4)
    let k0p4 = a.id(); a.op(128, &[t_u32, k0p4, k0_hi, c_u4]);
    let k0m4 = a.id(); a.op(130, &[t_u32, k0m4, k0_hi, c_u4]);
    let ok0p4 = a.id(); a.op(128, &[t_u32, ok0p4, sc_base, k0p4]);
    let ok0m4 = a.id(); a.op(128, &[t_u32, ok0m4, sc_base, k0m4]);
    let ok0 = a.id(); a.op(128, &[t_u32, ok0, sc_base, k0_hi]);
    let r_k0p4 = emit_read_u8(&mut a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, ok0p4);
    let r_k0m4 = emit_read_u8(&mut a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, ok0m4);
    let r_k0 = emit_read_u8(&mut a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, ok0);
    let s0a = a.id(); a.op(199, &[t_u32, s0a, r_k0p4, c_u15]);
    let s0b = a.id(); a.op(194, &[t_u32, s0b, r_k0m4, c_u6]);
    let s0c = a.id(); a.op(196, &[t_u32, s0c, s0b, c_u4]);
    let v_s0_hi = a.id(); a.op(197, &[t_u32, v_s0_hi, s0a, s0c]);
    let m0a = a.id(); a.op(194, &[t_u32, m0a, r_k0p4, c_u4]);
    let m0b = a.id(); a.op(194, &[t_u32, m0b, r_k0, c_u6]);
    let m0c = a.id(); a.op(196, &[t_u32, m0c, m0b, c_u4]);
    let v_m0_hi = a.id(); a.op(197, &[t_u32, v_m0_hi, m0a, m0c]);

    let k1p4 = a.id(); a.op(128, &[t_u32, k1p4, k1_hi, c_u4]);
    let k1m4 = a.id(); a.op(130, &[t_u32, k1m4, k1_hi, c_u4]);
    let ok1p4 = a.id(); a.op(128, &[t_u32, ok1p4, sc_base, k1p4]);
    let ok1m4 = a.id(); a.op(128, &[t_u32, ok1m4, sc_base, k1m4]);
    let ok1 = a.id(); a.op(128, &[t_u32, ok1, sc_base, k1_hi]);
    let r_k1p4 = emit_read_u8(&mut a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, ok1p4);
    let r_k1m4 = emit_read_u8(&mut a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, ok1m4);
    let r_k1 = emit_read_u8(&mut a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, ok1);
    let s1a = a.id(); a.op(199, &[t_u32, s1a, r_k1p4, c_u15]);
    let s1b = a.id(); a.op(194, &[t_u32, s1b, r_k1m4, c_u6]);
    let s1c = a.id(); a.op(196, &[t_u32, s1c, s1b, c_u4]);
    let v_s1_hi = a.id(); a.op(197, &[t_u32, v_s1_hi, s1a, s1c]);
    let m1a = a.id(); a.op(194, &[t_u32, m1a, r_k1p4, c_u4]);
    let m1b = a.id(); a.op(194, &[t_u32, m1b, r_k1, c_u6]);
    let m1c = a.id(); a.op(196, &[t_u32, m1c, m1b, c_u4]);
    let v_m1_hi = a.id(); a.op(197, &[t_u32, v_m1_hi, m1a, m1c]);
    a.op(62, &[var_sc0, v_s0_hi]); a.op(62, &[var_mn0, v_m0_hi]);
    a.op(62, &[var_sc1, v_s1_hi]); a.op(62, &[var_mn1, v_m1_hi]);
    a.op(249, &[l_sc_merge]);

    a.op(248, &[l_sc_merge]);
    let j64 = a.id(); a.op(132, &[t_u32, j64, jv, c_u64]);
    let xbase_j = a.id(); a.op(128, &[t_u32, xbase_j, xb, j64]);
    let j32 = a.id(); a.op(132, &[t_u32, j32, jv, c_u32]);
    let qbase_j = a.id(); a.op(128, &[t_u32, qbase_j, qs_base, j32]);
    a.op(62, &[var_l, c_u0]);
    a.op(62, &[var_s0, c_f0]); a.op(62, &[var_s1, c_f0]);
    a.op(62, &[var_x0, c_f0]); a.op(62, &[var_x1, c_f0]);
    a.op(249, &[l_lhdr]);

    a.op(248, &[l_lhdr]);
    let lv = a.id(); a.op(61, &[t_u32, lv, var_l]);
    let lcond = a.id(); a.op(177, &[t_bool, lcond, lv, c_u32]);
    a.op(246, &[l_lexit, l_lcont, 0]);
    a.op(250, &[lcond, l_lbody, l_lexit]);

    a.op(248, &[l_lbody]);
    let qoff = a.id(); a.op(128, &[t_u32, qoff, qbase_j, lv]);
    let qb = emit_read_u8(&mut a, t_u32, p_ssbo_u32, v_w, c_u0, c_u2, c_u3, c_u8, c_ff, qoff);
    let q0_u = a.id(); a.op(199, &[t_u32, q0_u, qb, c_u15]);
    let q1_u = a.id(); a.op(194, &[t_u32, q1_u, qb, c_u4]);
    let q0_f = a.id(); a.op(112, &[t_f32, q0_f, q0_u]);
    let q1_f = a.id(); a.op(112, &[t_f32, q1_f, q1_u]);
    let xi0 = a.id(); a.op(128, &[t_u32, xi0, xbase_j, lv]);
    let xi1 = a.id(); a.op(128, &[t_u32, xi1, xi0, c_u32]);
    let px0 = a.id(); a.op(65, &[p_ssbo_f32, px0, v_x, c_u0, xi0]);
    let xv0 = a.id(); a.op(61, &[t_f32, xv0, px0]);
    let px1 = a.id(); a.op(65, &[p_ssbo_f32, px1, v_x, c_u0, xi1]);
    let xv1 = a.id(); a.op(61, &[t_f32, xv1, px1]);
    let p0 = a.id(); a.op(133, &[t_f32, p0, q0_f, xv0]);
    let p1 = a.id(); a.op(133, &[t_f32, p1, q1_f, xv1]);
    let cs0 = a.id(); a.op(61, &[t_f32, cs0, var_s0]);
    let ns0 = a.id(); a.op(129, &[t_f32, ns0, cs0, p0]); a.op(62, &[var_s0, ns0]);
    let cs1 = a.id(); a.op(61, &[t_f32, cs1, var_s1]);
    let ns1 = a.id(); a.op(129, &[t_f32, ns1, cs1, p1]); a.op(62, &[var_s1, ns1]);
    let cx0 = a.id(); a.op(61, &[t_f32, cx0, var_x0]);
    let nx0 = a.id(); a.op(129, &[t_f32, nx0, cx0, xv0]); a.op(62, &[var_x0, nx0]);
    let cx1 = a.id(); a.op(61, &[t_f32, cx1, var_x1]);
    let nx1 = a.id(); a.op(129, &[t_f32, nx1, cx1, xv1]); a.op(62, &[var_x1, nx1]);
    a.op(249, &[l_lcont]);

    a.op(248, &[l_lcont]);
    let ln = a.id(); a.op(128, &[t_u32, ln, lv, c_u1]);
    a.op(62, &[var_l, ln]);
    a.op(249, &[l_lhdr]);

    a.op(248, &[l_lexit]);
    let sc0_u = a.id(); a.op(61, &[t_u32, sc0_u, var_sc0]);
    let mn0_u = a.id(); a.op(61, &[t_u32, mn0_u, var_mn0]);
    let sc1_u = a.id(); a.op(61, &[t_u32, sc1_u, var_sc1]);
    let mn1_u = a.id(); a.op(61, &[t_u32, mn1_u, var_mn1]);
    let sc0_f = a.id(); a.op(112, &[t_f32, sc0_f, sc0_u]);
    let mn0_f = a.id(); a.op(112, &[t_f32, mn0_f, mn0_u]);
    let sc1_f = a.id(); a.op(112, &[t_f32, sc1_f, sc1_u]);
    let mn1_f = a.id(); a.op(112, &[t_f32, mn1_f, mn1_u]);
    let d0 = a.id(); a.op(133, &[t_f32, d0, d_sc, sc0_f]);
    let m0 = a.id(); a.op(133, &[t_f32, m0, d_mn, mn0_f]);
    let d1 = a.id(); a.op(133, &[t_f32, d1, d_sc, sc1_f]);
    let m1 = a.id(); a.op(133, &[t_f32, m1, d_mn, mn1_f]);
    let fs0 = a.id(); a.op(61, &[t_f32, fs0, var_s0]);
    let fs1 = a.id(); a.op(61, &[t_f32, fs1, var_s1]);
    let fx0 = a.id(); a.op(61, &[t_f32, fx0, var_x0]);
    let fx1 = a.id(); a.op(61, &[t_f32, fx1, var_x1]);
    let t0a = a.id(); a.op(133, &[t_f32, t0a, d0, fs0]);
    let t0b = a.id(); a.op(133, &[t_f32, t0b, m0, fx0]);
    let t0 = a.id(); a.op(131, &[t_f32, t0, t0a, t0b]);
    let t1a = a.id(); a.op(133, &[t_f32, t1a, d1, fs1]);
    let t1b = a.id(); a.op(133, &[t_f32, t1b, m1, fx1]);
    let t1 = a.id(); a.op(131, &[t_f32, t1, t1a, t1b]);
    let t01 = a.id(); a.op(129, &[t_f32, t01, t0, t1]);
    let ca = a.id(); a.op(61, &[t_f32, ca, var_acc]);
    let na = a.id(); a.op(129, &[t_f32, na, ca, t01]);
    a.op(62, &[var_acc, na]);
    a.op(249, &[l_jcont]);

    a.op(248, &[l_jcont]);
    let jn = a.id(); a.op(128, &[t_u32, jn, jv, c_u1]);
    a.op(62, &[var_j, jn]);
    a.op(249, &[l_jhdr]);

    a.op(248, &[l_jexit]);
    a.op(249, &[l_bcont]);

    a.op(248, &[l_bcont]);
    let bn = a.id(); a.op(128, &[t_u32, bn, bv, c_sg]);
    a.op(62, &[var_b, bn]);
    a.op(249, &[l_bhdr]);

    a.op(248, &[l_bexit]);
    let fin_acc = a.id(); a.op(61, &[t_f32, fin_acc, var_acc]);
    let sg_sum = a.id(); a.op(350, &[t_f32, sg_sum, c_u3, 0, fin_acc]);
    let is_l0 = a.id(); a.op(170, &[t_bool, is_l0, lane, c_u0]);
    a.op(247, &[l_after, 0]);
    a.op(250, &[is_l0, l_store, l_after]);

    a.op(248, &[l_store]);
    let py = a.id(); a.op(65, &[p_ssbo_f32, py, v_y, c_u0, r]);
    a.op(62, &[py, sg_sum]);
    a.op(249, &[l_after]);

    a.op(248, &[l_after]);
    a.op(249, &[l_ret]);

    a.op(248, &[l_ret]);
    a.op(253, &[]);
    a.op(56, &[]);

    a.finish(0)
}

#[derive(Clone, Debug)]
pub struct VulkanDeviceInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_type: u32,
    pub vram_bytes: u64,
    pub vram_mb: usize,
    pub max_storage_buffer_range: u32,
    pub api_major: u32,
    pub api_minor: u32,
}

/// Auto-sharded persistent resident Vulkan GPU weight buffer supporting >4 GiB single matrices
/// and >maxStorageBufferRange tensors across 1 TB+ Vulkan VRAM without u32 SPIR-V offset overflow!
pub struct VulkanShardedWeightBuf {
    pub shards: Vec<(usize, usize, VulkanWeightBuf)>, // (row_start, row_count, buf)
    pub dtype: u32,
    pub rows: usize,
    pub cols: usize,
    pub total_bytes: usize,
}

/// Persistent resident Vulkan GPU weight buffer (uploaded ONCE, reused across tokens with zero PCIe weight copy).
pub struct VulkanWeightBuf {
    rt: Arc<VulkanRuntime>,
    pub buffer: VkBuffer,
    pub memory: VkDeviceMemory,
    pub nbytes: usize,
    pub dtype: u32,
    pub rows: usize,
    pub cols: usize,
}

impl Drop for VulkanWeightBuf {
    fn drop(&mut self) {
        unsafe {
            let _g = self.rt.lock.lock();
            (self.rt.fns.destroy_buffer)(self.rt.device, self.buffer, std::ptr::null());
            (self.rt.fns.free_mem)(self.rt.device, self.memory, std::ptr::null());
        }
    }
}

pub struct VulkanRuntime {
    fns: VkFns,
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    cmd_pool: VkCommandPool,
    cmd_buf: VkCommandBuffer,
    fence: VkFence,
    dsl: VkDescriptorSetLayout,
    pl: VkPipelineLayout,
    pipe_gemv_f32: VkPipeline,
    pipe_gemv_f32_sg: VkPipeline,
    pipe_gemv_q4_0_sg: VkPipeline,
    pipe_gemv_q8_0_sg: VkPipeline,
    pipe_gemv_q4_k_sg: VkPipeline,
    dp: VkDescriptorPool,
    ds: VkDescriptorSet,
    host_mem_type_mask: u32,
    max_compute_wg_x: u32,
    pub subgroup_size: u32,
    device_lost: AtomicBool,
    pub info: VulkanDeviceInfo,
    lock: Mutex<()>,
}

unsafe impl Send for VulkanRuntime {}
unsafe impl Sync for VulkanRuntime {}

impl Drop for VulkanRuntime {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.fns.device_wait_idle)(self.device);
            (self.fns.destroy_fence)(self.device, self.fence, std::ptr::null());
            (self.fns.destroy_cmd_pool)(self.device, self.cmd_pool, std::ptr::null());
            (self.fns.destroy_dp)(self.device, self.dp, std::ptr::null());
            for p in [
                self.pipe_gemv_q4_k_sg,
                self.pipe_gemv_q8_0_sg,
                self.pipe_gemv_q4_0_sg,
                self.pipe_gemv_f32_sg,
                self.pipe_gemv_f32,
            ] {
                if p != 0 {
                    (self.fns.destroy_pipe)(self.device, p, std::ptr::null());
                }
            }
            (self.fns.destroy_pl)(self.device, self.pl, std::ptr::null());
            (self.fns.destroy_dsl)(self.device, self.dsl, std::ptr::null());
            (self.fns.destroy_device)(self.device, std::ptr::null());
            (self.fns.destroy_instance)(self.instance, std::ptr::null());
        }
    }
}

static VULKAN_GLOBAL: OnceLock<Result<Arc<VulkanRuntime>, String>> = OnceLock::new();

pub fn get_vulkan_result() -> Result<Arc<VulkanRuntime>, String> {
    VULKAN_GLOBAL.get_or_init(|| VulkanRuntime::init().map(Arc::new)).clone()
}

pub fn get_vulkan() -> Option<Arc<VulkanRuntime>> {
    get_vulkan_result().ok()
}

impl VulkanRuntime {
    fn init() -> Result<Self, String> {
        let fns = VkFns::load()?;
        unsafe {
            let app = VkApplicationInfo {
                s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                p_next: std::ptr::null(),
                p_app_name: b"NanoJSLLM\0".as_ptr(),
                app_ver: 2,
                p_engine_name: b"NanoJSLLM-VK\0".as_ptr(),
                engine_ver: 2,
                api_ver: (1 << 22) | (1 << 12), // Vulkan 1.1
            };
            let ici = VkInstanceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                p_app_info: &app,
                enabled_layer_count: 0,
                pp_enabled_layer_names: std::ptr::null(),
                enabled_ext_count: 0,
                pp_enabled_ext_names: std::ptr::null(),
            };
            let mut instance: VkInstance = std::ptr::null_mut();
            let rc = (fns.create_instance)(&ici, std::ptr::null(), &mut instance);
            if rc != VK_SUCCESS || instance.is_null() {
                return Err(format!("vkCreateInstance rc={}", rc));
            }
            let mut dev_cnt = 0u32;
            let rc_cnt = (fns.enum_phys)(instance, &mut dev_cnt, std::ptr::null_mut());
            if (rc_cnt != VK_SUCCESS && rc_cnt != 1) || dev_cnt == 0 {
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err("No Vulkan physical devices".to_string());
            }
            let mut devs = vec![std::ptr::null_mut(); dev_cnt as usize];
            let rc_enum = (fns.enum_phys)(instance, &mut dev_cnt, devs.as_mut_ptr());
            if rc_enum != VK_SUCCESS && rc_enum != 1 {
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err(format!("vkEnumeratePhysicalDevices rc={}", rc_enum));
            }
            devs.truncate(dev_cnt as usize);

            // Rank physical devices: Discrete(2) > Integrated(1) > Virtual(3) > Other(0) > CPU(4)
            let rank_dev = |dt: u32| -> u32 {
                match dt {
                    2 => 5,
                    1 => 4,
                    3 => 3,
                    0 => 2,
                    _ => 1,
                }
            };
            let mut chosen: Option<(VkPhysicalDevice, u32, VulkanDeviceInfo, u32, u32)> = None;
            let min_vk11 = (1u32 << 22) | (1u32 << 12);
            for &pd in &devs {
                if pd.is_null() {
                    continue;
                }
                let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
                (fns.get_phys_props)(pd, &mut props);
                if props.api_version < min_vk11 {
                    continue;
                }
                let mut qcnt = 0u32;
                (fns.get_queue_fam_props)(pd, &mut qcnt, std::ptr::null_mut());
                if qcnt == 0 {
                    continue;
                }
                let mut qfams = vec![std::mem::zeroed::<VkQueueFamilyProperties>(); qcnt as usize];
                (fns.get_queue_fam_props)(pd, &mut qcnt, qfams.as_mut_ptr());
                qfams.truncate(qcnt as usize);
                let Some(qfam_idx) = qfams.iter().position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0) else {
                    continue;
                };
                let mut memp: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
                (fns.get_phys_mem_props)(pd, &mut memp);
                let want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                let mt_cnt = (memp.memory_type_count as usize).min(32);
                let mut host_mask = 0u32;
                for i in 0..mt_cnt {
                    if (memp.memory_types[i].property_flags & want) == want {
                        host_mask |= 1u32 << i;
                    }
                }
                if host_mask == 0 {
                    continue;
                }
                let mut vram_b = 0u64;
                let mh_cnt = (memp.memory_heap_count as usize).min(16);
                for h in 0..mh_cnt {
                    if (memp.memory_heaps[h].flags & 1) != 0 {
                        vram_b = vram_b.saturating_add(memp.memory_heaps[h].size);
                    }
                }
                let raw_ssbo_max = props.limits.max_image_dims_and_allocs[7];
                let max_storage_buffer_range = if raw_ssbo_max >= (16 << 20) {
                    raw_ssbo_max
                } else {
                    0x7FFF_FFC0
                };
                let nlen = props.device_name.iter().position(|&b| b == 0).unwrap_or(256);
                let info = VulkanDeviceInfo {
                    name: String::from_utf8_lossy(&props.device_name[..nlen]).trim().to_string(),
                    vendor_id: props.vendor_id,
                    device_type: props.device_type,
                    vram_bytes: vram_b,
                    vram_mb: (vram_b / 1_048_576) as usize,
                    max_storage_buffer_range,
                    api_major: (props.api_version >> 22) & 0x7f,
                    api_minor: (props.api_version >> 12) & 0x3ff,
                };
                let rnk = rank_dev(props.device_type);
                if chosen.as_ref().map_or(true, |c| (rnk, vram_b) > (c.4, c.2.vram_bytes)) {
                    chosen = Some((pd, qfam_idx as u32, info, host_mask, rnk));
                }
            }
            let Some((phys, qfam, info, host_mem_type_mask, _)) = chosen else {
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err("No Vulkan 1.1+ compute-capable device".to_string());
            };

            let prio = 1.0f32;
            let qci = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                queue_family_index: qfam,
                queue_count: 1,
                p_queue_priorities: &prio,
            };
            let dci = VkDeviceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &qci,
                enabled_layer_count: 0,
                pp_enabled_layer_names: std::ptr::null(),
                enabled_ext_count: 0,
                pp_enabled_ext_names: std::ptr::null(),
                p_enabled_features: std::ptr::null(),
            };
            let mut device: VkDevice = std::ptr::null_mut();
            let rc = (fns.create_device)(phys, &dci, std::ptr::null(), &mut device);
            if rc != VK_SUCCESS || device.is_null() {
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err(format!("vkCreateDevice rc={}", rc));
            }
            let mut queue: VkQueue = std::ptr::null_mut();
            (fns.get_device_queue)(device, qfam, 0, &mut queue);

            // Descriptor Set Layout (3 storage buffers: W, X, Y)
            let bindings = [
                VkDescriptorSetLayoutBinding { binding: 0, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptor_count: 1, stage_flags: VK_SHADER_STAGE_COMPUTE_BIT, p_immutable_samplers: std::ptr::null() },
                VkDescriptorSetLayoutBinding { binding: 1, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptor_count: 1, stage_flags: VK_SHADER_STAGE_COMPUTE_BIT, p_immutable_samplers: std::ptr::null() },
                VkDescriptorSetLayoutBinding { binding: 2, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptor_count: 1, stage_flags: VK_SHADER_STAGE_COMPUTE_BIT, p_immutable_samplers: std::ptr::null() },
            ];
            let dsl_ci = VkDescriptorSetLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                binding_count: 3,
                p_bindings: bindings.as_ptr(),
            };
            let mut dsl: VkDescriptorSetLayout = 0;
            if (fns.create_dsl)(device, &dsl_ci, std::ptr::null(), &mut dsl) != VK_SUCCESS {
                (fns.destroy_device)(device, std::ptr::null());
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err("vkCreateDescriptorSetLayout failed".into());
            }

            let pc_range = VkPushConstantRange {
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                offset: 0,
                size: 8,
            };
            let pl_ci = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &dsl,
                push_constant_range_count: 1,
                p_push_constant_ranges: &pc_range,
            };
            let mut pl: VkPipelineLayout = 0;
            if (fns.create_pl)(device, &pl_ci, std::ptr::null(), &mut pl) != VK_SUCCESS {
                (fns.destroy_dsl)(device, dsl, std::ptr::null());
                (fns.destroy_device)(device, std::ptr::null());
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err("vkCreatePipelineLayout failed".into());
            }

            let spirv = build_spirv_gemv_f32();
            let sm_ci = VkShaderModuleCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                code_size: spirv.len() * 4,
                p_code: spirv.as_ptr(),
            };
            let mut sm: VkShaderModule = 0;
            if (fns.create_shader)(device, &sm_ci, std::ptr::null(), &mut sm) != VK_SUCCESS {
                (fns.destroy_pl)(device, pl, std::ptr::null());
                (fns.destroy_dsl)(device, dsl, std::ptr::null());
                (fns.destroy_device)(device, std::ptr::null());
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err("vkCreateShaderModule(SPIR-V gemv_f32) failed".into());
            }
            let cp_ci = VkComputePipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                stage: VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    p_next: std::ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_COMPUTE_BIT,
                    module: sm,
                    p_name: b"main\0".as_ptr(),
                    p_specialization_info: std::ptr::null(),
                },
                layout: pl,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
            };
            let mut pipe_gemv_f32: VkPipeline = 0;
            let rc_p = (fns.create_cp)(device, 0, 1, &cp_ci, std::ptr::null(), &mut pipe_gemv_f32);
            (fns.destroy_shader)(device, sm, std::ptr::null());
            if rc_p != VK_SUCCESS {
                (fns.destroy_pl)(device, pl, std::ptr::null());
                (fns.destroy_dsl)(device, dsl, std::ptr::null());
                (fns.destroy_device)(device, std::ptr::null());
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err(format!("vkCreateComputePipelines rc={}", rc_p));
            }

            // Build optional SPIR-V 1.3 Subgroup (`OpGroupNonUniformFAdd`) quantized & F32 pipelines
            // dynamically sized to hardware `subgroupSize` (supports SIMD 4/8/16/32/64: Intel, Mesa llvmpipe, NVIDIA, Apple, AMD)!
            let mut subgroup_ok = false;
            let mut subgroup_size = 0u32;
            let mut max_compute_wg_x = 65535u32;
            if let Some(get_p2) = fns.get_phys_props2 {
                let mut sg_props: VkPhysicalDeviceSubgroupProperties = std::mem::zeroed();
                sg_props.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
                let mut props2: VkPhysicalDeviceProperties2 = std::mem::zeroed();
                props2.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                props2.p_next = &mut sg_props as *mut _ as *mut c_void;
                get_p2(phys, &mut props2);
                subgroup_size = sg_props.subgroup_size;
                subgroup_ok = (4..=64).contains(&subgroup_size)
                    && subgroup_size.is_power_of_two()
                    && (sg_props.supported_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0
                    && (sg_props.supported_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
                let wg_x = props2.properties.limits.max_compute_work_group_count[0];
                if wg_x >= 65535 {
                    max_compute_wg_x = wg_x;
                }
            }
            let sg_w = if subgroup_ok { subgroup_size } else { 32 };
            let build_opt_pipe = |spirv_words: &[u32]| -> VkPipeline {
                if !subgroup_ok {
                    return 0;
                }
                let sm_ci_opt = VkShaderModuleCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                    p_next: std::ptr::null(),
                    flags: 0,
                    code_size: spirv_words.len() * 4,
                    p_code: spirv_words.as_ptr(),
                };
                let mut sm_opt: VkShaderModule = 0;
                if (fns.create_shader)(device, &sm_ci_opt, std::ptr::null(), &mut sm_opt) != VK_SUCCESS || sm_opt == 0 {
                    return 0;
                }
                let ci_opt = VkComputePipelineCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    p_next: std::ptr::null(),
                    flags: 0,
                    stage: VkPipelineShaderStageCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        p_next: std::ptr::null(),
                        flags: 0,
                        stage: VK_SHADER_STAGE_COMPUTE_BIT,
                        module: sm_opt,
                        p_name: b"main\0".as_ptr(),
                        p_specialization_info: std::ptr::null(),
                    },
                    layout: pl,
                    base_pipeline_handle: 0,
                    base_pipeline_index: -1,
                };
                let mut pipe_opt: VkPipeline = 0;
                let rc = (fns.create_cp)(device, 0, 1, &ci_opt, std::ptr::null(), &mut pipe_opt);
                (fns.destroy_shader)(device, sm_opt, std::ptr::null());
                if rc == VK_SUCCESS { pipe_opt } else { 0 }
            };
            let pipe_gemv_f32_sg = build_opt_pipe(&build_spirv_gemv_f32_subgroup_for(sg_w));
            let pipe_gemv_q4_0_sg = build_opt_pipe(&build_spirv_gemv_q4_0_subgroup_for(sg_w));
            let pipe_gemv_q8_0_sg = build_opt_pipe(&build_spirv_gemv_q8_0_subgroup_for(sg_w));
            let pipe_gemv_q4_k_sg = build_opt_pipe(&build_spirv_gemv_q4_k_subgroup_for(sg_w));
            let destroy_all_pipes = || {
                for p in [pipe_gemv_q4_k_sg, pipe_gemv_q8_0_sg, pipe_gemv_q4_0_sg, pipe_gemv_f32_sg, pipe_gemv_f32] {
                    if p != 0 {
                        (fns.destroy_pipe)(device, p, std::ptr::null());
                    }
                }
            };

            let pool_sz = VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 3,
            };
            let dp_ci = VkDescriptorPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                max_sets: 1,
                pool_size_count: 1,
                p_pool_sizes: &pool_sz,
            };
            let mut dp: VkDescriptorPool = 0;
            let rc_dp = (fns.create_dp)(device, &dp_ci, std::ptr::null(), &mut dp);
            if rc_dp != VK_SUCCESS || dp == 0 {
                destroy_all_pipes();
                (fns.destroy_pl)(device, pl, std::ptr::null());
                (fns.destroy_dsl)(device, dsl, std::ptr::null());
                (fns.destroy_device)(device, std::ptr::null());
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err(format!("vkCreateDescriptorPool rc={}", rc_dp));
            }
            let ds_ai = VkDescriptorSetAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                descriptor_pool: dp,
                descriptor_set_count: 1,
                p_set_layouts: &dsl,
            };
            let mut ds: VkDescriptorSet = 0;
            let rc_ds = (fns.alloc_ds)(device, &ds_ai, &mut ds);
            if rc_ds != VK_SUCCESS || ds == 0 {
                (fns.destroy_dp)(device, dp, std::ptr::null());
                destroy_all_pipes();
                (fns.destroy_pl)(device, pl, std::ptr::null());
                (fns.destroy_dsl)(device, dsl, std::ptr::null());
                (fns.destroy_device)(device, std::ptr::null());
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err(format!("vkAllocateDescriptorSets rc={}", rc_ds));
            }

            let cmd_pool_ci = VkCommandPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index: qfam,
            };
            let mut cmd_pool: VkCommandPool = 0;
            let rc_cp = (fns.create_cmd_pool)(device, &cmd_pool_ci, std::ptr::null(), &mut cmd_pool);
            if rc_cp != VK_SUCCESS || cmd_pool == 0 {
                (fns.destroy_dp)(device, dp, std::ptr::null());
                destroy_all_pipes();
                (fns.destroy_pl)(device, pl, std::ptr::null());
                (fns.destroy_dsl)(device, dsl, std::ptr::null());
                (fns.destroy_device)(device, std::ptr::null());
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err(format!("vkCreateCommandPool rc={}", rc_cp));
            }
            let cb_ai = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                command_pool: cmd_pool,
                level: 0,
                command_buffer_count: 1,
            };
            let mut cmd_buf: VkCommandBuffer = std::ptr::null_mut();
            let rc_cb = (fns.alloc_cmd_buf)(device, &cb_ai, &mut cmd_buf);
            if rc_cb != VK_SUCCESS || cmd_buf.is_null() {
                (fns.destroy_cmd_pool)(device, cmd_pool, std::ptr::null());
                (fns.destroy_dp)(device, dp, std::ptr::null());
                destroy_all_pipes();
                (fns.destroy_pl)(device, pl, std::ptr::null());
                (fns.destroy_dsl)(device, dsl, std::ptr::null());
                (fns.destroy_device)(device, std::ptr::null());
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err(format!("vkAllocateCommandBuffers rc={}", rc_cb));
            }

            let fci = VkFenceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
            };
            let mut fence: VkFence = 0;
            let rc_f = (fns.create_fence)(device, &fci, std::ptr::null(), &mut fence);
            if rc_f != VK_SUCCESS || fence == 0 {
                (fns.destroy_cmd_pool)(device, cmd_pool, std::ptr::null());
                (fns.destroy_dp)(device, dp, std::ptr::null());
                destroy_all_pipes();
                (fns.destroy_pl)(device, pl, std::ptr::null());
                (fns.destroy_dsl)(device, dsl, std::ptr::null());
                (fns.destroy_device)(device, std::ptr::null());
                (fns.destroy_instance)(instance, std::ptr::null());
                return Err(format!("vkCreateFence rc={}", rc_f));
            }

            Ok(Self {
                fns,
                instance,
                device,
                queue,
                cmd_pool,
                cmd_buf,
                fence,
                dsl,
                pl,
                pipe_gemv_f32,
                pipe_gemv_f32_sg,
                pipe_gemv_q4_0_sg,
                pipe_gemv_q8_0_sg,
                pipe_gemv_q4_k_sg,
                dp,
                ds,
                host_mem_type_mask,
                max_compute_wg_x,
                subgroup_size,
                device_lost: AtomicBool::new(false),
                info,
                lock: Mutex::new(()),
            })
        }
    }

    unsafe fn alloc_host_buffer(&self, bytes: usize) -> Result<(VkBuffer, VkDeviceMemory), String> {
        let bci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            size: bytes.max(16) as u64,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: std::ptr::null(),
        };
        let mut buf: VkBuffer = 0;
        if (self.fns.create_buffer)(self.device, &bci, std::ptr::null(), &mut buf) != VK_SUCCESS || buf == 0 {
            return Err("vkCreateBuffer failed".into());
        }
        let mut req: VkMemoryRequirements = std::mem::zeroed();
        (self.fns.get_buf_mem_req)(self.device, buf, &mut req);
        let compat = req.memory_type_bits & self.host_mem_type_mask;
        if compat == 0 {
            (self.fns.destroy_buffer)(self.device, buf, std::ptr::null());
            return Err("No compatible host-visible coherent Vulkan memory type".into());
        }
        let mem_type_idx = compat.trailing_zeros();
        let mai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: std::ptr::null(),
            allocation_size: req.size,
            memory_type_index: mem_type_idx,
        };
        let mut mem: VkDeviceMemory = 0;
        if (self.fns.alloc_mem)(self.device, &mai, std::ptr::null(), &mut mem) != VK_SUCCESS || mem == 0 {
            (self.fns.destroy_buffer)(self.device, buf, std::ptr::null());
            return Err("vkAllocateMemory failed".into());
        }
        if (self.fns.bind_buf_mem)(self.device, buf, mem, 0) != VK_SUCCESS {
            (self.fns.free_mem)(self.device, mem, std::ptr::null());
            (self.fns.destroy_buffer)(self.device, buf, std::ptr::null());
            return Err("vkBindBufferMemory failed".into());
        }
        Ok((buf, mem))
    }

    /// Execute `y[r] = W[r] . x` on Vulkan GPU via SPIR-V 1.3 Compute Pipeline!
    pub fn matvec_f32(&self, w: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) -> Result<(), String> {
        if self.device_lost.load(Ordering::Acquire) {
            return Err("Vulkan device is lost".into());
        }
        let Some(elems) = rows.checked_mul(cols) else {
            return Err("Vulkan matvec_f32 dimension overflow".into());
        };
        if rows == 0
            || cols == 0
            || elems > u32::MAX as usize
            || rows > u32::MAX as usize
            || cols > u32::MAX as usize
            || w.len() < elems
            || x.len() < cols
            || out.len() < rows
        {
            return Err("Invalid Vulkan matvec_f32 dimensions".into());
        }
        let gx = (rows as u32).div_ceil(64);
        if gx > self.max_compute_wg_x {
            return Err(format!(
                "Vulkan matvec_f32 groupCountX={} exceeds maxComputeWorkGroupCount[0]={}",
                gx, self.max_compute_wg_x
            ));
        }
        let Some(wb) = elems.checked_mul(4) else {
            return Err("Vulkan matvec_f32 byte overflow".into());
        };
        let Some(xb) = cols.checked_mul(4) else {
            return Err("Vulkan matvec_f32 byte overflow".into());
        };
        let Some(yb) = rows.checked_mul(4) else {
            return Err("Vulkan matvec_f32 byte overflow".into());
        };
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let (bw, mw) = self.alloc_host_buffer(wb)?;
            let (bx, mx) = match self.alloc_host_buffer(xb) {
                Ok(v) => v,
                Err(e) => {
                    (self.fns.destroy_buffer)(self.device, bw, std::ptr::null());
                    (self.fns.free_mem)(self.device, mw, std::ptr::null());
                    return Err(e);
                }
            };
            let (by, my) = match self.alloc_host_buffer(yb) {
                Ok(v) => v,
                Err(e) => {
                    (self.fns.destroy_buffer)(self.device, bw, std::ptr::null());
                    (self.fns.free_mem)(self.device, mw, std::ptr::null());
                    (self.fns.destroy_buffer)(self.device, bx, std::ptr::null());
                    (self.fns.free_mem)(self.device, mx, std::ptr::null());
                    return Err(e);
                }
            };
            let cleanup = || {
                (self.fns.destroy_buffer)(self.device, bw, std::ptr::null());
                (self.fns.free_mem)(self.device, mw, std::ptr::null());
                (self.fns.destroy_buffer)(self.device, bx, std::ptr::null());
                (self.fns.free_mem)(self.device, mx, std::ptr::null());
                (self.fns.destroy_buffer)(self.device, by, std::ptr::null());
                (self.fns.free_mem)(self.device, my, std::ptr::null());
            };

            let mut ptr: *mut c_void = std::ptr::null_mut();
            let rc_mw = (self.fns.map_mem)(self.device, mw, 0, wb as u64, 0, &mut ptr);
            if rc_mw != VK_SUCCESS || ptr.is_null() {
                cleanup();
                return Err(format!("vkMapMemory(W) rc={}", rc_mw));
            }
            std::ptr::copy_nonoverlapping(w.as_ptr() as *const u8, ptr as *mut u8, wb);
            (self.fns.unmap_mem)(self.device, mw);

            ptr = std::ptr::null_mut();
            let rc_mx = (self.fns.map_mem)(self.device, mx, 0, xb as u64, 0, &mut ptr);
            if rc_mx != VK_SUCCESS || ptr.is_null() {
                cleanup();
                return Err(format!("vkMapMemory(X) rc={}", rc_mx));
            }
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, ptr as *mut u8, xb);
            (self.fns.unmap_mem)(self.device, mx);

            let bi_w = VkDescriptorBufferInfo { buffer: bw, offset: 0, range: wb as u64 };
            let bi_x = VkDescriptorBufferInfo { buffer: bx, offset: 0, range: xb as u64 };
            let bi_y = VkDescriptorBufferInfo { buffer: by, offset: 0, range: yb as u64 };
            let writes = [
                VkWriteDescriptorSet { s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, p_next: std::ptr::null(), dst_set: self.ds, dst_binding: 0, dst_array_element: 0, descriptor_count: 1, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, p_image_info: std::ptr::null(), p_buffer_info: &bi_w, p_texel_buffer_view: std::ptr::null() },
                VkWriteDescriptorSet { s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, p_next: std::ptr::null(), dst_set: self.ds, dst_binding: 1, dst_array_element: 0, descriptor_count: 1, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, p_image_info: std::ptr::null(), p_buffer_info: &bi_x, p_texel_buffer_view: std::ptr::null() },
                VkWriteDescriptorSet { s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, p_next: std::ptr::null(), dst_set: self.ds, dst_binding: 2, dst_array_element: 0, descriptor_count: 1, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, p_image_info: std::ptr::null(), p_buffer_info: &bi_y, p_texel_buffer_view: std::ptr::null() },
            ];
            (self.fns.update_ds)(self.device, 3, writes.as_ptr(), 0, std::ptr::null());

            let bi = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: std::ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: std::ptr::null(),
            };
            let rc_begin = (self.fns.begin_cmd)(self.cmd_buf, &bi);
            if rc_begin != VK_SUCCESS {
                cleanup();
                return Err(format!("vkBeginCommandBuffer rc={}", rc_begin));
            }
            (self.fns.cmd_bind_pipe)(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_gemv_f32);
            (self.fns.cmd_bind_ds)(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, self.pl, 0, 1, &self.ds, 0, std::ptr::null());
            let pc = [rows as u32, cols as u32];
            (self.fns.cmd_push_const)(self.cmd_buf, self.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc.as_ptr() as *const c_void);
            let gx = (rows as u32).div_ceil(64);
            (self.fns.cmd_dispatch)(self.cmd_buf, gx, 1, 1);
            let barrier = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: std::ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT,
            };
            (self.fns.cmd_pipeline_barrier)(
                self.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                1,
                &barrier,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
            let rc_end = (self.fns.end_cmd)(self.cmd_buf);
            if rc_end != VK_SUCCESS {
                cleanup();
                return Err(format!("vkEndCommandBuffer rc={}", rc_end));
            }

            let rc_rst = (self.fns.reset_fences)(self.device, 1, &self.fence);
            if rc_rst != VK_SUCCESS {
                cleanup();
                return Err(format!("vkResetFences rc={}", rc_rst));
            }
            let si = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: std::ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: std::ptr::null(),
                p_wait_dst_stage_mask: std::ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &self.cmd_buf,
                signal_semaphore_count: 0,
                p_signal_semaphores: std::ptr::null(),
            };
            let rc_sub = (self.fns.queue_submit)(self.queue, 1, &si, self.fence);
            if rc_sub != VK_SUCCESS {
                if rc_sub == VK_ERROR_DEVICE_LOST {
                    self.device_lost.store(true, Ordering::Release);
                }
                let _ = (self.fns.device_wait_idle)(self.device);
                cleanup();
                return Err(format!("vkQueueSubmit rc={}", rc_sub));
            }
            let rc_wait = (self.fns.wait_fences)(self.device, 1, &self.fence, 1, u64::MAX);
            if rc_wait != VK_SUCCESS {
                if rc_wait == VK_ERROR_DEVICE_LOST {
                    self.device_lost.store(true, Ordering::Release);
                }
                let _ = (self.fns.device_wait_idle)(self.device);
                cleanup();
                return Err(format!("vkWaitForFences rc={}", rc_wait));
            }
            ptr = std::ptr::null_mut();
            let rc_my = (self.fns.map_mem)(self.device, my, 0, yb as u64, 0, &mut ptr);
            if rc_my != VK_SUCCESS || ptr.is_null() {
                cleanup();
                return Err(format!("vkMapMemory(Y) rc={}", rc_my));
            }
            std::ptr::copy_nonoverlapping(ptr as *const u8, out.as_mut_ptr() as *mut u8, yb);
            (self.fns.unmap_mem)(self.device, my);

            cleanup();
            Ok(())
        }
    }

    /// Upload a weight matrix ONCE into a persistent resident Vulkan GPU buffer (`dtype`: 0=F32, 2=Q4_0, 8=Q8_0, 12=Q4_K).
    pub fn upload_weight_buf(
        self: &Arc<Self>,
        w_bytes: &[u8],
        dtype: u32,
        rows: usize,
        cols: usize,
    ) -> Result<VulkanWeightBuf, String> {
        if self.device_lost.load(Ordering::Acquire) {
            return Err("Vulkan device is lost".into());
        }
        if rows == 0 || cols == 0 || rows > u32::MAX as usize || cols > u32::MAX as usize {
            return Err("Invalid VulkanWeightBuf dimensions".into());
        }
        let (be, bb) = match dtype {
            0 => (1usize, 4usize),
            2 => (32, 18),
            8 => (32, 34),
            12 => (256, 144),
            _ => return Err(format!("Unsupported VulkanWeightBuf dtype {}", dtype)),
        };
        if cols % be != 0 {
            return Err(format!("Vulkan dtype {} requires cols % {} == 0 (got {})", dtype, be, cols));
        }
        let expected = (cols / be)
            .checked_mul(bb)
            .and_then(|rb| rb.checked_mul(rows))
            .ok_or("VulkanWeightBuf byte size overflow")?;
        if w_bytes.len() < expected {
            return Err(format!("VulkanWeightBuf truncated ({} < {})", w_bytes.len(), expected));
        }
        // SPIR-V u32 byte offsets require total buffer <= u32::MAX
        let padded = expected.checked_add(3).map(|v| v & !3).ok_or("VulkanWeightBuf pad overflow")?;
        if padded > u32::MAX as usize {
            return Err("VulkanWeightBuf exceeds 4 GiB u32 SPIR-V offset limit".into());
        }
        let _guard = self.lock.lock().map_err(|_| "Vulkan lock poisoned")?;
        unsafe {
            let (buf, mem) = self.alloc_host_buffer(padded)?;
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let rc = (self.fns.map_mem)(self.device, mem, 0, padded as u64, 0, &mut ptr);
            if rc != VK_SUCCESS || ptr.is_null() {
                (self.fns.destroy_buffer)(self.device, buf, std::ptr::null());
                (self.fns.free_mem)(self.device, mem, std::ptr::null());
                return Err(format!("vkMapMemory(Weight) rc={}", rc));
            }
            std::ptr::copy_nonoverlapping(w_bytes.as_ptr(), ptr as *mut u8, expected);
            if padded > expected {
                std::ptr::write_bytes((ptr as *mut u8).add(expected), 0, padded - expected);
            }
            (self.fns.unmap_mem)(self.device, mem);
            Ok(VulkanWeightBuf {
                rt: Arc::clone(self),
                buffer: buf,
                memory: mem,
                nbytes: padded,
                dtype,
                rows,
                cols,
            })
        }
    }

    /// Execute GEMV directly against a persistent resident `VulkanWeightBuf` using SPIR-V 1.3 Subgroup pipelines
    /// (`OpGroupNonUniformFAdd`) for F32 (0), Q4_0 (2), Q8_0 (8), and Q4_K (12) — ZERO weight re-upload!
    pub fn matvec_resident(
        &self,
        w: &VulkanWeightBuf,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        if self.device_lost.load(Ordering::Acquire) {
            return Err("Vulkan device is lost".into());
        }
        if x.len() < w.cols || out.len() < w.rows {
            return Err("Invalid Vulkan matvec_resident buffer length".into());
        }
        let (pipe, use_sg) = match w.dtype {
            0 if self.pipe_gemv_f32_sg != 0 && (w.rows as u32) <= self.max_compute_wg_x => (self.pipe_gemv_f32_sg, true),
            0 => (self.pipe_gemv_f32, false),
            2 if self.pipe_gemv_q4_0_sg != 0 => (self.pipe_gemv_q4_0_sg, true),
            8 if self.pipe_gemv_q8_0_sg != 0 => (self.pipe_gemv_q8_0_sg, true),
            12 if self.pipe_gemv_q4_k_sg != 0 => (self.pipe_gemv_q4_k_sg, true),
            dt => return Err(format!("Vulkan SPIR-V 1.3 subgroup pipeline unavailable for dtype {}", dt)),
        };
        let gx = if use_sg { w.rows as u32 } else { (w.rows as u32).div_ceil(64) };
        if gx > self.max_compute_wg_x {
            return Err(format!(
                "Vulkan dispatch groupCountX={} exceeds maxComputeWorkGroupCount[0]={}",
                gx, self.max_compute_wg_x
            ));
        }
        let xb = w.cols.checked_mul(4).ok_or("Vulkan X byte overflow")?;
        let yb = w.rows.checked_mul(4).ok_or("Vulkan Y byte overflow")?;
        let _guard = self.lock.lock().map_err(|_| "Vulkan lock poisoned")?;
        unsafe {
            let (bx, mx) = self.alloc_host_buffer(xb)?;
            let (by, my) = match self.alloc_host_buffer(yb) {
                Ok(v) => v,
                Err(e) => {
                    (self.fns.destroy_buffer)(self.device, bx, std::ptr::null());
                    (self.fns.free_mem)(self.device, mx, std::ptr::null());
                    return Err(e);
                }
            };
            let cleanup = || {
                (self.fns.destroy_buffer)(self.device, bx, std::ptr::null());
                (self.fns.free_mem)(self.device, mx, std::ptr::null());
                (self.fns.destroy_buffer)(self.device, by, std::ptr::null());
                (self.fns.free_mem)(self.device, my, std::ptr::null());
            };
            let mut ptr: *mut c_void = std::ptr::null_mut();
            if (self.fns.map_mem)(self.device, mx, 0, xb as u64, 0, &mut ptr) != VK_SUCCESS || ptr.is_null() {
                cleanup();
                return Err("vkMapMemory(X) failed".into());
            }
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, ptr as *mut u8, xb);
            (self.fns.unmap_mem)(self.device, mx);

            let bi_w = VkDescriptorBufferInfo { buffer: w.buffer, offset: 0, range: w.nbytes as u64 };
            let bi_x = VkDescriptorBufferInfo { buffer: bx, offset: 0, range: xb as u64 };
            let bi_y = VkDescriptorBufferInfo { buffer: by, offset: 0, range: yb as u64 };
            let writes = [
                VkWriteDescriptorSet { s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, p_next: std::ptr::null(), dst_set: self.ds, dst_binding: 0, dst_array_element: 0, descriptor_count: 1, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, p_image_info: std::ptr::null(), p_buffer_info: &bi_w, p_texel_buffer_view: std::ptr::null() },
                VkWriteDescriptorSet { s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, p_next: std::ptr::null(), dst_set: self.ds, dst_binding: 1, dst_array_element: 0, descriptor_count: 1, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, p_image_info: std::ptr::null(), p_buffer_info: &bi_x, p_texel_buffer_view: std::ptr::null() },
                VkWriteDescriptorSet { s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, p_next: std::ptr::null(), dst_set: self.ds, dst_binding: 2, dst_array_element: 0, descriptor_count: 1, descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, p_image_info: std::ptr::null(), p_buffer_info: &bi_y, p_texel_buffer_view: std::ptr::null() },
            ];
            (self.fns.update_ds)(self.device, 3, writes.as_ptr(), 0, std::ptr::null());

            let bi = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: std::ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: std::ptr::null(),
            };
            if (self.fns.begin_cmd)(self.cmd_buf, &bi) != VK_SUCCESS {
                cleanup();
                return Err("vkBeginCommandBuffer failed".into());
            }
            (self.fns.cmd_bind_pipe)(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            (self.fns.cmd_bind_ds)(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, self.pl, 0, 1, &self.ds, 0, std::ptr::null());
            let pc = [w.rows as u32, w.cols as u32];
            (self.fns.cmd_push_const)(self.cmd_buf, self.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc.as_ptr() as *const c_void);
            (self.fns.cmd_dispatch)(self.cmd_buf, gx, 1, 1);
            let barrier = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: std::ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT,
            };
            (self.fns.cmd_pipeline_barrier)(
                self.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                1,
                &barrier,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
            if (self.fns.end_cmd)(self.cmd_buf) != VK_SUCCESS
                || (self.fns.reset_fences)(self.device, 1, &self.fence) != VK_SUCCESS
            {
                cleanup();
                return Err("Vulkan cmd end/reset failed".into());
            }
            let si = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: std::ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: std::ptr::null(),
                p_wait_dst_stage_mask: std::ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &self.cmd_buf,
                signal_semaphore_count: 0,
                p_signal_semaphores: std::ptr::null(),
            };
            let rc_sub = (self.fns.queue_submit)(self.queue, 1, &si, self.fence);
            if rc_sub != VK_SUCCESS {
                if rc_sub == VK_ERROR_DEVICE_LOST {
                    self.device_lost.store(true, Ordering::Release);
                }
                let _ = (self.fns.device_wait_idle)(self.device);
                cleanup();
                return Err(format!("vkQueueSubmit rc={}", rc_sub));
            }
            let rc_wait = (self.fns.wait_fences)(self.device, 1, &self.fence, 1, u64::MAX);
            if rc_wait != VK_SUCCESS {
                if rc_wait == VK_ERROR_DEVICE_LOST {
                    self.device_lost.store(true, Ordering::Release);
                }
                let _ = (self.fns.device_wait_idle)(self.device);
                cleanup();
                return Err(format!("vkWaitForFences rc={}", rc_wait));
            }
            ptr = std::ptr::null_mut();
            if (self.fns.map_mem)(self.device, my, 0, yb as u64, 0, &mut ptr) != VK_SUCCESS || ptr.is_null() {
                cleanup();
                return Err("vkMapMemory(Y) failed".into());
            }
            std::ptr::copy_nonoverlapping(ptr as *const u8, out.as_mut_ptr() as *mut u8, yb);
            (self.fns.unmap_mem)(self.device, my);
            cleanup();
            Ok(())
        }
    }

    /// Upload an arbitrarily large (>4 GiB or >maxStorageBufferRange) weight matrix into row-sharded
    /// persistent resident Vulkan buffers (`dtype`: 0=F32, 2=Q4_0, 8=Q8_0, 12=Q4_K) for 1TB+ models!
    pub fn upload_weight_sharded(
        self: &Arc<Self>,
        w_bytes: &[u8],
        dtype: u32,
        rows: usize,
        cols: usize,
    ) -> Result<VulkanShardedWeightBuf, String> {
        if rows == 0 || cols == 0 || cols > u32::MAX as usize {
            return Err("Invalid VulkanShardedWeightBuf dimensions".into());
        }
        let (be, bb) = match dtype {
            0 => (1usize, 4usize),
            2 => (32, 18),
            8 => (32, 34),
            12 => (256, 144),
            _ => return Err(format!("Unsupported VulkanShardedWeightBuf dtype {}", dtype)),
        };
        if cols % be != 0 {
            return Err(format!("Vulkan dtype {} requires cols % {} == 0 (got {})", dtype, be, cols));
        }
        let row_b = (cols / be)
            .checked_mul(bb)
            .ok_or("VulkanShardedWeightBuf row byte overflow")?;
        let expected = row_b
            .checked_mul(rows)
            .ok_or("VulkanShardedWeightBuf total byte overflow")?;
        if w_bytes.len() < expected {
            return Err(format!("VulkanShardedWeightBuf truncated ({} < {})", w_bytes.len(), expected));
        }
        let ssbo_cap = (self.info.max_storage_buffer_range as usize)
            .min(0x7FFF_FFC0)
            .max(16 << 20);
        let max_rows_by_bytes = (ssbo_cap.saturating_sub(16) / row_b.max(1)).max(1);
        let max_rows_by_wg = (self.max_compute_wg_x as usize).max(65535);
        let rows_per_shard = max_rows_by_bytes.min(max_rows_by_wg).min(rows);

        let mut shards = Vec::with_capacity(rows.div_ceil(rows_per_shard));
        let mut total_bytes = 0usize;
        let mut r0 = 0usize;
        while r0 < rows {
            let rc = (rows - r0).min(rows_per_shard);
            let b0 = r0 * row_b;
            let b1 = (r0 + rc) * row_b;
            let sub = self.upload_weight_buf(&w_bytes[b0..b1], dtype, rc, cols)?;
            total_bytes = total_bytes.saturating_add(sub.nbytes);
            shards.push((r0, rc, sub));
            r0 += rc;
        }
        Ok(VulkanShardedWeightBuf {
            shards,
            dtype,
            rows,
            cols,
            total_bytes,
        })
    }

    /// Execute GEMV across all row-shards of a `VulkanShardedWeightBuf` into `out[0..rows]`.
    pub fn matvec_sharded_resident(
        &self,
        w: &VulkanShardedWeightBuf,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        if x.len() < w.cols || out.len() < w.rows {
            return Err("Invalid Vulkan matvec_sharded_resident buffer length".into());
        }
        for &(r0, rc, ref sub) in &w.shards {
            self.matvec_resident(sub, x, &mut out[r0..r0 + rc])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_spirv_compute_gemv_matches_cpu_oracle() {
        // Always validate SPIR-V 1.3 binary headers on every OS (even without Vulkan ICD)
        for spv in [
            build_spirv_gemv_f32_subgroup(),
            build_spirv_gemv_q4_0_subgroup(),
            build_spirv_gemv_q8_0_subgroup(),
            build_spirv_gemv_q4_k_subgroup(),
        ] {
            assert_eq!(spv[0], 0x0723_0203);
            assert_eq!(spv[1], 0x0001_0300);
            assert!(spv[3] > 20);
        }

        let Ok(vk) = get_vulkan_result() else {
            return;
        };
        assert!(
            vk.max_compute_wg_x >= 65535,
            "VkPhysicalDeviceLimits::maxComputeWorkGroupCount[0] ABI offset invalid: {}",
            vk.max_compute_wg_x
        );
        let rows = 64usize;
        let cols = 256usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.083).cos() * 0.7).collect();

        // 1. Resident F32 Subgroup GEMV
        let w_f32: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.037).sin() * 0.4).collect();
        let w_f32_b = unsafe { std::slice::from_raw_parts(w_f32.as_ptr() as *const u8, w_f32.len() * 4) };
        let res_f32 = vk.upload_weight_buf(w_f32_b, 0, rows, cols).expect("upload F32");
        let mut y_f32 = vec![0.0f32; rows];
        vk.matvec_resident(&res_f32, &x, &mut y_f32).expect("Vulkan resident F32 subgroup");
        for r in 0..rows {
            let ref_v: f32 = (0..cols).map(|c| w_f32[r * cols + c] * x[c]).sum();
            assert!((y_f32[r] - ref_v).abs() < 2e-4, "VK F32 sg row {}: {} vs {}", r, y_f32[r], ref_v);
        }

        if vk.pipe_gemv_q4_0_sg == 0 || vk.pipe_gemv_q8_0_sg == 0 || vk.pipe_gemv_q4_k_sg == 0 {
            return;
        }
        // 2. Resident Q4_0 Subgroup GEMV (18B / 32 weights)
        let nb32 = cols / 32;
        let mut w_q4 = Vec::with_capacity(rows * nb32 * 18);
        for r in 0..rows {
            for b in 0..nb32 {
                w_q4.extend_from_slice(&0x3800u16.to_le_bytes()); // f16 = 0.5
                for j in 0..16 {
                    let lo = ((r + b * 3 + j) % 16) as u8;
                    let hi = ((r * 2 + b + j + 5) % 16) as u8;
                    w_q4.push(lo | (hi << 4));
                }
            }
        }
        let res_q4 = vk.upload_weight_buf(&w_q4, 2, rows, cols).expect("upload Q4_0");
        let mut y_q4 = vec![0.0f32; rows];
        vk.matvec_resident(&res_q4, &x, &mut y_q4).expect("Vulkan resident Q4_0 subgroup");
        for r in 0..rows {
            let mut ref_v = 0.0f32;
            for b in 0..nb32 {
                let p = (r * nb32 + b) * 18;
                let mut s = 0.0f32;
                for j in 0..16 {
                    let q = w_q4[p + 2 + j];
                    s += ((q & 0x0F) as f32 - 8.0) * x[b * 32 + j];
                    s += ((q >> 4) as f32 - 8.0) * x[b * 32 + 16 + j];
                }
                ref_v += 0.5 * s;
            }
            assert!((y_q4[r] - ref_v).abs() < 5e-4, "VK Q4_0 sg row {}: {} vs {}", r, y_q4[r], ref_v);
        }

        // 3. Resident Q8_0 Subgroup GEMV (34B / 32 weights)
        let mut w_q8 = Vec::with_capacity(rows * nb32 * 34);
        for r in 0..rows {
            for b in 0..nb32 {
                w_q8.extend_from_slice(&0x3400u16.to_le_bytes()); // f16 = 0.25
                for j in 0..32 {
                    let q = (((r * 7 + b * 11 + j * 5) % 60) as i8 - 30) as u8;
                    w_q8.push(q);
                }
            }
        }
        let res_q8 = vk.upload_weight_buf(&w_q8, 8, rows, cols).expect("upload Q8_0");
        let mut y_q8 = vec![0.0f32; rows];
        vk.matvec_resident(&res_q8, &x, &mut y_q8).expect("Vulkan resident Q8_0 subgroup");
        for r in 0..rows {
            let mut ref_v = 0.0f32;
            for b in 0..nb32 {
                let p = (r * nb32 + b) * 34;
                let mut s = 0.0f32;
                for j in 0..32 {
                    s += (w_q8[p + 2 + j] as i8 as f32) * x[b * 32 + j];
                }
                ref_v += 0.25 * s;
            }
            assert!((y_q8[r] - ref_v).abs() < 5e-4, "VK Q8_0 sg row {}: {} vs {}", r, y_q8[r], ref_v);
        }

        // 4. Resident Q4_K Subgroup GEMV (144B / 256 weights)
        let nb256 = cols / 256;
        let mut w_q4k = Vec::with_capacity(rows * nb256 * 144);
        for r in 0..rows {
            for b in 0..nb256 {
                w_q4k.extend_from_slice(&0x3400u16.to_le_bytes()); // d = 0.25
                w_q4k.extend_from_slice(&0x3000u16.to_le_bytes()); // dmin = 0.125
                for s_i in 0..12 {
                    w_q4k.push(((r + b + s_i * 7 + 3) % 60) as u8);
                }
                for q_i in 0..128 {
                    let lo = ((r + q_i) % 16) as u8;
                    let hi = ((r * 3 + q_i + 5) % 16) as u8;
                    w_q4k.push(lo | (hi << 4));
                }
            }
        }
        let res_q4k = vk.upload_weight_buf(&w_q4k, 12, rows, cols).expect("upload Q4_K");
        let mut y_q4k = vec![0.0f32; rows];
        vk.matvec_resident(&res_q4k, &x, &mut y_q4k).expect("Vulkan resident Q4_K subgroup");
        for r in 0..rows {
            let p = r * 144;
            let sc = &w_q4k[p + 4..p + 16];
            let qs = &w_q4k[p + 16..p + 144];
            let mut ref_v = 0.0f32;
            for j in 0..4 {
                let get_sm = |k: usize| -> (u8, u8) {
                    if k < 4 {
                        (sc[k] & 63, sc[k + 4] & 63)
                    } else {
                        ((sc[k + 4] & 0x0F) | ((sc[k - 4] >> 6) << 4), (sc[k + 4] >> 4) | ((sc[k] >> 6) << 4))
                    }
                };
                let (s0, m0) = get_sm(j * 2);
                let (s1, m1) = get_sm(j * 2 + 1);
                let (mut a0, mut a1, mut x0, mut x1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for l in 0..32 {
                    let q = qs[j * 32 + l];
                    let xv0 = x[j * 64 + l];
                    let xv1 = x[j * 64 + 32 + l];
                    a0 += (q & 0x0F) as f32 * xv0;
                    a1 += (q >> 4) as f32 * xv1;
                    x0 += xv0;
                    x1 += xv1;
                }
                ref_v += (0.25 * s0 as f32 * a0 - 0.125 * m0 as f32 * x0)
                    + (0.25 * s1 as f32 * a1 - 0.125 * m1 as f32 * x1);
            }
            assert!((y_q4k[r] - ref_v).abs() < 2e-3, "VK Q4_K sg row {}: {} vs {}", r, y_q4k[r], ref_v);
        }

        // 5. Sharded >4GiB-capable `VulkanShardedWeightBuf` parity
        let mut y_sharded = vec![0.0f32; rows];
        let sh_q4k = vk.upload_weight_sharded(&w_q4k, 12, rows, cols).expect("upload sharded Q4_K");
        assert!(!sh_q4k.shards.is_empty());
        vk.matvec_sharded_resident(&sh_q4k, &x, &mut y_sharded).expect("Vulkan sharded Q4_K");
        for r in 0..rows {
            assert!((y_sharded[r] - y_q4k[r]).abs() < 1e-6);
        }
    }
}
