//! Zero-crate UEFI 2.10 Specification ABI bindings.
//! Covers SystemTable, BootServices, RuntimeServices, LoadedImage, SimpleFileSystem/File,
//! GraphicsOutputProtocol (GOP), SimpleTextInput/Output, MP Services (SMP multi-core),
//! PCI I/O Protocol, and LoadImage/StartImage live EFI hot-reloading.

#![allow(dead_code, non_camel_case_types, non_snake_case)]

use core::ffi::c_void;

pub type Handle = *mut c_void;
pub type Event = *mut c_void;
pub type Status = usize;
pub type PhysicalAddress = u64;
pub type VirtualAddress = u64;

pub const EFI_SUCCESS: Status = 0;
pub const EFI_ERROR_MASK: Status = 1usize << (usize::BITS - 1);
pub const EFI_BUFFER_TOO_SMALL: Status = EFI_ERROR_MASK | 5;
pub const EFI_NOT_READY: Status = EFI_ERROR_MASK | 6;
pub const EFI_NOT_FOUND: Status = EFI_ERROR_MASK | 14;

#[inline(always)]
pub fn is_err(s: Status) -> bool {
    (s & EFI_ERROR_MASK) != 0
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

pub const GUID_LOADED_IMAGE_PROTOCOL: Guid = Guid {
    data1: 0x5B1B_31A1,
    data2: 0x9562,
    data3: 0x11D2,
    data4: [0x8E, 0x3F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B],
};

pub const GUID_SIMPLE_FILE_SYSTEM_PROTOCOL: Guid = Guid {
    data1: 0x964E_5B22,
    data2: 0x6459,
    data3: 0x11D2,
    data4: [0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B],
};

pub const GUID_FILE_INFO: Guid = Guid {
    data1: 0x0957_6E92,
    data2: 0x6D3F,
    data3: 0x11D2,
    data4: [0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B],
};

pub const GUID_GRAPHICS_OUTPUT_PROTOCOL: Guid = Guid {
    data1: 0x9042_A9DE,
    data2: 0x23DC,
    data3: 0x4A38,
    data4: [0x96, 0xFB, 0x7A, 0xDE, 0xD0, 0x80, 0x51, 0x6A],
};

pub const GUID_MP_SERVICES_PROTOCOL: Guid = Guid {
    data1: 0x3FDD_A605,
    data2: 0xA76E,
    data3: 0x4F46,
    data4: [0xAD, 0x29, 0x12, 0xF4, 0x53, 0x1B, 0x3D, 0x08],
};

pub const GUID_PCI_IO_PROTOCOL: Guid = Guid {
    data1: 0x4CF5_B200,
    data2: 0x68B8,
    data3: 0x4CA5,
    data4: [0x9E, 0xEC, 0xB2, 0x3E, 0x3F, 0x50, 0x02, 0x9A],
};

pub const GUID_DEVICE_PATH_FROM_TEXT: Guid = Guid {
    data1: 0x05C9_9A21,
    data2: 0xC70F,
    data3: 0x4AD2,
    data4: [0x8A, 0x5F, 0x35, 0xDF, 0x33, 0x43, 0xF5, 0x1E],
};

pub const GUID_SIMPLE_POINTER_PROTOCOL: Guid = Guid {
    data1: 0x3187_8C87,
    data2: 0x0B75,
    data3: 0x11D5,
    data4: [0x9A, 0x4F, 0x00, 0x90, 0x27, 0x3F, 0xC1, 0x4D],
};

pub const GUID_ABSOLUTE_POINTER_PROTOCOL: Guid = Guid {
    data1: 0x8D59_D32B,
    data2: 0xC655,
    data3: 0x4AE9,
    data4: [0x9B, 0x15, 0xF2, 0x59, 0x04, 0x99, 0x2A, 0x43],
};

pub const GUID_SIMPLE_TEXT_INPUT_EX_PROTOCOL: Guid = Guid {
    data1: 0xDD9E_7534,
    data2: 0x7762,
    data3: 0x4698,
    data4: [0x8C, 0x14, 0xF5, 0x85, 0x17, 0xA6, 0x25, 0xAA],
};

pub const GUID_USB_IO_PROTOCOL: Guid = Guid {
    data1: 0x2B2F_68D6,
    data2: 0x0CD2,
    data3: 0x44CF,
    data4: [0x8E, 0x8B, 0xBB, 0xA2, 0x0B, 0x1B, 0x5B, 0x75],
};

pub const GUID_SERIAL_IO_PROTOCOL: Guid = Guid {
    data1: 0xBB25_CF6F,
    data2: 0xF1D4,
    data3: 0x11D2,
    data4: [0x9A, 0x0C, 0x00, 0x90, 0x27, 0x3F, 0xC1, 0xFD],
};

pub const GUID_SIMPLE_NETWORK_PROTOCOL: Guid = Guid {
    data1: 0xA198_32B9,
    data2: 0xAC25,
    data3: 0x11D3,
    data4: [0x9A, 0x2D, 0x00, 0x90, 0x27, 0x3F, 0xC1, 0x4D],
};

/// Dedicated Vendor GUID for NanoJSLLM-UEFI persistent NVRAM configuration variables.
pub const GUID_NANOJSLLM_CONFIG: Guid = Guid {
    data1: 0x4E41_4E4F,
    data2: 0x4A53,
    data3: 0x4C4C,
    data4: [0x4D, 0x55, 0x45, 0x46, 0x49, 0x56, 0x32, 0x00],
};

pub const EFI_VARIABLE_NON_VOLATILE: u32 = 0x0000_0001;
pub const EFI_VARIABLE_BOOTSERVICE_ACCESS: u32 = 0x0000_0002;
pub const EFI_VARIABLE_RUNTIME_ACCESS: u32 = 0x0000_0004;
pub const EFI_VARIABLE_NV_BS_RT: u32 =
    EFI_VARIABLE_NON_VOLATILE | EFI_VARIABLE_BOOTSERVICE_ACCESS | EFI_VARIABLE_RUNTIME_ACCESS;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TableHeader {
    pub signature: u64,
    pub revision: u32,
    pub header_size: u32,
    pub crc32: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct InputKey {
    pub scan_code: u16,
    pub unicode_char: u16,
}

#[repr(C)]
pub struct SimpleTextInputProtocol {
    pub reset: extern "efiapi" fn(*mut Self, bool) -> Status,
    pub read_key_stroke: extern "efiapi" fn(*mut Self, *mut InputKey) -> Status,
    pub wait_for_key: Event,
}

// ── Simple Text Input Ex Protocol (Modifiers, LEDs, Function/Hotkeys) ──

pub const EFI_SHIFT_STATE_VALID: u32 = 0x8000_0000;
pub const EFI_RIGHT_SHIFT_PRESSED: u32 = 0x0000_0001;
pub const EFI_LEFT_SHIFT_PRESSED: u32 = 0x0000_0002;
pub const EFI_RIGHT_CONTROL_PRESSED: u32 = 0x0000_0004;
pub const EFI_LEFT_CONTROL_PRESSED: u32 = 0x0000_0008;
pub const EFI_RIGHT_ALT_PRESSED: u32 = 0x0000_0010;
pub const EFI_LEFT_ALT_PRESSED: u32 = 0x0000_0020;
pub const EFI_RIGHT_LOGO_PRESSED: u32 = 0x0000_0040;
pub const EFI_LEFT_LOGO_PRESSED: u32 = 0x0000_0080;

pub const EFI_TOGGLE_STATE_VALID: u8 = 0x80;
pub const EFI_KEY_STATE_EXPOSED: u8 = 0x40;
pub const EFI_SCROLL_LOCK_ACTIVE: u8 = 0x01;
pub const EFI_NUM_LOCK_ACTIVE: u8 = 0x02;
pub const EFI_CAPS_LOCK_ACTIVE: u8 = 0x04;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct EfiKeyState {
    pub key_shift_state: u32,
    pub key_toggle_state: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EfiKeyData {
    pub key: InputKey,
    pub key_state: EfiKeyState,
}

impl Default for EfiKeyData {
    fn default() -> Self {
        Self {
            key: InputKey {
                scan_code: 0,
                unicode_char: 0,
            },
            key_state: EfiKeyState::default(),
        }
    }
}

pub type KeyNotifyFn = extern "efiapi" fn(*mut EfiKeyData) -> Status;

#[repr(C)]
pub struct SimpleTextInputExProtocol {
    pub reset: extern "efiapi" fn(*mut Self, bool) -> Status,
    pub read_key_stroke_ex: extern "efiapi" fn(*mut Self, *mut EfiKeyData) -> Status,
    pub wait_for_key_ex: Event,
    pub set_state: extern "efiapi" fn(*mut Self, *const u8) -> Status,
    pub register_key_notify:
        extern "efiapi" fn(*mut Self, *const EfiKeyData, KeyNotifyFn, *mut *mut c_void) -> Status,
    pub unregister_key_notify: extern "efiapi" fn(*mut Self, *mut c_void) -> Status,
}

#[repr(C)]
pub struct SimpleTextOutputMode {
    pub max_mode: i32,
    pub mode: i32,
    pub attribute: i32,
    pub cursor_column: i32,
    pub cursor_row: i32,
    pub cursor_visible: u8,
}

#[repr(C)]
pub struct SimpleTextOutputProtocol {
    pub reset: extern "efiapi" fn(*mut Self, bool) -> Status,
    pub output_string: extern "efiapi" fn(*mut Self, *const u16) -> Status,
    pub test_string: extern "efiapi" fn(*mut Self, *const u16) -> Status,
    pub query_mode: extern "efiapi" fn(*mut Self, usize, *mut usize, *mut usize) -> Status,
    pub set_mode: extern "efiapi" fn(*mut Self, usize) -> Status,
    pub set_attribute: extern "efiapi" fn(*mut Self, usize) -> Status,
    pub clear_screen: extern "efiapi" fn(*mut Self) -> Status,
    pub set_cursor_position: extern "efiapi" fn(*mut Self, usize, usize) -> Status,
    pub enable_cursor: extern "efiapi" fn(*mut Self, bool) -> Status,
    pub mode: *mut SimpleTextOutputMode,
}

pub const ALLOCATE_ANY_PAGES: u32 = 0;
pub const EFI_LOADER_DATA: u32 = 2;
pub const EFI_CONVENTIONAL_MEMORY: u32 = 7;

pub const LOCATE_BY_PROTOCOL: u32 = 2;

pub const RESET_COLD: u32 = 0;
pub const RESET_WARM: u32 = 1;
pub const RESET_SHUTDOWN: u32 = 2;

pub const TPL_APPLICATION: usize = 4;
pub const TPL_CALLBACK: usize = 8;
pub const TPL_NOTIFY: usize = 16;
pub const TPL_HIGH_LEVEL: usize = 31;

/// RAII Task Priority Level guard that raises UEFI TPL during bare-metal compute bursts
/// to suppress firmware background timer jitter while automatically restoring TPL on drop.
pub struct TplGuard {
    bs: *mut BootServices,
    old_tpl: usize,
    active: bool,
}

impl TplGuard {
    #[inline]
    pub unsafe fn raise(bs: *mut BootServices, new_tpl: usize) -> Self {
        if bs.is_null() {
            return Self { bs, old_tpl: TPL_APPLICATION, active: false };
        }
        let old_tpl = unsafe { ((*bs).raise_tpl)(new_tpl) };
        Self { bs, old_tpl, active: true }
    }
}

impl Drop for TplGuard {
    #[inline]
    fn drop(&mut self) {
        if self.active && !self.bs.is_null() {
            unsafe {
                ((*self.bs).restore_tpl)(self.old_tpl);
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryDescriptor {
    pub typ: u32,
    pub _pad: u32,
    pub physical_start: PhysicalAddress,
    pub virtual_start: VirtualAddress,
    pub number_of_pages: u64,
    pub attribute: u64,
}

#[repr(C)]
pub struct BootServices {
    pub hdr: TableHeader,
    // Task Priority Services
    pub raise_tpl: extern "efiapi" fn(usize) -> usize,
    pub restore_tpl: extern "efiapi" fn(usize),
    // Memory Services
    pub allocate_pages: extern "efiapi" fn(u32, u32, usize, *mut PhysicalAddress) -> Status,
    pub free_pages: extern "efiapi" fn(PhysicalAddress, usize) -> Status,
    pub get_memory_map: extern "efiapi" fn(*mut usize, *mut MemoryDescriptor, *mut usize, *mut usize, *mut u32) -> Status,
    pub allocate_pool: extern "efiapi" fn(u32, usize, *mut *mut u8) -> Status,
    pub free_pool: extern "efiapi" fn(*mut u8) -> Status,
    // Event & Timer Services
    pub create_event: *const c_void,
    pub set_timer: *const c_void,
    pub wait_for_event: extern "efiapi" fn(usize, *mut Event, *mut usize) -> Status,
    pub signal_event: *const c_void,
    pub close_event: *const c_void,
    pub check_event: *const c_void,
    // Protocol Handler Services
    pub install_protocol_interface: *const c_void,
    pub reinstall_protocol_interface: *const c_void,
    pub uninstall_protocol_interface: *const c_void,
    pub handle_protocol: extern "efiapi" fn(Handle, *const Guid, *mut *mut c_void) -> Status,
    pub _reserved: *const c_void,
    pub register_protocol_notify: *const c_void,
    pub locate_handle: *const c_void,
    pub locate_device_path: *const c_void,
    pub install_configuration_table: *const c_void,
    // Image Services
    pub load_image: extern "efiapi" fn(bool, Handle, *const c_void, *const c_void, usize, *mut Handle) -> Status,
    pub start_image: extern "efiapi" fn(Handle, *mut usize, *mut *mut u16) -> Status,
    pub exit: *const c_void,
    pub unload_image: extern "efiapi" fn(Handle) -> Status,
    pub exit_boot_services: extern "efiapi" fn(Handle, usize) -> Status,
    // Misc Services
    pub get_next_monotonic_count: *const c_void,
    pub stall: extern "efiapi" fn(usize) -> Status,
    pub set_watchdog_timer: extern "efiapi" fn(usize, u64, usize, *const u16) -> Status,
    // DriverSupport Services
    pub connect_controller:
        extern "efiapi" fn(Handle, *const Handle, *const c_void, bool) -> Status,
    pub disconnect_controller: *const c_void,
    // Open and Close Protocol Services
    pub open_protocol: *const c_void,
    pub close_protocol: *const c_void,
    pub open_protocol_information: *const c_void,
    // Library Services
    pub protocols_per_handle: *const c_void,
    pub locate_handle_buffer: extern "efiapi" fn(u32, *const Guid, *const c_void, *mut usize, *mut *mut Handle) -> Status,
    pub locate_protocol: extern "efiapi" fn(*const Guid, *const c_void, *mut *mut c_void) -> Status,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct EfiTime {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub pad1: u8,
    pub nanosecond: u32,
    pub timezone: i16,
    pub daylight: u8,
    pub pad2: u8,
}

#[repr(C)]
pub struct RuntimeServices {
    pub hdr: TableHeader,
    pub get_time: extern "efiapi" fn(*mut EfiTime, *mut c_void) -> Status,
    pub set_time: *const c_void,
    pub get_wakeup_time: *const c_void,
    pub set_wakeup_time: *const c_void,
    pub set_virtual_address_map: *const c_void,
    pub convert_pointer: *const c_void,
    pub get_variable: extern "efiapi" fn(*const u16, *const Guid, *mut u32, *mut usize, *mut u8) -> Status,
    pub get_next_variable_name: *const c_void,
    pub set_variable: extern "efiapi" fn(*const u16, *const Guid, u32, usize, *const u8) -> Status,
    pub get_next_high_mono_count: *const c_void,
    pub reset_system: extern "efiapi" fn(u32, Status, usize, *const c_void) -> !,
}

#[repr(C)]
pub struct SystemTable {
    pub hdr: TableHeader,
    pub firmware_vendor: *const u16,
    pub firmware_revision: u32,
    pub _pad: u32,
    pub console_in_handle: Handle,
    pub con_in: *mut SimpleTextInputProtocol,
    pub console_out_handle: Handle,
    pub con_out: *mut SimpleTextOutputProtocol,
    pub standard_error_handle: Handle,
    pub std_err: *mut SimpleTextOutputProtocol,
    pub runtime_services: *mut RuntimeServices,
    pub boot_services: *mut BootServices,
    pub number_of_table_entries: usize,
    pub configuration_table: *const c_void,
}

#[repr(C)]
pub struct LoadedImageProtocol {
    pub revision: u32,
    pub _pad: u32,
    pub parent_handle: Handle,
    pub system_table: *mut SystemTable,
    pub device_handle: Handle,
    pub file_path: *const c_void,
    pub reserved: *const c_void,
    pub load_options_size: u32,
    pub _pad2: u32,
    pub load_options: *const c_void,
    pub image_base: *const c_void,
    pub image_size: u64,
    pub image_code_type: u32,
    pub image_data_type: u32,
    pub unload: *const c_void,
}

// ── Simple File System & File Protocol ──

pub const EFI_FILE_MODE_READ: u64 = 0x0000_0000_0000_0001;
pub const EFI_FILE_MODE_WRITE: u64 = 0x0000_0000_0000_0002;
pub const EFI_FILE_MODE_CREATE: u64 = 0x8000_0000_0000_0000;
pub const EFI_FILE_DIRECTORY: u64 = 0x0000_0000_0000_0010;

#[repr(C)]
pub struct SimpleFileSystemProtocol {
    pub revision: u64,
    pub open_volume: extern "efiapi" fn(*mut Self, *mut *mut FileProtocol) -> Status,
}

#[repr(C)]
pub struct FileProtocol {
    pub revision: u64,
    pub open: extern "efiapi" fn(*mut Self, *mut *mut FileProtocol, *const u16, u64, u64) -> Status,
    pub close: extern "efiapi" fn(*mut Self) -> Status,
    pub delete: extern "efiapi" fn(*mut Self) -> Status,
    pub read: extern "efiapi" fn(*mut Self, *mut usize, *mut u8) -> Status,
    pub write: extern "efiapi" fn(*mut Self, *mut usize, *const u8) -> Status,
    pub get_position: extern "efiapi" fn(*mut Self, *mut u64) -> Status,
    pub set_position: extern "efiapi" fn(*mut Self, u64) -> Status,
    pub get_info: extern "efiapi" fn(*mut Self, *const Guid, *mut usize, *mut u8) -> Status,
    pub set_info: *const c_void,
    pub flush: extern "efiapi" fn(*mut Self) -> Status,
}

#[repr(C)]
pub struct FileInfoHeader {
    pub size: u64,
    pub file_size: u64,
    pub physical_size: u64,
    pub create_time: [u8; 16],
    pub last_access_time: [u8; 16],
    pub modification_time: [u8; 16],
    pub attribute: u64,
    // followed by null-terminated UTF-16 FileName[]
}

// ── Graphics Output Protocol (GOP) ──

pub const PIXEL_RGBX_8BIT: u32 = 0;
pub const PIXEL_BGRX_8BIT: u32 = 1;
pub const PIXEL_BITMASK: u32 = 2;
pub const PIXEL_BLT_ONLY: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PixelBitmask {
    pub red: u32,
    pub green: u32,
    pub blue: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GraphicsOutputModeInfo {
    pub version: u32,
    pub horizontal_resolution: u32,
    pub vertical_resolution: u32,
    pub pixel_format: u32,
    pub pixel_information: PixelBitmask,
    pub pixels_per_scan_line: u32,
}

#[repr(C)]
pub struct GraphicsOutputProtocolMode {
    pub max_mode: u32,
    pub mode: u32,
    pub info: *mut GraphicsOutputModeInfo,
    pub size_of_info: usize,
    pub frame_buffer_base: PhysicalAddress,
    pub frame_buffer_size: usize,
}

pub const EFI_BLT_VIDEO_FILL: u32 = 0;
pub const EFI_BLT_BUFFER_TO_VIDEO: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BltPixel {
    pub blue: u8,
    pub green: u8,
    pub red: u8,
    pub reserved: u8,
}

#[repr(C)]
pub struct GraphicsOutputProtocol {
    pub query_mode: extern "efiapi" fn(*mut Self, u32, *mut usize, *mut *mut GraphicsOutputModeInfo) -> Status,
    pub set_mode: extern "efiapi" fn(*mut Self, u32) -> Status,
    pub blt: extern "efiapi" fn(
        *mut Self,
        *mut BltPixel,
        u32,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ) -> Status,
    pub mode: *mut GraphicsOutputProtocolMode,
}

// ── Simple Pointer Protocol (Bare-Metal USB / PS2 Mouse & Touchpad) ──

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct SimplePointerState {
    pub relative_movement_x: i32,
    pub relative_movement_y: i32,
    pub relative_movement_z: i32,
    pub left_button: u8,
    pub right_button: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct SimplePointerMode {
    pub resolution_x: u64,
    pub resolution_y: u64,
    pub resolution_z: u64,
    pub left_button: u8,
    pub right_button: u8,
}

#[repr(C)]
pub struct SimplePointerProtocol {
    pub reset: extern "efiapi" fn(*mut Self, bool) -> Status,
    pub get_state: extern "efiapi" fn(*mut Self, *mut SimplePointerState) -> Status,
    pub wait_for_input: Event,
    pub mode: *mut SimplePointerMode,
}

// ── Absolute Pointer Protocol (Touchscreen, Precision Touchpad, USB Tablet) ──

pub const EFI_ABSP_TOUCH_ACTIVE: u32 = 0x0000_0001;
pub const EFI_ABS_ALT_ACTIVE: u32 = 0x0000_0002;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct AbsolutePointerMode {
    pub absolute_min_x: u64,
    pub absolute_min_y: u64,
    pub absolute_min_z: u64,
    pub absolute_max_x: u64,
    pub absolute_max_y: u64,
    pub absolute_max_z: u64,
    pub attributes: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct AbsolutePointerState {
    pub current_x: u64,
    pub current_y: u64,
    pub current_z: u64,
    pub active_buttons: u32,
}

#[repr(C)]
pub struct AbsolutePointerProtocol {
    pub reset: extern "efiapi" fn(*mut Self, bool) -> Status,
    pub get_state: extern "efiapi" fn(*mut Self, *mut AbsolutePointerState) -> Status,
    pub wait_for_input: Event,
    pub mode: *mut AbsolutePointerMode,
}

// ── USB I/O Protocol (Live Bare-Metal USB HID / Storage / Hub Enumeration) ──

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct UsbDeviceDescriptor {
    pub length: u8,
    pub descriptor_type: u8,
    pub bcd_usb: u16,
    pub device_class: u8,
    pub device_sub_class: u8,
    pub device_protocol: u8,
    pub max_packet_size0: u8,
    pub id_vendor: u16,
    pub id_product: u16,
    pub bcd_device: u16,
    pub str_manufacturer: u8,
    pub str_product: u8,
    pub str_serial_number: u8,
    pub num_configurations: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct UsbInterfaceDescriptor {
    pub length: u8,
    pub descriptor_type: u8,
    pub interface_number: u8,
    pub alternate_setting: u8,
    pub num_endpoints: u8,
    pub interface_class: u8,
    pub interface_sub_class: u8,
    pub interface_protocol: u8,
    pub interface: u8,
}

#[repr(C)]
pub struct UsbIoProtocol {
    pub usb_control_transfer: *const c_void,
    pub usb_bulk_transfer: *const c_void,
    pub usb_async_interrupt_transfer: *const c_void,
    pub usb_sync_interrupt_transfer: *const c_void,
    pub usb_isochronous_transfer: *const c_void,
    pub usb_async_isochronous_transfer: *const c_void,
    pub usb_get_device_descriptor:
        extern "efiapi" fn(*mut Self, *mut UsbDeviceDescriptor) -> Status,
    pub usb_get_config_descriptor: *const c_void,
    pub usb_get_interface_descriptor:
        extern "efiapi" fn(*mut Self, *mut UsbInterfaceDescriptor) -> Status,
    pub usb_get_endpoint_descriptor: *const c_void,
    pub usb_get_string_descriptor:
        extern "efiapi" fn(*mut Self, u16, u8, *mut *mut u16) -> Status,
    pub usb_get_supported_languages:
        extern "efiapi" fn(*mut Self, *mut *mut u16, *mut u16) -> Status,
    pub usb_port_reset: extern "efiapi" fn(*mut Self) -> Status,
}

// ── Simple Network Protocol (Bare-Metal Ethernet / NIC Status) ──

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SimpleNetworkMode {
    pub state: u32,
    pub hw_address_size: u32,
    pub media_header_size: u32,
    pub max_packet_size: u32,
    pub nvram_size: u32,
    pub nvram_access_size: u32,
    pub receive_filter_mask: u32,
    pub receive_filter_setting: u32,
    pub max_mcast_filter_count: u32,
    pub mcast_filter_count: u32,
    pub mcast_filter: [[u8; 32]; 16],
    pub current_address: [u8; 32],
    pub broadcast_address: [u8; 32],
    pub permanent_address: [u8; 32],
    pub if_type: u8,
    pub mac_address_changeable: u8,
    pub multiple_tx_supported: u8,
    pub media_present_supported: u8,
    pub media_present: u8,
}

#[repr(C)]
pub struct SimpleNetworkProtocol {
    pub revision: u64,
    pub start: *const c_void,
    pub stop: *const c_void,
    pub initialize: *const c_void,
    pub reset: *const c_void,
    pub shutdown: *const c_void,
    pub receive_filters: *const c_void,
    pub station_address: *const c_void,
    pub statistics: *const c_void,
    pub mcast_ip_to_mac: *const c_void,
    pub nv_data: *const c_void,
    pub get_status: *const c_void,
    pub transmit: *const c_void,
    pub receive: *const c_void,
    pub wait_for_packet: Event,
    pub mode: *mut SimpleNetworkMode,
}

// ── Multi-Processor Services Protocol (SMP Bare-Metal Multi-Core!) ──

pub type ApProcedure = extern "efiapi" fn(*mut c_void);

#[repr(C)]
pub struct MpServicesProtocol {
    pub get_number_of_processors: extern "efiapi" fn(*mut Self, *mut usize, *mut usize) -> Status,
    pub get_processor_info: *const c_void,
    pub startup_all_aps: extern "efiapi" fn(
        *mut Self,
        ApProcedure,
        bool,          // single_thread = false -> parallel across all APs!
        Event,         // wait_event = null -> blocking until all APs finish
        usize,         // timeout_in_microseconds (0 = infinite)
        *mut c_void,   // procedure_argument
        *mut *mut usize, // failed_cpu_list
    ) -> Status,
    pub startup_this_ap: *const c_void,
    pub switch_bsp: *const c_void,
    pub enable_disable_ap: *const c_void,
    pub who_am_i: extern "efiapi" fn(*mut Self, *mut usize) -> Status,
}

// ── PCI I/O Protocol (Direct Silicon Multi-Vendor GPU / NVMe / DMA Discovery) ──

pub const PCI_IO_WIDTH_UINT8: u32 = 0;
pub const PCI_IO_WIDTH_UINT16: u32 = 1;
pub const PCI_IO_WIDTH_UINT32: u32 = 2;
pub const PCI_IO_WIDTH_UINT64: u32 = 3;

pub const EFI_PCI_IO_ATTR_OP_GET: u32 = 0;
pub const EFI_PCI_IO_ATTR_OP_SET: u32 = 1;
pub const EFI_PCI_IO_ATTR_OP_ENABLE: u32 = 2;
pub const EFI_PCI_IO_ATTR_OP_DISABLE: u32 = 3;
pub const EFI_PCI_IO_ATTR_OP_SUPPORTED: u32 = 4;

pub const EFI_PCI_IO_ATTRIBUTE_IO: u64 = 0x0001;
pub const EFI_PCI_IO_ATTRIBUTE_MEMORY: u64 = 0x0002;
pub const EFI_PCI_IO_ATTRIBUTE_BUS_MASTER: u64 = 0x0004;
pub const EFI_PCI_IO_ATTRIBUTE_MEMORY_WRITE_COMBINE: u64 = 0x0040;
pub const EFI_PCI_IO_ATTRIBUTE_MEMORY_CACHED: u64 = 0x0080;
pub const EFI_PCI_IO_ATTRIBUTE_DUAL_ADDRESS_CYCLE: u64 = 0x8000;

/// Pluggable Bare-Metal UEFI GPU Compute Driver Protocol (`EFI_NANOJSLLM_GPU_COMPUTE_PROTOCOL`).
/// Any vendor, OEM, or `/hotload`-loaded UEFI GPU compute driver installing this protocol
/// automatically accelerates all 17 GGUF dtypes in `BareGpuManager`.
pub const GUID_NANOJSLLM_GPU_COMPUTE_PROTOCOL: Guid = Guid {
    data1: 0x4E4A_4750,
    data2: 0x5543,
    data3: 0x4D50,
    data4: [0x4E, 0x41, 0x4E, 0x4F, 0x47, 0x50, 0x55, 0x32],
};

#[repr(C)]
pub struct EfiGpuComputeProtocol {
    pub revision: u64,
    pub device_name: extern "efiapi" fn(*mut Self, *mut u8, usize) -> usize,
    pub vram_bytes: extern "efiapi" fn(*mut Self) -> u64,
    pub upload_tensor:
        extern "efiapi" fn(*mut Self, u64, u32, usize, usize, *const u8, usize) -> Status,
    pub evict_all: extern "efiapi" fn(*mut Self) -> Status,
    pub matvec:
        extern "efiapi" fn(*mut Self, u64, u32, usize, usize, *const f32, *mut f32) -> Status,
    pub matmul_batch:
        extern "efiapi" fn(*mut Self, u64, u32, usize, usize, usize, *const f32, *mut f32) -> Status,
}

#[repr(C)]
pub struct PciIoAccess {
    pub read: extern "efiapi" fn(*mut PciIoProtocol, u32, u8, u64, usize, *mut c_void) -> Status,
    pub write: extern "efiapi" fn(*mut PciIoProtocol, u32, u8, u64, usize, *const c_void) -> Status,
}

#[repr(C)]
pub struct PciIoConfigAccess {
    pub read: extern "efiapi" fn(*mut PciIoProtocol, u32, u32, usize, *mut c_void) -> Status,
    pub write: extern "efiapi" fn(*mut PciIoProtocol, u32, u32, usize, *const c_void) -> Status,
}

#[repr(C)]
pub struct PciIoProtocol {
    pub poll_mem: *const c_void,
    pub poll_io: *const c_void,
    pub mem: PciIoAccess,
    pub io: PciIoAccess,
    pub pci: PciIoConfigAccess,
    pub copy_mem:
        extern "efiapi" fn(*mut PciIoProtocol, u32, u8, u64, u8, u64, usize) -> Status,
    pub map: *const c_void,
    pub unmap: *const c_void,
    pub allocate_buffer: *const c_void,
    pub free_buffer: *const c_void,
    pub flush: extern "efiapi" fn(*mut PciIoProtocol) -> Status,
    pub get_location:
        extern "efiapi" fn(*mut Self, *mut usize, *mut usize, *mut usize, *mut usize) -> Status,
    pub attributes: extern "efiapi" fn(*mut Self, u32, u64, *mut u64) -> Status,
    pub get_bar_attributes:
        extern "efiapi" fn(*mut Self, u8, *mut u64, *mut *mut c_void) -> Status,
    pub set_bar_attributes:
        extern "efiapi" fn(*mut Self, u64, u8, *mut u64, *mut u64) -> Status,
    pub rom_size: u64,
    pub rom_image: *const c_void,
}

/// Convert ASCII/UTF-8 string to null-terminated UTF-16 Vec for UEFI APIs.
pub fn str_to_utf16(s: &str) -> alloc::vec::Vec<u16> {
    let mut out = alloc::vec::Vec::with_capacity(s.len() + 1);
    for ch in s.encode_utf16() {
        out.push(ch);
    }
    out.push(0);
    out
}

/// Convert null-terminated UTF-16 buffer to UTF-8 String.
pub fn utf16_to_string(buf: &[u16]) -> alloc::string::String {
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let mut s = alloc::string::String::new();
    for ch in core::char::decode_utf16(buf[..end].iter().copied()) {
        s.push(ch.unwrap_or('?'));
    }
    s
}

/// Read total available conventional physical RAM (in MB) from UEFI GetMemoryMap.
pub unsafe fn query_physical_ram_mb(bs: *mut BootServices) -> u64 {
    if bs.is_null() {
        return 0;
    }
    let min_desc = core::mem::size_of::<MemoryDescriptor>();
    let mut map_size: usize = 0;
    let mut map_key: usize = 0;
    let mut desc_size: usize = 0;
    let mut desc_ver: u32 = 0;
    let st = unsafe {
        ((*bs).get_memory_map)(
            &mut map_size,
            core::ptr::null_mut(),
            &mut map_key,
            &mut desc_size,
            &mut desc_ver,
        )
    };
    if st != EFI_BUFFER_TOO_SMALL || map_size == 0 {
        return 0;
    }
    let mut alloc_sz = map_size.saturating_add(desc_size.max(min_desc).saturating_mul(16));
    // 8-byte aligned storage via Vec<u64>
    let mut buf: alloc::vec::Vec<u64> = alloc::vec![0u64; alloc_sz.div_ceil(8)];
    let mut sz = buf.len() * 8;
    let mut st2 = unsafe {
        ((*bs).get_memory_map)(
            &mut sz,
            buf.as_mut_ptr() as *mut MemoryDescriptor,
            &mut map_key,
            &mut desc_size,
            &mut desc_ver,
        )
    };
    if st2 == EFI_BUFFER_TOO_SMALL && sz > 0 {
        alloc_sz = sz.saturating_add(desc_size.max(min_desc).saturating_mul(16));
        buf = alloc::vec![0u64; alloc_sz.div_ceil(8)];
        sz = buf.len() * 8;
        st2 = unsafe {
            ((*bs).get_memory_map)(
                &mut sz,
                buf.as_mut_ptr() as *mut MemoryDescriptor,
                &mut map_key,
                &mut desc_size,
                &mut desc_ver,
            )
        };
    }
    if is_err(st2) || desc_size < min_desc {
        return 0;
    }
    let base = buf.as_ptr() as *const u8;
    let mut pages: u64 = 0;
    let mut off = 0usize;
    while off.saturating_add(min_desc) <= sz {
        let d = unsafe { core::ptr::read_unaligned(base.add(off) as *const MemoryDescriptor) };
        if d.typ == EFI_CONVENTIONAL_MEMORY || d.typ == EFI_LOADER_DATA {
            pages = pages.saturating_add(d.number_of_pages);
        }
        off = match off.checked_add(desc_size) {
            Some(n) => n,
            None => break,
        };
    }
    pages / 256
}
