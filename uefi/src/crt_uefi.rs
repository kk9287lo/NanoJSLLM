//! Bare-metal UEFI C-runtime & page-backed `#[global_allocator]` (zero libc, zero OS).
//! Activated only when building the standalone PE32+ `BOOTX64.EFI` (`feature = "uefi-entry"`).

#![cfg(feature = "uefi-entry")]
#![allow(dead_code)]

use crate::efi::{ALLOCATE_ANY_PAGES, BootServices, EFI_LOADER_DATA, PhysicalAddress, is_err};
use core::alloc::{GlobalAlloc, Layout};
use core::arch::global_asm;
use core::panic::PanicInfo;
use core::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

static BOOT_SERVICES_PTR: AtomicPtr<BootServices> = AtomicPtr::new(core::ptr::null_mut());
static ALLOC_LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

pub fn init_allocator(bs: *mut BootServices) {
    BOOT_SERVICES_PTR.store(bs, Ordering::Release);
}

pub fn allocator_stats() -> (usize, usize) {
    (
        ALLOC_LIVE_BYTES.load(Ordering::Relaxed),
        ALLOC_PEAK_BYTES.load(Ordering::Relaxed),
    )
}

#[inline]
fn track_alloc(bytes: usize) {
    let live = ALLOC_LIVE_BYTES.fetch_add(bytes, Ordering::Relaxed) + bytes;
    let mut peak = ALLOC_PEAK_BYTES.load(Ordering::Relaxed);
    while live > peak {
        match ALLOC_PEAK_BYTES.compare_exchange_weak(peak, live, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(p) => peak = p,
        }
    }
}

#[inline]
fn track_dealloc(bytes: usize) {
    ALLOC_LIVE_BYTES.fetch_sub(bytes, Ordering::Relaxed);
}

/// Header stored immediately before every returned pointer so dealloc knows
/// the raw UEFI allocation address and whether it used `AllocatePages` or `AllocatePool`.
#[repr(C)]
struct AllocHeader {
    raw_ptr: usize,
    pages: usize, // 0 => AllocatePool, >0 => AllocatePages(pages)
    tracked_size: usize,
    magic: usize,
}

const ALLOC_MAGIC: usize = 0x4E41_4E4F_5545_4649; // "NANOUEFI"

pub struct UefiAllocator;

unsafe impl GlobalAlloc for UefiAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let bs = BOOT_SERVICES_PTR.load(Ordering::Acquire);
        if bs.is_null() {
            return core::ptr::null_mut();
        }
        let size = layout.size().max(1);
        let align = layout.align().max(16);
        let hdr_sz = core::mem::size_of::<AllocHeader>();
        let total = match size.checked_add(align).and_then(|v| v.checked_add(hdr_sz)) {
            Some(v) => v,
            None => return core::ptr::null_mut(),
        };

        // Use page allocation for >= 64 KB or large alignments (clean 4KB-aligned physical blocks)
        let (raw_addr, pages) = if total >= 65536 || align >= 4096 {
            let pages = total.div_ceil(4096);
            if pages == 0 {
                return core::ptr::null_mut();
            }
            let mut phys: PhysicalAddress = 0;
            let st = unsafe { ((*bs).allocate_pages)(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, pages, &mut phys) };
            if is_err(st) || phys == 0 {
                return core::ptr::null_mut();
            }
            (phys as usize, pages)
        } else {
            let mut ptr: *mut u8 = core::ptr::null_mut();
            let st = unsafe { ((*bs).allocate_pool)(EFI_LOADER_DATA, total, &mut ptr) };
            if is_err(st) || ptr.is_null() {
                return core::ptr::null_mut();
            }
            (ptr as usize, 0)
        };

        let user_addr = (raw_addr + hdr_sz + align - 1) & !(align - 1);
        let hdr_ptr = (user_addr - hdr_sz) as *mut AllocHeader;
        unsafe {
            hdr_ptr.write(AllocHeader {
                raw_ptr: raw_addr,
                pages,
                tracked_size: size,
                magic: ALLOC_MAGIC,
            });
        }
        track_alloc(size);
        user_addr as *mut u8
    }

    unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
        if ptr.is_null() {
            return;
        }
        let bs = BOOT_SERVICES_PTR.load(Ordering::Acquire);
        if bs.is_null() {
            return;
        }
        let hdr_sz = core::mem::size_of::<AllocHeader>();
        let hdr_ptr = (ptr as usize - hdr_sz) as *mut AllocHeader;
        let hdr = unsafe { hdr_ptr.read() };
        if hdr.magic != ALLOC_MAGIC {
            return;
        }
        // Clear magic immediately to prevent double-free corruption
        unsafe { (*hdr_ptr).magic = 0 };
        track_dealloc(hdr.tracked_size);
        if hdr.pages > 0 {
            let _ = unsafe { ((*bs).free_pages)(hdr.raw_ptr as PhysicalAddress, hdr.pages) };
        } else {
            let _ = unsafe { ((*bs).free_pool)(hdr.raw_ptr as *mut u8) };
        }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: UefiAllocator = UefiAllocator;

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    crate::hw::serial_write_str("\r\n[NANOJSLLM-UEFI RING-0 PANIC] ");
    if let Some(loc) = info.location() {
        crate::hw::serial_write_str(loc.file());
        crate::hw::serial_write_str(":");
        crate::hw::serial_write_u64(loc.line() as u64);
    }
    crate::hw::serial_write_str("\r\nSystem halted safely.\r\n");
    loop {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::asm!("hlt", options(nomem, nostack));
        }
    }
}

#[cfg(target_arch = "x86_64")]
global_asm!(
    // Stack probe for frames > 4KB (Microsoft x64 / MinGW ABI: size in RAX, preserves all regs)
    ".global ___chkstk_ms",
    "___chkstk_ms:",
    "push rcx",
    "push rax",
    "cmp rax, 0x1000",
    "lea rcx, [rsp + 24]",
    "jb 2f",
    "1:",
    "sub rcx, 0x1000",
    "or qword ptr [rcx], 0",
    "sub rax, 0x1000",
    "cmp rax, 0x1000",
    "ja 1b",
    "2:",
    "sub rcx, rax",
    "or qword ptr [rcx], 0",
    "pop rax",
    "pop rcx",
    "ret",

    ".global __chkstk",
    "__chkstk:",
    "jmp ___chkstk_ms",

    // Fast ERMS memcpy (Win64 ABI: dst=rcx, src=rdx, len=r8 -> rax=dst)
    ".global memcpy",
    "memcpy:",
    "mov rax, rcx",
    "push rdi",
    "push rsi",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    "cld",
    "rep movsb",
    "pop rsi",
    "pop rdi",
    "ret",

    // Overlap-safe memmove (Win64 ABI: dst=rcx, src=rdx, len=r8 -> rax=dst)
    ".global memmove",
    "memmove:",
    "mov rax, rcx",
    "push rdi",
    "push rsi",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    "cmp rdi, rsi",
    "jbe 3f",
    "lea r9, [rsi + rcx]",
    "cmp rdi, r9",
    "jae 3f",
    "lea rdi, [rdi + rcx - 1]",
    "lea rsi, [rsi + rcx - 1]",
    "std",
    "rep movsb",
    "cld",
    "jmp 4f",
    "3:",
    "cld",
    "rep movsb",
    "4:",
    "pop rsi",
    "pop rdi",
    "ret",

    // Fast ERMS memset (Win64 ABI: dst=rcx, val=edx, len=r8 -> rax=dst)
    ".global memset",
    "memset:",
    "mov r9, rcx",
    "push rdi",
    "mov rdi, rcx",
    "mov eax, edx",
    "mov rcx, r8",
    "cld",
    "rep stosb",
    "pop rdi",
    "mov rax, r9",
    "ret",

    // memcmp (Win64 ABI: a=rcx, b=rdx, len=r8 -> eax)
    ".global memcmp",
    "memcmp:",
    "xor eax, eax",
    "test r8, r8",
    "jz 6f",
    "5:",
    "movzx r9d, byte ptr [rcx]",
    "movzx r10d, byte ptr [rdx]",
    "sub r9d, r10d",
    "jnz 7f",
    "inc rcx",
    "inc rdx",
    "dec r8",
    "jnz 5b",
    "6:",
    "ret",
    "7:",
    "mov eax, r9d",
    "ret",

    // strlen (Win64 ABI: s=rcx -> rax)
    ".global strlen",
    "strlen:",
    "xor rax, rax",
    "8:",
    "cmp byte ptr [rcx + rax], 0",
    "je 9f",
    "inc rax",
    "jmp 8b",
    "9:",
    "ret",
);

#[unsafe(no_mangle)]
pub extern "C" fn _Unwind_Resume() -> ! {
    loop {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::asm!("hlt", options(nomem, nostack));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_eh_personality() {}
