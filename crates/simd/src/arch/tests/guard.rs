//! Slices flush against an inaccessible page: a kernel that reads or writes
//! one element past a slice (an unmasked tail) faults, and the test process
//! dies, instead of reading a neighbour's bytes unseen. Linux x86-64 only,
//! by its system calls directly (the crate links no libc).

use core::marker::PhantomData;

/// Linux x86-64 base page size for guard page alignment.
const PAGE: usize = 4_096;
const SYS_MMAP: usize = 9;
const SYS_MPROTECT: usize = 10;
const SYS_MUNMAP: usize = 11;
const PROT_NONE: usize = 0;
const PROT_READ_WRITE: usize = 3;
const MAP_PRIVATE_ANONYMOUS: usize = 0x22;

/// A raw Linux system call with up to six arguments.
fn syscall(n: usize, a: [usize; 6]) -> isize {
    let ret: isize;
    // SAFETY: the callers make only mmap, mprotect and munmap calls on
    // mappings this module owns; the kernel clobbers RCX and R11, declared.
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") isize::try_from(n).unwrap_or(-1) => ret,
            in("rdi") a[0], in("rsi") a[1], in("rdx") a[2],
            in("r10") a[3], in("r8") a[4], in("r9") a[5],
            lateout("rcx") _, lateout("r11") _,
            options(nostack),
        );
    }
    ret
}

/// `n` elements of `T` ending exactly at an inaccessible page.
#[derive(Debug)]
pub(crate) struct Guarded<T: Copy> {
    base: usize,
    mapped: usize,
    start: usize,
    n: usize,
    kind: PhantomData<T>,
}

impl<T: Copy + Default> Guarded<T> {
    /// A guarded slice holding `values`.
    pub(crate) fn of(values: &[T]) -> Guarded<T> {
        let n = values.len();
        let bytes = size_of_val(values);
        let data_pages = bytes.div_ceil(PAGE).max(1);
        let mapped = (data_pages + 1) * PAGE;
        let base = syscall(
            SYS_MMAP,
            [
                0,
                mapped,
                PROT_READ_WRITE,
                MAP_PRIVATE_ANONYMOUS,
                usize::MAX,
                0,
            ],
        );
        assert!(base > 0, "mmap failed: {base}");
        let base = base as usize;
        let guard = base + data_pages * PAGE;
        let rc = syscall(SYS_MPROTECT, [guard, PAGE, PROT_NONE, 0, 0, 0]);
        assert_eq!(rc, 0, "mprotect failed");
        let mut g = Guarded {
            base,
            mapped,
            start: guard - bytes,
            n,
            kind: PhantomData,
        };
        g.slice_mut().copy_from_slice(values);
        g
    }

    pub(crate) fn slice(&self) -> &[T] {
        // SAFETY: `start..start + n * size_of::<T>()` lies in the mapping's
        // readable pages, which this value owns until it unmaps them on drop;
        // `start` is aligned for T (the guard is page-aligned and `bytes` a
        // multiple of T's size); mapped memory is zeroed, a valid T bit
        // pattern for the f32, u16, i8 and i32 the tests use.
        unsafe { core::slice::from_raw_parts(self.start as *const T, self.n) }
    }

    pub(crate) fn slice_mut(&mut self) -> &mut [T] {
        // SAFETY: as `slice`, and `&mut self` makes the borrow exclusive.
        unsafe { core::slice::from_raw_parts_mut(self.start as *mut T, self.n) }
    }
}

impl<T: Copy> Drop for Guarded<T> {
    fn drop(&mut self) {
        syscall(SYS_MUNMAP, [self.base, self.mapped, 0, 0, 0, 0]);
    }
}
