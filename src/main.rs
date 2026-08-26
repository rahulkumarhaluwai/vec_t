//! `MyVec<T>` — a minimal from-scratch reimplementation of `Vec<T>`.
//!
//! Built using only manual allocation (`std::alloc`), raw pointers, and
//! `PhantomData` for ownership/drop-check signaling — no `std::vec::Vec`
//! anywhere inside it.

use std::alloc::{self, Layout};
use std::marker::PhantomData;
use std::mem;
use std::ops::{Deref, DerefMut, Index, IndexMut};
use std::ptr::{self, NonNull};

pub struct MyVec<T> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
    _marker: PhantomData<T>,
}

// SAFETY: MyVec<T> owns its T's just like Vec<T> does — the raw pointer
// inside is private and never exposed, so send/sync-ness should track T's,
// not be forced true (a raw pointer is neither Send nor Sync by default,
// which is exactly why we have to opt back in explicitly here).
unsafe impl<T: Send> Send for MyVec<T> {}
unsafe impl<T: Sync> Sync for MyVec<T> {}

impl<T> MyVec<T> {
    /// Creates an empty vector. No allocation happens until the first push.
    pub fn new() -> Self {
        MyVec {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
            _marker: PhantomData,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reported capacity. ZSTs never allocate a buffer, so their capacity
    /// is unbounded by definition — there's no backing memory to run out of.
    pub fn capacity(&self) -> usize {
        if mem::size_of::<T>() == 0 {
            usize::MAX
        } else {
            self.cap
        }
    }

    /// Grows the backing buffer, doubling capacity (or starting at 1 from
    /// an empty vector). Only ever reached when `size_of::<T>() != 0` —
    /// `push` special-cases ZSTs before this would be called.
    fn grow(&mut self) {
        debug_assert!(mem::size_of::<T>() != 0, "grow() must not run for ZSTs");

        let (new_cap, new_layout) = if self.cap == 0 {
            (1, Layout::array::<T>(1).unwrap())
        } else {
            let new_cap = self.cap.checked_mul(2).expect("capacity overflow");
            (new_cap, Layout::array::<T>(new_cap).unwrap())
        };

        // Layout::array already errors on overflow, but the allocator's
        // contract additionally requires the total size fit in an isize —
        // worth asserting explicitly rather than relying on it implicitly.
        assert!(
            new_layout.size() <= isize::MAX as usize,
            "allocation too large"
        );

        let new_ptr = if self.cap == 0 {
            // Nothing to carry over yet — this is the first real allocation.
            unsafe { alloc::alloc(new_layout) }
        } else {
            let old_layout = Layout::array::<T>(self.cap).unwrap();
            let old_ptr = self.ptr.as_ptr() as *mut u8;
            // Let the allocator try to grow/move the block itself instead
            // of us manually ptr::read-ing and ptr::write-ing every element
            // into a fresh allocation. Valid here because a realloc-based
            // move preserves the existing bytes verbatim, and T's bytes are
            // exactly what a bitwise relocation needs to preserve.
            unsafe { alloc::realloc(old_ptr, old_layout, new_layout.size()) }
        };

        self.ptr = match NonNull::new(new_ptr as *mut T) {
            Some(p) => p,
            None => alloc::handle_alloc_error(new_layout),
        };
        self.cap = new_cap;
    }

    pub fn push(&mut self, value: T) {
        // Only real allocations have a capacity to run out of — a ZST has
        // no buffer at all, so it never needs to grow.
        if mem::size_of::<T>() != 0 && self.len == self.cap {
            self.grow();
        }

        unsafe {
            // The slot at `len` holds uninitialized bytes, not a real T.
            // Plain `*ptr = value` would first try to Drop whatever
            // garbage is already there — ptr::write skips that entirely.
            //
            // This runs unconditionally, ZST included: `ptr::write` takes
            // ownership of `value` and does NOT drop it, unlike letting a
            // parameter fall out of scope unused. For a ZST, `.add(len)`
            // never actually moves the pointer (the "step" is zero bytes),
            // so every push/pop pair reads and writes the exact same
            // dangling-but-well-aligned address — there's no real memory
            // being touched, but ownership still moves through here
            // correctly, which is what makes `value`'s destructor run
            // exactly once, on pop or on drop, and never here.
            ptr::write(self.ptr.as_ptr().add(self.len), value);
        }
        self.len = self.len.checked_add(1).expect("capacity overflow");
    }

    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // Mirrors push: unconditional, ZST included. `ptr::read` bitwise-
        // copies the value out (zero bytes for a ZST, but still a valid
        // move) and hands ownership to the caller. The slot is now
        // logically empty; a future push will write there again.
        Some(unsafe { ptr::read(self.ptr.as_ptr().add(self.len)) })
    }
}

impl<T> Default for MyVec<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Drop for MyVec<T> {
    fn drop(&mut self) {
        // Drain and drop every live element first, reusing pop's already
        // ZST-aware, already-correct logic instead of duplicating it.
        // Dropping the buffer itself would NOT drop the T's living inside
        // it — those have to go first, individually.
        while self.pop().is_some() {}

        // Only free memory we actually allocated. This is false both for
        // ZSTs (never allocate) and for a MyVec that was created but never
        // pushed to (cap == 0, ptr is still the dangling placeholder).
        if self.cap != 0 {
            let layout = Layout::array::<T>(self.cap).unwrap();
            unsafe {
                alloc::dealloc(self.ptr.as_ptr() as *mut u8, layout);
            }
        }
    }
}

impl<T> Deref for MyVec<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> DerefMut for MyVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

// `for x in &myvec` desugars to a direct call to `IntoIterator::into_iter`,
// not a method call — so unlike `.iter()`, it does NOT autoderef through
// our `Deref` impl to find `[T]`'s iterator. Real `Vec<T>` has this exact
// same pair of impls alongside its `Deref`, for the same reason.
impl<'a, T> IntoIterator for &'a MyVec<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut MyVec<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<T> Index<usize> for MyVec<T> {
    type Output = T;
    fn index(&self, index: usize) -> &T {
        &(**self)[index]
    }
}

impl<T> IndexMut<usize> for MyVec<T> {
    fn index_mut(&mut self, index: usize) -> &mut T {
        &mut (**self)[index]
    }
}

fn main() {
    let mut v: MyVec<i32> = MyVec::new();
    for i in 0..10 {
        v.push(i);
    }
    println!("len = {}, cap = {}", v.len(), v.capacity());
    println!("as slice: {:?}", &*v);
    println!("v[3] = {}", v[3]);

    while let Some(x) = v.pop() {
        print!("{x} ");
    }
    println!();

    let mut zst: MyVec<()> = MyVec::new();
    zst.push(());
    zst.push(());
    println!("zst len = {}, cap = {}", zst.len(), zst.capacity());
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    #[test]
    fn new_is_empty_and_unallocated() {
        let v: MyVec<i32> = MyVec::new();
        assert_eq!(v.len(), 0);
        assert_eq!(v.capacity(), 0);
        assert!(v.is_empty());
    }

    #[test]
    fn push_and_pop_basic() {
        let mut v = MyVec::new();
        v.push(1);
        v.push(2);
        v.push(3);
        assert_eq!(v.len(), 3);
        assert_eq!(&*v, &[1, 2, 3]);

        assert_eq!(v.pop(), Some(3));
        assert_eq!(v.pop(), Some(2));
        assert_eq!(v.len(), 1);
        assert_eq!(v.pop(), Some(1));
        assert_eq!(v.pop(), None);
        assert!(v.is_empty());
    }

    #[test]
    fn growth_is_amortized_doubling() {
        let mut v = MyVec::new();
        let mut seen_caps = vec![];
        let mut last_cap = v.capacity();
        for i in 0..64 {
            v.push(i);
            if v.capacity() != last_cap {
                seen_caps.push(v.capacity());
                last_cap = v.capacity();
            }
        }
        assert_eq!(seen_caps[0], 1);
        for w in seen_caps.windows(2) {
            assert_eq!(w[1], w[0] * 2);
        }
        assert_eq!(v.len(), 64);
    }

    #[test]
    fn index_and_index_mut() {
        let mut v = MyVec::new();
        v.push(10);
        v.push(20);
        v.push(30);
        assert_eq!(v[1], 20);
        v[1] = 99;
        assert_eq!(v[1], 99);
    }

    #[test]
    fn deref_gives_slice_api_for_free() {
        let mut v = MyVec::new();
        for i in 1..=5 {
            v.push(i);
        }
        assert_eq!(v.first(), Some(&1));
        assert_eq!(v.last(), Some(&5));
        assert_eq!(v.iter().sum::<i32>(), 15);

        let mut collected = vec![];
        for x in &v {
            collected.push(*x);
        }
        assert_eq!(collected, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn zero_sized_types_never_allocate() {
        let mut v: MyVec<()> = MyVec::new();
        assert_eq!(v.capacity(), usize::MAX);
        for _ in 0..1000 {
            v.push(());
        }
        assert_eq!(v.len(), 1000);
        for _ in 0..1000 {
            assert_eq!(v.pop(), Some(()));
        }
        assert_eq!(v.pop(), None);
    }

    /// A wrapper that increments a shared counter every time it's dropped —
    /// the standard way to prove a container drops exactly the right
    /// elements, no more and no fewer.
    struct DropCounter(Rc<Cell<usize>>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    #[test]
    fn drop_on_scope_exit_drops_every_live_element() {
        let counter = Rc::new(Cell::new(0));
        {
            let mut v = MyVec::new();
            for _ in 0..10 {
                v.push(DropCounter(counter.clone()));
            }
            assert_eq!(counter.get(), 0);
        } // v drops here
        assert_eq!(counter.get(), 10);
    }
        #[test]
        fn myvec_is_send_across_threads() {
            let mut vec = MyVec::new();
            let handle = std::thread::spawn(move || {
                vec.push(10);
                vec.push(20);
                vec.push(30);
                vec.len()
            });
            assert_eq!(handle.join().unwrap(), 3);
        }

    #[test]
    fn pop_moves_ownership_out_it_is_not_a_drop() {
        let counter = Rc::new(Cell::new(0));
        let mut v = MyVec::new();
        for _ in 0..5 {
            v.push(DropCounter(counter.clone()));
        }

        // Popping moves the value out — MyVec itself does not drop it.
        // It's only dropped when the returned value falls out of scope.
        let popped = v.pop().unwrap();
        assert_eq!(counter.get(), 0);
        drop(popped);
        assert_eq!(counter.get(), 1);

        drop(v); // drops the remaining 4 live elements
        assert_eq!(counter.get(), 5);
    }

    #[test]
    fn partial_pop_then_drop_drops_only_what_remains() {
        let counter = Rc::new(Cell::new(0));
        let mut v = MyVec::new();
        for _ in 0..10 {
            v.push(DropCounter(counter.clone()));
        }
        for _ in 0..4 {
            drop(v.pop().unwrap());
        }
        assert_eq!(counter.get(), 4);
        drop(v);
        assert_eq!(counter.get(), 10);
    }

    #[test]
    fn zst_drop_runs_correct_number_of_times() {
        // A real drop-counter wrapper needs a field to hold the shared
        // counter, which would make it non-zero-sized — so to prove a ZST
        // itself is dropped the right number of times, the counter has to
        // live outside the type entirely, in a static.
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COUNT: AtomicUsize = AtomicUsize::new(0);

        struct ZstDrop;
        impl Drop for ZstDrop {
            fn drop(&mut self) {
                COUNT.fetch_add(1, Ordering::SeqCst);
            }
        }
        assert_eq!(mem::size_of::<ZstDrop>(), 0);

        {
            let mut v = MyVec::new();
            for _ in 0..7 {
                v.push(ZstDrop);
            }
            assert_eq!(COUNT.load(Ordering::SeqCst), 0);
        }
        assert_eq!(COUNT.load(Ordering::SeqCst), 7);
    }
}