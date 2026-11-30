use spirv_std::{
    arch::atomic_compare_exchange,
    memory::{Scope, Semantics},
};

/// Maximum number of slots to check
const MAX_PROBES: u32 = 16;
const EMPTY: u32 = 0;

/// Inserts (key, value) into `keys` with `keys_cap` capacity.
///
/// Returns (slot, newly_claimed)
pub fn insert(keys: &mut [u32], keys_cap: u32, slot: u32, check: u32) -> Option<(u32, u32)> {
    let check = check | 1;
    let mut slot = slot & (keys_cap - 1);
    for _ in 0..MAX_PROBES {
        let prev = unsafe {
            atomic_compare_exchange::<
                u32,
                { Scope::QueueFamily as u32 },
                { Semantics::NONE.bits() },
                { Semantics::NONE.bits() },
            >(&mut keys[slot as usize], check, EMPTY)
        };

        // First insert
        if prev == EMPTY {
            return Some((slot, 1));
        }

        // Re-insert same value
        if prev == check {
            return Some((slot, 0));
        }

        // Different value already inserted, try another slot
        slot = (slot + 1) & (keys_cap - 1);
    }

    None // Table is full
}
