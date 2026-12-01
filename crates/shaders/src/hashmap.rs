use spirv_std::{
    arch::atomic_compare_exchange,
    memory::{Scope, Semantics},
};

/// Maximum number of slots to check
const MAX_PROBES: u32 = 32;
const EMPTY: u32 = 0;
const EVICTION_THRESHOLD: u32 = 30;

/// Inserts (`slot`, `check`) into `keys` with `keys_cap` capacity.
///
/// Returns (slot, newly_claimed)
pub fn insert(
    keys: &mut [u32],
    last_seen: &[u32],
    frame: u32,
    keys_cap: u32,
    slot: u32,
    check: u32,
) -> Option<(u32, u32)> {
    let check = check | 1;
    let mut slot = slot & (keys_cap - 1);

    let mut oldest_slot = u32::MAX;
    let mut oldest_prev = 0u32;
    let mut oldest_age = EVICTION_THRESHOLD;

    for _ in 0..MAX_PROBES {
        // Check if the slot already contains our key
        if keys[slot as usize] == check {
            return Some((slot, 0));
        }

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

        // Expired value, record for eviction candidate
        let age = frame.wrapping_sub(last_seen[slot as usize]);
        if age > oldest_age {
            oldest_age = age;
            oldest_slot = slot;
            oldest_prev = prev;
        }

        // Different value already inserted, try another slot
        slot = (slot + 1) & (keys_cap - 1);
    }

    // No empty slots were found, try evicting the candidate
    let new_prev = unsafe {
        atomic_compare_exchange::<
            u32,
            { Scope::QueueFamily as u32 },
            { Semantics::NONE.bits() },
            { Semantics::NONE.bits() },
        >(&mut keys[oldest_slot as usize], check, oldest_prev)
    };

    if new_prev == oldest_prev {
        // First to insert our key
        return Some((oldest_slot, 1));
    }

    if new_prev == check {
        // Another thread inserted our key first
        return Some((oldest_slot, 0));
    }

    None // Table is full
}

/// Returns the index that (`slot`, `check`) would be inserted into `keys`.
pub fn slot_of(keys: &[u32], keys_cap: u32, slot: u32, check: u32) -> Option<u32> {
    let check = check | 1;
    let mut slot = slot & (keys_cap - 1);

    for _ in 0..MAX_PROBES {
        // Check if the slot already contains our key
        if keys[slot as usize] == check {
            return Some(slot);
        }

        // If we encounter an empty slot, the key can't be here.
        if keys[slot as usize] == EMPTY {
            break;
        }

        // Different value already inserted, try another slot
        slot = (slot + 1) & (keys_cap - 1);
    }

    return None;
}
