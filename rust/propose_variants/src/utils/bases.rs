//! The bases A, C, G and T, their indices and their complements.

/// The bases in the order of their indices
pub const BASES: [u8; 4] = *b"ACGT";

/// The index of a base among A, C, G and T, in either case
pub fn base_index(base: u8) -> Option<usize> {
    match base {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' => Some(3),
        _ => None,
    }
}

/// The complement of a base, in the same case, or the base itself if it isn't A, C, G or T
pub fn complement(base: u8) -> u8 {
    match base {
        b'A' => b'T',
        b'C' => b'G',
        b'G' => b'C',
        b'T' => b'A',
        b'a' => b't',
        b'c' => b'g',
        b'g' => b'c',
        b't' => b'a',
        other => other,
    }
}
