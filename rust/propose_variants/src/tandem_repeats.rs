//! Tandem repeats: the repeat units of sequences and their numbers of copies, as GATK's GATKVariantContextUtils finds
//! them for annotations, region trimming and the PCR indel model.

/// The length of the shortest unit whose whole copies make up a sequence, which is the sequence's length if no
/// shorter unit does, or 1 for an empty sequence
pub fn repeated_substring_length(bases: &[u8]) -> usize {
    (1..=bases.len())
        .find(|&length| {
            bases.len().is_multiple_of(length) && bases.chunks(length).all(|chunk| chunk == &bases[..length])
        })
        .unwrap_or(1)
}

/// The number of consecutive copies of a unit at the start of a sequence
pub fn leading_repetitions(unit: &[u8], bases: &[u8]) -> usize {
    if unit.is_empty() {
        return 0;
    }
    bases.chunks_exact(unit.len()).take_while(|&chunk| chunk == unit).count()
}

/// The number of consecutive copies of a unit at the end of a sequence, which the tests of the PCR indel error model
/// count as GATK does
#[cfg(test)]
pub fn trailing_repetitions(unit: &[u8], bases: &[u8]) -> usize {
    if unit.is_empty() {
        return 0;
    }
    bases.rchunks_exact(unit.len()).take_while(|&chunk| chunk == unit).count()
}

/// The repeats of an indel whose alleles share their first base: the repeat unit of the longer allele's other bases,
/// and the number of its copies in each allele's other bases followed by the reference after the indel, minus the
/// copies in the reference allele.  A count of zero means the allele isn't a tandem expansion or contraction of the
/// reference; a deletion of more copies than follow it gives a negative count.
pub fn indel_repeat_counts(ref_allele: &[u8], alt_allele: &[u8], following_reference: &[u8]) -> (Vec<u8>, [i64; 2]) {
    let (ref_bases, alt_bases) = (&ref_allele[1..], &alt_allele[1..]);
    let longer = if alt_bases.len() > ref_bases.len() { alt_bases } else { ref_bases };
    let unit = longer[..repeated_substring_length(longer).min(longer.len())].to_vec();
    let copies_in_reference = leading_repetitions(&unit, ref_bases) as i64;
    // the whole copies of the unit that the bases followed by the reference start with
    let copies = |bases: &[u8]| {
        let repeated = bases.iter().chain(following_reference).zip(unit.iter().cycle()).take_while(|(a, b)| a == b);
        (repeated.count() / unit.len()) as i64 - copies_in_reference
    };
    let counts = [copies(ref_bases), copies(alt_bases)];
    (unit, counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeat_units() {
        assert_eq!(repeated_substring_length(b"ATATAT"), 2);
        assert_eq!(repeated_substring_length(b"AAAA"), 1);
        assert_eq!(repeated_substring_length(b"ACTACT"), 3);
        // a trailing partial copy doesn't make a repeat
        assert_eq!(repeated_substring_length(b"ATATA"), 5);
        assert_eq!(repeated_substring_length(b""), 1);
    }

    #[test]
    fn copies_at_either_end() {
        assert_eq!(leading_repetitions(b"AT", b"ATATG"), 2);
        assert_eq!(leading_repetitions(b"AT", b"GATAT"), 0);
        assert_eq!(leading_repetitions(b"CCC", b"CCCCCCCC"), 2);
        assert_eq!(trailing_repetitions(b"AT", b"GATAT"), 2);
        assert_eq!(leading_repetitions(b"", b"AAA"), 0);
    }

    #[test]
    fn repeats_of_indels() {
        // GAT -> G in G(AT)3GG: the reference has 3 copies after the padding base, the alt 2
        assert_eq!(indel_repeat_counts(b"GAT", b"G", b"ATATATGG"), (b"AT".to_vec(), [3, 2]));
        // inserting AT into G(AT)2GC
        assert_eq!(indel_repeat_counts(b"G", b"GAT", b"ATATGC"), (b"AT".to_vec(), [2, 3]));
        // an insertion that isn't a repeat of what follows
        assert_eq!(indel_repeat_counts(b"G", b"GCG", b"ATAT").1, [0, 1]);
        // deleting two copies when none follow
        assert_eq!(indel_repeat_counts(b"GATAT", b"G", b"GG").1, [0, -2]);
    }
}
