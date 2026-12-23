//! Reads' alignments on other contigs, whose reads ADOC counts by allele for mitochondria mode's NUMT filter.  An
//! alignment onto low-complexity reference says nothing about where a fragment came from: a read that a two-color
//! instrument (NovaSeq, NextSeq) got no signal from reads as all Gs and aligns to a long G tract (GRCh38's
//! chr2:32,916,200-32,916,600 draws most of them), at a rate that differs between sequencing runs (MD-76).  So reads
//! keep only their alignments on other contigs onto reference that isn't of low complexity.

use anyhow::Result;

use crate::read::Read;
use crate::reference::CachedReference;

/// Reference bases are of low complexity if the most common of A, C, G and T is at least this share of them
const LOW_COMPLEXITY_BASE_SHARE: f64 = 0.8;

/// Leave out a read's alignments on other contigs that are onto low-complexity reference.  Those on contigs that the
/// reference lacks stay, since their bases are unknown.
pub fn drop_low_complexity_alignments(read: &mut Read, reference: &mut CachedReference) -> Result<()> {
    if read.other_contig_alignments.is_empty() {
        return Ok(());
    }
    let mut kept = Vec::with_capacity(read.other_contig_alignments.len());
    for alignment in &read.other_contig_alignments {
        if !reference.has_contig(alignment.contig) || !is_low_complexity(&reference.bases_uncached(alignment)?) {
            kept.push(*alignment);
        }
    }
    read.other_contig_alignments = kept.into_boxed_slice();
    Ok(())
}

/// Whether the most common of A, C, G and T is at least [`LOW_COMPLEXITY_BASE_SHARE`] of them, as in a homopolymer
/// tract, or there are none of them
fn is_low_complexity(bases: &[u8]) -> bool {
    let mut counts = [0usize; 4];
    for base in bases {
        match base {
            b'A' => counts[0] += 1,
            b'C' => counts[1] += 1,
            b'G' => counts[2] += 1,
            b'T' => counts[3] += 1,
            _ => {}
        }
    }
    let total: usize = counts.iter().sum();
    let most = counts.iter().max().copied().unwrap_or(0);
    total == 0 || most as f64 >= LOW_COMPLEXITY_BASE_SHARE * total as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::Interval;
    use crate::read::testing::read;
    use crate::reference::Reference;
    use crate::reference::testing::{contigs_of, write_fasta};

    #[test]
    fn low_complexity_bases() {
        assert!(is_low_complexity(b"GGGGGGGGGG"));
        assert!(is_low_complexity(b"GGGGGGGGAC")); // 80% G
        assert!(!is_low_complexity(b"GGGGGGGACT")); // 70% G
        assert!(!is_low_complexity(b"ACGTACGTAC"));
        // Ns don't count, and bases without any A, C, G or T are of low complexity
        assert!(is_low_complexity(b"GGGGNNNNNN"));
        assert!(is_low_complexity(b"NNNN"));
    }

    #[test]
    fn alignments_onto_low_complexity_reference_are_left_out() {
        let dir = tempfile::tempdir().unwrap();
        let fasta = [("chrM", &b"ACGTACGTAC"[..]), ("chr2", &b"ACGTACGTACGGGGGGGGGGACGTACGTAC"[..])];
        // the reads have a contig that the reference lacks
        let contigs = contigs_of(&[fasta[0], fasta[1], ("virus", &b"ACGT"[..])]);
        let mut reference =
            CachedReference::new(Reference::open(&write_fasta(dir.path(), &fasta), &contigs).unwrap(), 4);
        let mut numt = read("r", 1, "10M", &[b'A'; 10]);
        let (complex, g_tract, virus) = (Interval::new(1, 1, 10), Interval::new(1, 11, 20), Interval::new(2, 1, 4));
        numt.other_contig_alignments = Box::new([complex, g_tract, virus]);
        drop_low_complexity_alignments(&mut numt, &mut reference).unwrap();
        assert_eq!(&*numt.other_contig_alignments, &[complex, virus]);
        // a read whose only alignment elsewhere is onto the G tract has none left
        let mut no_signal_mate = read("s", 1, "10M", &[b'A'; 10]);
        no_signal_mate.other_contig_alignments = Box::new([g_tract]);
        drop_low_complexity_alignments(&mut no_signal_mate, &mut reference).unwrap();
        assert!(!no_signal_mate.has_alignment_on_other_contig());
    }
}
