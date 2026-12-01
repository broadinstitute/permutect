//! Clipping of inverted tandem repeat (ITR) artifacts.  When a sequence and its reverse complement lie near opposite
//! ends of a fragment, damage can let the fragment fold into a loop, after which end repair copies the 5' end of one
//! strand onto its 3' end.  A read then ends in a soft clip that is the reverse complement of its mate's start.  Since
//! the mate isn't at hand, we compare the soft clip with the reference where the mate starts and hard clip it if it
//! matches.

use anyhow::Result;

use crate::read::Read;
use crate::read::cigar::CigarOp;
use crate::read::clipping;
use crate::reference::CachedReference;
use crate::utils::bases::complement;

/// The artifact needs a palindrome of at least this many bases to form its loop
pub const MIN_PALINDROME_SIZE: usize = 5;
const MIN_FRACTION_OF_MATCHING_BASES: f64 = 0.9;

/// Hard clip a read's soft clip, or leading or trailing insertion, if it looks like an ITR artifact
pub fn clip_palindrome_artifact(
    read: Read,
    reference: &mut CachedReference,
    contig_length: i64,
) -> Result<Option<Read>> {
    let Some(adaptor_boundary) = read.adaptor_boundary().filter(|_| read.is_properly_paired()) else {
        return Ok(Some(read));
    };
    let read_is_upstream_of_mate = read.fragment_length > 0;
    let end_element = if read_is_upstream_of_mate { read.cigar.first() } else { read.cigar.last() };
    let Some(end_element) = end_element.filter(|element| matches!(element.op, CigarOp::S | CigarOp::I)) else {
        return Ok(Some(read));
    };
    let potential_artifact_length = end_element.len;
    let num_bases_to_compare = (potential_artifact_length + MIN_PALINDROME_SIZE).min(read.len());

    // the reference positions of the bases that are the reverse complement of the suspected artifact
    let (ref_start, ref_end) = if read_is_upstream_of_mate {
        (adaptor_boundary - num_bases_to_compare as i64, adaptor_boundary - 1)
    } else {
        (adaptor_boundary + 1, adaptor_boundary + num_bases_to_compare as i64)
    };
    // the fragment length or mate start might not fit the contig, and if the reference bases overlap the soft clip it
    // isn't an artifact
    if ref_start < 1 || ref_end > contig_length {
        return Ok(Some(read));
    }
    if (read_is_upstream_of_mate && ref_start < read.start) || (!read_is_upstream_of_mate && read.end() < ref_end) {
        return Ok(Some(read));
    }

    // traverse the reference forward and the read backward
    let reference_bases = reference.bases(&crate::genome::Interval::new(read.contig, ref_start, ref_end))?;
    let last_read_index = if read_is_upstream_of_mate { num_bases_to_compare - 1 } else { read.len() - 1 };
    let matches = reference_bases
        .iter()
        .enumerate()
        .filter(|&(n, &base)| complement(base) == read.bases[last_read_index - n])
        .count();
    if (matches as f64) / (num_bases_to_compare as f64) < MIN_FRACTION_OF_MATCHING_BASES {
        return Ok(Some(read));
    }
    let clipped = if read_is_upstream_of_mate {
        clipping::hard_clip_read_bases(read, 0, potential_artifact_length - 1)
    } else {
        let length = read.len();
        clipping::hard_clip_read_bases(read, length - potential_artifact_length, length - 1)
    };
    Ok(clipped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::testing::paired_read;
    use crate::reference::Reference;
    use crate::reference::testing::{contigs_of, pseudorandom_bases, write_fasta};

    fn reverse_complement(bases: &[u8]) -> Vec<u8> {
        bases.iter().rev().map(|&base| complement(base)).collect()
    }

    #[test]
    fn clips_a_soft_clip_that_mirrors_the_mates_start() {
        let dir = tempfile::tempdir().unwrap();
        let bases = pseudorandom_bases(300, 1);
        let fasta = [("1", bases.as_slice())];
        let contigs = contigs_of(&fasta);
        let mut reference =
            CachedReference::new(Reference::open(&write_fasta(dir.path(), &fasta), &contigs).unwrap(), 1000);

        // a forward read at 101 of a 60-base fragment, whose adaptor boundary is 161, with a 5-base leading soft clip:
        // its first 10 bases are the reverse complement of the reference at 151-160
        let mut read_bases = bases[95..140].to_vec();
        read_bases[..10].copy_from_slice(&reverse_complement(&bases[150..160]));
        let artifact = paired_read("artifact", 101, "5S40M", &read_bases, false, 120, 60);
        let clipped = clip_palindrome_artifact(artifact, &mut reference, 300).unwrap().unwrap();
        assert_eq!(clipped.cigar.to_string(), "5H40M");
        assert_eq!(clipped.start, 101);

        // the same soft clip without the palindrome is left alone
        let ordinary = paired_read("ordinary", 101, "5S40M", &bases[95..140], false, 120, 60);
        assert_eq!(
            clip_palindrome_artifact(ordinary, &mut reference, 300).unwrap().unwrap().cigar.to_string(),
            "5S40M"
        );
    }
}
