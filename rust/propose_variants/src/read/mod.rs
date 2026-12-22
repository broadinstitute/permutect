//! Aligned reads, which own their data, so that each assembly region can modify its own copies.

pub mod cigar;
pub mod clipping;
pub mod fragment;

use std::cmp::Ordering;

use crate::genome::Interval;
use cigar::{Cigar, CigarOp};

/// Reads whose fragments are at most this long may read into the adaptor
pub const DEFAULT_ADAPTOR_SIZE: i64 = 100;

/// SAM flags
pub mod flags {
    pub const PAIRED: u16 = 0x1;
    pub const PROPER_PAIR: u16 = 0x2;
    pub const UNMAPPED: u16 = 0x4;
    pub const MATE_UNMAPPED: u16 = 0x8;
    pub const REVERSE: u16 = 0x10;
    pub const MATE_REVERSE: u16 = 0x20;
    pub const FIRST_OF_PAIR: u16 = 0x40;
    pub const SECONDARY: u16 = 0x100;
    pub const FAILS_VENDOR_QUALITY_CHECK: u16 = 0x200;
    pub const DUPLICATE: u16 = 0x400;
    pub const SUPPLEMENTARY: u16 = 0x800;
}

/// A mapped read.  Positions are 1-based; `start` is that of the first aligned (not clipped) base.
#[derive(Clone, Debug, PartialEq)]
pub struct Read {
    pub name: String,
    pub contig: usize,
    pub start: i64,
    pub cigar: Cigar,
    pub bases: Vec<u8>,
    pub quals: Vec<u8>,
    /// the base insertion and deletion qualities of the BI and BD tags, if the read has them
    pub indel_quals: Option<IndelQuals>,
    pub flags: u16,
    pub mapping_quality: u8,
    /// the mate's contig, if it has one
    pub mate_contig: Option<usize>,
    pub mate_start: i64,
    pub fragment_length: i64,
    /// the index of the read's sample in the sorted list of samples
    pub sample: usize,
    /// the index of the read's read group among those of all the reads' inputs
    pub read_group: usize,
    /// the first and last aligned positions before [`clipping::revert_soft_clipped_bases`] turned the read's soft
    /// clips into aligned bases, as GATK records them in the os and oe tags, or `None` if no soft clips were reverted
    pub original_alignment: Option<(i64, i64)>,
    /// whether one of the alignments of the read's SA tag, the other parts of a split (chimeric) alignment, is on
    /// another contig
    pub has_split_alignment_on_other_contig: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IndelQuals {
    pub insertion: Vec<u8>,
    pub deletion: Vec<u8>,
}

impl Read {
    pub fn len(&self) -> usize {
        self.bases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bases.is_empty()
    }

    /// The position of the last aligned base, which is `start - 1` if the alignment spans no reference bases
    pub fn end(&self) -> i64 {
        self.start + self.cigar.reference_length() as i64 - 1
    }

    /// Does the alignment overlap the positions of an interval of the read's contig?
    pub fn overlaps(&self, interval: &Interval) -> bool {
        self.start <= interval.end && self.end() >= interval.start
    }

    /// The start of the alignment had its soft-clipped bases been aligned
    pub fn soft_start(&self) -> i64 {
        self.start - self.leading_clip_length(|op| op == CigarOp::S)
    }

    /// The start of the alignment had its soft- and hard-clipped bases been aligned
    pub fn unclipped_start(&self) -> i64 {
        self.start - self.leading_clip_length(CigarOp::is_clipping)
    }

    /// The end of the alignment had its soft- and hard-clipped bases been aligned
    pub fn unclipped_end(&self) -> i64 {
        self.end() + clip_length(self.cigar.elements().iter().rev(), CigarOp::is_clipping)
    }

    fn leading_clip_length(&self, counts: impl Fn(CigarOp) -> bool) -> i64 {
        clip_length(self.cigar.elements().iter(), counts)
    }

    fn has_flag(&self, flag: u16) -> bool {
        self.flags & flag != 0
    }

    pub fn is_paired(&self) -> bool {
        self.has_flag(flags::PAIRED)
    }

    pub fn is_properly_paired(&self) -> bool {
        self.is_paired() && self.has_flag(flags::PROPER_PAIR)
    }

    pub fn is_reverse_strand(&self) -> bool {
        self.has_flag(flags::REVERSE)
    }

    pub fn mate_is_unmapped(&self) -> bool {
        self.is_paired() && self.has_flag(flags::MATE_UNMAPPED)
    }

    pub fn mate_is_reverse_strand(&self) -> bool {
        self.is_paired() && self.has_flag(flags::MATE_REVERSE)
    }

    pub fn is_first_of_pair(&self) -> bool {
        self.is_paired() && self.has_flag(flags::FIRST_OF_PAIR)
    }

    pub fn is_supplementary(&self) -> bool {
        self.has_flag(flags::SUPPLEMENTARY)
    }

    /// Is part of the read's fragment aligned to another contig: its mate, or a part of a split alignment?  The reads
    /// of nuclear DNA that resembles another contig, such as a NUMT's reads mapped to chrM, often are.
    pub fn has_alignment_on_other_contig(&self) -> bool {
        self.has_split_alignment_on_other_contig
            || (self.is_paired()
                && !self.mate_is_unmapped()
                && self.mate_contig.is_some_and(|mate| mate != self.contig))
    }

    /// Is this the read of its pair whose strand matches the fragment's first strand, as orientation artifacts see it?
    pub fn is_f1r2(&self) -> bool {
        self.is_reverse_strand() != self.is_first_of_pair()
    }

    /// Does the read have a well-defined fragment, from which the adaptor boundary follows?  Its pair must be mapped
    /// on opposite strands, with a non-zero fragment length, and its mate must be where the fragment says.
    pub fn has_well_defined_fragment_size(&self) -> bool {
        if self.fragment_length == 0 || !self.is_paired() || self.mate_is_unmapped() {
            return false;
        }
        if self.is_reverse_strand() == self.mate_is_reverse_strand() {
            return false;
        }
        if self.is_reverse_strand() {
            self.end() > self.mate_start
        } else {
            self.start <= self.mate_start + self.fragment_length
        }
    }

    /// The position where the read would run into the adaptor: the base before its mate's start for reverse-strand
    /// reads, and its start plus the fragment length for forward-strand reads
    pub fn adaptor_boundary(&self) -> Option<i64> {
        if !self.has_well_defined_fragment_size() {
            None
        } else if self.is_reverse_strand() {
            Some(self.mate_start - 1)
        } else {
            Some(self.start + self.fragment_length.abs())
        }
    }

    /// The adaptor boundary of a read that reads into the adaptor, as GATK reckons it: one whose fragment is at most the
    /// adaptor size, by its signed fragment length
    pub fn reads_into_adaptor(&self) -> Option<i64> {
        (self.fragment_length <= DEFAULT_ADAPTOR_SIZE).then(|| self.adaptor_boundary()).flatten()
    }

    /// The index of the read base at a reference position and the operator of the CIGAR element there, counting
    /// soft-clipped bases as aligned.  A position in a deletion or skip gives the index of the base after it.
    pub fn read_index_at(&self, position: i64) -> Option<(usize, CigarOp)> {
        read_index_at(self.soft_start(), &self.cigar, position)
    }

    /// A copy of the read's base insertion qualities, or the default if it has none
    pub fn insertion_quals(&self) -> Vec<u8> {
        self.indel_quals.as_ref().map_or_else(|| vec![DEFAULT_INDEL_QUAL; self.len()], |quals| quals.insertion.clone())
    }

    /// A copy of the read's base deletion qualities, or the default if it has none
    pub fn deletion_quals(&self) -> Vec<u8> {
        self.indel_quals.as_ref().map_or_else(|| vec![DEFAULT_INDEL_QUAL; self.len()], |quals| quals.deletion.clone())
    }
}

/// The base insertion and deletion quality of reads without BI and BD tags
pub const DEFAULT_INDEL_QUAL: u8 = 45;

/// The order of reads by contig and start.  Stable sorts leave reads with the same start in the order they came in.
pub fn compare_coordinates(first: &Read, second: &Read) -> Ordering {
    (first.contig, first.start).cmp(&(second.contig, second.start))
}

/// The index of the read base at a reference position, given where the alignment starts, counting soft-clipped bases
/// as aligned, and the operator of the CIGAR element there.  A position in a deletion or skip gives the index of the
/// base after it.
pub fn read_index_at(soft_start: i64, cigar: &Cigar, position: i64) -> Option<(usize, CigarOp)> {
    if position < soft_start {
        return None;
    }
    let mut read_index = 0;
    let mut element_start = soft_start;
    for element in cigar.elements() {
        let consumes_position = element.op.consumes_reference() || element.op == CigarOp::S;
        let element_end = element_start + if consumes_position { element.len as i64 } else { 0 };
        if element_start <= position && position < element_end {
            let offset = if element.op.consumes_read() { (position - element_start) as usize } else { 0 };
            return Some((read_index + offset, element.op));
        }
        read_index += element.read_len();
        element_start = element_end;
    }
    None
}

fn clip_length<'a>(elements: impl Iterator<Item = &'a cigar::CigarElement>, counts: impl Fn(CigarOp) -> bool) -> i64 {
    elements
        .take_while(|element| element.op.is_clipping())
        .filter(|element| counts(element.op))
        .map(|element| element.len as i64)
        .sum()
}

#[cfg(test)]
pub mod testing {
    use super::*;

    /// A read of sample 0 with quality 30 at every base, mapped with mapping quality 60 to the forward strand of
    /// contig 0 without a mate
    pub fn read(name: &str, start: i64, cigar: &str, bases: &[u8]) -> Read {
        Read {
            name: name.to_string(),
            contig: 0,
            start,
            cigar: cigar.parse().unwrap(),
            bases: bases.to_vec(),
            quals: vec![30; bases.len()],
            indel_quals: None,
            flags: 0,
            mapping_quality: 60,
            mate_contig: None,
            mate_start: 0,
            fragment_length: 0,
            sample: 0,
            read_group: 0,
            original_alignment: None,
            has_split_alignment_on_other_contig: false,
        }
    }

    /// A properly paired read whose mate is on the opposite strand of the same contig
    pub fn paired_read(
        name: &str,
        start: i64,
        cigar: &str,
        bases: &[u8],
        reverse: bool,
        mate_start: i64,
        fragment_length: i64,
    ) -> Read {
        let mut read = read(name, start, cigar, bases);
        read.flags = flags::PAIRED
            | flags::PROPER_PAIR
            | flags::FIRST_OF_PAIR
            | if reverse { flags::REVERSE } else { flags::MATE_REVERSE };
        read.mate_contig = Some(0);
        read.mate_start = mate_start;
        read.fragment_length = fragment_length;
        read
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;

    #[test]
    fn clipped_starts_and_ends() {
        let read = read("r", 100, "2H3S10M2S", b"AAAAAAAAAAAAAAA");
        assert_eq!(read.end(), 109);
        assert_eq!(read.soft_start(), 97);
        assert_eq!(read.unclipped_start(), 95);
        assert_eq!(read.unclipped_end(), 111);
    }

    #[test]
    fn adaptor_boundary() {
        // forward read of a 50-base fragment: the adaptor starts after the fragment's end
        let forward = paired_read("f", 100, "60M", &[b'A'; 60], false, 90, 50);
        assert_eq!(forward.adaptor_boundary(), Some(150));
        assert_eq!(forward.reads_into_adaptor(), Some(150));

        // reverse read whose mate starts at 90: the adaptor ends just before the mate's start
        let reverse = paired_read("r", 80, "60M", &[b'A'; 60], true, 90, -50);
        assert_eq!(reverse.adaptor_boundary(), Some(89));
        assert_eq!(reverse.reads_into_adaptor(), Some(89));

        // a long fragment doesn't read into the adaptor
        let long = paired_read("l", 100, "60M", &[b'A'; 60], false, 300, 260);
        assert_eq!(long.reads_into_adaptor(), None);
    }

    #[test]
    fn alignments_on_other_contigs() {
        let unpaired = read("u", 100, "30M", &[b'A'; 30]);
        assert!(!unpaired.has_alignment_on_other_contig());
        let mut split = unpaired.clone();
        split.has_split_alignment_on_other_contig = true;
        assert!(split.has_alignment_on_other_contig());

        let pair = paired_read("p", 100, "30M", &[b'A'; 30], false, 200, 130);
        assert!(!pair.has_alignment_on_other_contig());
        let mut mate_elsewhere = pair.clone();
        mate_elsewhere.mate_contig = Some(1);
        assert!(mate_elsewhere.has_alignment_on_other_contig());
        // an unmapped mate has no alignment, wherever the aligner placed it
        let mut unmapped_mate = mate_elsewhere.clone();
        unmapped_mate.flags |= super::flags::MATE_UNMAPPED;
        assert!(!unmapped_mate.has_alignment_on_other_contig());
    }
}
