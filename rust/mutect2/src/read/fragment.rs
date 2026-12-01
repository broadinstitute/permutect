//! Fragments, the one or two reads of a sequenced molecule, and the adjustment of the qualities of overlapping mates,
//! whose PCR errors are shared.

use std::collections::HashMap;
use std::sync::Arc;

use super::{IndelQuals, Read};
use crate::genome::Interval;

/// The reads of a fragment and the interval they span
#[derive(Clone, Debug)]
pub struct Fragment {
    pub reads: Vec<Arc<Read>>,
    pub interval: Interval,
}

impl Fragment {
    /// The fragment of reads with the same name.  Of more than two, the first two that are primary, non-duplicate
    /// alignments make the fragment, or else the first read alone.
    pub fn from_reads(reads: Vec<Arc<Read>>) -> Self {
        assert!(!reads.is_empty(), "a fragment needs a read");
        let reads = if reads.len() <= 2 {
            reads
        } else {
            let primary: Vec<Arc<Read>> = reads
                .iter()
                .filter(|read| {
                    read.flags & (super::flags::DUPLICATE | super::flags::SECONDARY | super::flags::SUPPLEMENTARY) == 0
                })
                .take(2)
                .cloned()
                .collect();
            if primary.is_empty() { reads[..1].to_vec() } else { primary }
        };
        // from the first start to the last end, as GATK does.  A read realigned into an insertion covers no reference
        // bases and ends just before it starts, so a mate's span ends before such a read, but a lone read's includes it.
        let contig = reads[0].contig;
        let start = reads.iter().map(|read| read.start).min().expect("a read");
        let end = reads.iter().map(|read| read.end()).max().expect("a read");
        Self { reads, interval: Interval::new(contig, start.min(end), start.max(end)) }
    }
}

/// Cap the qualities of the bases where mates overlap, whose PCR errors are shared, at half the PCR qualities, so that
/// the pair's evidence adds up to them.  Where the mates' bases disagree, the base qualities are left alone.  The reads
/// must be in coordinate order.
pub fn clean_overlapping_read_pairs(reads: &mut [Read], half_pcr_snv_qual: u8, half_pcr_indel_qual: u8) {
    let mut unpaired: HashMap<(usize, &str), usize> = HashMap::new();
    let mut pairs = Vec::new();
    for (index, read) in reads.iter().enumerate() {
        let may_overlap_mate =
            read.is_paired() && !read.mate_is_unmapped() && read.mate_start != 0 && read.mate_start <= read.end();
        if !may_overlap_mate {
            continue;
        }
        let key = (read.sample, read.name.as_str());
        match unpaired.remove(&key) {
            Some(mate) => pairs.push((mate, index)),
            None => {
                unpaired.insert(key, index);
            }
        }
    }
    for (a, b) in pairs {
        let [read_a, read_b] = reads.get_disjoint_mut([a, b]).expect("distinct reads");
        adjust_quals_of_overlapping_pair(read_a, read_b, half_pcr_snv_qual, half_pcr_indel_qual);
    }
}

fn adjust_quals_of_overlapping_pair(a: &mut Read, b: &mut Read, half_pcr_snv_qual: u8, half_pcr_indel_qual: u8) {
    let (first, second) = if a.soft_start() < b.soft_start() { (a, b) } else { (b, a) };
    if first.end() < second.start || first.contig != second.contig {
        return;
    }
    // the offset in the first read of the second read's start, which must not be in a clip
    let Some((first_offset, _)) = first.read_index_at(second.start).filter(|(_, op)| !op.is_clipping()) else {
        return;
    };
    let index_at = |read: &Read, position: i64| read.read_index_at(position).map_or(0, |(index, _)| index);
    let first_end = index_at(first, first.end());
    let second_end = index_at(second, second.end());
    let second_offset = index_at(second, second.start);
    let overlap = (first_end as i64 - first_offset as i64).min(second_end as i64 - second_offset as i64) + 1;
    if overlap <= 0 {
        return;
    }
    let overlap = overlap as usize;

    for i in 0..overlap {
        let (fi, si) = (first_offset + i, second_offset + i);
        if first.bases[fi] == second.bases[si] {
            first.quals[fi] = first.quals[fi].min(half_pcr_snv_qual);
            second.quals[si] = second.quals[si].min(half_pcr_snv_qual);
        }
    }

    let cap = |read: &mut Read, from: usize| {
        let length = read.len();
        let indel_quals = read.indel_quals.get_or_insert_with(|| IndelQuals {
            insertion: vec![super::DEFAULT_INDEL_QUAL; length],
            deletion: vec![super::DEFAULT_INDEL_QUAL; length],
        });
        for i in from..from + overlap {
            indel_quals.insertion[i] = indel_quals.insertion[i].min(half_pcr_indel_qual);
            indel_quals.deletion[i] = indel_quals.deletion[i].min(half_pcr_indel_qual);
        }
    };
    cap(first, first_offset);
    cap(second, second_offset);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::testing::paired_read;

    #[test]
    fn overlapping_mates_share_half_the_pcr_qual() {
        // mates overlapping at 110-119, agreeing everywhere except at 115
        let first = paired_read("pair", 100, "20M", b"ACGTACGTACGTACGTACGT", false, 110, 30);
        let mut second_bases = b"GTACGTACGTACGTACGTAC".to_vec();
        second_bases[5] = b'A';
        let mut second = paired_read("pair", 110, "20M", &second_bases, true, 100, -30);
        second.quals = vec![35; 20];
        let mut reads = vec![first, second];
        clean_overlapping_read_pairs(&mut reads, 20, 25);
        assert_eq!(&reads[0].quals[..10], &[30; 10]);
        assert_eq!(reads[0].quals[10..15], [20; 5]);
        assert_eq!(reads[0].quals[15], 30); // disagreement
        assert_eq!(reads[0].quals[16..], [20; 4]);
        assert_eq!(reads[1].quals[..5], [20; 5]);
        assert_eq!(reads[1].quals[5], 35);
        assert_eq!(reads[1].quals[10..], [35; 10]);
        let indel_quals = reads[0].indel_quals.as_ref().unwrap();
        assert_eq!(indel_quals.insertion[9..11], [45, 25]);
    }

    #[test]
    fn fragments_span_their_reads() {
        let a = Arc::new(paired_read("p", 100, "20M", &[b'A'; 20], false, 150, 70));
        let b = Arc::new(paired_read("p", 150, "20M", &[b'A'; 20], true, 100, -70));
        let fragment = Fragment::from_reads(vec![a, b]);
        assert_eq!(fragment.interval, Interval::new(0, 100, 169));
    }

    #[test]
    fn fragments_end_before_a_mate_inside_an_insertion() {
        // a read realigned into an insertion starts at the base after it and ends at the base before
        let inserted = Arc::new(paired_read("p", 150, "20I", &[b'A'; 20], true, 100, -70));
        assert_eq!(Fragment::from_reads(vec![inserted.clone()]).interval, Interval::new(0, 149, 150));
        let mate = Arc::new(paired_read("p", 100, "20M", &[b'A'; 20], false, 150, 70));
        assert_eq!(Fragment::from_reads(vec![mate, inserted]).interval, Interval::new(0, 100, 149));
    }
}
