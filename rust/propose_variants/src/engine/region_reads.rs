//! Preparing a region's reads for calling.

use std::collections::HashMap;
use std::sync::Arc;

use crate::read::Read;

/// Reads whose fragments are longer than this are suspected of being mismapped
const HUGE_FRAGMENT_LENGTH: i64 = 1_000_000;
/// Reads shorter than this after trimming to the genotyping region are left out of genotyping
pub const MINIMUM_READ_LENGTH_AFTER_TRIMMING: usize = 10;

/// Remove PCR duplicates that weren't marked because their mates map, with mapping quality 0, to random places, so that
/// the duplicates' mates don't share a position.  Among reads whose mates are on another contig or far away, those with
/// the same sample, strand of the pair and unclipped start are suspects.  If more than half of a group's mates are on
/// one contig, one read with a mate there is kept and the rest are duplicates; otherwise they are all mapping errors.
pub fn remove_unmarked_duplicates(reads: &mut Vec<Read>) {
    let mut groups: HashMap<(usize, i64), Vec<usize>> = HashMap::new();
    for (index, read) in reads.iter().enumerate() {
        let suspicious = read.is_paired()
            && !read.mate_is_unmapped()
            && (read.mate_contig != Some(read.contig) || read.fragment_length.abs() > HUGE_FRAGMENT_LENGTH);
        if suspicious {
            let signed_start = if read.is_first_of_pair() { read.unclipped_start() } else { -read.unclipped_start() };
            groups.entry((read.sample, signed_start)).or_default().push(index);
        }
    }
    let mut is_duplicate = vec![false; reads.len()];
    for group in groups.values() {
        let mut by_mate_contig: HashMap<Option<usize>, Vec<usize>> = HashMap::new();
        for &index in group {
            by_mate_contig.entry(reads[index].mate_contig).or_default().push(index);
        }
        for members in by_mate_contig.values() {
            let kept = usize::from(members.len() > group.len() / 2);
            members.iter().skip(kept).for_each(|&index| is_duplicate[index] = true);
        }
    }
    let mut index = 0;
    reads.retain(|_| {
        index += 1;
        !is_duplicate[index - 1]
    });
}

/// The reads of each sample, in order
pub fn split_by_sample(reads: Vec<Arc<Read>>, number_of_samples: usize) -> Vec<Vec<Arc<Read>>> {
    let mut by_sample = vec![Vec::new(); number_of_samples];
    for read in reads {
        by_sample[read.sample].push(read);
    }
    by_sample
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::testing::paired_read;

    fn read_with_distant_mate(name: &str, start: i64, mate_contig: usize) -> Read {
        let mut read = paired_read(name, start, "50M", &[b'A'; 50], false, 1000, 0);
        read.mate_contig = Some(mate_contig);
        read
    }

    #[test]
    fn duplicates_with_mates_on_one_contig_keep_one_read() {
        let mut reads = vec![
            read_with_distant_mate("a", 100, 3),
            read_with_distant_mate("b", 100, 3),
            read_with_distant_mate("c", 100, 3),
        ];
        reads.push(paired_read("normal", 100, "50M", &[b'A'; 50], false, 150, 100));
        remove_unmarked_duplicates(&mut reads);
        let names: Vec<&str> = reads.iter().map(|read| read.name.as_str()).collect();
        assert_eq!(names, vec!["a", "normal"]);
    }

    #[test]
    fn mates_scattered_over_contigs_are_all_mapping_errors() {
        let mut reads = vec![
            read_with_distant_mate("a", 100, 3),
            read_with_distant_mate("b", 100, 4),
            read_with_distant_mate("c", 100, 5),
        ];
        remove_unmarked_duplicates(&mut reads);
        assert!(reads.is_empty());
    }
}
