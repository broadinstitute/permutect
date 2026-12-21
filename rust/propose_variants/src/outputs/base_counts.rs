//! Base counts, which propose_variants writes in mitochondria mode on request, for the contamination filter of
//! pre_permutect_filtering --mitochondria-mode: at each locus of the intervals, the counts of A, C, G and T among the
//! tumor samples' bases of quality at least [`MIN_BASE_QUALITY`] in primary alignments of mapping quality at least
//! [`MIN_MAPPING_QUALITY`], counted, as pileups count them, from the reads that propose_variants keeps, mates
//! separately and outside the adaptor.  Contamination shows at the loci where nothing is called, so a table has a row
//! for every locus of the intervals, in order:
//!
//! ```text
//! contig  position  ref  A  C     G  T
//! chrM    73        A    5  0     1  0
//! chrM    74        T    0  2  1903  3
//! ```

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use super::table;
use crate::genome::Contigs;
use crate::read::Read;
use crate::read::cigar::CigarOp;
use crate::utils::bases::base_index;

/// Reads of lower mapping quality, such as the nuclear copies' (NUMTs') reads, aren't counted
pub const MIN_MAPPING_QUALITY: u8 = 20;
/// Bases of lower quality aren't counted, as in mitochondria mode they make no events
pub const MIN_BASE_QUALITY: u8 = 20;
const COLUMNS: [&str; 7] = ["contig", "position", "ref", "A", "C", "G", "T"];

/// Writes the base counts of the tumor samples at the loci of the intervals
pub struct BaseCountsCollector {
    path: PathBuf,
    writer: BufWriter<File>,
    contigs: Contigs,
    is_normal: Vec<bool>,
}

impl BaseCountsCollector {
    /// The collector of the table at a path, if one is requested, given which samples are normal
    pub fn new(path: Option<&Path>, contigs: &Contigs, is_normal: &[bool]) -> Result<Option<Self>> {
        let Some(path) = path else {
            return Ok(None);
        };
        let writer = table::create(path, None, COLUMNS)?;
        Ok(Some(Self { path: path.to_path_buf(), writer, contigs: contigs.clone(), is_normal: is_normal.to_vec() }))
    }

    /// Whether a read's bases are counted: a tumor sample's primary alignment of high enough mapping quality
    fn counts(&self, read: &Read) -> bool {
        !self.is_normal[read.sample] && read.mapping_quality >= MIN_MAPPING_QUALITY && !read.is_supplementary()
    }

    fn write_row(&mut self, contig: usize, locus: i64, reference: u8, counts: &[u32; 4]) -> Result<()> {
        let [a, c, g, t] = counts;
        writeln!(self.writer, "{}\t{locus}\t{}\t{a}\t{c}\t{g}\t{t}", self.contigs.name(contig), reference as char)
            .with_context(|| format!("can't write base counts to {}", self.path.display()))
    }

    pub fn finish(mut self) -> Result<()> {
        self.writer.flush().with_context(|| format!("can't write base counts to {}", self.path.display()))
    }
}

/// The base counts of a contig's loci from some locus on, counted one read at a time, as reads are added to a
/// [`crate::traversal::locus_evidence::LocusEvidence`], and written once each locus is complete
pub struct BaseCountLoci<'a> {
    collector: &'a mut BaseCountsCollector,
    contig: usize,
    /// the counts of the loci from `start` on
    start: i64,
    counts: VecDeque<[u32; 4]>,
}

impl<'a> BaseCountLoci<'a> {
    /// The loci of a contig from a locus on
    pub fn new(collector: &'a mut BaseCountsCollector, contig: usize, start: i64) -> Self {
        Self { collector, contig, start, counts: VecDeque::new() }
    }

    /// Count the bases of a read at its loci in pileups, from its first to its last, except any before a locus already
    /// written or discarded
    pub fn count_read(&mut self, read: &Read, first_locus: i64, last_locus: i64) {
        let first_locus = first_locus.max(self.start);
        if !self.collector.counts(read) || first_locus > last_locus {
            return;
        }
        let needed = (last_locus - self.start + 1) as usize;
        if self.counts.len() < needed {
            self.counts.resize(needed, [0; 4]);
        }
        let mut element_start = read.start; // the locus of the current element's first on-genome base
        let mut element_offset = 0; // the read index of the current element's first base
        for element in read.cigar.elements() {
            let length = element.len as i64;
            match element.op {
                CigarOp::M | CigarOp::Eq | CigarOp::X => {
                    for locus in element_start.max(first_locus)..=(element_start + length - 1).min(last_locus) {
                        let offset = element_offset + (locus - element_start) as usize;
                        if read.quals[offset] >= MIN_BASE_QUALITY
                            && let Some(base) = base_index(read.bases[offset])
                        {
                            self.counts[(locus - self.start) as usize][base] += 1;
                        }
                    }
                    element_start += length;
                    element_offset += element.len;
                }
                CigarOp::D | CigarOp::N => element_start += length,
                CigarOp::I | CigarOp::S => element_offset += element.len,
                CigarOp::H | CigarOp::P => {}
            }
        }
    }

    /// Forget the loci before a locus, which must not be after the loci of reads still to come
    pub fn discard_before(&mut self, locus: i64) {
        while self.start < locus {
            self.counts.pop_front();
            self.start += 1;
        }
    }

    /// Write the counts of a complete locus, after those of every locus before it that is written, given its
    /// reference base
    pub fn write(&mut self, locus: i64, reference: u8) -> Result<()> {
        self.discard_before(locus);
        let counts = self.counts.pop_front().unwrap_or_default();
        self.start = locus + 1;
        self.collector.write_row(self.contig, locus, reference, &counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::flags;
    use crate::read::testing::read;
    use crate::reference::testing::contigs_of;

    #[test]
    fn bases_are_counted_one_read_at_a_time() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("base-counts.tsv");
        let contigs = contigs_of(&[("chrM", &[b'A'; 1000][..])]);
        let mut collector = BaseCountsCollector::new(Some(&path), &contigs, &[true, false]).unwrap().unwrap();
        let mut loci = BaseCountLoci::new(&mut collector, 0, 100);

        let tumor = |name: &str, start: i64, cigar: &str, bases: &[u8]| {
            let mut read = read(name, start, cigar, bases);
            read.sample = 1;
            read
        };
        // a soft clip, an insertion and a deletion; a low-quality base and an N aren't counted
        loci.count_read(&tumor("a", 100, "1S2M1I2M1D2M", b"TACGCATG"), 100, 106);
        let mut low_quality = tumor("b", 101, "3M", b"GGN");
        low_quality.quals[1] = MIN_BASE_QUALITY - 1;
        loci.count_read(&low_quality, 101, 103);
        // a read's loci in pileups, outside the adaptor, may be fewer than its aligned loci
        loci.count_read(&tumor("c", 101, "4M", b"TTTT"), 101, 102);
        // the normal's reads, reads of low mapping quality and supplementary reads aren't counted
        loci.count_read(&read("d", 100, "4M", b"CCCC"), 100, 103);
        let mut low_mapping_quality = tumor("e", 100, "4M", b"CCCC");
        low_mapping_quality.mapping_quality = MIN_MAPPING_QUALITY - 1;
        loci.count_read(&low_mapping_quality, 100, 103);
        let mut supplementary = tumor("f", 100, "4M", b"CCCC");
        supplementary.flags |= flags::SUPPLEMENTARY;
        loci.count_read(&supplementary, 100, 103);

        for locus in 100..=103 {
            loci.write(locus, b'A').unwrap();
        }
        // a gap between intervals, then a locus no read covers
        loci.discard_before(106);
        loci.write(106, b'C').unwrap();
        loci.write(110, b'G').unwrap();
        collector.finish().unwrap();

        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "contig\tposition\tref\tA\tC\tG\tT\n\
             chrM\t100\tA\t1\t0\t0\t0\n\
             chrM\t101\tA\t0\t1\t1\t1\n\
             chrM\t102\tA\t0\t1\t0\t1\n\
             chrM\t103\tA\t1\t0\t0\t0\n\
             chrM\t106\tC\t0\t0\t1\t0\n\
             chrM\t110\tG\t0\t0\t0\t0\n"
        );
    }
}
