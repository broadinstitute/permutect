//! The alleles of a site that a read's bases are consistent with, for reads that don't span the site with reference
//! anchors on both sides.

use super::cover::all_alleles;
use super::read::PositionalRead;

/// Gap costs, in mismatches, when a read's bases are aligned to a site's alleles
const GAP_OPEN: usize = 2;
const GAP_EXTEND: usize = 1;
const INFINITE_COST: usize = usize::MAX / 4;

/// The reference anchors of a read, its kmers on reference nodes: their read offsets and reference offsets, in read
/// order
#[derive(Default)]
pub struct Anchors {
    pub read_offsets: Vec<usize>,
    pub reference_offsets: Vec<usize>,
}

impl Anchors {
    pub fn len(&self) -> usize {
        self.read_offsets.len()
    }
}

/// A site, the window interval `start..end`, and its alleles, the sequences that may replace it
#[derive(Clone, Copy)]
pub struct SiteAlleles<'s> {
    pub start: usize,
    pub end: usize,
    pub alleles: &'s [Vec<u8>],
}

impl SiteAlleles<'_> {
    /// Base `x` of a window with the site replaced by an allele, which changes the window's length by `dl`
    fn haplotype_base(&self, window: &[u8], allele: &[u8], dl: i64, x: usize) -> u8 {
        if x < self.start {
            window[x]
        } else if x < self.start + allele.len() {
            allele[x - self.start]
        } else {
            window[(x as i64 - dl) as usize]
        }
    }

    /// How much longer than the site an allele is
    fn length_change(&self, allele: &[u8]) -> i64 {
        allele.len() as i64 - (self.end - self.start) as i64
    }
}

/// The alleles a read is consistent with at a site, as a bit mask, or 0 if the read is uninformative, and whether its
/// bases had to be aligned to the alleles
pub struct Consistency {
    pub alleles: u64,
    pub aligned: bool,
}

const UNINFORMATIVE: Consistency = Consistency { alleles: 0, aligned: false };

/// The alleles of a site that best match a read's bases next to its nearest reference anchor.  The read is
/// uninformative if it doesn't reach the site, matches every allele equally, or mismatches all of them.  The bases are
/// compared without gaps unless that leaves every allele with more than `max_mismatches`, as when the read carries an
/// indel no allele explains (an error, or a pruned event); then they are aligned, allowing one more gap.
pub fn consistency(
    window: &[u8],
    read: &PositionalRead,
    anchors: &Anchors,
    site: SiteAlleles,
    min_base_quality: u8,
    max_mismatches: usize,
) -> Consistency {
    let (s, t, n) = (site.start, site.end, read.len());
    let mut left = None;
    let mut right = None;
    for (x, &reference) in anchors.reference_offsets.iter().enumerate() {
        if reference < s {
            left = Some(x);
        } else if reference >= t && right.is_none() {
            right = Some(x);
        }
    }
    // each allele's haplotype bases from the anchor through the site, in the direction away from the anchor
    let forward = left.is_some();
    let (anchor_offset, haplotypes): (usize, Vec<Vec<u8>>) = if let Some(left) = left {
        let (ia, ra) = (anchors.read_offsets[left], anchors.reference_offsets[left]);
        if n - ia < s - ra + 1 {
            return UNINFORMATIVE;
        }
        let haplotypes = site
            .alleles
            .iter()
            .map(|allele| {
                let dl = site.length_change(allele);
                let end = (t as i64 + dl + 2).min(window.len() as i64 + dl);
                (ra..end.max(ra as i64) as usize).map(|x| site.haplotype_base(window, allele, dl, x)).collect()
            })
            .collect();
        (ia, haplotypes)
    } else if let Some(right) = right {
        let (ia, ra) = (anchors.read_offsets[right], anchors.reference_offsets[right]);
        if (ia as i64) < ra as i64 - t as i64 + 1 {
            return UNINFORMATIVE;
        }
        let lowest = s.saturating_sub(2) as i64;
        let haplotypes = site
            .alleles
            .iter()
            .map(|allele| {
                let dl = site.length_change(allele);
                let past_anchor = ra as i64 + dl;
                (lowest..past_anchor).rev().map(|x| site.haplotype_base(window, allele, dl, x as usize)).collect()
            })
            .collect();
        (ia, haplotypes)
    } else {
        return UNINFORMATIVE;
    };
    let longest = haplotypes.iter().map(Vec::len).max().unwrap_or(0);
    let band =
        site.alleles.iter().map(|allele| site.length_change(allele).unsigned_abs() as usize).max().unwrap_or(0) + 3;
    // the read's bases from the anchor, in the same direction
    let available = if forward { n - anchor_offset } else { anchor_offset };
    let length = available.min(longest + band);
    let indices: Vec<usize> =
        (0..length).map(|x| if forward { anchor_offset + x } else { anchor_offset - 1 - x }).collect();
    let bases: Vec<u8> = indices.iter().map(|&i| read.bases[i]).collect();
    let quals: Vec<u8> = indices.iter().map(|&i| read.quals[i]).collect();

    let mut costs: Vec<usize> =
        haplotypes.iter().map(|haplotype| mismatches(haplotype, &bases, &quals, min_base_quality)).collect();
    let mut best = costs.iter().copied().min().unwrap_or(usize::MAX);
    let mut aligned = false;
    if best > max_mismatches {
        let read_ended = length == available;
        costs = haplotypes
            .iter()
            .map(|haplotype| alignment_cost(haplotype, &bases, &quals, read_ended, band, min_base_quality))
            .collect();
        best = costs.iter().copied().min().unwrap_or(usize::MAX);
        if best > max_mismatches + GAP_OPEN {
            return UNINFORMATIVE;
        }
        aligned = true;
    }
    let consistent =
        costs.iter().enumerate().filter(|&(_, &cost)| cost == best).fold(0u64, |mask, (allele, _)| mask | 1 << allele);
    let alleles = if consistent == all_alleles(site.alleles.len()) { 0 } else { consistent };
    Consistency { alleles, aligned }
}

/// Mismatches between bases and a haplotype, compared without gaps, at bases of at least the minimum quality
fn mismatches(haplotype: &[u8], bases: &[u8], quals: &[u8], min_base_quality: u8) -> usize {
    haplotype
        .iter()
        .zip(bases.iter().zip(quals))
        .filter(|&(&expected, (&base, &qual))| base != expected && qual >= min_base_quality)
        .count()
}

/// The cost of the best alignment of read bases to haplotype bases that both start next to an anchor: a mismatch at a
/// base of at least the minimum quality costs 1, and a gap of g bases `GAP_OPEN + (g - 1) * GAP_EXTEND`.  Read bases
/// after the haplotype's end are free, as are haplotype bases after the read's end if the read ended there.  Only cells
/// within `band` of the diagonal are filled.
pub fn alignment_cost(
    haplotype: &[u8],
    bases: &[u8],
    quals: &[u8],
    read_ended: bool,
    band: usize,
    min_base_quality: u8,
) -> usize {
    let (rows, columns) = (haplotype.len(), bases.len());
    let width = columns + 1;
    // the costs of alignments ending in a base pair, a haplotype base the read lacks, and a read base the haplotype lacks
    let mut pair = vec![INFINITE_COST; (rows + 1) * width];
    let mut read_gap = pair.clone();
    let mut haplotype_gap = pair.clone();
    pair[0] = 0;
    for i in 0..=rows {
        for j in i.saturating_sub(band)..=columns.min(i + band) {
            let cell = i * width + j;
            if i > 0 && j > 0 {
                let diagonal = cell - width - 1;
                let cost = usize::from(bases[j - 1] != haplotype[i - 1] && quals[j - 1] >= min_base_quality);
                pair[cell] = pair[diagonal].min(read_gap[diagonal]).min(haplotype_gap[diagonal]) + cost;
            }
            if i > 0 {
                let up = cell - width;
                read_gap[cell] = (pair[up].min(haplotype_gap[up]) + GAP_OPEN).min(read_gap[up] + GAP_EXTEND);
            }
            if j > 0 {
                let back = cell - 1;
                haplotype_gap[cell] = (pair[back].min(read_gap[back]) + GAP_OPEN).min(haplotype_gap[back] + GAP_EXTEND);
            }
        }
    }
    let cost_at = |cell: usize| pair[cell].min(read_gap[cell]).min(haplotype_gap[cell]);
    let last_row = (0..=columns).map(|j| cost_at(rows * width + j)).min().unwrap_or(INFINITE_COST);
    if read_ended {
        let last_column = (0..=rows).map(|i| cost_at(i * width + columns)).min().unwrap_or(INFINITE_COST);
        last_row.min(last_column)
    } else {
        last_row
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cost(read: &[u8], low_quality_base: Option<usize>, read_ended: bool) -> usize {
        let mut quals = vec![30; read.len()];
        if let Some(index) = low_quality_base {
            quals[index] = 5;
        }
        alignment_cost(b"ACGTTGCAAGTC", read, &quals, read_ended, 4, 10)
    }

    #[test]
    fn alignment_costs() {
        assert_eq!(cost(b"ACGTTGCAAGTC", None, false), 0);
        assert_eq!(cost(b"ACGTAGCAAGTC", None, false), 1);
        // a mismatch at a base below the minimum quality is free
        assert_eq!(cost(b"ACGTAGCAAGTC", Some(4), false), 0);
        // a base missing from the read, or an extra one, is a gap; read bases past the haplotype are free
        assert_eq!(cost(b"ACGTGCAAGTCA", None, false), 2);
        assert_eq!(cost(b"ACGTTTGCAAGTC", None, false), 2);
        // haplotype bases past the read's end are free only if the read really ends there
        assert_eq!(cost(b"ACGTTG", None, true), 0);
        assert!(cost(b"ACGTTG", None, false) > 2);
    }
}
