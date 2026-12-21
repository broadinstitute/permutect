//! Realigning reads to the reference through their best haplotypes, so that annotations and Permutect see alignments
//! consistent with the assembly rather than the aligner's.  Reads may be aligned to windows of long haplotypes, such as
//! those of a whole mitochondrial genome, rather than to whole haplotypes.

use std::cmp::Reverse;
use std::sync::Arc;

use rustc_hash::FxHashMap;

use crate::alignment::{
    append_clipped_elements, apply_cigar_to_cigar, left_align_indels, read_start_on_reference_haplotype,
    trim_cigar_by_bases,
};
use crate::genome::Interval;
use crate::haplotype::Haplotype;
use crate::likelihoods::HaplotypeWindows;
use crate::likelihoods::allele_likelihoods::AlleleLikelihoods;
use crate::read::Read;
use crate::read::cigar::{Cigar, CigarBuilder};
use crate::read::clipping::bases_between_soft_clips;
use crate::smith_waterman::{OverhangStrategy, SwParameters, align};

/// Haplotypes beyond the read's end pad its alignment to the reference with this many matches
const HAPLOTYPE_CIGAR_PADDING: usize = 1000;

/// A window of a haplotype with its padded alignment to the reference, and the same window of the reference haplotype
type HaplotypeWindow = (Haplotype, Cigar, Haplotype);

/// Replace each read in the likelihoods with its realignment to the reference through its best haplotype, where ties
/// favor the reference and then haplotypes with simpler alignments.  `reference_start` is the position of the start of
/// the reference bases the haplotypes are aligned to.  With windows, each read is aligned to its window of its best
/// haplotype, unless the haplotype can't be cut there.
pub fn realign_reads_to_best_haplotypes(
    likelihoods: &mut AlleleLikelihoods<Arc<Read>, Haplotype>,
    reference_haplotype: &Haplotype,
    reference_start: i64,
    parameters: &SwParameters,
    windows: Option<HaplotypeWindows>,
) {
    let priority = |haplotype: &Haplotype| (haplotype.is_reference, Reverse(haplotype.cigar.elements().len()));
    // each haplotype's padded alignment to the reference, and its windows, made when a read first needs them
    let mut padded_haplotype_cigars: Vec<Option<Cigar>> = vec![None; likelihoods.number_of_alleles()];
    let mut haplotype_windows: FxHashMap<(usize, i64, i64), Option<HaplotypeWindow>> = FxHashMap::default();
    for best in likelihoods.best_alleles_breaking_ties(priority) {
        let Some(haplotype_index) = best.allele else { continue };
        let haplotype = &likelihoods.alleles()[haplotype_index];
        let read = &likelihoods.evidence(best.sample)[best.evidence];
        let window = match windows {
            Some(windows) if haplotype.location == reference_haplotype.location => {
                let interval = windows.window(read.start, read.end(), &haplotype.location);
                haplotype_windows
                    .entry((haplotype_index, interval.start, interval.end))
                    .or_insert_with(|| window_of(haplotype, reference_haplotype, &interval))
                    .as_ref()
            }
            _ => None,
        };
        let alignment = match window {
            Some((window, padded_window_cigar, reference_window)) => {
                alignment_to_reference(read, window, padded_window_cigar, reference_window, reference_start, parameters)
            }
            None => {
                let padded_haplotype_cigar = padded_haplotype_cigars[haplotype_index]
                    .get_or_insert_with(|| haplotype.padded_cigar(HAPLOTYPE_CIGAR_PADDING));
                alignment_to_reference(
                    read,
                    haplotype,
                    padded_haplotype_cigar,
                    reference_haplotype,
                    reference_start,
                    parameters,
                )
            }
        };
        if let Some((start, cigar)) = alignment {
            // the read is changed in place if the likelihoods hold its only reference, as they do in the region
            // caller, and otherwise copied
            let read = Arc::make_mut(&mut likelihoods.evidence_mut(best.sample)[best.evidence]);
            read.start = start;
            read.cigar = cigar;
        }
    }
}

/// A haplotype and the reference haplotype, which span the same interval, cut to a window, with the haplotype's
/// padded alignment to the reference, unless either can't be cut there
fn window_of(haplotype: &Haplotype, reference_haplotype: &Haplotype, window: &Interval) -> Option<HaplotypeWindow> {
    let haplotype = haplotype.trim(window)?;
    let reference = reference_haplotype.trim(window)?;
    let padded_cigar = haplotype.padded_cigar(HAPLOTYPE_CIGAR_PADDING);
    Some((haplotype, padded_cigar, reference))
}

/// The start and CIGAR of a read aligned to the reference by aligning it to a haplotype, whose alignment to the
/// reference padded with `HAPLOTYPE_CIGAR_PADDING` matches is given, and composing that alignment with the haplotype's,
/// with its indels left-aligned, or `None` if Smith-Waterman can't align it to the haplotype
fn alignment_to_reference(
    read: &Read,
    haplotype: &Haplotype,
    padded_haplotype_cigar: &Cigar,
    reference_haplotype: &Haplotype,
    reference_start: i64,
    parameters: &SwParameters,
) -> Option<(i64, Cigar)> {
    let unclipped_bases = bases_between_soft_clips(read)?;
    let soft_clipped_bases = read.len() - unclipped_bases.len();
    let alignment = align(&haplotype.bases, unclipped_bases, parameters, OverhangStrategy::SoftClip);
    let read_start_on_haplotype = alignment.alignment_offset;
    let mut builder = CigarBuilder::default();
    builder.add_all(alignment.cigar.elements());
    let read_to_haplotype = builder.make();

    // the read's start relative to the reference haplotype, from the haplotype's alignment to the reference
    let read_start_on_reference_haplotype =
        read_start_on_reference_haplotype(padded_haplotype_cigar, read_start_on_haplotype);
    let read_start =
        reference_start + (haplotype.alignment_start_hap_wrt_ref + read_start_on_reference_haplotype) as i64;

    // the haplotype's alignment to the reference from the read's start on, through which the read's alignment passes
    let haplotype_to_reference =
        trim_cigar_by_bases(padded_haplotype_cigar, read_start_on_haplotype, padded_haplotype_cigar.read_length() - 1)
            .cigar;
    let read_to_reference = apply_cigar_to_cigar(&read_to_haplotype, &haplotype_to_reference);
    let left_aligned = left_align_indels(
        &read_to_reference,
        &reference_haplotype.bases,
        unclipped_bases,
        read_start_on_reference_haplotype,
    );
    assert_eq!(
        left_aligned.cigar.read_length() + soft_clipped_bases,
        read.len(),
        "realigning read {} gave CIGAR {} of the wrong length",
        read.name,
        left_aligned.cigar
    );

    // left alignment may have moved a deletion to the start of the read and dropped it, moving the start
    let start = read_start + left_aligned.leading_deletion_bases_removed as i64;
    Some((start, append_clipped_elements(&left_aligned.cigar, &read.cigar)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::Interval;
    use crate::read::testing::read;
    use crate::smith_waterman::ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS;

    fn haplotype(bases: &[u8], cigar: &str, is_reference: bool) -> Haplotype {
        let cigar = cigar.parse().unwrap();
        Haplotype::new(bases.to_vec(), is_reference, Interval::new(0, 1001, 1020), &cigar, 0)
    }

    #[test]
    fn a_read_with_a_haplotypes_deletion_aligns_with_the_deletion() {
        // the reference and a haplotype with a 2-base deletion after its tenth base
        let reference_bases = b"ACGTACGTTAGGCCTTAAGGCTAG";
        let reference = haplotype(reference_bases, "24M", true);
        let mut alt_bases = reference_bases[..10].to_vec();
        alt_bases.extend_from_slice(&reference_bases[12..]);
        let alt = haplotype(&alt_bases, "10M2D12M", false);
        // the read, mapped by the aligner without the deletion, is the alt haplotype from its third base
        let original = read("r", 1003, "20M", &alt_bases[2..]);
        let padded_cigar = alt.padded_cigar(HAPLOTYPE_CIGAR_PADDING);
        let parameters = &ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS;
        let (start, cigar) =
            alignment_to_reference(&original, &alt, &padded_cigar, &reference, 1001, parameters).unwrap();
        assert_eq!(start, 1003);
        assert_eq!(cigar.to_string(), "8M2D12M");

        // realigning in place, where a read shared elsewhere is copied rather than changed
        let haplotypes = vec![reference.clone(), alt.clone()];
        let shared = Arc::new(original.clone());
        let mut likelihoods = AlleleLikelihoods::new(haplotypes, vec![vec![shared.clone(), Arc::new(original)]]);
        likelihoods.allele_values_mut(0, 1).copy_from_slice(&[-1.0, -1.0]);
        likelihoods.allele_values_mut(0, 0).copy_from_slice(&[-5.0, -5.0]);
        realign_reads_to_best_haplotypes(&mut likelihoods, &reference, 1001, parameters, None);
        for read in likelihoods.evidence(0) {
            assert_eq!((read.start, read.cigar.to_string()), (1003, "8M2D12M".to_string()));
        }
        assert_eq!(shared.cigar.to_string(), "20M");
    }

    /// Reads realigned to windows of long haplotypes get the alignments they get from whole haplotypes
    #[test]
    fn windows_give_the_alignments_of_whole_haplotypes() {
        let mut random = fastrand::Rng::with_seed(5);
        let reference_bases: Vec<u8> = (0..3_000).map(|_| b"ACGT"[random.usize(..4)]).collect();
        let location = Interval::new(0, 1, 3_000);
        let reference = Haplotype::new(reference_bases.clone(), true, location, &"3000M".parse().unwrap(), 0);
        // a haplotype with a 2-base deletion at 1,501-1,502 and an SNV at 2,401
        let mut alt_bases = reference_bases.clone();
        alt_bases[2_400] = if alt_bases[2_400] == b'A' { b'C' } else { b'A' };
        alt_bases.drain(1_500..1_502);
        let alt = Haplotype::new(alt_bases.clone(), false, location, &"1500M2D1498M".parse().unwrap(), 0);
        // reads of the alt haplotype across the deletion and the SNV, and away from both, mapped without the deletion
        let reads: Vec<Arc<Read>> = [1_430, 1_480, 2_350, 600]
            .iter()
            .enumerate()
            .map(|(n, &start)| {
                Arc::new(read(&format!("r{n}"), start as i64 + 1, "100M", &alt_bases[start..start + 100]))
            })
            .collect();
        let realigned = |windows: Option<HaplotypeWindows>| {
            let mut likelihoods = AlleleLikelihoods::new(vec![reference.clone(), alt.clone()], vec![reads.clone()]);
            likelihoods.allele_values_mut(0, 1).fill(-1.0);
            likelihoods.allele_values_mut(0, 0).fill(-5.0);
            let parameters = &ALIGNMENT_TO_BEST_HAPLOTYPE_SW_PARAMETERS;
            realign_reads_to_best_haplotypes(&mut likelihoods, &reference, 1, parameters, windows);
            likelihoods.evidence(0).iter().map(|read| (read.start, read.cigar.to_string())).collect::<Vec<_>>()
        };
        let whole = realigned(None);
        assert_eq!(whole[1], (1_481, "20M2D80M".to_string()));
        assert_eq!(realigned(Some(HaplotypeWindows { padding: 50, tile: 200 })), whole);
    }
}
