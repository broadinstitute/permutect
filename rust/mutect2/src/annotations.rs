//! Mutect2's standard annotations of calls, from the likelihoods of the reads and fragments given the call's alleles:
//! allele depths (AD, FAD), depths (DP), read orientation counts (F1R2, F2R1), strand bias tables (SB, AS_SB_TABLE),
//! medians of base quality, mapping quality, fragment length and read position (MBQ, MMQ, MFRL, MPOS), and tandem
//! repeats (STR, RU, RPA).

use std::sync::Arc;

use crate::genome::Interval;
use crate::genotyping::GenotypedCall;
use crate::likelihoods::allele_likelihoods::{AlleleLikelihoods, BestAllele};
use crate::read::Read;
use crate::read::cigar::CigarOp;
use crate::tandem_repeats::indel_repeat_counts;
use crate::variant::{SiteAllele, Value, VariantCall};

/// Orientation counts only count fragments whose first read's base at the variant has at least this quality
const ORIENTATION_MINIMUM_BASE_QUALITY: u8 = 20;
/// The allele-specific strand bias table counts a sample's reads only if it has more than this many
const AS_STRAND_BIAS_MIN_COUNT: i32 = 2;
/// The median mapping quality of an allele without reads, which shouldn't count against it
const MAPPING_QUALITY_FOR_NO_READS: i32 = 60;
/// The median read position of an allele without reads, which shouldn't count against it
const READ_POSITION_FOR_NO_READS: i32 = 50;
const MAPPING_QUALITY_UNAVAILABLE: u8 = 255;

/// Add Mutect2's standard annotations to a call, given the reference bases of the region's padded span, which is
/// `reference_window`
pub fn annotate(genotyped: &mut GenotypedCall, reference: &[u8], reference_window: Interval) {
    let GenotypedCall { call, read_likelihoods: reads, read_best_alleles, strand_counts, fragment_likelihoods, .. } =
        genotyped;
    let number_of_alleles = call.alleles.len();

    // INFO annotations
    if reads.total_evidence_count() > 0 {
        call.info.insert("DP", Value::Integer(reads.total_evidence_count() as i32));
    }
    call.info.insert("AS_SB_TABLE", Value::String(allele_specific_strand_bias(strand_counts, number_of_alleles)));
    let usable: Vec<&BestAllele> =
        read_best_alleles.iter().filter(|best| best.is_informative() && is_usable(read_of(reads, best))).collect();
    let medians = |value: &dyn Fn(&Read) -> Option<i32>, include_reference: bool, no_reads: i32| {
        let per_allele = per_allele_values(&usable, reads, number_of_alleles, value);
        let first = usize::from(!include_reference);
        Value::Integers(per_allele[first..].iter().map(|values| median(values).unwrap_or(no_reads)).collect())
    };
    call.info.insert("MBQ", medians(&|read| base_quality_at(read, call.start).map(i32::from), true, 0));
    call.info.insert("MMQ", medians(&|read| Some(i32::from(read.mapping_quality)), true, MAPPING_QUALITY_FOR_NO_READS));
    call.info.insert("MFRL", medians(&|read| Some(read.fragment_length.unsigned_abs() as i32), true, 0));
    call.info.insert("MPOS", medians(&|read| read_position(read, call), false, READ_POSITION_FOR_NO_READS));
    if let Some((repeats, unit)) = tandem_repeats(call, reference, reference_window) {
        call.info.insert("STR", Value::Flag);
        call.info.insert("RU", Value::String(String::from_utf8_lossy(&unit).into_owned()));
        call.info.insert("RPA", Value::Integers(repeats));
    }

    // FORMAT annotations
    let fragment_best = fragment_likelihoods.best_alleles();
    for ((sample, genotype), counts) in call.genotypes.iter_mut().enumerate().zip(strand_counts.iter()) {
        let allele_depths: Vec<i32> = counts.iter().map(|[forward, reverse]| forward + reverse).collect();
        genotype.attributes.insert("DP", Value::Integer(allele_depths.iter().sum()));
        genotype.attributes.insert("AD", Value::Integers(allele_depths));
        let sample_fragments: Vec<&BestAllele> =
            fragment_best.iter().filter(|best| best.sample == sample && best.is_informative()).collect();
        genotype
            .attributes
            .insert("FAD", Value::Integers(allele_counts(sample_fragments.iter().copied(), number_of_alleles)));

        let (mut f1r2, mut f2r1) = (vec![0; number_of_alleles], vec![0; number_of_alleles]);
        for best in &sample_fragments {
            let first_read = &fragment_likelihoods.evidence(best.sample)[best.evidence].reads[0];
            let quality = base_quality_at(first_read, call.start).unwrap_or(0);
            if is_usable(first_read) && quality >= ORIENTATION_MINIMUM_BASE_QUALITY {
                let counts = if first_read.is_f1r2() { &mut f1r2 } else { &mut f2r1 };
                counts[best.allele.expect("informative evidence has a best allele")] += 1;
            }
        }
        genotype.attributes.insert("F1R2", Value::Integers(f1r2));
        genotype.attributes.insert("F2R1", Value::Integers(f2r1));

        // reference forward, reference reverse, alt forward and alt reverse
        let alts = |strand: usize| counts[1..].iter().map(|alt| alt[strand]).sum();
        genotype.attributes.insert("SB", Value::Integers(vec![counts[0][0], counts[0][1], alts(0), alts(1)]));
    }
}

fn read_of<'a>(likelihoods: &'a AlleleLikelihoods<Arc<Read>, SiteAllele>, best: &BestAllele) -> &'a Read {
    &likelihoods.evidence(best.sample)[best.evidence]
}

fn is_usable(read: &Read) -> bool {
    read.mapping_quality != 0 && read.mapping_quality != MAPPING_QUALITY_UNAVAILABLE
}

/// The number of units of evidence whose best allele is each allele
fn allele_counts<'a>(best_alleles: impl Iterator<Item = &'a BestAllele>, number_of_alleles: usize) -> Vec<i32> {
    let mut counts = vec![0; number_of_alleles];
    for best in best_alleles {
        counts[best.allele.expect("informative evidence has a best allele")] += 1;
    }
    counts
}

/// A value of each read for each allele of which it's the best
fn per_allele_values(
    best_alleles: &[&BestAllele],
    likelihoods: &AlleleLikelihoods<Arc<Read>, SiteAllele>,
    number_of_alleles: usize,
    value: &dyn Fn(&Read) -> Option<i32>,
) -> Vec<Vec<i32>> {
    let mut values = vec![Vec::new(); number_of_alleles];
    for best in best_alleles {
        if let Some(v) = value(read_of(likelihoods, best)) {
            values[best.allele.expect("informative evidence has a best allele")].push(v);
        }
    }
    values
}

/// Forward and reverse counts of the informative reads of each allele, "fwd,rev|fwd,rev|...", over the samples with
/// more than a couple of informative reads, given the counts of each sample
fn allele_specific_strand_bias(strand_counts: &[Vec<[i32; 2]>], number_of_alleles: usize) -> String {
    let mut table = vec![[0i32; 2]; number_of_alleles];
    for sample_table in strand_counts {
        if sample_table.iter().flatten().sum::<i32>() > AS_STRAND_BIAS_MIN_COUNT {
            for (counts, sample_counts) in table.iter_mut().zip(sample_table) {
                counts[0] += sample_counts[0];
                counts[1] += sample_counts[1];
            }
        }
    }
    table.iter().map(|[forward, reverse]| format!("{forward},{reverse}")).collect::<Vec<_>>().join("|")
}

/// The quality of a read's base at a reference position, if the read has a base there
pub(crate) fn base_quality_at(read: &Read, position: i64) -> Option<u8> {
    if position < read.start || read.end() < position {
        return None;
    }
    let (index, op) = read.read_index_at(position)?;
    op.consumes_read().then(|| read.quals[index])
}

/// The distance of a variant's start from the nearer end of a read, counting clipped bases
pub(crate) fn read_position(read: &Read, call: &VariantCall) -> Option<i32> {
    if call.start < read.start || read.end() < call.start {
        return None;
    }
    // a read starting with an insertion right after the variant's end is at position zero
    let first_unclipped = read.cigar.elements().iter().map(|e| e.op).find(|op| !op.is_clipping());
    if read.start == call.end() + 1 && first_unclipped == Some(CigarOp::I) {
        return Some(0);
    }
    let (offset, _) = read.read_index_at(call.start)?;
    let hard_clip = |element: Option<&crate::read::cigar::CigarElement>| {
        element.filter(|e| e.op == CigarOp::H).map_or(0, |e| e.len)
    };
    let left = hard_clip(read.cigar.first()) + offset;
    let right = read.len() - 1 - offset + hard_clip(read.cigar.last());
    Some(left.min(right) as i32)
}

/// The median, rounded half up, of a non-empty list
fn median(values: &[i32]) -> Option<i32> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    let middle =
        if n % 2 == 1 { sorted[n / 2] as f64 } else { (sorted[n / 2 - 1] as f64 + sorted[n / 2] as f64) / 2.0 };
    Some((middle + 0.5).floor() as i32)
}

/// For an indel call, the number of repeats of a repeat unit in each allele followed by the reference after the call,
/// and the unit, if every alt allele is a tandem expansion or contraction of the context
fn tandem_repeats(call: &VariantCall, reference: &[u8], reference_window: Interval) -> Option<(Vec<i32>, Vec<u8>)> {
    let alts = call.alt_alleles();
    if alts.iter().any(|alt| alt.len() == call.reference().len()) {
        return None; // only indel calls have tandem repeats
    }
    let remaining = reference.get((call.start + 1 - reference_window.start) as usize..)?;
    let mut lengths = Vec::new();
    let mut unit = Vec::new();
    for alt in alts {
        let (alt_unit, counts) = indel_repeat_counts(call.reference(), alt, remaining);
        if counts.contains(&0) {
            return None;
        }
        if lengths.is_empty() {
            lengths.push(counts[0] as i32);
        }
        lengths.push(counts[1] as i32);
        unit = alt_unit;
    }
    Some((lengths, unit))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn medians_round_half_up() {
        assert_eq!(median(&[]), None);
        assert_eq!(median(&[3, 1, 2]), Some(2));
        assert_eq!(median(&[10, 11]), Some(11));
        assert_eq!(median(&[10, 12, 30, 1]), Some(11));
    }
}
