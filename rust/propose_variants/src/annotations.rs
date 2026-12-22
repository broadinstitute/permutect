//! Mutect2's standard annotations of calls, from the likelihoods of the reads and fragments given the call's alleles:
//! allele depths (AD, FAD), allele fractions (AF), depths (DP), read orientation counts (F1R2, F2R1) and tandem repeats
//! (STR, RU, RPA), and Permutect's: allele depths by strand (ADF, ADR) and of reads with an alignment on another contig
//! (ADOC).

use crate::genome::Interval;
use crate::genotyping::GenotypedCall;
use crate::likelihoods::allele_likelihoods::BestAllele;
use crate::read::Read;
use crate::read::cigar::CigarOp;
use crate::tandem_repeats::indel_repeat_counts;
use crate::variant::{Value, VariantCall};

/// Orientation counts only count fragments whose first read's base at the variant has at least this quality
const ORIENTATION_MINIMUM_BASE_QUALITY: u8 = 20;
const MAPPING_QUALITY_UNAVAILABLE: u8 = 255;

/// Add Mutect2's standard annotations to a call, given the reference bases of the region's padded span, which is
/// `reference_window`
pub fn annotate(genotyped: &mut GenotypedCall, reference: &[u8], reference_window: Interval) {
    let GenotypedCall {
        call, read_likelihoods: reads, strand_counts, other_contig_counts, fragment_likelihoods, ..
    } = genotyped;
    let number_of_alleles = call.alleles.len();

    // INFO annotations
    if reads.total_evidence_count() > 0 {
        call.info.insert("DP", Value::Integer(reads.total_evidence_count() as i32));
    }
    if let Some((repeats, unit)) = tandem_repeats(call, reference, reference_window) {
        call.info.insert("STR", Value::Flag);
        call.info.insert("RU", Value::String(String::from_utf8_lossy(&unit).into_owned()));
        call.info.insert("RPA", Value::Integers(repeats));
    }

    // FORMAT annotations
    let fragment_best = fragment_likelihoods.best_alleles();
    let sample_counts = strand_counts.iter().zip(other_contig_counts.iter());
    for ((sample, genotype), (counts, other_contig)) in call.genotypes.iter_mut().enumerate().zip(sample_counts) {
        let allele_depths: Vec<i32> = counts.iter().map(|[forward, reverse]| forward + reverse).collect();
        genotype.attributes.insert("DP", Value::Integer(allele_depths.iter().sum()));
        if let Some(fractions) = allele_fractions(&allele_depths) {
            genotype.attributes.insert("AF", Value::Floats(fractions));
        }
        genotype.attributes.insert("AD", Value::Integers(allele_depths));
        genotype.attributes.insert("ADF", Value::Integers(counts.iter().map(|[forward, _]| *forward).collect()));
        genotype.attributes.insert("ADR", Value::Integers(counts.iter().map(|[_, reverse]| *reverse).collect()));
        genotype.attributes.insert("ADOC", Value::Integers(other_contig.clone()));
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
    }
}

fn is_usable(read: &Read) -> bool {
    read.mapping_quality != 0 && read.mapping_quality != MAPPING_QUALITY_UNAVAILABLE
}

/// Each alt allele's share of the reads of all the alleles, given their depths (the ref allele's first), or None without
/// reads.  Mutect2's AF is the posterior mean of a somatic allele fraction; this is the reads' own share, which, unlike
/// AD, stays right for each alt when a multiallelic record is split (bcftools norm -m -any keeps only the ref's and that
/// alt's depths in AD).
fn allele_fractions(allele_depths: &[i32]) -> Option<Vec<f64>> {
    let total: i32 = allele_depths.iter().sum();
    (total > 0).then(|| allele_depths[1..].iter().map(|&depth| f64::from(depth) / f64::from(total)).collect())
}

/// The number of units of evidence whose best allele is each allele
fn allele_counts<'a>(best_alleles: impl Iterator<Item = &'a BestAllele>, number_of_alleles: usize) -> Vec<i32> {
    let mut counts = vec![0; number_of_alleles];
    for best in best_alleles {
        counts[best.allele.expect("informative evidence has a best allele")] += 1;
    }
    counts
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
    let (offset, _) = read.read_index_at(call.start)?;
    let hard_clip = |element: Option<&crate::read::cigar::CigarElement>| {
        element.filter(|e| e.op == CigarOp::H).map_or(0, |e| e.len)
    };
    let left = hard_clip(read.cigar.first()) + offset;
    let right = read.len() - 1 - offset + hard_clip(read.cigar.last());
    Some(left.min(right) as i32)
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
    fn allele_fractions_count_every_alleles_reads() {
        // 10873 TC>CC,CT in NA19043's 1000 Genomes chrM: the minor allele beside the homoplasmy is 5 of 1,362 reads
        let fractions = allele_fractions(&[0, 1357, 5]).unwrap();
        assert!((fractions[0] - 1357.0 / 1362.0).abs() < 1e-12);
        assert!((fractions[1] - 5.0 / 1362.0).abs() < 1e-12);
        assert_eq!(allele_fractions(&[0, 0, 0]), None);
    }
}
