//! What Permutect derives from an alt allele and its reference context: the allele's STR info, and the ref and alt
//! haplotypes, the context with each allele in place.  Datasets give them in each record, so that preprocessing reads
//! them rather than deriving them in Python, which took a quarter of its parsing.  They must be exactly what Permutect's
//! Python reference implementation gives: get_str_info_array and get_ref_and_alt_sequences in
//! permutect/utils/allele_utils.py, as permutect.data.datum.gatk_variant_features calls them, on the context and the
//! alleles in upper case, trimmed on the right.  Tests in both languages check a shared table of cases,
//! integration-tests/allele-contexts.tsv, and the records of the integration tests' datasets.

use super::featurize::CONTEXT_LENGTH;

/// The index of the call's start in the reference context
const MIDDLE: usize = CONTEXT_LENGTH / 2;

/// A haplotype has a gap where the other allele has bases it lacks: the deleted bases of a deletion's alt haplotype, and
/// the inserted bases of an insertion's ref haplotype.  Python encodes it as 4.
pub const GAP: u8 = b'-';

/// An alt allele's STR info and haplotypes
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlleleContext {
    /// the insertion length, the deletion length, the length of the repeat unit, the number of units in the inserted
    /// or deleted bases (1 for a substitution, whose unit is its alt allele), and the repeats of the unit in the
    /// reference just before and just after the variant
    pub str_info: [usize; 6],
    /// the reference context, but for an insertion, whose inserted bases are gaps in it
    pub ref_haplotype: [u8; CONTEXT_LENGTH],
    /// the reference context with the alt allele in place of the ref allele, cut to the context's length
    pub alt_haplotype: [u8; CONTEXT_LENGTH],
}

impl AlleleContext {
    /// The STR info and haplotypes of an alt allele of a call whose reference context is `context`
    pub fn new(context: &[u8; CONTEXT_LENGTH], ref_allele: &[u8], alt_allele: &[u8]) -> Self {
        let mut context = *context;
        context.make_ascii_uppercase();
        let (ref_allele, alt_allele) = (ref_allele.to_ascii_uppercase(), alt_allele.to_ascii_uppercase());
        let (ref_allele, alt_allele) = trim_on_right(&ref_allele, &alt_allele);
        let (ref_haplotype, alt_haplotype) = haplotypes(&context, ref_allele, alt_allele);
        Self { str_info: str_info(&context, ref_allele, alt_allele), ref_haplotype, alt_haplotype }
    }
}

/// The alleles without the bases they end with in common, keeping at least one base of each
fn trim_on_right<'a>(ref_allele: &'a [u8], alt_allele: &'a [u8]) -> (&'a [u8], &'a [u8]) {
    let (mut ref_end, mut alt_end) = (ref_allele.len(), alt_allele.len());
    while ref_end > 1 && alt_end > 1 && ref_allele[ref_end - 1] == alt_allele[alt_end - 1] {
        (ref_end, alt_end) = (ref_end - 1, alt_end - 1);
    }
    (&ref_allele[..ref_end], &alt_allele[..alt_end])
}

/// See [`AlleleContext::str_info`]
fn str_info(context: &[u8], ref_allele: &[u8], alt_allele: &[u8]) -> [usize; 6] {
    let insertion_length = alt_allele.len().saturating_sub(ref_allele.len());
    let deletion_length = ref_allele.len().saturating_sub(alt_allele.len());
    // an indel's inserted or deleted bases are those after its first, the anchor base, before which repeats are counted
    let (unit, num_units, anchor) = if ref_allele.len() == alt_allele.len() {
        (alt_allele, 1, 0)
    } else {
        let (unit, num_units) = repeat_unit(&(if insertion_length > 0 { alt_allele } else { ref_allele })[1..]);
        (unit, num_units, 1)
    };
    // repeats after the substituted or anchor base.  A deletion's deleted bases count among them.
    let after = context.get(MIDDLE + ref_allele.len().min(alt_allele.len())..).unwrap_or_default();
    let repeats_before = trailing_repeats(&context[..MIDDLE + anchor], unit);
    [insertion_length, deletion_length, unit.len(), num_units, repeats_before, leading_repeats(after, unit)]
}

/// The shortest unit of which bases are repeats, and the number of repeats, eg ATATAT -> (AT, 3), AAAAA -> (A, 5) and
/// ATGTG -> (ATGTG, 1)
fn repeat_unit(bases: &[u8]) -> (&[u8], usize) {
    (1..=bases.len())
        .filter(|length| bases.len().is_multiple_of(*length))
        .map(|length| &bases[..length])
        .find(|unit| bases.chunks(unit.len()).all(|chunk| chunk == *unit))
        .map_or((bases, 1), |unit| (unit, bases.len() / unit.len()))
}

/// How many times a unit repeats at the start of bases, eg ATATGGG, AT -> 2
fn leading_repeats(bases: &[u8], unit: &[u8]) -> usize {
    if unit.is_empty() {
        return 0;
    }
    bases.chunks_exact(unit.len()).take_while(|chunk| *chunk == unit).count()
}

/// How many times a unit repeats at the end of bases, eg ATATGGG, G -> 3
fn trailing_repeats(bases: &[u8], unit: &[u8]) -> usize {
    if unit.is_empty() {
        return 0;
    }
    bases.rchunks_exact(unit.len()).take_while(|chunk| *chunk == unit).count()
}

/// The ref and alt haplotypes: see [`AlleleContext`].  The alleles are cut to the context's flank, which a haplotype has
/// room for after the call's start.
fn haplotypes(
    context: &[u8; CONTEXT_LENGTH],
    ref_allele: &[u8],
    alt_allele: &[u8],
) -> ([u8; CONTEXT_LENGTH], [u8; CONTEXT_LENGTH]) {
    let ref_allele = &ref_allele[..ref_allele.len().min(MIDDLE)];
    let alt_allele = &alt_allele[..alt_allele.len().min(MIDDLE)];
    let (mut ref_haplotype, mut alt_haplotype) = (*context, *context);
    if ref_allele.len() >= alt_allele.len() {
        // a substitution or deletion: the alt allele, then gaps for the bases it lacks, in place of the ref allele.  The
        // ref haplotype is the context itself.
        let replaced = &mut alt_haplotype[MIDDLE..MIDDLE + ref_allele.len()];
        replaced.fill(GAP);
        replaced[..alt_allele.len()].copy_from_slice(alt_allele);
    } else {
        // an insertion: the context after the ref allele moves over for the inserted bases, which are gaps in the ref
        // haplotype, and its end is cut off
        let (ref_end, alt_end) = (MIDDLE + ref_allele.len(), MIDDLE + alt_allele.len());
        let after = &context[ref_end..CONTEXT_LENGTH - (alt_end - ref_end)];
        ref_haplotype[MIDDLE..ref_end].copy_from_slice(ref_allele);
        ref_haplotype[ref_end..alt_end].fill(GAP);
        ref_haplotype[alt_end..].copy_from_slice(after);
        alt_haplotype[MIDDLE..alt_end].copy_from_slice(alt_allele);
        alt_haplotype[alt_end..].copy_from_slice(after);
    }
    (ref_haplotype, alt_haplotype)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An allele's STR info and its haplotypes as text
    fn of(context: &str, ref_allele: &str, alt_allele: &str) -> ([usize; 6], String, String) {
        let context: [u8; CONTEXT_LENGTH] = context.as_bytes().try_into().unwrap();
        let allele = AlleleContext::new(&context, ref_allele.as_bytes(), alt_allele.as_bytes());
        let text = |haplotype: [u8; CONTEXT_LENGTH]| String::from_utf8(haplotype.to_vec()).unwrap();
        (allele.str_info, text(allele.ref_haplotype), text(allele.alt_haplotype))
    }

    // The expected values are those of the Python reference, gatk_variant_features, whose haplotypes encode A, C, G, T
    // and the gap as 0 to 4

    #[test]
    fn substitutions() {
        // an SNV's unit is its alt base, here repeated once after it and once before
        let context = "ACGTACGTAGCGTTTACGTAC";
        assert_eq!(of(context, "C", "G"), ([0, 0, 1, 1, 1, 1], context.into(), "ACGTACGTAGGGTTTACGTAC".into()));
        // an MNV, untrimmed: CGT>GAT is CG>GA
        assert_eq!(of(context, "CGT", "GAT"), ([0, 0, 2, 1, 0, 0], context.into(), "ACGTACGTAGGATTTACGTAC".into()));
    }

    #[test]
    fn deletions() {
        // a deletion of two Ts of four, whose unit T repeats four times after the anchor base, counting the deleted
        let context = "ACGTACGTAGCTTTTACGTAC";
        assert_eq!(of(context, "CTT", "C"), ([0, 2, 1, 2, 0, 4], context.into(), "ACGTACGTAGC--TTACGTAC".into()));
        // a deletion longer than the flank is cut to it in the alt haplotype
        let (info, _, alt) = of(context, "CTTTTACGTACGT", "C");
        assert_eq!((info, alt), ([0, 12, 12, 1, 0, 0], "ACGTACGTAGC---------C".into()));
    }

    #[test]
    fn insertions() {
        // the context moves over for the inserted AC, which repeats four times before the anchor base
        let context = "GGGACACACACTTTTTTTTTT";
        let ref_haplotype = "GGGACACACAC--TTTTTTTT";
        assert_eq!(of(context, "C", "CAC"), ([2, 0, 2, 1, 4, 0], ref_haplotype.into(), "GGGACACACACACTTTTTTTT".into()));
        // and here twice after it
        assert_eq!(of("TTTTTTTTTTCACACGGGGGG", "C", "CAC").0, [2, 0, 2, 1, 0, 2]);
        // an insertion longer than the flank is cut to it in both haplotypes
        let (info, ref_haplotype, alt_haplotype) = of("GGGGGGGGGGCTTTTTTTTTT", "C", "CAAAAAAAAAAAAA");
        assert_eq!(info, [13, 0, 1, 13, 0, 0]);
        assert_eq!((ref_haplotype, alt_haplotype), ("GGGGGGGGGGC---------T".into(), "GGGGGGGGGGCAAAAAAAAAT".into()));
    }

    #[test]
    fn lower_case_and_n() {
        // lower case is upper case, and N stays N, which Python encodes as T
        let context = "acgtacgtagcgtttacgtan";
        assert_eq!(of(context, "c", "g"), of(&context.to_uppercase(), "C", "G"));
        assert_eq!(of(context, "c", "g").2, "ACGTACGTAGGGTTTACGTAN");
    }

    /// A file of the integration tests, in the repository's root
    fn integration_test_file(name: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../integration-tests").join(name)
    }

    /// Check an allele's haplotypes line and STR info line, as Python gives them, of a case
    fn check(context: &str, alleles: (&str, &str), haplotypes: &str, str_info: &str, case: &str) {
        let (info, ref_haplotype, alt_haplotype) = of(context, alleles.0, alleles.1);
        let info: Vec<String> = info.iter().map(usize::to_string).collect();
        let actual = (format!("{ref_haplotype} {alt_haplotype}"), info.join(" "));
        assert_eq!(actual, (haplotypes.into(), str_info.into()), "{case}: {context} {}->{}", alleles.0, alleles.1);
    }

    #[test]
    fn shared_cases() {
        // the table of cases that Python's tests hold to the reference implementation
        let table = std::fs::read_to_string(integration_test_file("allele-contexts.tsv")).unwrap();
        let rows: Vec<Vec<&str>> =
            table.lines().filter(|line| !line.starts_with('#')).map(|line| line.split('\t').collect()).collect();
        assert!(rows.len() > 400);
        for row in rows {
            let [context, ref_allele, alt_allele, ref_haplotype, alt_haplotype, str_info, case] = row[..] else {
                panic!("{row:?} isn't a case");
            };
            check(context, (ref_allele, alt_allele), &format!("{ref_haplotype} {alt_haplotype}"), str_info, case);
        }
    }

    #[test]
    fn integration_test_datasets() {
        // every record of the datasets of the integration tests, which Python's tests also hold to the reference
        for name in ["hiseqx-NA12878-8000-data-plain-text.dataset", "seqc2-wes-chr20-plain-text.dataset"] {
            let text = std::fs::read_to_string(integration_test_file(name)).unwrap();
            let (mut lines, mut num_records) = (text.lines(), 0);
            while let Some(_label) = lines.next() {
                let record: Vec<&str> = lines.by_ref().take(6).collect();
                let [variant, context, haplotypes, str_info, _info, counts] = record[..] else {
                    panic!("{name} ends in a record");
                };
                let alleles = variant.split_once(',').and_then(|(_, alleles)| alleles.split_once("->")).unwrap();
                check(context, alleles, haplotypes, str_info, variant);
                // skip the reads, the original counts, and the tumor's and normal's sequencing error log likelihoods
                let num_reads: usize = counts.split(' ').map(|count| count.parse::<usize>().unwrap()).sum();
                lines.nth(num_reads + 2);
                num_records += 1;
            }
            assert!(num_records > 500, "{name} has {num_records} records");
        }
    }
}
