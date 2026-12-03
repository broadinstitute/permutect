//! Physical phasing of the calls of a region by the called haplotypes that carry their alt alleles: calls whose alt
//! alleles are always on the same haplotypes are in phase, and calls whose alt alleles are never on the same haplotype,
//! which between them cover every haplotype with a call, are in opposite phase.

use std::collections::BTreeSet;

use super::GenotypedCall;
use crate::haplotype::Haplotype;
use crate::variant::{SPANNING_DELETION, Value, VariantCall};

/// The phase of a call's alt allele within its phase group
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// "0|1"
    Zero1,
    /// "1|0"
    One0,
}

impl Phase {
    fn description(self) -> &'static str {
        match self {
            Phase::Zero1 => "0|1",
            Phase::One0 => "1|0",
        }
    }

    /// The position in a heterozygous genotype of the alt allele
    fn alt_allele_position(self) -> usize {
        match self {
            Phase::Zero1 => 1,
            Phase::One0 => 0,
        }
    }

    fn opposite(self) -> Phase {
        match self {
            Phase::Zero1 => Phase::One0,
            Phase::One0 => Phase::Zero1,
        }
    }
}

/// Phase calls, adding PID, PGT and PS to their genotypes, using the called haplotypes (indices into `haplotypes`)
pub fn phase_calls(calls: &mut [GenotypedCall], called_haplotypes: &BTreeSet<usize>, haplotypes: &[Haplotype]) {
    let haplotypes_of_calls: Vec<BTreeSet<usize>> =
        calls.iter().map(|call| haplotypes_with_alt(&call.call, called_haplotypes, haplotypes)).collect();
    let (phases, number_of_groups) = phase_set_mapping(&haplotypes_of_calls);
    for group in 0..number_of_groups {
        let members: Vec<(usize, Phase)> = phases
            .iter()
            .enumerate()
            .filter_map(|(n, phase)| phase.filter(|(g, _)| *g == group).map(|(_, phase)| (n, phase)))
            .collect();
        assert!(members.len() >= 2, "a phase group needs at least two calls");
        let first = &calls[members[0].0].call;
        let id = format!(
            "{}_{}_{}",
            first.start,
            String::from_utf8_lossy(first.reference()),
            String::from_utf8_lossy(&first.alleles[1])
        );
        let phase_set = first.start;
        for (member, phase) in members {
            phase_call(&mut calls[member].call, &id, phase, phase_set);
        }
    }
}

/// The called haplotypes that have a call's alt allele, if it has exactly one alt allele starting at its position
fn haplotypes_with_alt(
    call: &VariantCall,
    called_haplotypes: &BTreeSet<usize>,
    haplotypes: &[Haplotype],
) -> BTreeSet<usize> {
    let mut site_specific = call.alt_alleles().iter().filter(|alt| alt.as_slice() != SPANNING_DELETION);
    let (Some(alt), None) = (site_specific.next(), site_specific.next()) else {
        return BTreeSet::new();
    };
    called_haplotypes
        .iter()
        .copied()
        .filter(|&h| haplotypes[h].events().at(call.start).is_some_and(|event| event.alt_allele == *alt))
        .collect()
}

/// The phase group and phase of each call that can be phased, and the number of groups, or no groups if the calls can't
/// be phased consistently
fn phase_set_mapping(haplotypes_of_calls: &[BTreeSet<usize>]) -> (Vec<Option<(usize, Phase)>>, usize) {
    let n = haplotypes_of_calls.len();
    let total_haplotypes = haplotypes_of_calls.iter().flatten().collect::<BTreeSet<_>>().len();
    let mut mapping = vec![None; n];
    let mut groups = 0;
    for i in 0..n.saturating_sub(1) {
        let call_haplotypes = &haplotypes_of_calls[i];
        if call_haplotypes.is_empty() {
            continue;
        }
        // a call on every alt haplotype may phase with calls on some of them, which narrows which it can phase with
        let call_on_all = call_haplotypes.len() == total_haplotypes;
        let mut available = call_haplotypes.clone();
        for (j, comp_haplotypes) in haplotypes_of_calls.iter().enumerate().skip(i + 1) {
            if comp_haplotypes.is_empty() {
                continue;
            }
            let comp_on_all = comp_haplotypes.len() == total_haplotypes;
            let in_phase = if call_haplotypes == comp_haplotypes
                || (call_on_all && comp_haplotypes.is_subset(&available))
                || comp_on_all
            {
                true
            } else if call_haplotypes.len() + comp_haplotypes.len() == total_haplotypes
                && call_haplotypes.is_disjoint(comp_haplotypes)
            {
                false
            } else {
                continue;
            };
            let comp_phase = |call_phase: Phase| if in_phase { call_phase } else { call_phase.opposite() };
            match (mapping[i], mapping[j]) {
                // the comp being in a group already but not the call means an unphasable situation
                (None, Some(_)) => return (vec![None; n], 0),
                (None, None) => {
                    mapping[i] = Some((groups, Phase::Zero1));
                    mapping[j] = Some((groups, comp_phase(Phase::Zero1)));
                    if in_phase {
                        available.retain(|h| comp_haplotypes.contains(h));
                    }
                    groups += 1;
                }
                (Some((group, call_phase)), None) => mapping[j] = Some((group, comp_phase(call_phase))),
                (Some(_), Some(_)) => {}
            }
        }
    }
    (mapping, groups)
}

fn phase_call(call: &mut VariantCall, id: &str, phase: Phase, phase_set: i64) {
    let VariantCall { alleles, genotypes, .. } = call;
    for genotype in genotypes {
        let is_het = genotype.alleles.iter().any(|&allele| allele != genotype.alleles[0]);
        let phased_allele = genotype.alleles.get(phase.alt_allele_position()).map(|&allele| &alleles[allele]);
        let is_site_specific_alt =
            |allele: Option<&Vec<u8>>| allele.is_some_and(|a| a.as_slice() != SPANNING_DELETION && *a != alleles[0]);
        if is_het && !is_site_specific_alt(phased_allele) {
            genotype.alleles.reverse();
        }
        genotype.phased = true;
        genotype.attributes.insert("PID", Value::String(id.to_string()));
        genotype.attributes.insert("PGT", Value::String(phase.description().to_string()));
        genotype.attributes.insert("PS", Value::Integer(phase_set as i32));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sets(lists: &[&[usize]]) -> Vec<BTreeSet<usize>> {
        lists.iter().map(|list| list.iter().copied().collect()).collect()
    }

    #[test]
    fn calls_on_the_same_haplotypes_are_in_phase() {
        let mapping = phase_set_mapping(&sets(&[&[1, 2], &[1, 2], &[]]));
        assert_eq!(mapping, (vec![Some((0, Phase::Zero1)), Some((0, Phase::Zero1)), None], 1));
    }

    #[test]
    fn calls_on_complementary_haplotypes_are_in_opposite_phase() {
        let mapping = phase_set_mapping(&sets(&[&[1], &[2]]));
        assert_eq!(mapping, (vec![Some((0, Phase::Zero1)), Some((0, Phase::One0))], 1));
    }

    #[test]
    fn calls_sharing_some_haplotypes_are_not_phased() {
        assert_eq!(phase_set_mapping(&sets(&[&[1, 2], &[2, 3], &[1, 3]])), (vec![None; 3], 0));
    }
}
