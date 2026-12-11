//! The choice of haplotypes, as an allele per site, that covers the alleles of a region's sites and the patterns of
//! alleles that its fragments carry.
//!
//! A pattern has, per site, the bit mask of the alleles its fragment is consistent with, or 0 where the fragment is
//! uninformative.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use rustc_hash::FxHashMap;

/// Haplotypes as an allele per site, and the number of fragments that support each
#[derive(Debug, PartialEq)]
pub struct Cover {
    pub alleles: Vec<Vec<usize>>,
    pub supports: Vec<usize>,
}

/// Choose haplotypes so that every recurring pattern is consistent with one and every allele is on one.  The most
/// frequent patterns seed haplotypes first; a pattern merges into the compatible haplotype it overlaps most, unless that
/// would pin a site of the haplotype to a minority allele, in which case a pattern seen in at least `min_support`
/// fragments branches into a new haplotype.  Sites no pattern decides take their most frequent allele.
///
/// `allele_counts` has the number of alleles of each site, and `counts` the number of fragments with each pattern.
/// The haplotypes come sorted by decreasing support, then by their alleles, so the reference first among ties.
pub fn cover(min_support: usize, allele_counts: &[usize], patterns: &[Vec<u64>], counts: &[usize]) -> Cover {
    let n_sites = allele_counts.len();
    // per site, the alleles of fragments that determine it, by decreasing count, ties to the lower allele
    let most_common: Vec<Vec<usize>> = (0..n_sites)
        .map(|site| {
            let mut frequencies: BTreeMap<usize, usize> = BTreeMap::new();
            for (pattern, &count) in patterns.iter().zip(counts) {
                if let Some(allele) = single_allele(pattern[site]) {
                    *frequencies.entry(allele).or_default() += count;
                }
            }
            let mut alleles: Vec<(usize, usize)> = frequencies.into_iter().collect();
            alleles.sort_by_key(|&(allele, count)| (Reverse(count), allele));
            alleles.into_iter().map(|(allele, _)| allele).collect()
        })
        .collect();
    let majority: Vec<usize> = most_common.iter().map(|alleles| alleles.first().copied().unwrap_or(0)).collect();

    // patterns by decreasing count, then by decreasing number of determined sites, then in a fixed order
    let mut ordered: Vec<usize> = (0..patterns.len()).collect();
    let keys: Vec<(Reverse<usize>, Reverse<usize>, String)> = patterns
        .iter()
        .zip(counts)
        .map(|(pattern, &count)| {
            let determined = pattern.iter().filter(|&&mask| single_allele(mask).is_some()).count();
            (Reverse(count), Reverse(determined), representation(pattern))
        })
        .collect();
    ordered.sort_by(|&a, &b| keys[a].cmp(&keys[b]));

    let mut haplotypes: Vec<Vec<u64>> = Vec::new();
    let mut supports: Vec<usize> = Vec::new();
    for &p in &ordered {
        let pattern = &patterns[p];
        // the compatible haplotype the pattern overlaps most, the more supported among ties
        let mut best: Option<(usize, usize, usize)> = None;
        for (h, haplotype) in haplotypes.iter().enumerate() {
            if !compatible(haplotype, pattern) {
                continue;
            }
            let overlap = haplotype.iter().zip(pattern).filter(|&(&a, &b)| a != 0 && b != 0).count();
            if best.is_none_or(|(_, best_overlap, best_support)| {
                overlap > best_overlap || (overlap == best_overlap && supports[h] > best_support)
            }) {
                best = Some((h, overlap, supports[h]));
            }
        }
        match best {
            Some((h, _, _)) if !introduces_minority(&haplotypes[h], pattern, &majority) => {
                haplotypes[h] = merge(&haplotypes[h], pattern);
                supports[h] += counts[p];
            }
            Some((h, _, _)) if counts[p] >= min_support => {
                haplotypes.push(merge(&haplotypes[h], pattern));
                supports.push(counts[p]);
            }
            None if counts[p] >= min_support => {
                haplotypes.push(pattern.clone());
                supports.push(counts[p]);
            }
            _ => {}
        }
    }

    let mut finals: FxHashMap<Vec<usize>, usize> = FxHashMap::default();
    for (haplotype, &support) in haplotypes.iter().zip(&supports) {
        *finals.entry(finalize(haplotype, allele_counts, &most_common)).or_default() += support;
    }
    finals.entry(vec![0; n_sites]).or_default();
    // every allele must be on some haplotype: merge the patterns that determine it, and complete the rest
    for (site, &allele_count) in allele_counts.iter().enumerate() {
        for allele in 0..allele_count {
            if finals.keys().any(|choice| choice[site] == allele) {
                continue;
            }
            let mut haplotype = vec![0u64; n_sites];
            haplotype[site] = 1 << allele;
            let mut support = 0;
            for &p in &ordered {
                if patterns[p][site] == 1 << allele && compatible(&haplotype, &patterns[p]) {
                    haplotype = merge(&haplotype, &patterns[p]);
                    support += counts[p];
                }
            }
            let mut choice = finalize(&haplotype, allele_counts, &most_common);
            choice[site] = allele;
            *finals.entry(choice).or_default() += support;
        }
    }

    let mut entries: Vec<(Vec<usize>, usize)> = finals.into_iter().collect();
    entries.sort_by(|(a, a_support), (b, b_support)| b_support.cmp(a_support).then_with(|| a.cmp(b)));
    let (alleles, supports) = entries.into_iter().unzip();
    Cover { alleles, supports }
}

/// The mask of all of a site's alleles
pub fn all_alleles(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1 << n) - 1 }
}

/// The allele of a mask with exactly one
fn single_allele(mask: u64) -> Option<usize> {
    (mask.count_ones() == 1).then(|| mask.trailing_zeros() as usize)
}

/// Does no site of the haplotype exclude the pattern's alleles there?
fn compatible(haplotype: &[u64], pattern: &[u64]) -> bool {
    haplotype.iter().zip(pattern).all(|(&a, &b)| a == 0 || b == 0 || a & b != 0)
}

/// The haplotype narrowed to the pattern's alleles at the sites both determine, and either's elsewhere
fn merge(haplotype: &[u64], pattern: &[u64]) -> Vec<u64> {
    haplotype
        .iter()
        .zip(pattern)
        .map(|(&a, &b)| match (a, b) {
            (0, b) => b,
            (a, 0) => a,
            (a, b) => a & b,
        })
        .collect()
}

/// Would merging the pattern into the haplotype newly pin one of its sites to alleles excluding the site's majority
/// allele?
fn introduces_minority(haplotype: &[u64], pattern: &[u64], majority: &[usize]) -> bool {
    haplotype
        .iter()
        .zip(pattern)
        .zip(majority)
        .any(|((&a, &b), &majority)| b != 0 && (a == 0 || a & !b != 0) && b & (1 << majority) == 0)
}

/// An allele for every site of a partially determined haplotype: the determined allele, or else the site's most
/// frequent allele among those allowed.  Fragments that would pin an open site to a minority allele have made their own
/// haplotype instead (see [`cover`]), and fragments that reach only that site carry no phase, so neither decides it.
fn finalize(haplotype: &[u64], allele_counts: &[usize], most_common: &[Vec<usize>]) -> Vec<usize> {
    haplotype
        .iter()
        .enumerate()
        .map(|(site, &mask)| {
            single_allele(mask).unwrap_or_else(|| {
                let options = if mask != 0 { mask } else { all_alleles(allele_counts[site]) };
                most_common[site]
                    .iter()
                    .copied()
                    .find(|&allele| options & (1 << allele) != 0)
                    .unwrap_or(options.trailing_zeros() as usize)
            })
        })
        .collect()
}

/// A pattern as text, such as `(None, frozenset({0, 2}))`, which orders patterns that tie on everything else.  The
/// GATK implementation, which inherited it from the Python prototype, orders them the same way.
fn representation(pattern: &[u64]) -> String {
    let sites: Vec<String> = pattern
        .iter()
        .map(|&mask| {
            if mask == 0 {
                "None".to_string()
            } else {
                let alleles: Vec<String> = (0..64).filter(|a| mask & (1 << a) != 0).map(|a| a.to_string()).collect();
                format!("frozenset({{{}}})", alleles.join(", "))
            }
        })
        .collect();
    format!("({}{})", sites.join(", "), if pattern.len() == 1 { "," } else { "" })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two sites: a germline het at site 1 and a recurrent error, allele 1 at site 2, in 2 fragments that reach only
    /// site 2.  The error branches off the alt haplotype, whose fragments never reach site 2; that open site must take
    /// the majority allele 0, or the germline haplotype (1, 0) would be lost.
    #[test]
    fn open_sites_take_the_majority_allele() {
        let patterns = [vec![1, 1], vec![2, 0], vec![0, 2]];
        let cover = cover(2, &[2, 2], &patterns, &[40, 30, 2]);
        assert_eq!(cover.alleles, vec![vec![0, 0], vec![1, 0], vec![1, 1]]);
        assert_eq!(cover.supports, vec![40, 30, 2]);
    }

    #[test]
    fn every_allele_is_on_a_haplotype() {
        // allele 2 of the only site is never determined by a fragment, so a haplotype of its own carries it
        let cover = cover(2, &[3], &[vec![1], vec![2]], &[10, 5]);
        assert_eq!(cover.alleles, vec![vec![0], vec![1], vec![2]]);
        assert_eq!(cover.supports, vec![10, 5, 0]);
    }

    #[test]
    fn representations() {
        assert_eq!(representation(&[0, 0b101]), "(None, frozenset({0, 2}))");
        assert_eq!(representation(&[2]), "(frozenset({1}),)");
    }
}
