//! The likelihoods of each sample's evidence (reads or fragments) given each allele (haplotypes, or the alleles of a
//! variant), as GATK's AlleleLikelihoods holds them.

use crate::haplotype::Haplotype;
use crate::utils::math::log10_to_log;

/// Evidence whose best allele's likelihood beats the second best's by more than this, in log10 units, is informative
const LOG10_INFORMATIVE_THRESHOLD: f64 = 0.2;

/// Something that likelihoods can be of, which may be the reference
pub trait Allele {
    fn is_reference(&self) -> bool;
}

impl Allele for Haplotype {
    fn is_reference(&self) -> bool {
        self.is_reference
    }
}

/// The best allele for a unit of evidence, by index, and how much better it is than the second best
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BestAllele {
    pub sample: usize,
    pub evidence: usize,
    /// the best allele, or `None` if there are no alleles to choose from
    pub allele: Option<usize>,
    /// the difference between the best and second-best likelihoods
    pub confidence: f64,
}

impl BestAllele {
    pub fn is_informative(&self) -> bool {
        self.confidence > LOG10_INFORMATIVE_THRESHOLD
    }
}

/// The log likelihoods, base 10 unless switched to natural logs, of each sample's evidence given each allele
#[derive(Clone, Debug)]
pub struct AlleleLikelihoods<E, A> {
    alleles: Vec<A>,
    /// the evidence of each sample
    evidence: Vec<Vec<E>>,
    /// the likelihoods of each sample's evidence, allele by allele: given allele `a`, that of evidence `e` is at
    /// `a * evidence_count + e`
    values: Vec<Vec<f64>>,
    is_natural_log: bool,
}

impl<E, A: Allele> AlleleLikelihoods<E, A> {
    /// Likelihoods of zero for every sample's evidence given every allele
    pub fn new(alleles: Vec<A>, evidence: Vec<Vec<E>>) -> Self {
        let values = evidence.iter().map(|sample_evidence| vec![0.0; alleles.len() * sample_evidence.len()]).collect();
        Self { alleles, evidence, values, is_natural_log: false }
    }

    pub fn number_of_samples(&self) -> usize {
        self.evidence.len()
    }

    pub fn number_of_alleles(&self) -> usize {
        self.alleles.len()
    }

    pub fn alleles(&self) -> &[A] {
        &self.alleles
    }

    /// The alleles, to modify in ways that don't change which allele each is, such as computing their events
    pub fn alleles_mut(&mut self) -> &mut [A] {
        &mut self.alleles
    }

    pub fn evidence(&self, sample: usize) -> &[E] {
        &self.evidence[sample]
    }

    /// The evidence of a sample, to replace in place, for example with realigned reads
    pub fn evidence_mut(&mut self, sample: usize) -> &mut [E] {
        &mut self.evidence[sample]
    }

    pub fn evidence_count(&self, sample: usize) -> usize {
        self.evidence[sample].len()
    }

    pub fn total_evidence_count(&self) -> usize {
        self.evidence.iter().map(Vec::len).sum()
    }

    pub fn is_natural_log(&self) -> bool {
        self.is_natural_log
    }

    /// The likelihood of a sample's evidence given an allele
    #[cfg(test)]
    pub fn get(&self, sample: usize, allele: usize, evidence: usize) -> f64 {
        self.allele_values(sample, allele)[evidence]
    }

    #[cfg(test)]
    pub fn set(&mut self, sample: usize, allele: usize, evidence: usize, value: f64) {
        self.allele_values_mut(sample, allele)[evidence] = value;
    }

    /// The likelihoods of each of a sample's units of evidence given an allele
    pub fn allele_values(&self, sample: usize, allele: usize) -> &[f64] {
        let count = self.evidence_count(sample);
        &self.values[sample][allele * count..(allele + 1) * count]
    }

    /// The likelihoods of each of a sample's units of evidence given an allele, to fill in
    pub fn allele_values_mut(&mut self, sample: usize, allele: usize) -> &mut [f64] {
        let count = self.evidence_count(sample);
        &mut self.values[sample][allele * count..(allele + 1) * count]
    }

    pub fn switch_to_natural_log(&mut self) {
        assert!(!self.is_natural_log, "the likelihoods are already natural logs");
        self.values.iter_mut().flatten().for_each(|value| *value = log10_to_log(*value));
        self.is_natural_log = true;
    }

    fn informative_threshold(&self) -> f64 {
        if self.is_natural_log { log10_to_log(LOG10_INFORMATIVE_THRESHOLD) } else { LOG10_INFORMATIVE_THRESHOLD }
    }

    /// Raise each unit of evidence's likelihoods to at least `cap` (a negative number) below its best likelihood, where
    /// the best may be the reference allele's only if `best_can_be_reference`
    pub fn normalize_likelihoods(&mut self, cap: f64, best_can_be_reference: bool) {
        assert!(cap < 0.0, "the likelihood cap must be negative");
        if cap == f64::NEG_INFINITY || self.alleles.len() <= 1 {
            return;
        }
        let excluded = if best_can_be_reference { None } else { self.alleles.iter().position(Allele::is_reference) };
        for sample in 0..self.number_of_samples() {
            let mut floors = self.maximum_likelihoods(sample, excluded);
            floors.iter_mut().for_each(|floor| *floor += cap);
            // each allele's row of likelihoods lines up with the floors
            for (value, &floor) in self.values[sample].iter_mut().zip(floors.iter().cycle()) {
                *value = value.max(floor);
            }
        }
    }

    /// The highest likelihood of each of a sample's units of evidence given any allele but an excluded one
    fn maximum_likelihoods(&self, sample: usize, excluded: Option<usize>) -> Vec<f64> {
        let mut maxima = vec![f64::NEG_INFINITY; self.evidence_count(sample)];
        for allele in (0..self.alleles.len()).filter(|&allele| Some(allele) != excluded) {
            for (maximum, &value) in maxima.iter_mut().zip(self.allele_values(sample, allele)) {
                *maximum = maximum.max(value);
            }
        }
        maxima
    }

    /// The best allele for each unit of evidence of each sample, where ties within the informative threshold of the best
    /// likelihood go to the allele with the highest priority
    pub fn best_alleles_breaking_ties(&self, priority: impl Fn(&A) -> f64) -> Vec<BestAllele> {
        let priorities: Vec<f64> = self.alleles.iter().map(priority).collect();
        (0..self.number_of_samples())
            .flat_map(|sample| (0..self.evidence_count(sample)).map(move |evidence| (sample, evidence)))
            .map(|(sample, evidence)| self.best_allele(sample, evidence, &priorities))
            .collect()
    }

    /// The best allele for each unit of evidence of each sample, with ties going to the reference
    pub fn best_alleles(&self) -> Vec<BestAllele> {
        self.best_alleles_breaking_ties(|allele| if allele.is_reference() { 1.0 } else { 0.0 })
    }

    /// The best allele for a unit of evidence, with ties within the informative threshold broken by priority
    fn best_allele(&self, sample: usize, evidence: usize, priorities: &[f64]) -> BestAllele {
        if self.alleles.is_empty() {
            return BestAllele { sample, evidence, allele: None, confidence: 0.0 };
        }
        let count = self.evidence_count(sample);
        let likelihood = |allele: usize| self.values[sample][allele * count + evidence];
        let (mut best, mut second_best) = (0, 0);
        let (mut best_likelihood, mut second_best_likelihood) = (likelihood(0), f64::NEG_INFINITY);
        for allele in 1..self.alleles.len() {
            let value = likelihood(allele);
            if value > best_likelihood {
                (second_best, second_best_likelihood) = (best, best_likelihood);
                (best, best_likelihood) = (allele, value);
            } else if value > second_best_likelihood {
                (second_best, second_best_likelihood) = (allele, value);
            }
        }

        let threshold = self.informative_threshold();
        if best_likelihood - second_best_likelihood < threshold {
            let (mut best_priority, mut second_best_priority) = (priorities[best], priorities[second_best]);
            for (allele, &priority) in priorities.iter().enumerate() {
                if allele == best || best_likelihood - likelihood(allele) > threshold {
                    continue;
                }
                if priority > best_priority {
                    (second_best, second_best_priority) = (best, best_priority);
                    (best, best_priority) = (allele, priority);
                } else if priority > second_best_priority {
                    (second_best, second_best_priority) = (allele, priority);
                }
            }
        }

        let best_likelihood = likelihood(best);
        let second_best_likelihood = if second_best != best { likelihood(second_best) } else { f64::NEG_INFINITY };
        let confidence =
            if best_likelihood == second_best_likelihood { 0.0 } else { best_likelihood - second_best_likelihood };
        BestAllele { sample, evidence, allele: Some(best), confidence }
    }

    /// Keep only the evidence that satisfies a predicate
    #[cfg(test)]
    pub fn retain_evidence(&mut self, mut keep: impl FnMut(&E) -> bool) {
        for sample in 0..self.number_of_samples() {
            let is_removed: Vec<bool> = self.evidence[sample].iter().map(|unit| !keep(unit)).collect();
            self.remove_evidence(sample, &is_removed);
        }
    }

    /// Remove the evidence whose best likelihood is below a minimum, which depends on the evidence, returning each
    /// sample's removed evidence
    pub fn filter_poorly_modeled_evidence(&mut self, min_true_likelihood: impl Fn(&E) -> f64) -> Vec<Vec<E>> {
        assert!(!self.alleles.is_empty(), "filtering evidence requires alleles");
        (0..self.number_of_samples())
            .map(|sample| {
                let maxima = self.maximum_likelihoods(sample, None);
                let is_removed: Vec<bool> = self.evidence[sample]
                    .iter()
                    .zip(&maxima)
                    .map(|(unit, &maximum)| maximum < min_true_likelihood(unit))
                    .collect();
                self.remove_evidence(sample, &is_removed)
            })
            .collect()
    }

    /// Remove the units of a sample's evidence that are flagged, returning them
    fn remove_evidence(&mut self, sample: usize, is_removed: &[bool]) -> Vec<E> {
        if !is_removed.contains(&true) {
            return Vec::new();
        }
        // each allele's row of likelihoods lines up with the flags
        let mut is_removed_value = is_removed.iter().cycle();
        self.values[sample].retain(|_| is_removed_value.next() == Some(&false));
        let (mut kept, mut removed) = (Vec::new(), Vec::new());
        for (unit, &is_removed) in std::mem::take(&mut self.evidence[sample]).into_iter().zip(is_removed) {
            if is_removed { removed.push(unit) } else { kept.push(unit) }
        }
        self.evidence[sample] = kept;
        removed
    }
}

impl<E: Clone, A: Allele> AlleleLikelihoods<E, A> {
    /// Likelihoods of new alleles, each of which corresponds to some of the old ones, whose maximum likelihood it gets
    pub fn marginalize<B: Allele>(
        &self,
        new_alleles: Vec<B>,
        old_alleles_of_each: &[Vec<usize>],
    ) -> AlleleLikelihoods<E, B> {
        self.marginalize_retaining(new_alleles, old_alleles_of_each, |_| true)
    }

    /// Likelihoods of new alleles, as `marginalize` gives them, of only the evidence that satisfies a predicate
    pub fn marginalize_retaining<B: Allele>(
        &self,
        new_alleles: Vec<B>,
        old_alleles_of_each: &[Vec<usize>],
        mut keep: impl FnMut(&E) -> bool,
    ) -> AlleleLikelihoods<E, B> {
        assert_eq!(new_alleles.len(), old_alleles_of_each.len(), "each new allele needs its old alleles");
        let mut evidence = Vec::with_capacity(self.number_of_samples());
        let mut values = Vec::with_capacity(self.number_of_samples());
        for (sample, sample_evidence) in self.evidence.iter().enumerate() {
            let kept: Vec<usize> = (0..sample_evidence.len()).filter(|&e| keep(&sample_evidence[e])).collect();
            let mut sample_values = Vec::with_capacity(new_alleles.len() * kept.len());
            for old_alleles in old_alleles_of_each {
                let start = sample_values.len();
                sample_values.resize(start + kept.len(), f64::NEG_INFINITY);
                // folding in the old alleles one at a time takes each unit of evidence's maxima in the old alleles' order
                for &old in old_alleles {
                    let old_values = self.allele_values(sample, old);
                    for (maximum, &e) in sample_values[start..].iter_mut().zip(&kept) {
                        *maximum = maximum.max(old_values[e]);
                    }
                }
            }
            values.push(sample_values);
            evidence.push(kept.iter().map(|&e| sample_evidence[e].clone()).collect());
        }
        AlleleLikelihoods { alleles: new_alleles, evidence, values, is_natural_log: self.is_natural_log }
    }

    /// Likelihoods of groups of evidence with the same key, such as the reads of a fragment, whose likelihoods are the
    /// sums of their members' likelihoods.  Groups come in order of their first members.
    pub fn group_evidence<'a, K: Eq + std::hash::Hash, F>(
        &'a self,
        key: impl Fn(&'a E) -> K,
        gather: impl Fn(Vec<E>) -> F,
    ) -> AlleleLikelihoods<F, A>
    where
        A: Clone,
    {
        let mut evidence = Vec::with_capacity(self.number_of_samples());
        let mut values = Vec::with_capacity(self.number_of_samples());
        for sample in 0..self.number_of_samples() {
            let mut group_of_key = std::collections::HashMap::new();
            let mut groups: Vec<Vec<usize>> = Vec::new();
            for (index, unit) in self.evidence[sample].iter().enumerate() {
                let group = *group_of_key.entry(key(unit)).or_insert_with(|| {
                    groups.push(Vec::new());
                    groups.len() - 1
                });
                groups[group].push(index);
            }
            values.push(
                (0..self.alleles.len())
                    .map(|allele| self.allele_values(sample, allele))
                    .flat_map(|row| groups.iter().map(move |members| members.iter().map(|&m| row[m]).sum::<f64>()))
                    .collect(),
            );
            evidence.push(
                groups
                    .iter()
                    .map(|members| gather(members.iter().map(|&m| self.evidence[sample][m].clone()).collect()))
                    .collect(),
            );
        }
        AlleleLikelihoods { alleles: self.alleles.clone(), evidence, values, is_natural_log: self.is_natural_log }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    struct TestAllele(&'static str, bool);

    impl Allele for TestAllele {
        fn is_reference(&self) -> bool {
            self.1
        }
    }

    /// one sample with three reads, likelihoods given a reference and two alts
    fn likelihoods() -> AlleleLikelihoods<&'static str, TestAllele> {
        let alleles = vec![TestAllele("ref", true), TestAllele("alt1", false), TestAllele("alt2", false)];
        let mut likelihoods = AlleleLikelihoods::new(alleles, vec![vec!["r0", "r1", "r2"]]);
        for (allele, values) in [[-1.0, -5.0, -3.0], [-4.0, -1.0, -3.1], [-6.0, -6.0, -9.0]].iter().enumerate() {
            likelihoods.allele_values_mut(0, allele).copy_from_slice(values);
        }
        likelihoods
    }

    #[test]
    fn best_alleles() {
        let best = likelihoods().best_alleles();
        assert_eq!(best.iter().map(|b| b.allele).collect::<Vec<_>>(), vec![Some(0), Some(1), Some(0)]);
        assert!((best[0].confidence - 3.0).abs() < 1e-12);
        // r2's reference and alt1 likelihoods differ by less than the threshold, so it's uninformative
        assert!(best[0].is_informative() && !best[2].is_informative());
        // breaking ties in favor of alt1 instead
        let best = likelihoods().best_alleles_breaking_ties(|allele| if allele.0 == "alt1" { 1.0 } else { 0.0 });
        assert_eq!(best[2].allele, Some(1));
    }

    #[test]
    fn normalizing_caps_the_worst_likelihoods() {
        let mut l = likelihoods();
        l.normalize_likelihoods(-2.0, true);
        assert_eq!(l.allele_values(0, 2), &[-3.0, -3.0, -5.0]);
        assert_eq!(l.allele_values(0, 0), &[-1.0, -3.0, -3.0]);
        // from the best non-reference likelihoods instead
        let mut l = likelihoods();
        l.normalize_likelihoods(-2.0, false);
        assert_eq!(l.allele_values(0, 2), &[-6.0, -3.0, -3.1 - 2.0]);
        assert_eq!(l.allele_values(0, 0), &[-1.0, -3.0, -3.0]);
    }

    #[test]
    fn marginalizing_takes_maxima() {
        let marginal =
            likelihoods().marginalize(vec![TestAllele("ref", true), TestAllele("alt", false)], &[vec![0], vec![1, 2]]);
        assert_eq!(marginal.allele_values(0, 1), &[-4.0, -1.0, -3.1]);
        assert_eq!(marginal.evidence(0), &["r0", "r1", "r2"]);
    }

    #[test]
    fn marginalizing_some_evidence_matches_marginalizing_and_then_retaining() {
        // two samples, with old alleles out of order and an allele without old alleles
        let alleles = vec![TestAllele("ref", true), TestAllele("alt1", false), TestAllele("alt2", false)];
        let mut l = AlleleLikelihoods::new(alleles, vec![vec!["r0", "r1", "r2"], vec!["n0", "n1"]]);
        for (allele, values) in [[-1.0, -5.0, -3.0], [-4.0, -1.0, -3.1], [-6.0, -6.0, -9.0]].iter().enumerate() {
            l.allele_values_mut(0, allele).copy_from_slice(values);
            l.allele_values_mut(1, allele).copy_from_slice(&values[1..]);
        }
        l.switch_to_natural_log();
        let new_alleles = || vec![TestAllele("ref", true), TestAllele("alt", false), TestAllele("none", false)];
        let old_alleles_of_each = [vec![0], vec![2, 1], vec![]];
        let keep = |read: &&str| *read != "r1" && *read != "n0";
        let mut expected = l.marginalize(new_alleles(), &old_alleles_of_each);
        expected.retain_evidence(keep);
        let marginal = l.marginalize_retaining(new_alleles(), &old_alleles_of_each, keep);
        for sample in 0..2 {
            assert_eq!(marginal.evidence(sample), expected.evidence(sample));
            for allele in 0..3 {
                assert_eq!(marginal.allele_values(sample, allele), expected.allele_values(sample, allele));
            }
        }
        assert_eq!(marginal.evidence(0), &["r0", "r2"]);
        assert_eq!(marginal.allele_values(0, 1), &[l.get(0, 1, 0), l.get(0, 1, 2)]);
        assert_eq!(marginal.allele_values(1, 2), &[f64::NEG_INFINITY]);
        assert!(marginal.is_natural_log());
    }

    #[test]
    fn marginalizing_twice_matches_marginalizing_once() {
        let mut l = likelihoods();
        l.set(0, 2, 1, f64::NEG_INFINITY);
        let site_alleles = vec![TestAllele("alt", false), TestAllele("ref", true), TestAllele("none", false)];
        let site = l.marginalize(site_alleles, &[vec![2, 1], vec![0], vec![]]);
        let emitted = || vec![TestAllele("ref", true), TestAllele("alt", false)];
        let twice = site.marginalize(emitted(), &[vec![1], vec![0]]);
        let once = l.marginalize(emitted(), &[vec![0], vec![2, 1]]);
        let bits = |values: &[f64]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        for allele in 0..2 {
            assert_eq!(bits(twice.allele_values(0, allele)), bits(once.allele_values(0, allele)));
        }
    }

    #[test]
    fn filtering_and_retaining_evidence() {
        let mut l = likelihoods();
        assert_eq!(l.filter_poorly_modeled_evidence(|_| -2.5), vec![vec!["r2"]]);
        assert_eq!(l.evidence(0), &["r0", "r1"]);
        assert_eq!(l.allele_values(0, 1), &[-4.0, -1.0]);
        l.retain_evidence(|read| *read != "r0");
        assert_eq!(l.evidence(0), &["r1"]);
        assert_eq!(l.allele_values(0, 0), &[-5.0]);
    }

    #[test]
    fn grouping_sums_likelihoods() {
        let grouped = likelihoods().group_evidence(|read| *read == "r2", |reads| reads.len());
        assert_eq!(grouped.evidence(0), &[2, 1]);
        assert_eq!(grouped.allele_values(0, 0), &[-6.0, -3.0]);
    }

    #[test]
    fn natural_logs() {
        let mut l = likelihoods();
        l.switch_to_natural_log();
        assert!((l.get(0, 0, 0) - -10f64.ln()).abs() < 1e-12);
    }
}
