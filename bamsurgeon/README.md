# Synthetic tumors

Two workflows that put known somatic SNVs and indels into the reads of a real BAM or CRAM, so that callers can be
evaluated on any sequencing data against an exact truth set:

| | `spike_in.wdl` (recommended) | `bam_surgeon.wdl` |
|---|---|---|
| Tool | `spike_in.py` (this folder) | bamsurgeon 1.4.1 with `bamsurgeon-1.4.1.patch` |
| SNVs | base changed in place; alignment, MAPQ and qualities unchanged | read pairs realigned one mutation at a time |
| Indels | reads rebuilt and realigned in one bwa run | read pairs realigned one mutation at a time |
| Mutant reads | molecules of one haplotype, with their duplicates | molecules of one haplotype (`--phase`) |
| Truth | every spiked site, with its realized ALT counts | sites with ≥ 2 ALT reads in Mutect2 force-calling; the rest are masked |

Both workflows draw the same sites for the same inputs and seed, and both write their output by replacing the edited
reads in the original file in one streaming pass. Every other record (supplementary alignments, unmapped reads,
chrM, decoys) is left as it was. The output is a CRAM by default.

## Sites

`spike_in.py make-sites` draws positions uniformly over `intervals`, weighted by length. Sites are at least 2 kb apart,
and no N lies within 60 bp of a site.
- **VAF:** log-uniform between `min_vaf` and `max_vaf` (0.03–0.5) by default; `uniform` and `beta` are also available.
- **SNV alleles:** uniform over the three other bases.
- **Indels:** half insertions, half deletions; length L has probability ∝ L⁻² up to 50 bp. Half of the insertions duplicate the
  following bases (tandem duplications); the rest are random sequence.
- **VCF representation:** left-aligned and trimmed.

`sites_used` (`sites.tsv`) can be passed back as `sites` to spike the same mutations into another sample.

## How the reads are edited

A heterozygous somatic mutation is present in a fraction of the DNA molecules, all from one haplotype. Every read of a
mutant molecule carries it, whatever its base quality, pairing or duplicate status. For each site:

1. **Grouping.** The read pairs covering the site are grouped into molecules: duplicates go with their original.
2. **Phasing.** Germline heterozygous SNPs within 1 kb are found from the reads themselves and phased into blocks. Each block gets
   a random mutant haplotype. A molecule on the mutant haplotype is mutant with probability 2·VAF, one on the other
   haplotype with probability max(0, 2·VAF − 1), and an unphased molecule with probability VAF.
3. **Minimum.** If that gives fewer than `min_alt_molecules` (2), more molecules are added, mutant haplotype first.

`spike_in.py` then edits the reads.
- **SNVs:** every record of a mutant molecule that covers the site gets the ALT base, whether the base is aligned or
  soft-clipped. The exception is a read whose base there was already a sequencing error, which keeps it. NM, MD and AS
  are updated. Nothing is realigned, so this works whatever aligner made the input.
- **Indels:** each read of a mutant molecule keeps its 5′ end and reads through the indel. It gains reference bases at its
  3′ end (deletions) or loses bases there (insertions), and every base keeps its own quality.
  - All mutant pairs are realigned in one `bwa mem` run, with the bwa version and options of the original alignment (from
    its `@PG` line). The index is ALT-aware, and fixed insert-size statistics (`-I`) are estimated from the input the
    way bwa estimates them.
  - Read groups, duplicate and QC-fail flags, OQ and other tags are restored. MC and MQ are recomputed, and alignment
    tags the input doesn't have (e.g. XS) are dropped.
  - Molecules that already have an indel within 20 bp of the site (stutter, or another haplotype) are not used.
- **Skipped sites:** sites with a germline variant within 5 bp, or a germline indel within 10 bp, are skipped, so every
  truth allele is a clean somatic event. Poorly mapped sites are skipped too, by CallableLoci's POOR_MAPPING_QUALITY
  rule: at least 10 reads, more than 10% of them with MAPQ ≤ 20. Mutect2 ignores reads below MAPQ 20, so spiked reads
  there would be mostly invisible to it, and the truth needs no CallableLoci mask for mappability.

`spike_extra_args` can add `--realign-snvs`: SNV molecules are then realigned like indel molecules instead of
edited in place, so that MAPQ and placement react to the new base.

## Haplotype mode (HLA genes)

In highly polymorphic genes such as the classical HLA genes, germline variants come every 10–30 bp. The 5 bp rule would
skip most sites there, the polymorphic exons above all, and the reads' own hets are a poor substitute for the sample's
known haplotypes. Given `germline_haplotypes`, the base sample's phased germline variants (a VCF with phased GTs, e.g.
from long reads; its first sample), and `haplotype_regions`, where that VCF is complete, sites inside the regions
are spiked differently:
- **Mutant haplotype:** one of the two haplotypes is chosen at random, and each molecule is assigned to the haplotype
  of at least 80% of its bases at the heterozygous SNVs. A molecule of the mutant haplotype is mutant with
  probability min(1, 2·VAF), the other haplotype's with probability max(0, 2·VAF − 1) (never at VAF ≤ 0.5, the
  default maximum), and an unassigned molecule (no het seen) with probability VAF. A molecule whose alleles conflict
  is never mutant: it is most likely a read of a paralog placed here (`site_stats`: `conflicting_molecules`).
- **Skipped sites:** only those where a germline variant of either haplotype overlaps the event (from its left-aligned
  anchor through its last reference base, or through the inserted length of an insertion), and indels with a germline
  indel of the mutant haplotype within 10 bp. Sites next to germline SNVs are kept, and so are poorly mapped sites:
  MAPQ is reported (`low_mapq`), not used to skip.
- **Indel reads** are extended with the mutant haplotype's bases instead of the reference's.
- **Truth:** INFO `HAP` is the mutant haplotype (1 or 2, in GT order) and `GERMLINE_50BP` lists its germline alleles
  within 50 bp, so a scorer can recognize the somatic allele merged with nearby germline alleles of its haplotype.
  `site_stats` adds the molecules of each haplotype.

Sites outside the regions are spiked as usual. The haplotypes must be expressible as variants against the reference:
a haplotype that maps to a different locus (e.g. a DR4 haplotype's DRB1, which maps to GRCh38's DRB5) can't be used.

`bam_surgeon.wdl` makes bamsurgeon do the same as far as it can:
- **Read extraction:** reads within 1 kb of the sites, plus their mates, are extracted once.
- **bwa realignment:** bamsurgeon runs bwa with the original alignment's version and options plus `-I` (environment
  variables added by the patch), using the ALT-aware index.
- **Read selection:** mutations go on reads of any base quality and pairing.
- **Deletion padding:** reverse reads are padded with reference bases at their 3′ end.
- **Phasing:** `--phase` puts each mutation on one haplotype.

What bamsurgeon still does differently:
- it realigns both mates of every read at the site, mutant or not;
- it drops new supplementary alignments;
- it leaves duplicates of mutant reads unmutated;
- it loses MC/MQ tags.

## Why not the old pipeline

The previous `bam_surgeon.wdl` (bamsurgeon 1.4.1 as released, bwa 0.7.12) produced truth sets that were not a fair
test. The figures below are from hiseqx NA24143, compared read by read with the original CRAM.
- **VAF:** the `somatic_allele_fraction` input was ignored. Randomsites' VAF column (0.25 + 0.25·Beta(2,2)) overrides it,
  so the "vaf25" and "vaf50" sets had the same VAFs (median 0.36) and nothing below 0.17.
- **Site placement:**
  - randomsites picks an interval uniformly rather than by length, so short intervals were heavily oversampled;
  - realignment without the `.alt` file left almost no truth in ALT-covered regions.
- **Realignment:** bwa estimated insert sizes from the few dozen pairs of each mutation and often failed.
  - Re-running bamsurgeon's realignment on unmutated reads dropped 10.6% of reads from MAPQ ≥ 20 to < 20.
  - It turned 29% of proper pairs improper.
  - With `-I`, those figures are 0.1% and 0.1%.
- **Phantoms:** 36% of spiked sites became "phantoms". Their reads stayed in the BAM, unmasked.
- **Read selection:** ALT never appeared on reads with base quality < 13 or on improper pairs, and appeared on both
  haplotypes at 84% of sites with a nearby germline het.
- **Dropped records:** every supplementary alignment in the genome, chrM and the unmapped reads were dropped.

## Running

```
base_bam                     BAM or CRAM of the sample to turn into a tumor (its matched normal is a different library)
base_bam_index               optional in spike_in.wdl: default <base_bam>.crai (CRAM), <base_bam minus .bam>.bai (BAM)
ref_fasta, ref_fai, ref_dict
bwa_index_files              e.g. gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta.64.{alt,amb,ann,bwt,pac,sa}
intervals                    e.g. gs://gcp-public-data--broad-references/hg38/v0/wgs_calling_regions.hg38.interval_list
num_snvs, num_indels         default 4000 and 1000
min_vaf, max_vaf             default 0.03 and 0.5
output_name                  optional in spike_in.wdl: default <base_bam's file name minus .bam/.cram>-spike-in
output_cram                  default true; false writes a BAM
```

Outputs:
- `synthetic_tumor` (+ index);
- `truth_vcf`;
- `site_stats` (spike_in) or `phantom_mask` (bamsurgeon);
- `sites_used`.

For evaluation, use `truth_vcf` as the truth and add `phantom_mask` to the evaluation masks if there is one. The
truth's INFO gives each site's realized ALT_READS and DP, so recall can be stratified by realized VAF.

Practical notes:
- **Female samples:** leave chrY out of `intervals`, or its sites are skipped for lack of coverage.
- **Low VAFs:** at ~40x the default log-uniform VAFs give about a quarter of the sites only 2 ALT reads. Mutect2 almost
  never calls those, and Permutect rarely passes 3-read sites. In the hiseqx NA24143 test, Permutect's recall at 2, 3,
  4 and ≥ 6 ALT reads was 0, 0.00, 0.52 and ≥ 0.88 for SNVs and 0, 0.20, 0.65 and ≥ 0.85 for indels. Stratify recall by
  ALT_READS, or raise `min_vaf` if one headline number is wanted.

## Docker images

```
docker build --platform linux/amd64 -f spike_in.Dockerfile -t us.gcr.io/broad-dsde-methods/davidben/spike_in:<tag> .
docker build --platform linux/amd64 -f bamsurgeon.Dockerfile -t us.gcr.io/broad-dsde-methods/davidben/bam_surgeon:<tag> .
```

`spike_in` contains `spike_in.py`, samtools 1.21 and bwa 0.7.15 and 0.7.17. `bam_surgeon.wdl` uses it for its
site, extraction and merge steps.

## Other files

- `callable_loci.wdl`: CallableLoci masks for evaluations.
- `check_bamsurgeon_truth.wdl`: Mutect2 force-calling of a truth VCF.
- `print_reads.wdl`: a GATK PrintReads helper.
