# Mitochondrial callers for comparison with Permutect's mitochondria mode

Five published callers run on the same chrM evaluation data as `propose_variants --mitochondria-mode` and
`pre_permutect_filtering --mitochondria-mode`.  Each runs with its authors' defaults.

| tool | version | how it runs | output scored |
|---|---|---|---|
| GATK MitochondriaPipeline | the WDL of GATK 4.7.0.0, with the 4.7.0.0 image | Dockstore `github.com/broadinstitute/gatk/MitochondriaPipeline`, version `4.7.0.0`; 6 rows with the memory fork in `gatk/` | `split_vcf`, PASS records |
| MitoHPC | commit fe5a733 (2024-02-29, VERSION 20240222) | `mitohpc.wdl` in `mitohpc.Dockerfile`'s image | `calls_03` (heteroplasmies ≥ 3%) and `calls_all`, all records |
| mtDNA-Server 2 | v2.1.16 | `mtdna_server_2.wdl` in `mtdna_server_2.Dockerfile`'s image | `calls`, PASS records |
| mity | 2.0.1 | `mity.wdl` in the authors' image | `calls`, PASS records |
| LoFreq | 2.1.5 | `lofreq.wdl` in BioContainers' image | `calls`, PASS records |

## GATK MitochondriaPipeline

This is the pipeline behind gnomAD's mtDNA calls:
- it subsets chrM reads, dropping reads whose mate is on another contig;
- it realigns them to chrM and to chrM shifted by 8 kb, for the control region across the origin;
- Mutect2 calls in mitochondria mode;
- FilterMutectCalls filters, using Haplochecker's contamination estimate and a blocklist of artifact sites.

Its 4.7.0.0 WDL still defaults to the GATK 4.1.7.0 image.  The config sets `gatk_docker_override` to
`us.gcr.io/broad-gatk/gatk:4.7.0.0`, as GATK's own CI test of this WDL does with the image it builds.  The config also
sets `max_read_length` to 500, because Ultima reads reach 429 bp.  The WDL uses it only to size CollectWgsMetrics, and
its comment says a value that is too small can make that step fail.  `vaf_filter_threshold` is left unset, as in the
WDL, so no allele-fraction filter applies: at ~100x (the MitoHPC simulation) the pipeline passes ~1,500 calls per
sample, down to TLOD 0.3.  RevertSam's 2 GB machine (1 GB Java heap) runs
out of memory on Ultima reads, which carry large per-read tags.  So the 8 Ultima rows have `gatk_revertsam_mem` = 8000,
which the config passes to `MitochondriaPipeline.RevertSam.machine_mem`; the other rows lack it, so Terra omits the
input and they keep the WDL's default.

The pipeline gives Mutect2 7 GB below a mean chrM coverage of 25,000 and 14 GB above, in a declaration that is not an
input.  Mutect2 runs out of memory on the 6 datasets whose mean coverage is 18,400-24,500 (the HG001, HG003 and HG004
NovaSeq genomes, two NovaSeq mixtures and the held-out HG003 HiSeq 2x250).  `gatk/` holds a fork of the pipeline's
`MitochondriaPipeline.wdl` and `AlignAndCall.wdl` whose only change is an optional input `m2_mem_gb` for that memory
(and URL imports, for Terra).  Those 6 rows have `gatk_m2_mem` = 14, the WDL's own value at high coverage, and ran with
the config `davidben/mito-gatk-mitochondria-pipeline-fork` (method `davidben/gatk-mitochondria-pipeline-fork`); the
other 83 ran GATK's pipeline from Dockstore.  The chrM, shifted-chrM and blocklist resources
are Broad's public ones in `gs://gcp-public-data--broad-references/hg38/v0/chrM/` (see GATK's
`ExampleInputsMitochondriaPipeline.json`).  `autosomal_coverage`, which turns on FilterMutectCalls' NuMT filter, is
left unset, as in the WDL.

## MitoHPC

`mitohpc.Dockerfile` follows the authors' Dockerfile, pinned to one commit.  It installs only the default chrM
references, and it points apt at old-releases.ubuntu.com because Ubuntu 23.04 is end of life.  It downloads GRCh38
(hs38DH, from which the installer extracts the chrM and NUMT references) from the 1000 Genomes mirror on AWS, because
the installer's FTP download from EBI stalled.  The WDL runs the
pipeline as the README does (`init.sh`, `run.sh > run.all.sh`, `bash run.all.sh`) with `init.sh`'s defaults:
- the reads of chrM and of two reference NUMTs are subsampled to 222,000 reads (~2,000x);
- they are realigned to a circularized chrM, and reads that align better to the NUMTs are dropped;
- Mutect2 (GATK 4.3.0.0, without `--mitochondria-mode`) calls; then it calls again against the sample's own
  consensus, the second iteration;
- the heteroplasmy thresholds are 3, 5 and 10%.

MitoHPC needs paired reads: before alignment, `filter.sh` keeps only reads whose mate follows them, so it drops every
read of the single-end Ultima datasets and fails on them.

The outputs are the second iteration's calls at each threshold and with none (`calls_all`).  MitoHPC reports every
record whatever its Mutect2 FILTER: its filter rule `HP_FRULE` has been off by default since 2024-02.  So these VCFs
are scored with all filters.  AF is in INFO.  A few records, in the difficult stretches near 300, 453 and 16180,
carry the sample's own sequence as REF instead of rCRS's (e.g. 297 `ACCAAACCCCCCCCCTCC...`); the scorer's `bcftools
norm -c e` refuses such a VCF, so those records are dropped first with `bcftools norm -c x -f chrM.fa` (all are
graylisted).

## mtDNA-Server 2

`mtdna_server_2.Dockerfile` adds Nextflow 24.10.9 and the pipeline's code at tag v2.1.16 to the authors' image for that
release, so that one task runs the whole Nextflow pipeline with the local executor.  Every parameter is the default:
- fusion mode: mutserve calls SNVs and Mutect2 calls indels;
- detection limit 1%;
- base and mapping quality 20;
- no subsampling;
- coverage estimation, which marks a variant `LOW_COVERAGE` when its level is below what its depth can detect.

The pipeline writes a table, `variants.annotated.txt`.  The WDL also writes it as a VCF: FILTER = `Filter`,
`FORMAT/AF` = `VariantLevel`, `FORMAT/DP` = `Coverage`.

Known bug of v2.1.16 (and of master at 7e41e35): `bin/VariantMerger.java`, which merges mutserve's SNVs with Mutect2's
indels, special-cases position 3107 (rCRS's `N`) with `if (lastPos == 0 || pos == 3107)`, which replaces the pending
row without writing it.  So whenever mutserve reports a 3107 row, the variant sorted just before 3107 is silently
dropped, and so are all but the last 3107 row.  This costs it common homoplasmies such as 2259, 2706 and 3010.  The
calls are scored as the pipeline writes them.

## mity

mity is a clinical mtDNA caller built on freebayes.  `mity.wdl` runs `mity call --normalise` with the authors'
defaults in their image, `drmjc/mity:2.0.1` (Docker Hub digest
`sha256:c2d6bec896d870f834a8fa238e53989d08748bc0e527ac16da618c25ab22b317`), copied as shipped to
`us.gcr.io/broad-dsde-methods/davidben/mity:2.0.1` to spare Docker Hub's pull limits:
- freebayes (1.3.5) with ploidy 2, minimum alternate fraction 1%, at least 4 alternate reads, mapping quality 30 and
  base quality 24;
- normalisation, which splits multiallelic records and MNPs, then sets FILTER to PASS or FAIL from strand-bias and
  quality tests.

With base quality 24 required, mity makes no calls on data whose bases are all Q20, such as the MitoHPC simulation.
`--reference hg38` selects mity's bundled GRCh38 chrM; its default, hs37d5, names the contig MT.  mity's heteroplasmy
level is `FORMAT/VAF`, while `INFO/AF` is freebayes' genotype allele frequency (0.5 or 1).  So the scored VCF (`calls`)
is mity's (`mity_vcf`) with `FORMAT/AF` = `VAF` added.

## LoFreq

LoFreq is a general low-frequency caller that many heteroplasmy studies use.  `lofreq.wdl` follows its documentation for
calling SNVs and indels in Illumina data without GATK's BQSR: `lofreq indelqual --dindel` adds indel qualities, then
`lofreq call-parallel --call-indels` calls, and LoFreq's default filters label FILTER.  It skips the optional Viterbi
realignment.  The image is BioContainers' build of the last release, 2.1.5 (`2.1.5--py312h0f9ed62_16`, pinned by
digest).  The reference is Broad's chrM FASTA, so the WDL first keeps only the BAM's chrM reads (`samtools view BAM
chrM`): `lofreq indelqual` crashes (exit 139) on reads of contigs missing from the FASTA, such as the mtDNA reads that
bwa places on NUMTs in the MitoHPC simulation.

## Data and Terra setup

The evaluation data are the chrM truth sets in `gs://broad-dsp-david-benjamin/mito-truth` (see its README):
- 54 evaluation datasets (`eval_slices/`), 8 of which lack read groups, so their copies with read groups added are
  in `eval_slices_rg/`;
- 35 held-out datasets (`heldout_slices/`);
- three more benchmarks, each with its truth release (truth, `eval_datasets.tsv`, the scripts that built it) in a
  `release/` folder beside its BAMs, scored with the same `score_all.py`:
  - `sim_mitohpc`: MitoHPC's 30 simulated samples (`examples1`, commit fe5a733), BAMs and truth as shipped (~100x,
    Q20 bases; homoplasmies and heteroplasmies at 16%); minimum AF 5%;
  - `kgp30x`: chrM slices of the 1000 Genomes 30x (NYGC) CRAMs of 221 HPRC release 2 people, homoplasmies only
    (minimum AF 0.5), truth = their HPRC assemblies' chrM.  `slice_chrM.wdl` slices each CRAM from the 1000 Genomes
    AWS mirror (the EBI HTTPS server refuses many parallel connections, and the AnVIL copy is requester-pays).  The
    truth marks UNCERTAIN the sites where the assembly and the person's own NYGC reads disagree (an HPRC allele below
    AF 0.5 in the reads, or another allele at 0.5 or more): five people have stretches of contig error (HG02717,
    HG04187, NA20799, HG00741, NA21110), and some NYGC heteroplasmies are above 0.5.  `kgp30x/release-v1/` keeps the
    pure HPRC truth;
  - `kgp_mixtures`: 110 in-silico mixtures of NA12878's NYGC reads with 22 L-haplogroup donors' (L0-L5), at 1, 5, 50,
    90 and 99% donor; minimum AF 0.005.  Truth: GIAB HG001's homoplasmies and the donors' kgp30x truth, at the
    depth-weighted fraction.  A minority allele of a pure component is UNCERTAIN when it is far above its median over
    the 221 kgp30x people (real DNA: a heteroplasmy or the person's own NUMT); NovaSeq's two-colour A>C / T>G errors,
    which sit at 0.2-1% on both strands at the same positions in everyone, stay as artifacts to reject;
- the trio parents (`kgp_trios/slices/`): chrM slices of the 1000 Genomes 30x genomes of both parents of the 121
  kgp30x people who are the children of 1000 Genomes trios.  There is no truth: the trio checks compare a child's
  calls with its mother's, from whom all mtDNA comes, and use the father's reads to recognize alleles that aren't
  mtDNA.  Every caller ran on the mothers.  The slices of HG00619 and HG00620 come from EBI's CRAMs, because the AWS
  mirror's index of each is empty (0 bytes).  The checks, their inputs and their outputs are archived in
  `gs://broad-dsp-david-benjamin/permutect-paper-comparisons/truth/MITO_KGP_TRIOS/` (its `README.md` defines them).

Each BAM's header must say `@HD ... SO:coordinate`.  MitoHPC's `filter.sh` and mtDNA-Server 2's mutserve refuse other
sort orders, and the GATK pipeline's PrintReads then writes no index, so its next task fails.  The NIST HiSeq 2500 BAMs
say `SO:unsorted` although they are sorted and indexed.  So the bucket's copies of those 14 slices (the 8 in
`eval_slices_rg/` and 6 held-out ones) have their headers set to `SO:coordinate` and are reindexed.

In the Permutect Terra workspace:
- the `mito_dataset` table has one row per dataset.  The id is the dataset's key, with `+` replaced by `_`.  Its
  columns are `key`, `bam`, `bai`, `eval_set` (`eval` or `heldout_A/B/C`), `truth_group`, `truth_sample`,
  `dataset` and `score_min_af`;
- the `mito_dataset_set` table has the sets `mito_all`, `mito_eval` and `mito_heldout`, and `mito_sim_mitohpc`,
  `mito_kgp30x` and `mito_kgp_mixtures` (`eval_set` `sim_mitohpc`, `kgp30x`, `kgp_mixtures`), and
  `mito_kgp_trio_parents` (242) and `mito_kgp_trio_mothers` (121), whose rows have `eval_set` `kgp_trio_parent`, `role`
  (`mother` or `father`) and `trio_child`;
- the configs are `davidben/mito-gatk-mitochondria-pipeline` (and `-fork`, method
  `davidben/gatk-mitochondria-pipeline-fork`), `davidben/mito-mitohpc` (method `davidben/mitohpc`),
  `davidben/mito-mtdna-server-2` (method `davidben/mtdna-server-2`), `davidben/mito-mity` (method `davidben/mity`) and
  `davidben/mito-lofreq` (method `davidben/lofreq`), and `davidben/mito-slice-chrM` (method `davidben/slice-chrM`) for
  the kgp30x slices.

Score the evaluation datasets with `scripts/score_all.py` of the truth release.  Name each VCF `<key>.vcf`.  Every
run's outputs and scores, and the truth releases, are archived in
`gs://broad-dsp-david-benjamin/permutect-paper-comparisons` (sets `MITO_*` and `mito_manifest.csv`; its README
describes them).

Permutect's calls come from the same slices, run locally: `propose_variants -L chrM --mitochondria-mode`, then
`bcftools norm -m -any`, then `pre_permutect_filtering --mitochondria-mode` (strand-bias filter only; no contamination
inputs).  The held-out datasets' calls come from runs with the contamination inputs (`--mitochondria-base-counts`,
`--haplogroup-tree`, `--haplogroup-weights`), with the contamination filter then taken out of their FILTER column, so
that every evaluation is scored without it.  The output has no AF field, so the scorer takes each alt's share of AD;
after the multiallelic split, AD is only (ref, this alt), which inflates a minor allele beside a homoplasmic alt to
~100% (Permutect Backlog BG-49: 9 of its scored FPs on kgp30x and 1 on kgp_mixtures).
