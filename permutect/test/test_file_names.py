import os

# this ought to be .../permutect/permutect/test/, where the first "permutect" is the github repo folder
test_dir = os.path.dirname(__file__)
integration_test_dir = os.path.abspath(os.path.join(test_dir, "..", "..", "integration-tests"))

# The first 8000 data of the training dataset that Permutect v0.13's Mutect2 (GATK a4c7cae86, the v0.13.1 image's) made
# of HiSeq X NA12878 (O1D1, chr1 from its start) with the GIAB HG001 truth, and its preprocess_dataset output with
# source 0.  The ref and alt haplotypes and STR info lines that propose_variants now writes were inserted in each record,
# as gatk_variant_features gives them, which left the preprocessed data as they were.
SMALL_PLAIN_TEXT_DATA = os.path.join(integration_test_dir, "hiseqx-NA12878-8000-data-plain-text.dataset")
PREPROCESSED_DATA = os.path.join(integration_test_dir, "preprocessed-dataset.tar")

# reference contexts and alleles, and the haplotypes and STR info that propose_variants writes of them, as
# gatk_variant_features, the reference implementation, gives them, which the Rust and Python tests both check
ALLELE_CONTEXTS = os.path.join(integration_test_dir, "allele-contexts.tsv")

HG38_CONTIGS_TABLE = os.path.join(integration_test_dir, "hg38-contigs.table")
HG38_CHR20_REFERENCE = os.path.join(integration_test_dir, "Homo_sapiens_assembly38_chr20.fasta")

# The Permutect v0.13.1 release's artifact model, permutect-v0.12.2-artifact-model.pt, saved again with the strength of
# its adversarial alt count prediction, 0.01, which it was trained with
RELEASE_ARTIFACT_MODEL = os.path.join(integration_test_dir, "permutect-v0.12.2-artifact-model.pt")

# chr20 of the Mutect2 outputs of SEQC2's WES_IL_T_1 and WES_IL_N_1 in the Permutect v0.13.1 release's evaluation: the
# VCF, which FilterMutectCalls didn't filter, its index and stats, the test dataset, labeled by SEQC2's truth, with the
# haplotypes and STR info lines inserted likewise, and Mutect2's pileup summaries at common variants
SEQC2_WES_PLAIN_TEXT_DATA = os.path.join(integration_test_dir, "seqc2-wes-chr20-plain-text.dataset")
SEQC2_WES_TUMOR_PILEUPS = os.path.join(integration_test_dir, "seqc2-wes-chr20-tumor.pileups.table")
SEQC2_WES_NORMAL_PILEUPS = os.path.join(integration_test_dir, "seqc2-wes-chr20-normal.pileups.table")
MUTECT2_SEQC2_WES_VCF = os.path.join(integration_test_dir, "mutect2_seqc2_wes_chr20.vcf")
MUTECT2_SEQC2_WES_VCF_INDEX = MUTECT2_SEQC2_WES_VCF + ".idx"
MUTECT2_SEQC2_WES_STATS = MUTECT2_SEQC2_WES_VCF + ".stats"
# The release's slippage model for SEQC2's HiSeq 4000 WES, whose easy STR regions are cut to chr20, saved again with the
# repeat settings of the counts table it learned from, the defaults
SEQC2_WES_SLIPPAGE_MODEL = os.path.join(integration_test_dir, "seqc2-wes-chr20.slippage-model.pt")

# SEQC2's WES_IL_T_1 and WES_IL_N_1 (HiSeq 4000 exomes of HCC1395 and HCC1395BL, aligned to GDC's GRCh38.d1.vd1) in the
# intervals, 100 kb of chr20 with the most of Mutect2's calls and common SNPs per read, at full depth, with a header of
# chr20 alone and without reads whose mates map to other contigs; the release calling configuration's germline resource
# (dbSNP and All of Us common variants, with gnomAD's MNVs) and common SNPs for segmentation (gnomAD 4.1's, with allele
# frequencies above 0.02) in the intervals; and a mask of 1 kb of them
SEQC2_WES_SLICE_DIR = os.path.join(integration_test_dir, "seqc2-wes-chr20-slice")
SEQC2_WES_SLICE_TUMOR_BAM = os.path.join(SEQC2_WES_SLICE_DIR, "WES_IL_T_1.bam")
SEQC2_WES_SLICE_NORMAL_BAM = os.path.join(SEQC2_WES_SLICE_DIR, "WES_IL_N_1.bam")
SEQC2_WES_SLICE_INTERVALS = os.path.join(SEQC2_WES_SLICE_DIR, "intervals.bed")
SEQC2_WES_SLICE_MASKS = os.path.join(SEQC2_WES_SLICE_DIR, "masks.bed")
SEQC2_WES_SLICE_GERMLINE_RESOURCE = os.path.join(
    SEQC2_WES_SLICE_DIR, "dbsnp_plus_aou_common-hg38-with-gnomad-mnvs-AF-only.vcf.gz"
)
SEQC2_WES_SLICE_COMMON_VARIANTS = os.path.join(
    SEQC2_WES_SLICE_DIR, "af-only-gnomad-4.1.0-hg38-biallelic-snps-gt-0_02.vcf.gz"
)
# a resource bundle of the slices' germline resource and common SNPs and of SEQC2_WES_SLIPPAGE_MODEL, with paths
# relative to it
SEQC2_WES_SLICE_BUNDLE = os.path.join(SEQC2_WES_SLICE_DIR, "bundle.json")

# GATK's CalculateContamination test data: GetPileupSummaries tables of NA12891 reads spiked into NA12892 and of small
# gene panels, and in a subdirectory the segments that GATK's CalculateContamination found in them
CONTAMINATION_TEST_DIR = os.path.join(integration_test_dir, "calculate-contamination")
GATK_CONTAMINATION_SEGMENTS_DIR = os.path.join(CONTAMINATION_TEST_DIR, "gatk-segments")

# F1R2 counts from Permutect v0.13.1's Mutect2 (--f1r2-tar-gz, tumor-only) on GATK test data, in scatters from
# SplitIntervals.  DREAM challenge synthetic tumor 4 (sample synthetic.challenge.set4.tumour), b37 chr20 in two halves:
# every context has data.  The small read orientation test bam of GATK's LearnReadOrientationModelIntegrationTest, its
# intervals in 3 scatters: about half the contexts have too few sites and keep GATK's flat prior.
READ_ORIENTATION_TEST_DIR = os.path.join(integration_test_dir, "read-orientation")
DREAM_TUMOR_4_F1R2_SCATTERS = [
    os.path.join(READ_ORIENTATION_TEST_DIR, f"dream-tumor-4.f1r2-scatter-{n}.tar.gz") for n in range(2)
]
HAPMAP_F1R2_SCATTERS = [
    os.path.join(READ_ORIENTATION_TEST_DIR, f"hapmap-read-orientation.f1r2-scatter-{n}.tar.gz") for n in range(3)
]
