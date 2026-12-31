# propose_variants

The part of Permutect that proposes the somatic variants that `filter_variants` filters.  It's a Rust port of GATK
Mutect2, as of GATK's `db_6d_replace_locus_iterator` branch, whose de Bruijn graph assembly it replaces with the
positional assembler of GATK's `db_7_augmented_assembly` branch, whose k-mer graph is anchored to reference positions.
It makes Mutect2's calls and writes the outputs Permutect's pipeline uses: the VCF and its stats, F1R2 counts, pileup
summaries, and Permutect training and test datasets with their contigs and read-groups tables.

## Building and testing

The pixi environment `rust` has the toolchain:

```
pixi run -e rust propose-variants-build    # target/release/propose_variants
pixi run -e rust propose-variants-test
pixi run -e rust propose-variants-lint     # rustfmt and clippy
```

Beyond the environment, building on Linux needs some of the system's tools, which a minimal docker image lacks: libclang
and the C library's headers, for rust-htslib's bindings to htslib, and perl, make and ranlib, for the OpenSSL that its
libcurl builds.  The conda-forge toolchain names `ar` by its target, so set `AR=x86_64-conda-linux-gnu-ar` unless the
system has its own, and if cargo can't fetch crates for lack of certificates, point `CARGO_HTTP_CAINFO` at the system's.
With `LIBZ_SYS_STATIC=1`, zlib is linked statically too, and the binary needs only the C library and libgcc, so that it
runs outside the pixi environment, as in Permutect's Docker image.

## Running

The arguments have GATK's long names and Mutect2's defaults, with two dashes or, as GATK also spells them, one, for
example:

```
propose_variants -R ref.fasta -I tumor.bam -I normal.bam --normal-sample NORMAL \
    --germline-resource af-only-gnomad.vcf.gz \
    --panel-of-normals pon.vcf.gz -L intervals.interval_list -O calls.vcf.gz --threads 4 \
    --f1r2-tar-gz f1r2.tar.gz --permutect-test-dataset test-dataset.txt.gz
```

`propose_variants --help` lists them all.  Instead of naming the normal's samples, `--normal-input normal.bam` makes
every sample of an input a normal.  `--alleles given.vcf` force-calls the alleles of a VCF, and
`--force-call-filtered-alleles` those of its filtered records too.  `-XL` excludes intervals, in the same forms as `-L`,
from those to call.  `--scatter-count N --scatter-index i` calls only the i-th, from 0, of N scatters of the intervals
with nearly equal numbers of bases.  `--kmer-size` is the positional assembler's one k-mer size (10), and of Mutect2's
other assembly arguments it takes only those that carry over to it, such as `--min-pruning`.  Aligned bases below
`--min-event-base-quality` (12), such as NovaSeq's Q11 bin, read as the reference base in assembly: their errors make
no k-mers, but unlike bases below `--min-base-quality-score` (10) they don't split reads.  Regions are called on `--threads` threads; the output doesn't depend on their number.  Every 5 minutes at most,
propose_variants logs how far it has got: the end of its latest region, the share of the intervals' bases up to
there, and the active regions so far, so a run that stops logging has stalled.

### Reading from buckets

The reads, the reference and the VCFs may be URLs, such as `gs://bucket/tumor.bam`, which htslib streams.  For gs://,
htslib takes the access token from `GCS_OAUTH_TOKEN` or, rereading it before the token expires, from the file that
`HTS_AUTH_LOCATION` names, which may hold the JSON that the GCP metadata server returns for a token:

```
curl -s -H 'Metadata-Flavor: Google' \
    http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token > token.json
HTS_AUTH_LOCATION=token.json propose_variants -I gs://bucket/tumor.bam --read-index tumor.bai ...
```

`--read-index` gives the indices of the reads, one for each `-I`, as GATK's does.  htslib copies the index of a remote
file to the working directory under its own name, so without local indices, two remote inputs with the same name are an
error.  A remote bgzipped VCF needs its index beside it.  `--gcs-project-for-requester-pays`, as in GATK, or
`GCS_REQUESTER_PAYS_PROJECT` names the project to bill for requester-pays buckets, but htslib bills it only given a token
in `GCS_OAUTH_TOKEN`, which it never rereads, so the run must end before that token expires.  A token from the metadata
server may have as little as 5 minutes left.  htslib's libcurl is built with its own OpenSSL, so unless `CURL_CA_BUNDLE`
names one, propose_variants points it at the system's certificate bundle.

A read of a remote file that fails is tried again, from the file reopened, for about two minutes.  htslib sets no
timeout on its transfers, so on Linux propose_variants gives each a low speed limit: a transfer that receives less than
a byte per second for a minute fails and is tried again, where htslib alone would wait for it forever.  macOS's linker
can't make this change, so there a stalled read still hangs.  A remote CRAM makes its first seek as it opens, and is
reopened if the seek fails: htslib makes a remote file's first seek at once, not at the next read as it makes later
ones, and its CRAM reader, left unable to seek, would read later queries from the wrong place.

### Tumor log odds

An alt allele's tumor log odds (`TLOD`) come from genotyping the region's haplotypes rather than, as in Mutect2, its
alleles.  Mutect2 gives each fragment, for each allele of a site, the likelihood of its likeliest haplotype with the
allele, fits the tumor's allele fractions by variational Bayes, and compares the log evidence given every allele with
that given all but the alt.  propose_variants fits the tumor's fractions of the haplotypes themselves, with the same
model and the fragments relevant to the site, and compares the log evidence given every haplotype with that given the
haplotypes without the allele.  A Dirichlet prior over haplotypes isn't robust to ones that the reads don't need, such
as the assembler's recombinations of real events, which would take fractions from the real ones, so each set of
haplotypes is pruned first: in one pass, in order of increasing support in the tumor, each haplotype but the reference
and those with alleles to force-call is dropped if its leave-one-out log10 evidence ratio is below
`--haplotype-pruning-lod` (3, the emission threshold, so that pruning drops no haplotype that an emitted allele needs).
Most candidates are decided by closed-form bounds on their ratios, without refitting the fractions without them.

### Workflow

Permutect's workflow, `scripts/permutect.wdl`, runs propose_variants, on the `PATH` of its docker image, on scatters of
the intervals, and then either filters its calls or prepares its training dataset.

### Mitochondria mode

`--mitochondria-mode` calls a mitochondrial genome, given with `-L` (such as `-L chrM`), as one region rather than
porting GATK's mitochondria mode:

- Each interval, such as all of `chrM`, is one active region, assembled whole by the positional assembler, so that each
  haplotype carries the variants of the whole molecule.  Haplotypes are aligned to the reference by their events, since
  Smith-Waterman takes seconds for each 16.6-kb haplotype, and up to 512 are kept unless
  `--max-num-haplotypes-in-population` says otherwise.
- Adaptive pruning tests each substitution against an error rate of its own kind (by reference and alt base), with a
  binomial test that puts no prior on the allele fraction: Mutect2's prior costs about the log of the depth, which at
  thousands of reads prunes heteroplasmies below 1%.  Only bases of at least Q20 make events, unless
  `--min-event-base-quality` says otherwise.
- Reads of any mapping quality are kept, unless `--minimum-mapping-quality` says otherwise, since the mitochondrial
  reads of stretches shared with nuclear copies (NUMTs) have low mapping qualities, and base qualities aren't capped by
  mapping quality.
- Fragments, mates together, are downsampled by a hash of their names to a mean depth of
  `--mitochondria-target-depth` (2,000x), which costs one more pass over the reads, instead of by alignment start.
- Reads are scored against, and realigned to, windows of the haplotypes: each read's span widened by 50 bases and out
  to multiples of 200, with each distinct window of bases scored once.  This gives the whole haplotypes' likelihoods
  at a small fraction of the cost.
- The tumor log odds are the alleles', as Mutect2's are, unless `--haplotype-pruning-lod` is given: genotyping
  haplotypes (above), pruning hundreds of whole-genome haplotypes, took up to 200 times as long on NovaSeq chrM data
  and lowered F1 on the evaluation datasets it finished.
- In Permutect datasets, a pair of reads more than half the genome apart is a fragment through the origin, whose
  length and distances from a call are measured around the circle from the reads' positions: aligners give such a
  pair about 16 kb, the length of its linear span or, as BWA does, the distance between its reads' 5' ends.

The region is called on one thread, and the junction of a circular genome's ends isn't assembled across.  Filter its
calls with `pre_permutect_filtering --mitochondria-mode`, which adds a strand bias filter from the `ADF` and `ADR`
annotations (each allele's reads on the forward and on the reverse strand, written in every mode) and skips the hairpin
filter, which filters true heteroplasmies near the stem loops of mitochondrial tRNAs and rRNAs, and the multiallelic
indel filter.  Split multiallelic records first, as `scripts/permutect.wdl` does, so that each allele is filtered on its
own.  Each sample's `AF` (each alt allele's share of the reads of all the alleles, AD / DP, written in every mode) stays
right in a split record, unlike `AD`, which `bcftools norm -m -any` cuts to the ref allele's and that alt's depths: a
minor allele beside a homoplasmy has the homoplasmy's reads in its ref depth.

It also adds a NUMT filter from the `ADOC` annotation (each allele's reads whose mate or a part of whose split (SA)
alignment is on another contig, written in every mode).  The reads of a NUMT, a nuclear copy of mtDNA, that map to chrM
have mates or split alignments on the nuclear chromosome around it, so an alt allele of allele fraction less than 0.5 is
filtered if at least 3 of its reads do, their share of its reads is at least 0.1 more than the ref allele's, and that
many would be unlikely (a binomial p-value less than 0.001) at the ref allele's share.  The ref allele is the baseline
because the NUMTs of the reference draw some reads of the chrM alleles they carry, true ones included, and of the sites
around them.  A NUMT's alleles more than a fragment's length from both of its ends have no such reads, so the filter
misses those of NUMTs longer than about a kilobase.  `ADOC` leaves out alignments onto low-complexity reference (the
most common base at least 80% of the alignment's reference bases; for a mate, as many bases as the read has): reads
that a two-color instrument got no signal from read as all Gs and align to a long G tract (GRCh38's
chr2:32,916,200-32,916,600), at a rate that differs between sequencing runs, so they say nothing about where a fragment
came from.

`--mitochondria-base-counts` writes a table of the counts of A, C, G and T at every locus, in the tumor's bases of at
least Q20 in reads of mapping quality at least 20 (leaving out most NUMT reads), from which
`pre_permutect_filtering --mitochondria-mode --mitochondria-base-counts` estimates contamination by other people's
mtDNA: the haplogroups of PhyloTree (`--haplogroup-tree` and `--haplogroup-weights`, haplogrep's files, in
gs://permutect/mitochondria) whose alleles show together, at one fraction, over the sequencing errors.  It filters the
alleles that the contaminants explain better than sequencing error or a heteroplasmy, annotating each allele that a
contaminant could carry with its log odds of being contamination (`CONTLOD`), and
`--mitochondria-contamination-table` writes the sample's haplogroup and the contaminants' haplogroups and fractions.  A
mixture of samples, whose minor sample looks just like contamination, takes `--no-contamination-filter`, which keeps
the annotation.

## What isn't ported

De Bruijn graph assembly, plain or linked, pileup calling, GVCF output, bamouts, flow mode, DRAGEN mode (but
`--dragstr-params-path`, DRAGstr's gap penalties, is ported) and PDHMM, the mitochondria (but see above) and microbial
modes, and Permutect's ULTIMA dataset mode.

## Differences from GATK

The port has GATK Mutect2's model, apart from its tumor log odds (above), but not its arbitrary choices, so its output
differs from GATK's in details.  Random choices, such as which reads are downsampled, which reads go into Permutect
datasets and which germline regions are kept, come from generators with fixed seeds; ties, as between equally
supported haplotypes or alleles, go whichever way is simplest; reads of several files merge by their starts; and
numbers are written as Rust writes them.
The output is deterministic and doesn't depend on the number of threads.  DRAGstr counts the copies of a repeat at the
start of a read in full, where DRAGEN and GATK count one fewer.  Permutect datasets number read groups in the order of
the inputs, where GATK uses the order of htsjdk's merged header.  In force-calling, an allele is forced only if a given
allele at the same site is consistent with it, where GATK forces the consistent alleles of every site of the region;
the loci of given alleles count as callable and have F1R2 counts as other loci do, where GATK leaves them out; and a
given deletion whose first base is just before a haplotype isn't inserted into it.

## collect_str_slippage_counts

The crate's second binary ports GATK CollectSTRSlippageCounts, which counts the fragments that change the length of each
short tandem repeat by each number of repeat units, the training data of Permutect's slippage model
(`scripts/learn_slippage_model.wdl`).  Its table is byte for byte GATK's apart from more lines of metadata, which name
the reference's contigs and their lengths and record which STRs it counts, and its arguments are GATK's, with the same
names and defaults, so that a GATK command line carries over with `gatk CollectSTRSlippageCounts` replaced:

```
collect_str_slippage_counts -R ref.fasta -I normal.bam -L intervals.interval_list \
    --germline-resource af-only-gnomad.vcf.gz -O slippage-counts.table
```

It reads and filters the reads as propose_variants does, from buckets too, with `--read-index` and
`--gcs-project-for-requester-pays`, and takes `-L` and `-XL` in the same forms.  The germline resource is a VCF, read as
text, as GATK reads it, which must be bgzipped and indexed if it's remote.  GATK's other engine arguments, such as
`--interval-padding` and `--read-filter`, aren't accepted.

## concordance

The crate's third binary, `concordance`, is a port of GATK's Concordance, with which Permutect's workflow evaluates
the filtered calls against truth variants.  It takes GATK's arguments, and its summary and filter analysis are GATK's,
byte for byte:

```
concordance -truth truth.vcf -eval calls.vcf.gz -L intervals.bed -XL masks.list \
    -summary summary.txt -filter-analysis filter-analysis.txt --status-vcfs status
```

`--status-vcfs` writes `true_positives.vcf.gz`, `false_positives.vcf.gz`, `false_negatives.vcf.gz`,
`filtered_false_negatives.vcf.gz` and `filtered_true_negatives.vcf.gz` to a directory, bgzipped and indexed, with the
records, written as GATK writes them, of each concordance state.  `-tpfn`, `-tpfp` and `-ftnfn` write GATK's own VCFs
of records with their states, bgzipped and indexed if their names end in `.gz`.  The inputs may be plain or bgzipped,
local or URLs.  The module documentation of `src/concordance` describes its few differences from GATK.

As GATK does, `-L` and `-XL` keep every record that overlaps the intervals less the excluded ones.  With
`--contained-only`, which GATK lacks and Permutect's workflows pass, they keep only the records whose whole reference
span lies within them, of the truth VCF and of the calls alike: an indel that runs out of the intervals, or into an
excluded one, then counts as nothing rather than as a false positive or a false negative.
