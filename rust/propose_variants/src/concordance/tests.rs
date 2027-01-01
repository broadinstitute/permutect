//! Tests of whole runs, whose expected outputs are those of GATK's Concordance, as of the commit from which Permutect's
//! image's GATK was built, on the same VCFs.  The eval VCF's samples aren't sorted, so that GATK writes its genotypes
//! anew.

use std::io::Read as _;
use std::path::Path;

use rust_htslib::bcf::{self, Read as _};
use tempfile::TempDir;

use super::*;

const TRUTH: &[&str] = &[
    "##fileformat=VCFv4.2",
    "##FILTER=<ID=LowConf,Description=\"low confidence\">",
    "##INFO=<ID=END,Number=1,Type=Integer,Description=\"End\">",
    "##INFO=<ID=SOMATIC,Number=0,Type=Flag,Description=\"Somatic\">",
    "##INFO=<ID=SVTYPE,Number=1,Type=String,Description=\"SV type\">",
    "##INFO=<ID=VAF,Number=1,Type=Float,Description=\"Variant allele fraction\">",
    "##contig=<ID=1,length=1000>",
    "##contig=<ID=2,length=1000>",
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
    "1\t100\t.\tA\tC\t.\tPASS\tVAF=0.5;SOMATIC",
    "1\t200\t.\tA\tG\t.\tPASS\tSOMATIC",
    "1\t300\t.\tAT\tA\t.\tPASS\tSOMATIC",
    "1\t400\t.\tA\tC,G\t.\tPASS\tSOMATIC",
    "1\t500\t.\tAC\tGT\t.\tPASS\tSOMATIC",
    "1\t600\t.\tA\tT\t.\tLowConf\tSOMATIC",
    "1\t700\t.\tA\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=750",
    "1\t788\t.\tACGTA\tA\t.\tPASS\tSOMATIC",
    "1\t800\t.\tA\tC\t.\tPASS\tSOMATIC",
    "2\t50\t.\tG\tA\t.\tPASS\tSOMATIC",
    "2\t60\t.\tA\tC,T\t.\tPASS\tSOMATIC",
    "2\t500\t.\tG\tA\t.\tPASS\tSOMATIC",
];

const EVAL: &[&str] = &[
    "##fileformat=VCFv4.2",
    "##FILTER=<ID=PASS,Description=\"All filters passed\">",
    "##FILTER=<ID=weak,Description=\"weak evidence\">",
    "##FILTER=<ID=strong,Description=\"strong artifact\">",
    "##FORMAT=<ID=AD,Number=R,Type=Integer,Description=\"Allelic depths\">",
    "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">",
    "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">",
    "##INFO=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">",
    "##INFO=<ID=STR,Number=0,Type=Flag,Description=\"Tandem repeat\">",
    "##INFO=<ID=TLOD,Number=A,Type=Float,Description=\"Log odds\">",
    "##contig=<ID=1,length=1000>",
    "##contig=<ID=2,length=1000>",
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ttumor\tnormal",
    "1\t100\t.\tA\tC\t45.125\tPASS\tTLOD=20.5;DP=30\tGT:AD:DP\t0/1:10,10:20\t0/0:10,0:10",
    "1\t150\t.\tC\tT\t.\tweak;strong\tTLOD=3.1;DP=20\tGT:AD:DP\t0/1:15,2:17\t0/0:.:.",
    "1\t200\t.\tA\tG\t.\tweak\tDP=25\tGT:AD\t0/1:20,3\t0/0:5,0",
    "1\t250\t.\tC\tA\t.\tstrong\tDP=40\tGT:DP:AD\t0|1:40:30,10\t0|0:12:12,0",
    "1\t350\t.\tCA\tC\t.\tPASS\tDP=31;STR\tGT:AD:DP\t0/1:20,11:31\t0/0:9,0:9",
    "1\t400\t.\tA\tC\t.\tPASS\tDP=50\tGT:AD\t0/1:40,10\t0/0:20,0",
    "1\t400\t.\tA\tG\t.\tPASS\tDP=50\tGT:AD\t0/1:40,9\t0/0:20,0",
    "1\t450\t.\tG\tT\t.\t.\tDP=12\tGT:AD\t0/1:6,6\t0/0:7,0",
    "1\t500\t.\tAC\tGT\t.\tPASS\tDP=60\tGT:AD\t0/1:30,30\t0/0:30,0",
    "1\t600\t.\tA\tT\t.\tPASS\tDP=33\tGT:AD\t0/1:30,3\t0/0:30,0",
    "1\t788\t.\tACGTA\tA\t.\tPASS\tDP=33\tGT:AD\t0/1:30,3\t0/0:30,0",
    "1\t800\t.\tA\tC\t.\tPASS\tDP=33\tGT:AD\t0/1:30,3\t0/0:30,0",
    "2\t50\t.\tG\tC\t.\tPASS\tDP=33\tGT:AD\t0/1:30,3\t0/0:30,0",
    "2\t60\t.\tA\tT,C\t.\tPASS\tDP=33\tGT:AD\t0/1:30,3\t0/0:30,0",
    "2\t500\t.\tG\tA\t.\tPASS\tDP=33\tGT:AD\t0/1:30,3\t0/0:30,0",
];

/// Run on the VCFs, with all the outputs, in a new directory
fn run_on(truth: &[&str], eval: &[&str], intervals: &[&str], excluded: &[&str]) -> Result<TempDir> {
    run_with_eval_named("eval.vcf", truth, eval, intervals, excluded, false)
}

/// Run on the VCFs, writing the eval VCF under the given name, bgzipped and indexed if it ends in .gz, and with
/// --contained-only if `contained_only`
fn run_with_eval_named(
    eval_name: &str,
    truth: &[&str],
    eval: &[&str],
    intervals: &[&str],
    excluded: &[&str],
    contained_only: bool,
) -> Result<TempDir> {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    std::fs::write(path("truth.vcf"), truth.join("\n") + "\n").unwrap();
    if eval_name.ends_with(".gz") {
        let mut writer = rust_htslib::bgzf::Writer::from_path(path(eval_name)).unwrap();
        std::io::Write::write_all(&mut writer, (eval.join("\n") + "\n").as_bytes()).unwrap();
        drop(writer);
        bcf::index::build(path(eval_name), None, 1, bcf::index::Type::Tbx).unwrap();
    } else {
        std::fs::write(path(eval_name), eval.join("\n") + "\n").unwrap();
    }
    run(ConcordanceArgs {
        truth: path("truth.vcf"),
        eval: path(eval_name),
        summary: path("summary.txt"),
        filter_analysis: Some(path("filter-analysis.txt")),
        true_positives_and_false_negatives: Some(path("tpfn.vcf")),
        true_positives_and_false_positives: Some(path("tpfp.vcf")),
        filtered_true_negatives_and_false_negatives: Some(path("ftnfn.vcf.gz")),
        status_vcfs: Some(path("status")),
        intervals: intervals.iter().map(|spec| spec.to_string()).collect(),
        exclude_intervals: excluded.iter().map(|spec| spec.to_string()).collect(),
        contained_only,
        threads: 2,
    })?;
    Ok(dir)
}

/// The text of a file, plain or bgzipped
fn text(path: &Path) -> String {
    let mut text = String::new();
    rust_htslib::bgzf::Reader::from_path(path).unwrap().read_to_string(&mut text).unwrap();
    text
}

/// The record lines of a VCF
fn records(path: &Path) -> Vec<String> {
    text(path).lines().filter(|line| !line.starts_with('#')).map(str::to_string).collect()
}

/// The contig, position and INFO of each record of a VCF
fn sites(path: &Path) -> Vec<String> {
    let site = |line: &String| {
        let fields: Vec<&str> = line.split('\t').collect();
        format!("{} {} {}", fields[0], fields[1], fields[7])
    };
    records(path).iter().map(site).collect()
}

#[test]
fn summary_and_filter_analysis_are_those_of_gatk() {
    let dir = run_on(TRUTH, EVAL, &["1", "2:1-100"], &["1:790-810"]).unwrap();
    assert_eq!(
        text(&dir.path().join("summary.txt")),
        "type\tTP\tFP\tFN\tRECALL\tPRECISION\nSNP\t2\t5\t3\t0.4\t0.286\nINDEL\t2\t1\t1\t0.667\t0.667\n"
    );
    assert_eq!(
        text(&dir.path().join("filter-analysis.txt")),
        "filter\ttn\tfn\tuniq_tn\tuniq_fn\nstrong\t2\t0\t1\t0\nPASS\t0\t0\t0\t0\nweak\t1\t1\t0\t1\n"
    );
}

#[test]
fn records_are_those_gatk_writes() {
    let dir = run_on(TRUTH, EVAL, &["1", "2:1-100"], &["1:790-810"]).unwrap();
    // the truth records of true positives, false negatives (the multiallelic truth record doesn't match the split eval
    // records, and the indel at 1:788 overlaps the intervals before the excluded ones), and filtered false negatives
    let tpfn = [
        "1\t100\t.\tA\tC\t.\tPASS\tSOMATIC;STATUS=TP;VAF=0.5",
        "1\t200\t.\tA\tG\t.\tPASS\tSOMATIC;STATUS=FFN",
        "1\t300\t.\tAT\tA\t.\tPASS\tSOMATIC;STATUS=FN",
        "1\t400\t.\tA\tC,G\t.\tPASS\tSOMATIC;STATUS=FN",
        "1\t500\t.\tAC\tGT\t.\tPASS\tSOMATIC;STATUS=TP",
        "1\t788\t.\tACGTA\tA\t.\tPASS\tSOMATIC;STATUS=TP",
        "2\t50\t.\tG\tA\t.\tPASS\tSOMATIC;STATUS=FN",
        "2\t60\t.\tA\tC,T\t.\tPASS\tSOMATIC;STATUS=TP",
    ];
    let tpfp = [
        "1\t100\t.\tA\tC\t45.13\tPASS\tDP=30;STATUS=TP;TLOD=20.5\tGT:AD:DP\t0/1:10,10:20\t0/0:10,0:10",
        "1\t350\t.\tCA\tC\t.\tPASS\tDP=31;STATUS=FP;STR\tGT:AD:DP\t0/1:20,11:31\t0/0:9,0:9",
        "1\t400\t.\tA\tC\t.\tPASS\tDP=50;STATUS=FP\tGT:AD\t0/1:40,10\t0/0:20,0",
        "1\t400\t.\tA\tG\t.\tPASS\tDP=50;STATUS=FP\tGT:AD\t0/1:40,9\t0/0:20,0",
        "1\t450\t.\tG\tT\t.\t.\tDP=12;STATUS=FP\tGT:AD\t0/1:6,6\t0/0:7,0",
        "1\t500\t.\tAC\tGT\t.\tPASS\tDP=60;STATUS=TP\tGT:AD\t0/1:30,30\t0/0:30,0",
        "1\t600\t.\tA\tT\t.\tPASS\tDP=33;STATUS=FP\tGT:AD\t0/1:30,3\t0/0:30,0",
        "1\t788\t.\tACGTA\tA\t.\tPASS\tDP=33;STATUS=TP\tGT:AD\t0/1:30,3\t0/0:30,0",
        "2\t50\t.\tG\tC\t.\tPASS\tDP=33;STATUS=FP\tGT:AD\t0/1:30,3\t0/0:30,0",
        "2\t60\t.\tA\tT,C\t.\tPASS\tDP=33;STATUS=TP\tGT:AD\t0/1:30,3\t0/0:30,0",
    ];
    let ftnfn = [
        "1\t150\t.\tC\tT\t.\tstrong;weak\tDP=20;STATUS=FTN;TLOD=3.1\tGT:AD:DP\t0/1:15,2:17\t0/0",
        "1\t200\t.\tA\tG\t.\tweak\tDP=25;STATUS=FFN\tGT:AD\t0/1:20,3\t0/0:5,0",
        "1\t250\t.\tC\tA\t.\tstrong\tDP=40;STATUS=FTN\tGT:AD:DP\t0|1:30,10:40\t0|0:12,0:12",
    ];
    assert_eq!(records(&dir.path().join("tpfn.vcf")), tpfn);
    assert_eq!(records(&dir.path().join("tpfp.vcf")), tpfp);
    assert_eq!(records(&dir.path().join("ftnfn.vcf.gz")), ftnfn);
    assert!(dir.path().join("ftnfn.vcf.gz.tbi").exists());

    // the status VCFs hold the records of each state, as the workflow extracted them from GATK's VCFs
    let with_status = |lines: &[&str], status: &str| -> Vec<String> {
        let has_status =
            |line: &&&str| line.split('\t').nth(7).unwrap().split(';').any(|field| field == format!("STATUS={status}"));
        lines.iter().filter(has_status).map(|line| line.to_string()).collect()
    };
    for (name, lines, status) in [
        ("false_negatives", &tpfn[..], "FN"),
        ("true_positives", &tpfp[..], "TP"),
        ("false_positives", &tpfp[..], "FP"),
        ("filtered_false_negatives", &ftnfn[..], "FFN"),
        ("filtered_true_negatives", &ftnfn[..], "FTN"),
    ] {
        let path = dir.path().join("status").join(format!("{name}.vcf.gz"));
        assert_eq!(records(&path), with_status(lines, status), "{name}");
        let header = if status == "FN" { TRUTH } else { EVAL };
        let expected_header: Vec<&str> = header.iter().copied().filter(|line| line.starts_with('#')).collect();
        let header_lines: Vec<String> =
            text(&path).lines().filter(|line| line.starts_with('#')).map(String::from).collect();
        assert_eq!(header_lines.len(), expected_header.len() + 1);
        assert!(header_lines.iter().any(|line| line == encoding::status_header_line()));
        assert!(bcf::IndexedReader::from_path(&path).is_ok(), "{name} is indexed");
    }
}

#[test]
fn with_contained_only_records_that_reach_out_of_the_intervals_dont_count() {
    // The deletion at 1:788 reaches into the excluded 1:790-810, so it's neither the true positive it is without
    // --contained-only nor anything else; the other records lie within the intervals or outside them.
    let dir = run_with_eval_named("eval.vcf", TRUTH, EVAL, &["1", "2:1-100"], &["1:790-810"], true).unwrap();
    assert_eq!(
        text(&dir.path().join("summary.txt")),
        "type\tTP\tFP\tFN\tRECALL\tPRECISION\nSNP\t2\t5\t3\t0.4\t0.286\nINDEL\t1\t1\t1\t0.5\t0.5\n"
    );
    let at_788 = |path: &Path| sites(path).iter().any(|site| site.starts_with("1 788 "));
    assert!(!at_788(&dir.path().join("tpfn.vcf")) && !at_788(&dir.path().join("tpfp.vcf")));
}

#[test]
fn without_intervals_every_record_counts() {
    let dir = run_on(TRUTH, EVAL, &[], &[]).unwrap();
    assert_eq!(
        text(&dir.path().join("summary.txt")),
        "type\tTP\tFP\tFN\tRECALL\tPRECISION\nSNP\t4\t5\t3\t0.571\t0.444\nINDEL\t2\t1\t1\t0.667\t0.667\n"
    );
    let truth_sites = sites(&dir.path().join("tpfn.vcf"));
    assert_eq!(
        truth_sites[6..],
        ["1 800 SOMATIC;STATUS=TP", "2 50 SOMATIC;STATUS=FN", "2 60 SOMATIC;STATUS=TP", "2 500 SOMATIC;STATUS=TP"]
    );
}

#[test]
fn excluded_intervals_alone_are_cut_from_the_whole_genome() {
    let dir = run_on(TRUTH, EVAL, &[], &["1:1-150", "2"]).unwrap();
    assert_eq!(
        text(&dir.path().join("summary.txt")),
        "type\tTP\tFP\tFN\tRECALL\tPRECISION\nSNP\t1\t4\t2\t0.333\t0.2\nINDEL\t2\t1\t1\t0.667\t0.667\n"
    );
    assert_eq!(
        text(&dir.path().join("filter-analysis.txt")),
        "filter\ttn\tfn\tuniq_tn\tuniq_fn\nstrong\t1\t0\t1\t0\nPASS\t0\t0\t0\t0\nweak\t0\t1\t0\t1\n"
    );
    assert_eq!(sites(&dir.path().join("ftnfn.vcf.gz")), ["1 200 DP=25;STATUS=FFN", "1 250 DP=40;STATUS=FTN"]);
}

#[test]
fn status_vcfs_of_states_without_records_are_empty_and_indexed() {
    let dir = run_on(TRUTH, EVAL, &["2"], &[]).unwrap();
    for name in ["filtered_false_negatives", "filtered_true_negatives"] {
        let path = dir.path().join("status").join(format!("{name}.vcf.gz"));
        assert!(records(&path).is_empty());
        assert!(bcf::IndexedReader::from_path(&path).is_ok());
        assert!(bcf::Reader::from_path(&path).unwrap().records().next().is_none());
    }
    assert_eq!(sites(&dir.path().join("status/true_positives.vcf.gz")).len(), 2);
}

#[test]
fn records_out_of_the_truth_headers_order_are_an_error_with_intervals() {
    let mut eval = EVAL.to_vec();
    eval.swap(13, 25);
    let error = run_on(TRUTH, &eval, &["1", "2"], &[]).unwrap_err();
    assert!(format!("{error:#}").contains("not sorted"), "{error:#}");
    // without intervals, records on contigs that the truth VCF's header lacks are an error when compared
    let mut truth = TRUTH.to_vec();
    truth.retain(|line| !line.starts_with("##contig=<ID=2"));
    let error = run_on(&truth, EVAL, &[], &[]).unwrap_err();
    assert!(format!("{error:#}").contains("contig 2 isn't in the truth VCF's header"), "{error:#}");
}

#[test]
fn without_contig_lines_the_contigs_of_the_truth_records_are_in_order_of_appearance() {
    let truth: Vec<&str> = TRUTH.iter().copied().filter(|line| !line.starts_with("##contig")).collect();
    let with_contig_lines = run_on(TRUTH, EVAL, &[], &[]).unwrap();
    let without = run_on(&truth, EVAL, &[], &[]).unwrap();
    for name in ["summary.txt", "filter-analysis.txt", "tpfp.vcf", "ftnfn.vcf.gz"] {
        assert_eq!(text(&without.path().join(name)), text(&with_contig_lines.path().join(name)), "{name}");
    }
    // intervals need the contigs' lengths
    assert!(run_on(&truth, EVAL, &["1"], &[]).is_err());
}

#[test]
fn an_indexed_vcf_is_read_in_the_order_of_the_truth_vcfs_contigs() {
    // the eval VCF's records of contig 2 before those of contig 1, which GATK reads through the index in the order of
    // the truth VCF's contigs
    let (header, records): (Vec<&str>, Vec<&str>) = EVAL.iter().partition(|line| line.starts_with('#'));
    let on_contig = |prefix: &'static str| records.iter().copied().filter(move |line| line.starts_with(prefix));
    let reordered: Vec<&str> = header.into_iter().chain(on_contig("2\t")).chain(on_contig("1\t")).collect();
    let intervals = ["1", "2:1-100"];
    let expected = run_on(TRUTH, EVAL, &intervals, &["1:790-810"]).unwrap();
    let indexed = run_with_eval_named("eval.vcf.gz", TRUTH, &reordered, &intervals, &["1:790-810"], false).unwrap();
    for name in ["summary.txt", "filter-analysis.txt", "tpfn.vcf", "tpfp.vcf", "ftnfn.vcf.gz"] {
        assert_eq!(text(&indexed.path().join(name)), text(&expected.path().join(name)), "{name}");
    }
    // without the index, those records are out of order
    assert!(run_with_eval_named("eval.vcf", TRUTH, &reordered, &intervals, &[], false).is_err());
}

#[test]
fn arguments_have_gatks_names() {
    let parse = |args: &[&str]| crate::args::try_parse_gatk_style::<ConcordanceArgs>(args).unwrap();
    let args = parse(&[
        "concordance",
        "-truth",
        "truth.vcf",
        "-eval",
        "eval.vcf.gz",
        "-L",
        "intervals.bed",
        "-XL",
        "masks.list",
        "-tpfn",
        "tpfn.vcf",
        "-tpfp",
        "tpfp.vcf",
        "-ftnfn",
        "ftnfn.vcf",
        "-filter-analysis",
        "filter-analysis.txt",
        "-summary",
        "summary.txt",
        "--status-vcfs",
        "status",
        "--contained-only",
    ]);
    assert_eq!(args.eval, PathBuf::from("eval.vcf.gz"));
    assert!(args.contained_only);
    assert_eq!((args.intervals, args.exclude_intervals), (vec!["intervals.bed".into()], vec!["masks.list".into()]));
    assert_eq!(args.filtered_true_negatives_and_false_negatives, Some(PathBuf::from("ftnfn.vcf")));
    assert_eq!(args.status_vcfs, Some(PathBuf::from("status")));
    let args = parse(&["concordance", "--truth", "t", "--evaluation", "e", "-S", "s"]);
    assert_eq!(args.summary, PathBuf::from("s"));
    assert!(!args.contained_only);
}
