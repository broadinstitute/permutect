//! The stats, which propose_variants writes beside its output VCF, as GATK Mutect2 does: a table of statistics, the
//! number of callable sites, which is filter_variants' genomic span, and the tallies of the tumor's sequencing errors
//! (see [`super::seq_error_counts`]), from which filter_variants fits their overdispersion.  Each statistic is a sum over
//! the loci, so that the stats of scatters merge by adding their values.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use super::seq_error_counts::SeqErrorCounts;
use super::table;

/// The statistic of the number of callable sites: loci with enough depth, or active
const CALLABLE_SITES: &str = "callable";

/// The path of the stats of an output VCF, which is the VCF's path with .stats appended
pub fn stats_path(output_vcf: &Path) -> PathBuf {
    let mut path = output_vcf.as_os_str().to_owned();
    path.push(".stats");
    PathBuf::from(path)
}

/// Write the stats table, given the number of callable sites and the tallies of the tumor's sequencing errors
pub fn write_stats(path: &Path, callable_sites: u64, seq_error_counts: &SeqErrorCounts) -> Result<()> {
    let mut writer = table::create(path, None, ["statistic", "value"])?;
    std::iter::once((CALLABLE_SITES.to_string(), callable_sites.to_string()))
        .chain(seq_error_counts.statistics())
        .try_for_each(|(name, value)| table::write_row(&mut writer, [name, value]))
        .and_then(|()| writer.flush())
        .with_context(|| format!("can't write stats {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_table() {
        let dir = tempfile::tempdir().unwrap();
        let path = stats_path(&dir.path().join("calls.vcf.gz"));
        assert_eq!(path.file_name().unwrap(), "calls.vcf.gz.stats");
        write_stats(&path, 2_900_000_000, &SeqErrorCounts::default()).unwrap();
        let expected = "statistic\tvalue\ncallable\t2900000000\nseq_error_bases\t0\nseq_error_error_sum\t0\n";
        assert_eq!(std::fs::read_to_string(&path).unwrap(), expected);
    }
}
