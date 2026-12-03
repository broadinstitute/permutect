//! The stats, which propose_variants writes beside its output VCF, as GATK Mutect2 does, and whose number of callable
//! sites is filter_variants' genomic span: a table of statistics, of which there is one, the number of callable sites.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use super::table;

/// The statistic of the number of callable sites: loci with enough depth, or active
const CALLABLE_SITES: &str = "callable";

/// The path of the stats of an output VCF, which is the VCF's path with .stats appended
pub fn stats_path(output_vcf: &Path) -> PathBuf {
    let mut path = output_vcf.as_os_str().to_owned();
    path.push(".stats");
    PathBuf::from(path)
}

/// Write the stats table, given the number of callable sites
pub fn write_stats(path: &Path, callable_sites: u64) -> Result<()> {
    let mut writer = table::create(path, None, ["statistic", "value"])?;
    table::write_row(&mut writer, [CALLABLE_SITES, &callable_sites.to_string()])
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
        write_stats(&path, 2_900_000_000).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "statistic\tvalue\ncallable\t2900000000\n");
    }
}
