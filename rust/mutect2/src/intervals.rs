//! The intervals to call, from `-L` arguments: Picard interval lists, BED files, files of interval strings, any of
//! them local or URLs and plain or gzipped, or interval strings such as `chr1`, `chr1:100` and `chr1:100-200`.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};

use crate::genome::{Contigs, Interval};
use crate::io::location::{is_url, open_text};

/// The union of the intervals that the specs name, sorted and with overlapping or abutting intervals merged, or every
/// contig of the reads that the reference has, in full, if there are no specs.  Intervals must lie on contigs that the
/// reference has.
pub fn load_intervals(
    specs: &[String],
    contigs: &Contigs,
    has_contig: impl Fn(usize) -> bool,
) -> Result<Vec<Interval>> {
    if specs.is_empty() {
        return Ok((0..contigs.len())
            .filter(|&contig| has_contig(contig))
            .map(|contig| contigs.whole(contig))
            .collect());
    }
    let mut intervals = Vec::new();
    for spec in specs {
        intervals.extend(parse_spec(spec, contigs).with_context(|| format!("invalid intervals {spec}"))?);
    }
    if let Some(interval) = intervals.iter().find(|interval| !has_contig(interval.contig)) {
        bail!("contig {} of the intervals is not in the reference", contigs.name(interval.contig));
    }
    Ok(merge(intervals))
}

/// Sort intervals and merge those that overlap or abut
pub fn merge(mut intervals: Vec<Interval>) -> Vec<Interval> {
    intervals.sort();
    let mut merged: Vec<Interval> = Vec::with_capacity(intervals.len());
    for interval in intervals {
        match merged.last_mut() {
            Some(last) if last.contig == interval.contig && interval.start <= last.end + 1 => {
                last.end = last.end.max(interval.end);
            }
            _ => merged.push(interval),
        }
    }
    merged
}

fn parse_spec(spec: &str, contigs: &Contigs) -> Result<Vec<Interval>> {
    let path = Path::new(spec);
    if !(is_url(path) || path.is_file()) {
        return Ok(vec![parse_interval_string(spec, contigs)?]);
    }
    let text = open_text(path)?;
    let lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    let spec = spec.strip_suffix(".gz").unwrap_or(spec);
    if spec.ends_with(".interval_list") {
        lines.filter(|line| !line.starts_with('@')).map(|line| parse_interval_list_line(line, contigs)).collect()
    } else if spec.ends_with(".bed") {
        lines
            .filter(|line| !(line.starts_with('#') || line.starts_with("track") || line.starts_with("browser")))
            .map(|line| parse_bed_line(line, contigs))
            .collect()
    } else {
        lines.filter(|line| !line.starts_with('#')).map(|line| parse_interval_string(line, contigs)).collect()
    }
}

/// `contig start end strand name`, with 1-based closed coordinates
fn parse_interval_list_line(line: &str, contigs: &Contigs) -> Result<Interval> {
    let fields: Vec<&str> = line.split('\t').collect();
    ensure!(fields.len() >= 3, "interval list line has too few fields: {line}");
    make_interval(contigs, fields[0], parse_position(fields[1])?, parse_position(fields[2])?)
}

/// `contig start end ...`, with 0-based half-open coordinates
fn parse_bed_line(line: &str, contigs: &Contigs) -> Result<Interval> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    ensure!(fields.len() >= 3, "BED line has too few fields: {line}");
    make_interval(contigs, fields[0], parse_position(fields[1])? + 1, parse_position(fields[2])?)
}

/// `contig`, `contig:position` or `contig:start-end`, where a contig name may itself contain colons
fn parse_interval_string(text: &str, contigs: &Contigs) -> Result<Interval> {
    if let Some(contig) = contigs.index(text) {
        return Ok(contigs.whole(contig));
    }
    let (contig, range) = text.rsplit_once(':').ok_or_else(|| anyhow!("unknown contig in {text}"))?;
    let (start, end) = match range.split_once('-') {
        Some((start, end)) => (parse_position(start)?, parse_position(end)?),
        None => {
            let position = parse_position(range)?;
            (position, position)
        }
    };
    make_interval(contigs, contig, start, end)
}

fn parse_position(text: &str) -> Result<i64> {
    text.replace(',', "").parse().with_context(|| format!("invalid position {text}"))
}

fn make_interval(contigs: &Contigs, contig_name: &str, start: i64, end: i64) -> Result<Interval> {
    let contig =
        contigs.index(contig_name).ok_or_else(|| anyhow!("contig {contig_name} is not in the reads' header"))?;
    if start < 1 || end > contigs.length(contig) || start > end {
        bail!("{contig_name}:{start}-{end} is not a valid interval on a contig of length {}", contigs.length(contig));
    }
    Ok(Interval::new(contig, start, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contigs() -> Contigs {
        Contigs::new([("1".to_string(), 1000), ("HLA-A*01:01".to_string(), 500)])
    }

    #[test]
    fn interval_strings() {
        let contigs = contigs();
        assert_eq!(parse_interval_string("1", &contigs).unwrap(), Interval::new(0, 1, 1000));
        assert_eq!(parse_interval_string("1:5", &contigs).unwrap(), Interval::new(0, 5, 5));
        assert_eq!(parse_interval_string("1:1,000-1,000", &contigs).unwrap(), Interval::new(0, 1000, 1000));
        assert_eq!(parse_interval_string("HLA-A*01:01", &contigs).unwrap(), Interval::new(1, 1, 500));
        assert_eq!(parse_interval_string("HLA-A*01:01:10-20", &contigs).unwrap(), Interval::new(1, 10, 20));
        assert!(parse_interval_string("1:0-5", &contigs).is_err());
        assert!(parse_interval_string("2:1-5", &contigs).is_err());
    }

    #[test]
    fn bed_coordinates_are_half_open() {
        assert_eq!(parse_bed_line("1\t99\t200\tname", &contigs()).unwrap(), Interval::new(0, 100, 200));
    }

    #[test]
    fn intervals_lie_on_contigs_of_the_reference() {
        let contigs = contigs();
        let has_first = |contig: usize| contig == 0;
        assert_eq!(load_intervals(&[], &contigs, has_first).unwrap(), vec![Interval::new(0, 1, 1000)]);
        assert!(load_intervals(&["HLA-A*01:01:10-20".to_string()], &contigs, has_first).is_err());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("intervals.bed.gz");
        let mut writer = rust_htslib::bgzf::Writer::from_path(&path).unwrap();
        std::io::Write::write_all(&mut writer, b"1\t99\t200\n").unwrap();
        drop(writer);
        let spec = path.display().to_string();
        assert_eq!(load_intervals(&[spec], &contigs, has_first).unwrap(), vec![Interval::new(0, 100, 200)]);
    }

    #[test]
    fn merging_joins_overlapping_and_abutting_intervals() {
        let merged = merge(vec![
            Interval::new(0, 50, 60),
            Interval::new(0, 10, 20),
            Interval::new(0, 21, 30),
            Interval::new(1, 1, 5),
            Interval::new(0, 55, 70),
        ]);
        assert_eq!(merged, vec![Interval::new(0, 10, 30), Interval::new(0, 50, 70), Interval::new(1, 1, 5)]);
    }
}
