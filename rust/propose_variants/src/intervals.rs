//! The intervals to call, from `-L` arguments, less those of `-XL` arguments: Picard interval lists, BED files, files
//! of interval strings, any of them local or URLs and plain or gzipped, or interval strings such as `chr1`, `chr1:100`
//! and `chr1:100-200`.  With `--scatter-count` and `--scatter-index`, only a scatter of them is called.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};

use crate::genome::{Contigs, Interval};
use crate::io::location::{is_url, open_text};

/// The union of the intervals that the specs name, or every contig of the reads that the reference has, in full, if
/// there are no specs, less the union of the intervals that the excluded specs name, sorted and with overlapping or
/// abutting intervals merged.  Intervals to call must lie on contigs that the reference has, and some must be left.
pub fn load_intervals(
    specs: &[String],
    excluded_specs: &[String],
    contigs: &Contigs,
    has_contig: impl Fn(usize) -> bool,
) -> Result<Vec<Interval>> {
    let intervals = if specs.is_empty() {
        (0..contigs.len()).filter(|&contig| has_contig(contig)).map(|contig| contigs.whole(contig)).collect()
    } else {
        let intervals = parse_specs(specs, contigs)?;
        if let Some(interval) = intervals.iter().find(|interval| !has_contig(interval.contig)) {
            bail!("contig {} of the intervals is not in the reference", contigs.name(interval.contig));
        }
        merge(intervals)
    };
    if excluded_specs.is_empty() {
        return Ok(intervals);
    }
    let remaining = subtract(intervals, &merge(parse_specs(excluded_specs, contigs)?));
    ensure!(!remaining.is_empty(), "the excluded intervals leave no intervals to call");
    Ok(remaining)
}

/// The sorted, merged intervals of a file: a Picard interval list, a BED file or a file of interval strings, local or a
/// URL and plain or gzipped
pub fn load_interval_file(path: &Path, contigs: &Contigs) -> Result<Vec<Interval>> {
    ensure!(is_url(path) || path.is_file(), "intervals file {} doesn't exist", path.display());
    let spec = path.to_str().with_context(|| format!("non-UTF-8 path {}", path.display()))?;
    Ok(merge(parse_spec(spec, contigs).with_context(|| format!("invalid intervals {spec}"))?))
}

/// The sorted, merged intervals that overlap an interval
pub fn overlapping(intervals: &[Interval], interval: &Interval) -> Vec<Interval> {
    let first = intervals.partition_point(|other| (other.contig, other.end) < (interval.contig, interval.start));
    intervals[first..].iter().take_while(|other| other.overlaps(interval)).copied().collect()
}

fn parse_specs(specs: &[String], contigs: &Contigs) -> Result<Vec<Interval>> {
    let mut intervals = Vec::new();
    for spec in specs {
        intervals.extend(parse_spec(spec, contigs).with_context(|| format!("invalid intervals {spec}"))?);
    }
    Ok(intervals)
}

/// The parts of sorted, merged intervals outside other sorted, merged intervals
fn subtract(intervals: Vec<Interval>, excluded: &[Interval]) -> Vec<Interval> {
    let mut remaining = Vec::with_capacity(intervals.len());
    // the first excluded interval that doesn't end before the current interval, which is all that later intervals need
    let mut first = 0;
    for mut interval in intervals {
        while first < excluded.len()
            && (excluded[first].contig, excluded[first].end) < (interval.contig, interval.start)
        {
            first += 1;
        }
        for cut in excluded[first..].iter().take_while(|cut| cut.contig == interval.contig && cut.start <= interval.end)
        {
            if cut.start > interval.start {
                remaining.push(Interval::new(interval.contig, interval.start, cut.start - 1));
            }
            interval.start = interval.start.max(cut.end + 1);
        }
        if interval.start <= interval.end {
            remaining.push(interval);
        }
    }
    remaining
}

/// The `index`-th, from 0, of `count` scatters of sorted, merged intervals with `total` bases in all: the bases from the
/// `index * total / count`-th up to but not including the `(index + 1) * total / count`-th, in order.  The scatters
/// partition the intervals into shares whose numbers of bases differ by at most one, splitting intervals at their
/// boundaries.
pub fn scatter(intervals: Vec<Interval>, count: usize, index: usize) -> Result<Vec<Interval>> {
    if count == 1 {
        return Ok(intervals);
    }
    let total: i64 = intervals.iter().map(Interval::len).sum();
    ensure!(total >= count as i64, "the intervals' {total} bases are too few for {count} scatters");
    let (first, end) = (total * index as i64 / count as i64, total * (index as i64 + 1) / count as i64);
    let mut scattered = Vec::new();
    // the number of bases of the intervals before the current one
    let mut offset = 0;
    for interval in intervals {
        let (start, stop) = (first.max(offset), end.min(offset + interval.len()));
        if start < stop {
            let shift = interval.start - offset;
            scattered.push(Interval::new(interval.contig, start + shift, stop - 1 + shift));
        }
        offset += interval.len();
    }
    Ok(scattered)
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
    fn interval_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("confident.bed");
        std::fs::write(&path, "1\t29\t40\n1\t9\t20\n1\t19\t25\n").unwrap();
        assert_eq!(
            load_interval_file(&path, &contigs()).unwrap(),
            [Interval::new(0, 10, 25), Interval::new(0, 30, 40)]
        );
        // a file that doesn't exist isn't taken for an interval string
        assert!(load_interval_file(&dir.path().join("1"), &contigs()).is_err());
    }

    #[test]
    fn overlapping_intervals() {
        let intervals = [Interval::new(0, 10, 20), Interval::new(0, 30, 40), Interval::new(1, 5, 8)];
        assert_eq!(overlapping(&intervals, &Interval::new(0, 15, 35)), intervals[..2]);
        assert!(overlapping(&intervals, &Interval::new(0, 21, 29)).is_empty());
        assert_eq!(overlapping(&intervals, &Interval::new(1, 1, 5)), intervals[2..]);
    }

    #[test]
    fn intervals_lie_on_contigs_of_the_reference() {
        let contigs = contigs();
        let has_first = |contig: usize| contig == 0;
        assert_eq!(load_intervals(&[], &[], &contigs, has_first).unwrap(), vec![Interval::new(0, 1, 1000)]);
        assert!(load_intervals(&["HLA-A*01:01:10-20".to_string()], &[], &contigs, has_first).is_err());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("intervals.bed.gz");
        let mut writer = rust_htslib::bgzf::Writer::from_path(&path).unwrap();
        std::io::Write::write_all(&mut writer, b"1\t99\t200\n").unwrap();
        drop(writer);
        let spec = path.display().to_string();
        assert_eq!(load_intervals(&[spec], &[], &contigs, has_first).unwrap(), vec![Interval::new(0, 100, 200)]);
    }

    #[test]
    fn excluded_intervals_are_cut_out() {
        let contigs = contigs();
        let specs = |texts: &[&str]| texts.iter().map(|text| text.to_string()).collect::<Vec<_>>();
        let load = |included: &[&str], excluded: &[&str]| {
            load_intervals(&specs(included), &specs(excluded), &contigs, |_| true)
        };
        // from the whole genome, and from intervals: one in the middle, one at an end, one in full, one not at all
        assert_eq!(
            load(&[], &["1:101-200", "HLA-A*01:01"]).unwrap(),
            vec![Interval::new(0, 1, 100), Interval::new(0, 201, 1000)]
        );
        assert_eq!(
            load(&["1:1-100", "1:201-300", "1:401-500", "HLA-A*01:01:1-50"], &["1:51-60", "1:290-450", "1:480-520"])
                .unwrap(),
            vec![
                Interval::new(0, 1, 50),
                Interval::new(0, 61, 100),
                Interval::new(0, 201, 289),
                Interval::new(0, 451, 479),
                Interval::new(1, 1, 50)
            ]
        );
        assert!(load(&["1:1-100"], &["1:1-200"]).is_err());
    }

    #[test]
    fn scatters_partition_the_intervals_into_nearly_equal_shares() {
        // 22 bases, whose scatters are bases 0 to 6, 7 to 13 and 14 to 21
        let intervals = vec![Interval::new(0, 1, 10), Interval::new(0, 21, 25), Interval::new(1, 1, 7)];
        let scatters: Vec<Vec<Interval>> = (0..3).map(|index| scatter(intervals.clone(), 3, index).unwrap()).collect();
        assert_eq!(scatters[0], vec![Interval::new(0, 1, 7)]);
        assert_eq!(scatters[1], vec![Interval::new(0, 8, 10), Interval::new(0, 21, 24)]);
        assert_eq!(scatters[2], vec![Interval::new(0, 25, 25), Interval::new(1, 1, 7)]);
        assert_eq!(scatter(intervals.clone(), 1, 0).unwrap(), intervals);
        // every base in exactly one of many scatters
        let many: Vec<Interval> = (0..22).flat_map(|index| scatter(intervals.clone(), 22, index).unwrap()).collect();
        assert_eq!(merge(many), intervals);
        assert!(scatter(intervals, 23, 0).is_err());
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
