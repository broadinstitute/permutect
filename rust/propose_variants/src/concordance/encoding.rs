//! Writing a record as GATK's Concordance writes it, through htsjdk, with its concordance state as the STATUS INFO
//! field.  htsjdk writes what it parsed of a record anew: the position as an integer, the alleles in upper case, QUAL
//! with two decimals, the distinct filters sorted, and the INFO fields sorted by key, with flags and fields of no
//! values written as keys alone.  It writes the genotype columns as they were read if the header's samples are
//! sorted, and otherwise writes the genotypes anew: GT first and then the other keys sorted, with keys that every
//! sample lacks left out, integer fields such as GQ written as integers, GL turned into PL, and each sample's missing
//! trailing fields dropped.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write as _;

use anyhow::{Context, Result, anyhow, bail, ensure};

use super::java;
use super::records::Record;

/// The INFO field of a record's concordance state
pub const STATUS_KEY: &str = "STATUS";

/// What htsjdk's writer needs to know of an INFO field from its header line
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoField {
    /// whether its type is Flag
    flag: bool,
    /// whether it has the fixed count 0, as any flag of a fixed count does, which leaves the writer to write its key
    /// alone
    no_values: bool,
}

impl InfoField {
    /// The field of a header line's ID, Number and Type.  htsjdk repairs the header line of a standard field that
    /// disagrees with its own.
    pub fn new(id: &str, number: Option<&str>, kind: Option<&str>) -> Self {
        let (number, kind) = match id {
            "DB" | "SOMATIC" => (Some("0"), Some("Flag")),
            "END" | "DP" | "SB" | "AN" | "MQ0" | "MQ" => (Some("1"), None),
            "AF" | "AC" => (Some("A"), None),
            _ => (number, kind),
        };
        let flag = kind == Some("Flag");
        let fixed_count = number.and_then(|number| number.parse::<i32>().ok());
        Self { flag, no_values: fixed_count.is_some_and(|count| count == 0 || flag) }
    }
}

/// The STATUS field's header line, as GATK writes it
pub fn status_header_line() -> &'static str {
    "##INFO=<ID=STATUS,Number=1,Type=String,Description=\"Truth status: TP/FP/FN for true positive/false positive/false negative.\">"
}

/// Writes the records of a VCF as htsjdk does
pub struct RecordEncoder {
    /// the INFO fields of the header, the first line of each ID
    info: HashMap<Vec<u8>, InfoField>,
    samples: usize,
    /// whether htsjdk writes the genotype columns as they were read, which it does if the samples are sorted
    genotypes_as_read: bool,
}

impl RecordEncoder {
    pub fn new(info: impl IntoIterator<Item = (String, InfoField)>, samples: &[String]) -> Self {
        let mut fields = HashMap::new();
        for (id, field) in info {
            fields.entry(id.into_bytes()).or_insert(field);
        }
        fields.insert(STATUS_KEY.as_bytes().to_vec(), InfoField::new(STATUS_KEY, Some("1"), Some("String")));
        Self { info: fields, samples: samples.len(), genotypes_as_read: samples.is_sorted() }
    }

    /// Append a record as htsjdk writes it, with the given STATUS, and its line end
    pub fn encode(&self, record: &Record, status: &str, out: &mut Vec<u8>) -> Result<()> {
        let fields: Vec<&[u8]> = record.line.splitn(9, |&byte| byte == b'\t').collect();
        let site = || format!("{}:{}", record.contig_name(), record.start);
        out.extend_from_slice(fields[0]);
        write!(out, "\t{}\t", record.start)?;
        out.extend_from_slice(fields[2]);
        out.push(b'\t');
        out.extend_from_slice(record.reference_allele());
        out.push(b'\t');
        if record.alt_alleles().is_empty() {
            out.push(b'.');
        }
        for (n, alt) in record.alt_alleles().iter().enumerate() {
            if n > 0 {
                out.push(b',');
            }
            out.extend_from_slice(alt);
        }
        out.push(b'\t');
        encode_qual(fields[5], out).with_context(|| format!("invalid QUAL of the record at {}", site()))?;
        out.push(b'\t');
        match &record.filters {
            None => out.push(b'.'),
            Some(filters) if filters.is_empty() => out.extend_from_slice(b"PASS"),
            Some(filters) => out.extend_from_slice(filters.join(";").as_bytes()),
        }
        out.push(b'\t');
        self.encode_info(fields[7], status, out);
        if let Some(&genotypes) = fields.get(8) {
            out.push(b'\t');
            if self.genotypes_as_read {
                out.extend_from_slice(genotypes);
            } else {
                self.encode_genotypes(genotypes, record.alleles.len(), out)
                    .with_context(|| format!("invalid genotypes of the record at {}", site()))?;
            }
        }
        out.push(b'\n');
        Ok(())
    }

    fn info_field(&self, key: &[u8]) -> Option<InfoField> {
        self.info.get(key).copied()
    }

    /// The INFO fields, with the STATUS, sorted by key.  A flag is a key without a value; htsjdk drops a flag set to
    /// 0, gives an empty value and a field of the header that isn't a flag but has no value the missing value ".",
    /// and writes the key alone of a field of no values.
    fn encode_info(&self, info: &[u8], status: &str, out: &mut Vec<u8>) {
        let mut fields: BTreeMap<&[u8], Option<&[u8]>> = BTreeMap::new();
        if info != b"." {
            for field in info.split(|&byte| byte == b';') {
                let (key, value) = match field.iter().position(|&byte| byte == b'=') {
                    Some(equals) => (&field[..equals], &field[equals + 1..]),
                    None => {
                        let has_value = self.info_field(field).is_some_and(|info_field| !info_field.flag);
                        fields.insert(field, has_value.then_some(b"."));
                        continue;
                    }
                };
                if value == b"0" && self.info_field(key).is_some_and(|info_field| info_field.flag) {
                    continue;
                }
                fields.insert(key, Some(if value.is_empty() { b"." } else { value }));
            }
        }
        fields.insert(STATUS_KEY.as_bytes(), Some(status.as_bytes()));
        for (n, (key, value)) in fields.into_iter().enumerate() {
            if n > 0 {
                out.push(b';');
            }
            out.extend_from_slice(key);
            if let Some(value) = value
                && !self.info_field(key).is_some_and(|info_field| info_field.no_values)
            {
                out.push(b'=');
                out.extend_from_slice(value);
            }
        }
    }

    /// The FORMAT and sample columns of a record of the given number of alleles, written anew
    fn encode_genotypes(&self, columns: &[u8], allele_count: usize, out: &mut Vec<u8>) -> Result<()> {
        let columns: Vec<&[u8]> = columns.split(|&byte| byte == b'\t').collect();
        ensure!(
            columns.len() == self.samples + 1,
            "{} genotypes where the header has {} samples",
            columns.len() - 1,
            self.samples
        );
        let keys: Vec<&[u8]> = columns[0].split(|&byte| byte == b':').collect();
        // whether PL has been read for any sample, after which GL is ignored
        let mut pl_read = false;
        let genotypes: Vec<Genotype> = columns[1..]
            .iter()
            .map(|column| Genotype::decode(&keys, column, allele_count, &mut pl_read))
            .collect::<Result<_>>()?;

        // GT, then the keys of any sample, sorted
        let mut format: BTreeSet<&[u8]> = genotypes.iter().flat_map(|g| g.attributes.keys().copied()).collect();
        for (key, present) in [
            (b"GQ".as_slice(), genotypes.iter().any(|g| g.gq != -1)),
            (b"DP", genotypes.iter().any(|g| g.dp != -1)),
            (b"AD", genotypes.iter().any(|g| g.ad.is_some())),
            (b"PL", genotypes.iter().any(|g| g.pl.is_some())),
            (b"FT", genotypes.iter().any(|g| g.filters.is_some())),
        ] {
            if present {
                format.insert(key);
            }
        }
        let has_gt = genotypes.iter().any(|g| !g.alleles.is_empty()) || format.is_empty();
        let format: Vec<&[u8]> = has_gt.then_some(b"GT".as_slice()).into_iter().chain(format).collect();
        out.extend_from_slice(&format.join(b":".as_slice()));

        for genotype in &genotypes {
            out.push(b'\t');
            if has_gt {
                ensure!(!genotype.alleles.is_empty(), "GTs can't be missing for some samples if others have them");
                let separator = if genotype.phased { "|" } else { "/" };
                let gt: Vec<String> = genotype
                    .alleles
                    .iter()
                    .map(|allele| allele.map_or(".".to_string(), |index| index.to_string()))
                    .collect();
                out.extend_from_slice(gt.join(separator).as_bytes());
            }
            let integers = |values: &Option<Vec<i32>>| match values {
                Some(values) => values.iter().map(i32::to_string).collect::<Vec<_>>().join(","),
                None => ".".to_string(),
            };
            let integer = |value: i32| if value == -1 { ".".to_string() } else { value.to_string() };
            let mut values: Vec<String> = format[usize::from(has_gt)..]
                .iter()
                .map(|&key| match key {
                    b"FT" => genotype.filters.clone().unwrap_or_else(|| "PASS".to_string()),
                    b"GQ" => integer(genotype.gq),
                    b"DP" => integer(genotype.dp),
                    b"AD" => integers(&genotype.ad),
                    b"PL" => integers(&genotype.pl),
                    _ => genotype.attributes.get(key).map_or(".".to_string(), |v| String::from_utf8_lossy(v).into()),
                })
                .collect();
            while values.last().is_some_and(|value| value.bytes().all(|byte| byte == b'.' || byte == b',')) {
                values.pop();
            }
            for (n, value) in values.iter().enumerate() {
                if n > 0 || has_gt {
                    out.push(b':');
                }
                out.extend_from_slice(value.as_bytes());
            }
        }
        Ok(())
    }
}

/// QUAL as htsjdk writes it: missing if "." or -1, which VCF 3 wrote for missing, and otherwise the phred-scaled
/// probability, through its log10, with two decimals, or none if they're zeros
fn encode_qual(qual: &[u8], out: &mut Vec<u8>) -> Result<()> {
    if qual == b"." {
        out.push(b'.');
        return Ok(());
    }
    let text = String::from_utf8_lossy(qual);
    let value: f64 = text.parse().map_err(|_| anyhow!("{text} is not a number"))?;
    let log10_error = value / -10.0;
    // a log10 probability of 1 is htsjdk's missing value
    if (value < 0.0 && (value + 1.0).abs() < 0.00005) || log10_error == 1.0 {
        out.push(b'.');
        return Ok(());
    }
    let formatted = java::format_two_decimals(log10_error * -10.0 + 0.0);
    out.extend_from_slice(formatted.strip_suffix(".00").unwrap_or(&formatted).as_bytes());
    Ok(())
}

/// A sample's genotype as htsjdk reads it
struct Genotype<'a> {
    /// the indices of the genotype's alleles, with None for a no-call
    alleles: Vec<Option<usize>>,
    phased: bool,
    /// GQ, or -1 if missing
    gq: i32,
    /// DP, or -1 if missing
    dp: i32,
    ad: Option<Vec<i32>>,
    pl: Option<Vec<i32>>,
    /// the sample's filters, sorted and joined by semicolons, or None if it passes
    filters: Option<String>,
    /// the other fields, other than those whose values are missing
    attributes: HashMap<&'a [u8], &'a [u8]>,
}

impl<'a> Genotype<'a> {
    fn decode(keys: &[&'a [u8]], column: &'a [u8], allele_count: usize, pl_read: &mut bool) -> Result<Self> {
        let values: Vec<&[u8]> = column.split(|&byte| byte == b':').collect();
        ensure!(values.len() <= keys.len(), "a sample has more values than keys");
        let mut genotype = Genotype {
            alleles: Vec::new(),
            phased: false,
            gq: -1,
            dp: -1,
            ad: None,
            pl: None,
            filters: None,
            attributes: HashMap::new(),
        };
        let text = |value: &[u8]| String::from_utf8_lossy(value).into_owned();
        let number =
            |value: &[u8]| text(value).parse::<f64>().with_context(|| format!("invalid number {}", text(value)));
        for (n, &key) in keys.iter().enumerate() {
            if key == b"GT" {
                ensure!(n == 0, "GT must be the first key");
                genotype.alleles = gt_alleles(values[0], allele_count)?;
                genotype.phased = values[0].contains(&b'|');
                continue;
            }
            let Some(&value) = values.get(n) else { continue };
            match key {
                b"FT" => match value {
                    b"." => {}
                    b"" => bail!("an empty FT"),
                    b"PASS" => genotype.filters = None,
                    _ => {
                        let mut filters: Vec<String> = text(value).split(';').map(str::to_string).collect();
                        while filters.last().is_some_and(String::is_empty) {
                            filters.pop();
                        }
                        filters.sort();
                        genotype.filters = (!filters.is_empty()).then(|| filters.join(";"));
                    }
                },
                _ if value == b"." => {}
                b"GQ" if value == b"-1" => genotype.gq = -1,
                b"GQ" => genotype.gq = java::round(number(value)?) as i32,
                b"AD" => genotype.ad = integers(value),
                b"PL" => {
                    genotype.pl = integers(value);
                    *pl_read = true;
                }
                b"GL" if !*pl_read => genotype.pl = Some(gl_to_pl(&text(value))?),
                b"GL" => {}
                b"DP" => genotype.dp = text(value).parse().with_context(|| format!("invalid DP {}", text(value)))?,
                _ => {
                    genotype.attributes.insert(key, value);
                }
            }
        }
        Ok(genotype)
    }
}

/// The alleles of a GT field, which may be separated by any number of slashes and bars
fn gt_alleles(gt: &[u8], allele_count: usize) -> Result<Vec<Option<usize>>> {
    gt.split(|&byte| byte == b'/' || byte == b'|')
        .filter(|allele| !allele.is_empty())
        .map(|allele| {
            if allele == b"." {
                return Ok(None);
            }
            let text = String::from_utf8_lossy(allele);
            let index: usize = text.parse().map_err(|_| anyhow!("invalid GT allele {text}"))?;
            ensure!(index < allele_count, "GT allele {index} is not an allele of the record");
            Ok(Some(index))
        })
        .collect()
}

/// Comma-separated integers, or None if any isn't one
fn integers(values: &[u8]) -> Option<Vec<i32>> {
    values.split(|&byte| byte == b',').map(|value| std::str::from_utf8(value).ok()?.parse().ok()).collect()
}

/// The phred-scaled likelihoods of GL's log10 likelihoods, relative to the greatest
fn gl_to_pl(gl: &str) -> Result<Vec<i32>> {
    let mut parts: Vec<&str> = gl.split(',').collect();
    while parts.last().is_some_and(|part| part.is_empty()) {
        parts.pop();
    }
    ensure!(!parts.is_empty() && parts.iter().all(|&part| part != "."), "missing values of GL={gl}");
    let likelihoods: Vec<f64> =
        parts.iter().map(|part| part.parse()).collect::<Result<_, _>>().context(format!("GL={gl}"))?;
    let greatest = likelihoods.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Ok(likelihoods
        .iter()
        .map(|&likelihood| java::round((-10.0 * (likelihood - greatest)).min(f64::from(i32::MAX))) as i32)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::concordance::records::tests::contigs;

    fn encoder(samples: &[&str]) -> RecordEncoder {
        let info = [
            ("DP", "1", "Integer"),
            ("SOMATIC", "0", "Flag"),
            ("DB", "1", "String"),
            ("NONE", "0", "Integer"),
            ("FLAGS", "1", "Flag"),
            ("STATUS", "0", "Flag"),
        ];
        let info = info.map(|(id, number, kind)| (id.to_string(), InfoField::new(id, Some(number), Some(kind))));
        RecordEncoder::new(info, &samples.iter().map(|sample| sample.to_string()).collect::<Vec<_>>())
    }

    fn encode(encoder: &RecordEncoder, line: &str) -> String {
        let record = Record::parse(line.as_bytes().to_vec(), &contigs()).unwrap();
        let mut out = Vec::new();
        encoder.encode(&record, "TP", &mut out).unwrap();
        String::from_utf8(out).unwrap().strip_suffix('\n').unwrap().to_string()
    }

    #[test]
    fn site_fields_are_written_as_htsjdk_writes_them() {
        let encoder = encoder(&[]);
        assert_eq!(
            encode(&encoder, "1\t0100\trs1\tac\tgt,<DEL>,.\t45.125\tb;a;b\tZ=1;DP=10;A=x,,y;SOMATIC;B="),
            "1\t100\trs1\tAC\tGT,<DEL>\t45.13\ta;b\tA=x,,y;B=.;DP=10;SOMATIC;STATUS=TP;Z=1"
        );
        assert_eq!(encode(&encoder, "1\t100\t.\tA\t.\t.\t.\t."), "1\t100\t.\tA\t.\t.\t.\tSTATUS=TP");
        for (qual, expected) in
            [("100", "100"), ("0", "0"), ("-1", "."), ("-10", "."), ("12.5", "12.50"), ("1e3", "1000")]
        {
            let line = format!("1\t100\t.\tA\tC\t{qual}\tPASS\t.");
            assert_eq!(encode(&encoder, &line), format!("1\t100\t.\tA\tC\t{expected}\tPASS\tSTATUS=TP"), "{qual}");
        }
    }

    #[test]
    fn info_fields_are_written_as_htsjdk_writes_them() {
        let encoder = encoder(&[]);
        let info = |info: &str| {
            let line = encode(&encoder, &format!("1\t100\t.\tA\tC\t.\tPASS\t{info}"));
            line.rsplit('\t').next().unwrap().to_string()
        };
        // a flag set to 0 is dropped, a field that isn't a flag without a value is missing, the standard DB is a flag
        assert_eq!(info("SOMATIC=0;DP;DB=yes;UNKNOWN"), "DB;DP=.;STATUS=TP;UNKNOWN");
        // fields of no values are written as keys, the last of repeated fields counts, and the STATUS replaces any
        assert_eq!(info("NONE=3;FLAGS=1;DP=1;DP=2;STATUS=x"), "DP=2;FLAGS;NONE;STATUS=TP");
        assert_eq!(info("b=1;B=2;a=3"), "B=2;STATUS=TP;a=3;b=1");
    }

    #[test]
    fn genotypes_of_sorted_samples_are_written_as_read() {
        let encoder = encoder(&["normal", "tumor"]);
        let line = "1\t100\t.\tA\tC\t.\tPASS\t.\tGT:XX:AD:GQ\t0|0:.:10,0:35.6\t0/1:3:.";
        assert!(encode(&encoder, line).ends_with("\tGT:XX:AD:GQ\t0|0:.:10,0:35.6\t0/1:3:."));
    }

    #[test]
    fn genotypes_of_unsorted_samples_are_written_anew() {
        let encoder = encoder(&["tumor", "normal"]);
        let genotypes = |alleles: &str, columns: &str| {
            let line = encode(&encoder, &format!("1\t100\t.\t{alleles}\t.\tPASS\t.\t{columns}"));
            line.splitn(9, '\t').nth(8).unwrap().to_string()
        };
        // GT first, the other keys sorted, GQ rounded, a key missing from every sample left out, and missing trailing
        // values dropped
        assert_eq!(
            genotypes("A\tC", "GT:XX:GQ:AD:YY:DP\t0|1:.:35.6:3,4:y\t0/0:.:.:10,.:.:20"),
            "GT:AD:DP:GQ:YY\t0|1:3,4:.:36:y\t0/0:.:20"
        );
        // GL becomes PL, unless a PL came first; FT sorted, and PASS for a sample without filters
        assert_eq!(
            genotypes("A\tC", "GT:GL:FT\t0/1:-1,0,-2.5:b;a\t0:-0.1,-1,-2:PASS"),
            "GT:FT:PL\t0/1:a;b:10,0,25\t0:PASS:0,9,19"
        );
        assert_eq!(genotypes("A\tC", "GT:PL:GL\t0/1:1,0,2:-1,0,-2\t0/1:.:-1,0,-2"), "GT:PL\t0/1:1,0,2\t0/1");
        // repeated separators and no-calls
        assert_eq!(genotypes("A\tC,G", "GT\t1//2\t.|2"), "GT\t1/2\t.|2");
        // no GT, and a sample with every value missing
        assert_eq!(genotypes("A\tC", "DP:AD\t5:1,2\t.:."), "AD:DP\t1,2:5\t");
    }

    #[test]
    fn invalid_genotypes_are_errors() {
        let encoder = encoder(&["tumor", "normal"]);
        let encode = |columns: &str| {
            let line = format!("1\t100\t.\tA\tC\t.\tPASS\t.\t{columns}");
            let record = Record::parse(line.into_bytes(), &contigs()).unwrap();
            encoder.encode(&record, "TP", &mut Vec::new())
        };
        assert!(encode("GT\t0/1\t0/1").is_ok());
        assert!(encode("GT\t0/2\t0/1").is_err());
        assert!(encode("GT\t0/1").is_err());
        assert!(encode("AD:GT\t1,2:0/1\t1,2:0/1").is_err());
        assert!(encode("GT:AD\t0/1:1,2:5\t0/1").is_err());
        assert!(encode("GT:AD\t0/1:1,2\t:1,2").is_err());
    }
}
