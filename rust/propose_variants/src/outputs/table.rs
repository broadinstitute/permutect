//! GATK's tables: tab-separated values under a header line of column names, which metadata lines such as the sample's
//! (`#<METADATA>SAMPLE=tumor`) may precede.

use std::fmt::Display;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};

/// Create a table and write its sample metadata line, if it has a sample, and its header line
pub fn create(
    path: &Path,
    sample: Option<&str>,
    columns: impl IntoIterator<Item = impl Display>,
) -> Result<BufWriter<File>> {
    let mut writer =
        BufWriter::new(File::create(path).with_context(|| format!("can't create table {}", path.display()))?);
    write_header(&mut writer, sample, columns).with_context(|| format!("can't write table {}", path.display()))?;
    Ok(writer)
}

/// Write a table's sample metadata line, if it has a sample, and its header line
fn write_header(
    writer: &mut impl Write,
    sample: Option<&str>,
    columns: impl IntoIterator<Item = impl Display>,
) -> io::Result<()> {
    if let Some(sample) = sample {
        writeln!(writer, "#<METADATA>SAMPLE={sample}")?;
    }
    write_row(writer, columns)
}

/// Write a line of tab-separated fields
pub fn write_row(writer: &mut impl Write, fields: impl IntoIterator<Item = impl Display>) -> io::Result<()> {
    for (n, field) in fields.into_iter().enumerate() {
        if n > 0 {
            writer.write_all(b"\t")?;
        }
        write!(writer, "{field}")?;
    }
    writer.write_all(b"\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_rows() {
        let mut text = Vec::new();
        write_header(&mut text, Some("tumor sample"), ["a", "b"]).unwrap();
        write_row(&mut text, [1, 2]).unwrap();
        write_header(&mut text, None, ["c"]).unwrap();
        assert_eq!(String::from_utf8(text).unwrap(), "#<METADATA>SAMPLE=tumor sample\na\tb\n1\t2\nc\n");
    }
}
