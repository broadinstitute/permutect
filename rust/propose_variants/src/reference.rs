//! Reference bases from an indexed FASTA.

use std::ffi::CString;
use std::os::unix::ffi::OsStrExt as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use rust_htslib::htslib;

use crate::genome::{Contigs, Interval};
use crate::io::location::retrying;

/// An indexed FASTA, whose bases come upper-cased, with every base other than A, C, G and T as N.  Each thread opens
/// its own, since htslib's FASTA reader isn't thread-safe.
pub struct Reference {
    path: PathBuf,
    fasta: Fasta,
    contigs: Contigs,
    /// whether the reference has each of the reads' contigs
    has_contig: Vec<bool>,
}

impl Reference {
    /// Open a FASTA whose contigs in common with the reads have the same lengths.  As in GATK, the reads may have
    /// contigs that the reference lacks, such as viral sequences, whose loci can't be called.
    pub fn open(path: &Path, contigs: &Contigs) -> Result<Self> {
        let fasta = retrying(path, |_| Fasta::open(path))?;
        let mut has_contig = Vec::with_capacity(contigs.len());
        for contig in 0..contigs.len() {
            let name = contigs.name(contig);
            let length = fasta.length(name)?;
            ensure!(
                length.is_none_or(|length| length == contigs.length(contig)),
                "contig {name} has length {} in the reference but {} in the reads",
                length.unwrap_or_default(),
                contigs.length(contig)
            );
            has_contig.push(length.is_some());
        }
        Ok(Self { path: path.to_path_buf(), fasta, contigs: contigs.clone(), has_contig })
    }

    /// Whether the reference has one of the reads' contigs
    pub fn has_contig(&self, contig: usize) -> bool {
        self.has_contig[contig]
    }

    /// The bases of an interval, which must lie within its contig
    pub fn bases(&mut self, interval: &Interval) -> Result<Vec<u8>> {
        let name = self.contigs.name(interval.contig);
        let Self { path, fasta, .. } = self;
        let mut bases = retrying(path, |attempt| {
            if attempt > 1 {
                *fasta = Fasta::open(path)?;
            }
            fasta.fetch(name, interval.start - 1, interval.end - 1)
        })
        .with_context(|| format!("can't read reference bases of {name}:{}-{}", interval.start, interval.end))?;
        for base in &mut bases {
            *base = match base.to_ascii_uppercase() {
                upper @ (b'A' | b'C' | b'G' | b'T') => upper,
                _ => b'N',
            };
        }
        Ok(bases)
    }

    pub fn contig_length(&self, contig: usize) -> i64 {
        self.contigs.length(contig)
    }
}

/// htslib's reader of an indexed FASTA, local or remote, used directly because rust-htslib's doesn't check for
/// failures: a FASTA that can't be opened, or a read that fails, would be a null pointer
struct Fasta(*mut htslib::faidx_t);

// htslib's reader may move between threads, though not be shared by them
unsafe impl Send for Fasta {}

impl Fasta {
    /// A FASTA, with its .fai index, and its .gzi index if it's bgzipped, beside it
    fn open(path: &Path) -> Result<Self> {
        let location = CString::new(path.as_os_str().as_bytes())?;
        // SAFETY: location is a valid C string
        let reader = unsafe { htslib::fai_load(location.as_ptr()) };
        ensure!(!reader.is_null(), "can't open reference {} with its index", path.display());
        Ok(Self(reader))
    }

    /// The length of a contig, or None if the FASTA lacks it
    fn length(&self, name: &str) -> Result<Option<i64>> {
        let name = CString::new(name)?;
        // SAFETY: the reader is open and name is a valid C string
        let length = unsafe { htslib::faidx_seq_len64(self.0, name.as_ptr()) };
        Ok((length >= 0).then_some(length))
    }

    /// The bases from 0-based `start` to `end`, inclusive
    fn fetch(&self, name: &str, start: i64, end: i64) -> Result<Vec<u8>> {
        let c_name = CString::new(name)?;
        let mut length: htslib::hts_pos_t = 0;
        // SAFETY: the reader is open, c_name is a valid C string, and htslib returns a buffer of `length` bases that
        // the caller must free, or null on failure
        unsafe {
            let bases = htslib::faidx_fetch_seq64(self.0, c_name.as_ptr(), start, end, &mut length);
            ensure!(!bases.is_null() && length >= 0, "can't read {name}:{}-{} from the reference", start + 1, end + 1);
            let copy = std::slice::from_raw_parts(bases.cast::<u8>(), length as usize).to_vec();
            htslib::hts_free(bases.cast());
            Ok(copy)
        }
    }
}

impl Drop for Fasta {
    fn drop(&mut self) {
        // SAFETY: the reader is open, and isn't used after this
        unsafe { htslib::fai_destroy(self.0) }
    }
}

/// A reference that fetches bases in large blocks, for callers whose queries move along a contig
pub struct CachedReference {
    reference: Reference,
    block_size: i64,
    block: Interval,
    bases: Vec<u8>,
}

impl CachedReference {
    pub fn new(reference: Reference, block_size: i64) -> Self {
        Self { reference, block_size, block: Interval::new(0, 1, 0), bases: Vec::new() }
    }

    /// The bases of an interval, which must lie within its contig
    pub fn bases(&mut self, interval: &Interval) -> Result<&[u8]> {
        if !self.block.contains(interval) {
            let contig_length = self.reference.contig_length(interval.contig);
            let end = interval.end.max(interval.start + self.block_size - 1).min(contig_length);
            self.block = Interval::new(interval.contig, interval.start, end);
            self.bases = self.reference.bases(&self.block)?;
        }
        let offset = (interval.start - self.block.start) as usize;
        Ok(&self.bases[offset..offset + interval.len() as usize])
    }

    /// Whether the reference has one of the reads' contigs
    pub fn has_contig(&self, contig: usize) -> bool {
        self.reference.has_contig(contig)
    }

    /// The bases of an interval, which must lie within its contig, fetched by themselves, leaving the cached block as
    /// it is: for scattered queries away from the loci the block follows
    pub fn bases_uncached(&mut self, interval: &Interval) -> Result<Vec<u8>> {
        self.reference.bases(interval)
    }

    pub fn contig_length(&self, contig: usize) -> i64 {
        self.reference.contig_length(contig)
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{contigs_of, write_fasta};
    use super::*;

    #[test]
    fn contigs_in_common_must_have_the_same_lengths() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_fasta(dir.path(), &[("1", b"ACGTACGT"), ("2", b"acgtnnRY")]);
        // the reads may have a contig that the reference lacks
        let mut reference = Reference::open(&path, &contigs_of(&[("1", b"ACGTACGT"), ("virus", b"ACGT")])).unwrap();
        assert_eq!(reference.bases(&Interval::new(0, 2, 5)).unwrap(), b"CGTA");
        assert!(reference.has_contig(0) && !reference.has_contig(1));
        // reading a contig the reference lacks is an error, not a crash
        assert!(reference.bases(&Interval::new(1, 1, 4)).is_err());
        let mut reference = Reference::open(&path, &contigs_of(&[("2", b"ACGTACGT")])).unwrap();
        assert_eq!(reference.bases(&Interval::new(0, 1, 8)).unwrap(), b"ACGTNNNN");
        assert!(Reference::open(&path, &contigs_of(&[("1", b"ACGT")])).is_err());
        // as is opening a FASTA that isn't there
        assert!(Reference::open(&dir.path().join("missing.fasta"), &contigs_of(&[("1", b"ACGT")])).is_err());
    }

    #[test]
    fn a_cached_reference_moves_between_contigs() {
        let dir = tempfile::tempdir().unwrap();
        let fasta = [("1", &b"ACGTACGTAC"[..]), ("2", &b"TTGGCCAATT"[..])];
        let reference = Reference::open(&write_fasta(dir.path(), &fasta), &contigs_of(&fasta)).unwrap();
        let mut reference = CachedReference::new(reference, 4);
        assert_eq!(reference.bases(&Interval::new(0, 2, 3)).unwrap(), b"CG");
        // the same loci of another contig, then loci within that contig's block, then the first contig again
        assert_eq!(reference.bases(&Interval::new(1, 2, 3)).unwrap(), b"TG");
        assert_eq!(reference.bases(&Interval::new(1, 4, 5)).unwrap(), b"GC");
        assert_eq!(reference.bases(&Interval::new(0, 4, 5)).unwrap(), b"TA");
    }
}

#[cfg(test)]
pub mod testing {
    use std::fmt::Write as _;
    use std::path::{Path, PathBuf};

    use crate::genome::Contigs;

    /// Write a FASTA, with each contig's bases on one line, and its index into a directory
    pub fn write_fasta(dir: &Path, contigs: &[(&str, &[u8])]) -> PathBuf {
        let path = dir.join("reference.fasta");
        let (mut fasta, mut index) = (Vec::new(), String::new());
        for (name, bases) in contigs {
            fasta.extend_from_slice(format!(">{name}\n").as_bytes());
            let offset = fasta.len();
            fasta.extend_from_slice(bases);
            fasta.push(b'\n');
            writeln!(index, "{name}\t{}\t{offset}\t{}\t{}", bases.len(), bases.len(), bases.len() + 1).unwrap();
        }
        std::fs::write(&path, fasta).unwrap();
        std::fs::write(dir.join("reference.fasta.fai"), index).unwrap();
        path
    }

    pub fn contigs_of(contigs: &[(&str, &[u8])]) -> Contigs {
        Contigs::new(contigs.iter().map(|(name, bases)| (name.to_string(), bases.len() as i64)))
    }

    /// Bases that look random but are the same every time
    pub fn pseudorandom_bases(length: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        (0..length)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                b"ACGT"[(state >> 62) as usize]
            })
            .collect()
    }
}
