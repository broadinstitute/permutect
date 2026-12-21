//! A bgzipped VCF or a BCF with a tabix or CSI index, read by region through htslib's synced VCF reader as
//! rust-htslib's bcf::IndexedReader reads it, but an error when htslib can't open the file.  bcf::IndexedReader takes
//! the 0 with which htslib's bcf_sr_add_reader reports a failure for success, and goes on to read a header that isn't
//! there, so that a remote file whose open failed, as when a request for it failed, crashed propose_variants with a
//! segfault instead of failing an attempt to be tried again (BG-46; rust-bio/rust-htslib#507 would fix it).

use std::ffi::{CStr, CString};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rust_htslib::bcf::{self, header::HeaderView};
use rust_htslib::htslib;

pub struct IndexedVcf {
    /// htslib's synced reader, with this file as its one reader
    readers: *mut htslib::bcf_srs_t,
    header: Arc<HeaderView>,
    /// the contig of the last fetch, whose records alone are read
    contig: Option<u32>,
}

// SAFETY: the synced reader belongs to this value alone, as rust-htslib's bcf::IndexedReader, which is Send, owns its own
unsafe impl Send for IndexedVcf {}

impl IndexedVcf {
    /// The file `name`, which may be a URL, with its index beside it
    pub fn open(name: &str) -> Result<Self> {
        let name = CString::new(name).context("a name with a null byte")?;
        // SAFETY: the synced reader is destroyed here if it isn't returned, and its first reader, which
        // bcf_sr_add_reader adds when it returns 1, has a header
        unsafe {
            let readers = htslib::bcf_sr_init();
            ensure!(!readers.is_null(), "can't make a reader");
            htslib::bcf_sr_set_opt(readers, htslib::bcf_sr_opt_t_BCF_SR_REQUIRE_IDX);
            if htslib::bcf_sr_add_reader(readers, name.as_ptr()) != 1 {
                let reason = error_text((*readers).errnum);
                htslib::bcf_sr_destroy(readers);
                bail!(reason);
            }
            let header = htslib::bcf_hdr_dup((*(*readers).readers).header);
            if header.is_null() {
                htslib::bcf_sr_destroy(readers);
                bail!("can't copy the header");
            }
            Ok(Self { readers, header: Arc::new(HeaderView::from_ptr(header)), contig: None })
        }
    }

    /// A record for [`read`](Self::read) to read into
    pub fn empty_record(&self) -> bcf::Record {
        bcf::Record::new(Arc::clone(&self.header))
    }

    /// Go to a position (0-based) of a contig, from which [`read`](Self::read) reads on to the end of the contig, and
    /// whether the file has records of the contig: htslib seeks only to the contigs of the index, which lacks those of
    /// the header without records
    pub fn fetch(&mut self, contig: &str, start: i64) -> bool {
        self.contig = None;
        let (Ok(rid), Ok(name)) = (self.header.name2rid(contig.as_bytes()), CString::new(contig)) else {
            return false;
        };
        // SAFETY: the synced reader is open
        if unsafe { htslib::bcf_sr_seek(self.readers, name.as_ptr(), start) } != 0 {
            return false;
        }
        self.contig = Some(rid);
        true
    }

    /// Read the next record of the contig of the last fetch into a record of [`empty_record`](Self::empty_record), or
    /// None after its last record
    pub fn read(&mut self, record: &mut bcf::Record) -> Option<Result<()>> {
        // SAFETY: the synced reader is open, and has its one reader's record first in that reader's buffer when
        // bcf_sr_next_line returns a nonzero mask of the readers with a record
        unsafe {
            if htslib::bcf_sr_next_line(self.readers) == 0 {
                let errnum = (*self.readers).errnum;
                return (errnum != 0).then(|| Err(anyhow!("can't read a record: {}", error_text(errnum))));
            }
            htslib::bcf_copy(record.inner, *(*(*self.readers).readers).buffer);
            htslib::bcf_unpack(record.inner, htslib::BCF_UN_ALL as i32);
        }
        (record.rid() == self.contig).then_some(Ok(()))
    }
}

impl Drop for IndexedVcf {
    fn drop(&mut self) {
        // SAFETY: the synced reader is open, and destroyed only here
        unsafe { htslib::bcf_sr_destroy(self.readers) }
    }
}

/// htslib's text for an error of a synced reader
fn error_text(errnum: htslib::bcf_sr_error) -> String {
    // SAFETY: bcf_sr_strerror returns a static string or strerror's
    unsafe { CStr::from_ptr(htslib::bcf_sr_strerror(errnum as i32)).to_string_lossy().into_owned() }
}
