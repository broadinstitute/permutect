//! Opening the inputs that htslib reads, which may be local files or URLs such as gs://bucket/file on Google Cloud
//! Storage.  htslib takes the access token for gs:// from GCS_OAUTH_TOKEN or, rereading it as the token expires, from
//! the file that HTS_AUTH_LOCATION names, which may hold the JSON that the GCP metadata server returns for a token.

use std::io::Read as _;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use log::warn;
use rust_htslib::{bam, bam::Read as _, bcf, bcf::Read as _, bgzf};
use url::Url;

use super::indexed_vcf::IndexedVcf;

/// Where Linux distributions and macOS keep the certificates of the certificate authorities
const CA_BUNDLES: [&str; 5] = [
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/ca-bundle.pem",
    "/etc/ssl/cert.pem",
    "/usr/local/etc/openssl/cert.pem",
];

/// Unless CURL_CA_BUNDLE names one, the system's bundle of certificate authorities, with which htslib's libcurl, which
/// is built with its own OpenSSL, checks the certificates of https:// and gs:// servers
pub fn ca_bundle_for_htslib() -> Option<&'static str> {
    if std::env::var_os("CURL_CA_BUNDLE").is_some() {
        return None;
    }
    CA_BUNDLES.into_iter().find(|bundle| Path::new(bundle).is_file())
}

/// Whether a path is a URL, such as gs://bucket/file, rather than a local file
pub fn is_url(path: &Path) -> bool {
    path.to_str().is_some_and(|path| path.contains("://"))
}

/// How many times a read of a remote file is tried.  Cloud Storage expects its clients to retry requests that fail
/// with errors such as HTTP 500, but htslib doesn't, so a read of a remote file that fails is tried again, after waits
/// that double from FIRST_RETRY_WAIT to at most MAX_RETRY_WAIT, about two minutes in all.
/// On Linux, a read whose transfer stalls fails too, and is tried again (io/stalls.rs).
const REMOTE_ATTEMPTS: u32 = 8;
const FIRST_RETRY_WAIT: Duration = Duration::from_secs(1);
const MAX_RETRY_WAIT: Duration = Duration::from_secs(60);

/// The result of `attempt`, which is given the number of the attempt, from 1, and is tried again if it fails and
/// `path` is remote.  An attempt after a failure must reopen the file, since htslib's reader of a remote file can't
/// recover from a failed request.
pub fn retrying<T>(path: &Path, attempt: impl FnMut(u32) -> Result<T>) -> Result<T> {
    retrying_after(path, FIRST_RETRY_WAIT, attempt)
}

fn retrying_after<T>(path: &Path, first_wait: Duration, mut attempt: impl FnMut(u32) -> Result<T>) -> Result<T> {
    let mut wait = first_wait;
    for number in 1.. {
        match attempt(number) {
            Err(error) if is_url(path) && number < REMOTE_ATTEMPTS => {
                warn!("{error:#}, reading {}; trying again in {} s", path.display(), wait.as_secs_f64());
                std::thread::sleep(wait);
                wait = (wait * 2).min(MAX_RETRY_WAIT);
            }
            result => return result.with_context(|| format!("reading {}", path.display())),
        }
    }
    unreachable!("the attempts end")
}

fn url_of(text: &str) -> Result<Url> {
    Url::parse(text).with_context(|| format!("{text} is not a valid URL"))
}

/// A reader that htslib opens from a path, which may be a URL
fn open<'a, R>(
    path: &'a Path,
    from_path: impl FnOnce(&'a Path) -> rust_htslib::errors::Result<R>,
    from_url: impl FnOnce(&Url) -> rust_htslib::errors::Result<R>,
) -> Result<R> {
    Ok(if is_url(path) { from_url(&url_of(&path.display().to_string())?)? } else { from_path(path)? })
}

/// An indexed BAM or CRAM, whose index is `index` if given, or else beside it as <file>.bai, <file>.crai, <file>.csi
/// or, for <name>.bam, <name>.bai.  htslib copies the index of a remote file to the working directory unless it's given.
pub fn open_indexed_reads(path: &Path, index: Option<&Path>) -> Result<bam::IndexedReader> {
    let reader = match index {
        Some(index) if is_url(path) => {
            // htslib reads an index named after the file and "##idx##"
            let url = url_of(&format!("{}##idx##{}", path.display(), index.display()))?;
            bam::IndexedReader::from_url(&url).map_err(Into::into)
        }
        Some(index) if is_url(index) => {
            bail!("the remote index {} of the local reads {}", index.display(), path.display())
        }
        Some(index) => bam::IndexedReader::from_path_and_index(path, index).map_err(Into::into),
        None => open(path, bam::IndexedReader::from_path, bam::IndexedReader::from_url),
    };
    let reader = reader.and_then(|reader| {
        // rust-htslib doesn't check that htslib read the header, which it reads apart from the index (BG-46)
        ensure!(!reader.header().inner_ptr().is_null(), "can't read the header");
        Ok(reader)
    });
    reader.with_context(|| format!("can't open indexed reads {}", path.display()))
}

/// A VCF, read from start to end
pub fn open_vcf(path: &Path) -> Result<bcf::Reader> {
    let reader = open(path, bcf::Reader::from_path, bcf::Reader::from_url).and_then(|reader| {
        // rust-htslib doesn't check that htslib read the header (BG-46)
        // SAFETY: the pointer is only compared with null
        ensure!(!unsafe { reader.header().as_ptr() }.is_null(), "can't read the header");
        Ok(reader)
    });
    reader.with_context(|| format!("can't open {}", path.display()))
}

/// A VCF with a tabix or CSI index beside it, read by region
pub fn open_indexed_vcf(path: &Path) -> Result<IndexedVcf> {
    let name = match path.to_str() {
        Some(name) if is_url(path) => url_of(name)?.to_string(),
        Some(name) => name.to_string(),
        None => bail!("{} is not UTF-8", path.display()),
    };
    IndexedVcf::open(&name).with_context(|| format!("can't open indexed {}", path.display()))
}

/// The whole of a text file, plain, gzipped or bgzipped
pub fn open_text(path: &Path) -> Result<String> {
    let mut text = String::new();
    open(path, bgzf::Reader::from_path, bgzf::Reader::from_url)
        .with_context(|| format!("can't open {}", path.display()))?
        .read_to_string(&mut text)
        .with_context(|| format!("can't read {}", path.display()))?;
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_have_a_scheme() {
        assert!(is_url(Path::new("gs://bucket/reads.bam")));
        assert!(is_url(Path::new("https://example.com/reads.bam")));
        assert!(!is_url(Path::new("/data/reads.bam")));
        assert!(!is_url(Path::new("reads.bam")));
    }

    #[test]
    fn only_reads_of_remote_files_are_retried() {
        let failing_until = |successful: u32, path: &str| {
            let mut attempts = Vec::new();
            let result = retrying_after(Path::new(path), Duration::ZERO, |number| {
                attempts.push(number);
                if number < successful { bail!("failed") } else { Ok(number) }
            });
            (result.ok(), attempts.len())
        };
        assert_eq!(failing_until(3, "gs://bucket/variants.vcf.gz"), (Some(3), 3));
        assert_eq!(failing_until(REMOTE_ATTEMPTS + 1, "gs://bucket/variants.vcf.gz"), (None, REMOTE_ATTEMPTS as usize));
        assert_eq!(failing_until(2, "variants.vcf.gz"), (None, 1));
        assert_eq!(failing_until(1, "variants.vcf.gz"), (Some(1), 1));
    }

    /// htslib's synced VCF reader returns 0 when it can't open a file or its index, as when a request for a remote file
    /// fails, which rust-htslib's bcf::IndexedReader took for success before reading the header that the reader lacks,
    /// so that propose_variants crashed with a segfault instead of trying again (BG-46).  htslib opens a file:// URL as
    /// it opens a remote file, without the check of rust-htslib's from_path that a local file exists.
    #[test]
    fn an_indexed_vcf_that_cant_be_opened_is_an_error_that_is_tried_again() {
        use std::io::Write as _;
        let dir = tempfile::tempdir().unwrap();
        let mut writer = bgzf::Writer::from_path(dir.path().join("unindexed.vcf.gz")).unwrap();
        writer.write_all(b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n").unwrap();
        drop(writer);
        for name in ["missing.vcf.gz", "unindexed.vcf.gz"] {
            let url = format!("file://{}", dir.path().join(name).display());
            let mut attempts = 0;
            let result = retrying_after(Path::new(&url), Duration::ZERO, |_| {
                attempts += 1;
                open_indexed_vcf(Path::new(&url))
            });
            let Err(error) = result else { panic!("opened {url}") };
            assert_eq!(attempts, REMOTE_ATTEMPTS, "{url}");
            assert!(format!("{error:#}").contains(&format!("can't open indexed {url}")), "{error:#}");
        }
    }

    /// rust-htslib's VCF reader doesn't check that htslib read the header, which reading records then dereferences
    #[test]
    fn a_vcf_whose_header_cant_be_read_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("headless.vcf");
        std::fs::write(&path, "##fileformat=VCFv4.2\n").unwrap(); // no #CHROM line
        let Err(error) = open_vcf(&path) else { panic!("opened a VCF without a header") };
        assert!(format!("{error:#}").contains("header"), "{error:#}");
    }

    #[test]
    fn a_remote_index_of_local_reads_is_an_error() {
        let error = open_indexed_reads(Path::new("reads.bam"), Some(Path::new("gs://bucket/reads.bai"))).unwrap_err();
        assert!(format!("{error:#}").contains("remote index"));
    }
}
