//! Remote reads that stall fail, rather than waiting forever.  htslib reads URLs, such as gs://bucket/file, through
//! libcurl but sets no timeout on its transfers, so when a connection goes silent without closing, htslib's read waits
//! for it forever.  On Linux, build.rs has the linker send htslib's calls of curl_easy_init here, to give each transfer
//! htslib starts a low speed limit, which the transfers that its seeks start copy (curl_easy_duphandle).  libcurl then
//! fails a transfer that receives fewer than STALL_SPEED bytes per second for STALL_SECONDS, though not while it's
//! paused, as htslib pauses its transfers between reads, and the read waiting on it fails, so that
//! `location::retrying` reopens the file and reads on.

use std::ffi::c_long;

use curl_sys::{CURL, CURLOPT_LOW_SPEED_LIMIT, CURLOPT_LOW_SPEED_TIME, curl_easy_setopt};

/// A transfer that receives fewer bytes per second than this ...
const STALL_SPEED: c_long = 1;
/// ... for this many seconds has stalled.  The unit tests wait less.
const STALL_SECONDS: c_long = if cfg!(test) { 2 } else { 60 };

unsafe extern "C" {
    /// libcurl's curl_easy_init, by the name that --wrap gives it
    fn __real_curl_easy_init() -> *mut CURL;
}

/// What htslib calls in place of curl_easy_init: a new transfer, as from curl_easy_init, with a low speed limit
#[unsafe(no_mangle)]
pub extern "C" fn __wrap_curl_easy_init() -> *mut CURL {
    // SAFETY: curl_easy_init takes no arguments and returns a new handle or null, and curl_easy_setopt takes these
    // options' values as longs.  A failure to set them leaves the transfer as htslib would have had it.
    unsafe {
        let easy = __real_curl_easy_init();
        if !easy.is_null() {
            curl_easy_setopt(easy, CURLOPT_LOW_SPEED_LIMIT, STALL_SPEED);
            curl_easy_setopt(easy, CURLOPT_LOW_SPEED_TIME, STALL_SECONDS);
        }
        easy
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::path::Path;
    use std::sync::mpsc;
    use std::time::Duration;

    use crate::io::location::{open_text, retrying};

    /// The URL of a local HTTP server of `body`, whose first response stalls after `sent` bytes, holding its connection
    /// open, and whose later responses are whole
    fn serve_stalling_once(body: Vec<u8>, sent: usize) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/lines.txt", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let mut stalled = Vec::new();
            for (n, stream) in listener.incoming().enumerate() {
                let mut stream = stream.unwrap();
                // the request's lines, through the blank one that ends its headers
                let mut request = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                while request.read_line(&mut line).unwrap() > 2 {
                    line.clear();
                }
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len()).unwrap();
                if n == 0 {
                    stream.write_all(&body[..sent]).unwrap();
                    stalled.push(stream);
                } else {
                    stream.write_all(&body).unwrap();
                }
            }
        });
        url
    }

    #[test]
    fn stalled_reads_fail_and_are_tried_again() {
        let body: Vec<u8> = (0..20_000).flat_map(|n| format!("line {n}\n").into_bytes()).collect();
        let url = serve_stalling_once(body.clone(), 50_000);
        // read on another thread, so that a read that hangs fails the test instead of hanging it
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || sender.send(retrying(Path::new(&url), |_| open_text(Path::new(&url)))));
        let text = receiver.recv_timeout(Duration::from_secs(60)).expect("the stalled read hung").unwrap();
        assert_eq!(text.into_bytes(), body);
    }
}
