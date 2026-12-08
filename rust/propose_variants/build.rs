//! On Linux, htslib's calls of libcurl's curl_easy_init go to `__wrap_curl_easy_init` in io/stalls.rs, which gives each
//! transfer htslib starts a low speed limit, so that remote reads that stall fail, and are tried again, instead of
//! waiting forever.  macOS's linker has no --wrap.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo::rustc-link-arg=-Wl,--wrap=curl_easy_init");
        // the binaries take the wrapper from the crate's library, which the linker reads before htslib, so it must look
        // for the wrapper from the start
        println!("cargo::rustc-link-arg=-Wl,--undefined=__wrap_curl_easy_init");
    }
}
