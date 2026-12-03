//! concordance: GATK's Concordance, which evaluates a VCF of calls against a VCF of truth variants

use anyhow::Result;

use propose_variants::ca_bundle_for_htslib;
use propose_variants::concordance::{ConcordanceArgs, run};

fn main() -> Result<()> {
    if let Some(bundle) = ca_bundle_for_htslib() {
        // SAFETY: no other thread is running yet to read the environment
        unsafe { std::env::set_var("CURL_CA_BUNDLE", bundle) };
    }
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    run(ConcordanceArgs::parse_gatk_style(std::env::args_os()))
}
