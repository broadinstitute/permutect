use anyhow::Result;

use mutect2::Mutect2Args;
use mutect2::ca_bundle_for_htslib;

fn main() -> Result<()> {
    if let Some(bundle) = ca_bundle_for_htslib() {
        // SAFETY: no other thread is running yet to read the environment
        unsafe { std::env::set_var("CURL_CA_BUNDLE", bundle) };
    }
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    mutect2::run(Mutect2Args::parse_gatk_style(std::env::args_os()).validate()?)
}
