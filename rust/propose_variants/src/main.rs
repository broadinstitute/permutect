use anyhow::Result;
use log::warn;

use propose_variants::ProposeVariantsArgs;
use propose_variants::ca_bundle_for_htslib;

#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> Result<()> {
    if let Some(bundle) = ca_bundle_for_htslib() {
        // SAFETY: no other thread is running yet to read the environment
        unsafe { std::env::set_var("CURL_CA_BUNDLE", bundle) };
    }
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = ProposeVariantsArgs::parse_gatk_style(std::env::args_os()).validate()?;
    // htslib takes the requester-pays project only from the environment
    if let Some(project) = &args.gcs_project_for_requester_pays {
        // SAFETY: no other thread is running yet to read the environment
        unsafe { std::env::set_var("GCS_REQUESTER_PAYS_PROJECT", project) };
    }
    if std::env::var_os("GCS_REQUESTER_PAYS_PROJECT").is_some() && std::env::var_os("GCS_OAUTH_TOKEN").is_none() {
        warn!("htslib bills the requester-pays project only given an access token in GCS_OAUTH_TOKEN");
    }
    propose_variants::run(args)
}
