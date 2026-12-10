mod cli;

fn main() -> std::process::ExitCode {
    match cli::run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{}", dekide::scrub_secrets(&error.to_string(), &[]));
            std::process::ExitCode::FAILURE
        }
    }
}
