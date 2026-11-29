use std::{path::PathBuf, process::ExitCode};

use clap::{Parser, Subcommand, error::ErrorKind};
use serde_json::{Value, json};

use crate::{
    config::DataPaths,
    db,
    error::{Error, Result},
    import::{self, Sources},
    model::{OnnxEmbedder, OnnxReranker},
    search,
};

#[derive(Parser)]
#[command(disable_help_subcommand = true)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Import {
        path: PathBuf,
    },
    Search {
        #[arg(value_parser = nonblank)]
        query: String,
        #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u32).range(1..=30))]
        limit: u32,
    },
}

fn nonblank(query: &str) -> std::result::Result<String, &'static str> {
    if query.trim().is_empty() {
        Err("expected a nonblank query")
    } else {
        Ok(query.to_owned())
    }
}

pub fn run() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(err) if err.kind() == ErrorKind::DisplayHelp => {
            print!("{err}");
            return ExitCode::SUCCESS;
        }
        Err(err) => return fail(2, Error::new("INVALID_ARGUMENT", err.to_string())),
    };
    match execute(cli.command) {
        Ok((code, response)) => {
            println!("{response}");
            ExitCode::from(code)
        }
        Err(error) => fail(1, error),
    }
}

fn fail(code: u8, error: Error) -> ExitCode {
    eprintln!("{}", json!({"status": "error", "error": error}));
    ExitCode::from(code)
}

fn execute(command: Command) -> Result<(u8, Value)> {
    match command {
        Command::Import { path } => {
            let sources = Sources::collect(&path)?;
            let data = DataPaths::resolve()?;
            let mut conn = db::open_import(&data.db)?;
            let result = import::import(&mut conn, sources, &mut OnnxEmbedder::new(data.config))?;
            let (code, status) = if result.counts.failed > 0 {
                (1, "partial")
            } else {
                (0, "ok")
            };
            Ok((
                code,
                json!({
                    "status": status,
                    "counts": result.counts,
                    "new_embeddings": result.new_embeddings,
                    "failures": result.failures
                }),
            ))
        }
        Command::Search { query, limit } => {
            let data = DataPaths::resolve()?;
            let conn = db::open_search(&data.db)?;
            if !search::has_searchable_chunks(&conn)? {
                return Ok((0, json!({"status": "ok", "results": []})));
            }
            let mut embedder = OnnxEmbedder::new(data.config.clone());
            let mut reranker = OnnxReranker::load(&data.config)?;
            let results =
                search::search(&conn, &query, limit as usize, &mut embedder, &mut reranker)?;
            Ok((0, json!({"status": "ok", "results": results})))
        }
    }
}
