use std::{
    fs, io,
    path::{Path, PathBuf},
};

use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::{
    chunk,
    error::{Error, Result},
    model::{DOCUMENT_PREFIX, Embedder, validate_embedding},
    session::{Entry, Session},
};

#[derive(Debug, Default, Serialize)]
pub struct Counts {
    pub created: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub failed: usize,
}

#[derive(Debug, Serialize)]
pub struct Failure {
    pub source_path: String,
    pub code: &'static str,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
}

impl Failure {
    fn new(source_path: PathBuf, error: Error, line: Option<usize>) -> Self {
        Self {
            source_path: source_path.to_string_lossy().into_owned(),
            code: error.code,
            message: error.message,
            line,
            details: error.details,
        }
    }
}

#[derive(Debug, Default, Serialize)]
pub struct Outcome {
    pub counts: Counts,
    pub new_embeddings: usize,
    pub failures: Vec<Failure>,
}

pub struct Sources {
    files: Vec<PathBuf>,
    failures: Vec<Failure>,
}

impl Sources {
    pub fn collect(path: &Path) -> Result<Self> {
        let meta = fs::metadata(path).map_err(|err| {
            let code = if err.kind() == io::ErrorKind::NotFound {
                "INPUT_NOT_FOUND"
            } else {
                "INPUT_ERROR"
            };
            Error::new(code, err.to_string()).with_details(json!({"path": path.to_string_lossy()}))
        })?;
        let mut sources = Self {
            files: Vec::new(),
            failures: Vec::new(),
        };
        if meta.is_file() {
            sources.files.push(path.to_owned());
        } else if meta.is_dir() {
            let mut pending = vec![path.to_owned()];
            while let Some(dir) = pending.pop() {
                sources.scan_dir(&dir, &mut pending);
            }
            sources.files.sort_unstable();
            sources
                .failures
                .sort_by(|a, b| a.source_path.cmp(&b.source_path));
        } else {
            return Err(Error::new("INPUT_ERROR", "Expected a file or directory"));
        }
        Ok(sources)
    }

    fn scan_dir(&mut self, dir: &Path, pending: &mut Vec<PathBuf>) {
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(err) => return self.discovery_failure(dir, err),
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(err) => {
                    self.discovery_failure(dir, err);
                    continue;
                }
            };
            let path = entry.path();
            match entry.file_type() {
                Ok(ty) if ty.is_dir() => pending.push(path),
                Ok(ty) if ty.is_file() && path.extension().is_some_and(|ext| ext == "jsonl") => {
                    self.files.push(path);
                }
                Ok(_) => {}
                Err(err) => self.discovery_failure(&path, err),
            }
        }
    }

    fn discovery_failure(&mut self, path: &Path, error: io::Error) {
        self.failures.push(Failure::new(
            path.to_owned(),
            Error::new("INPUT_ERROR", error.to_string()),
            None,
        ));
    }
}

pub fn import(
    conn: &mut Connection,
    sources: Sources,
    embedder: &mut impl Embedder,
) -> Result<Outcome> {
    let mut outcome = Outcome {
        failures: sources.failures,
        ..Outcome::default()
    };
    for path in sources.files {
        let canonical = match fs::canonicalize(&path) {
            Ok(path) => path,
            Err(err) => {
                outcome.failures.push(Failure::new(
                    path,
                    Error::new("INPUT_ERROR", err.to_string()),
                    None,
                ));
                continue;
            }
        };
        let source = display_path(&canonical);
        let session = match Session::read(&canonical) {
            Ok(session) => session,
            Err(err) => {
                outcome
                    .failures
                    .push(Failure::new(source, err.error, err.line));
                continue;
            }
        };
        match store(conn, &source, session, embedder) {
            Ok((Change::Created, count)) => {
                outcome.counts.created += 1;
                outcome.new_embeddings += count;
            }
            Ok((Change::Updated, count)) => {
                outcome.counts.updated += 1;
                outcome.new_embeddings += count;
            }
            Ok((Change::Unchanged, _)) => outcome.counts.unchanged += 1,
            Err(err) => outcome.failures.push(Failure::new(source, err, None)),
        }
    }
    outcome.counts.failed = outcome.failures.len();
    if outcome.counts.failed > 0
        && outcome.counts.created + outcome.counts.updated + outcome.counts.unchanged == 0
    {
        return Err(Error::new("IMPORT_FAILED", "No session could be imported")
            .with_details(json!({"failures": outcome.failures})));
    }
    Ok(outcome)
}

fn display_path(canonical: &Path) -> PathBuf {
    #[cfg(windows)]
    if let Some(path) = canonical.to_str() {
        if let Some(unc) = path.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{unc}"));
        }
        if let Some(disk) = path.strip_prefix(r"\\?\")
            && disk.as_bytes().get(1) == Some(&b':')
        {
            return PathBuf::from(disk);
        }
    }
    canonical.to_owned()
}

enum Change {
    Created,
    Updated,
    Unchanged,
}

fn store(
    conn: &mut Connection,
    source: &Path,
    session: Session,
    embedder: &mut impl Embedder,
) -> Result<(Change, usize)> {
    let source = source
        .to_str()
        .ok_or_else(|| Error::new("INPUT_ERROR", "Path is not valid Unicode"))?;
    let tx = conn.transaction()?;
    let stored: Option<(i64, String)> = tx
        .query_row(
            "SELECT id, source_path FROM sessions WHERE pi_session_id = ?1",
            [&session.id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    let (change, session_id) = if let Some((id, path)) = stored {
        if path != source {
            return Err(Error::new(
                "SESSION_CONFLICT",
                format!("Session ID is already registered from {path}"),
            ));
        }
        if unchanged(&tx, id, &session.entries)? {
            return Ok((Change::Unchanged, 0));
        }
        tx.execute("DELETE FROM entries WHERE session_id = ?1", [id])?;
        (Change::Updated, id)
    } else {
        tx.execute(
            "INSERT INTO sessions (pi_session_id, source_path) VALUES (?1, ?2)",
            params![session.id, source],
        )?;
        (Change::Created, tx.last_insert_rowid())
    };

    let mut new_embeddings = 0;
    for entry in session.entries {
        tx.execute(
            "INSERT INTO entries (session_id, pi_entry_id, kind, body, tool_name) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![session_id, entry.id, entry.kind, entry.body, entry.tool_name],
        )?;
        let entry_id = tx.last_insert_rowid();
        for (chunk_no, range) in chunk::split(&entry.body, embedder)?.into_iter().enumerate() {
            let input = format!("{DOCUMENT_PREFIX}{}", &entry.body[range.clone()]);
            let hash: [u8; 32] = Sha256::digest(input.as_bytes()).into();
            let existing: Option<i64> = tx
                .query_row(
                    "SELECT id FROM embeddings WHERE input_hash = ?1",
                    [&hash[..]],
                    |row| row.get(0),
                )
                .optional()?;
            let embedding_id = if let Some(id) = existing {
                id
            } else {
                let vector = embedder.embed(&input)?;
                validate_embedding(&vector)?;
                let blob: Vec<u8> = vector
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                tx.execute(
                    "INSERT INTO embeddings (input_hash, vector) VALUES (?1, ?2)",
                    params![&hash[..], blob],
                )?;
                new_embeddings += 1;
                tx.last_insert_rowid()
            };
            tx.execute(
                "INSERT INTO chunks (entry_id, chunk_no, start_byte, end_byte, embedding_id) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![entry_id, chunk_no as i64, range.start as i64, range.end as i64, embedding_id],
            )?;
        }
    }
    // Keep unreferenced vectors as an input-keyed cache; only attached chunks are searchable.
    tx.commit()?;
    Ok((change, new_embeddings))
}

fn unchanged(conn: &Connection, session: i64, expected: &[Entry]) -> Result<bool> {
    let mut stmt = conn.prepare("SELECT pi_entry_id, kind, body, tool_name FROM entries WHERE session_id = ?1 ORDER BY pi_entry_id")?;
    let mut rows = stmt.query([session])?;
    for entry in expected {
        let Some(row) = rows.next()? else {
            return Ok(false);
        };
        if row.get::<_, String>(0)? != entry.id
            || row.get::<_, String>(1)? != entry.kind
            || row.get::<_, String>(2)? != entry.body
            || row.get::<_, Option<String>>(3)? != entry.tool_name
        {
            return Ok(false);
        }
    }
    Ok(rows.next()?.is_none())
}
