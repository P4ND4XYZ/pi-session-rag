use std::{fs, io, path::Path};

use rusqlite::{Connection, OpenFlags};
use serde_json::json;

use crate::error::{Error, Result};

pub fn open_import(path: &Path) -> Result<Connection> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent).map_err(|err| Error::new("DB_ERROR", err.to_string()))?;
    }
    let conn = Connection::open(path)?;
    conn.execute_batch(include_str!("schema.sql"))?;
    Ok(conn)
}

pub fn open_search(path: &Path) -> Result<Connection> {
    match fs::metadata(path) {
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Err(Error::new("DB_NOT_FOUND", "Database not found")
                .with_details(json!({"path": path.to_string_lossy()})));
        }
        Err(err) => return Err(Error::new("DB_ERROR", err.to_string())),
        Ok(_) => {}
    }
    Ok(Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY,
    )?)
}
