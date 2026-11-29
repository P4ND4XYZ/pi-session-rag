use std::{
    collections::HashSet,
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

use serde_json::Value;

use crate::error::Error;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub id: String,
    pub kind: String,
    pub body: String,
    pub tool_name: Option<String>,
}

pub(crate) struct Session {
    pub id: String,
    pub entries: Vec<Entry>,
}

pub(crate) struct ReadError {
    pub error: Error,
    pub line: Option<usize>,
}

impl ReadError {
    fn invalid(line: usize, message: impl Into<String>) -> Self {
        Self {
            error: Error::new("INVALID_SESSION", message),
            line: Some(line),
        }
    }
}

impl Session {
    pub fn read(path: &Path) -> Result<Self, ReadError> {
        let file = File::open(path).map_err(|err| ReadError {
            error: Error::new("INPUT_ERROR", err.to_string()),
            line: None,
        })?;
        let mut records = BufReader::new(file)
            .lines()
            .enumerate()
            .map(|(index, line)| {
                let number = index + 1;
                let line = line.map_err(|err| ReadError::invalid(number, err.to_string()))?;
                let value: Value = serde_json::from_str(&line)
                    .map_err(|err| ReadError::invalid(number, err.to_string()))?;
                Ok((number, value))
            });
        let (_, header) = records
            .next()
            .ok_or_else(|| ReadError::invalid(1, "Missing session header"))??;
        let id = header["id"].as_str().filter(|id| !id.is_empty());
        let id = match id {
            Some(id) if header["type"] == "session" && header["version"].as_u64() == Some(3) => {
                id.to_owned()
            }
            _ => return Err(ReadError::invalid(1, "Expected a Pi v3 session header")),
        };
        let mut entries = Vec::new();
        let mut seen = HashSet::new();
        for record in records {
            let (line, record) = record?;
            let field_error = |err| ReadError::invalid(line, err);
            let kind = string(&record, "type").map_err(field_error)?;
            if kind == "session" {
                return Err(ReadError::invalid(line, "Unexpected session header"));
            }
            let entry_id = record["id"].as_str().filter(|id| !id.is_empty());
            if let Some(entry_id) = entry_id
                && !seen.insert(entry_id.to_owned())
            {
                return Err(ReadError::invalid(line, "Duplicate entry ID"));
            }
            if !matches!(
                kind,
                "message" | "branch_summary" | "compaction" | "custom_message"
            ) {
                continue;
            }
            let entry_id = entry_id
                .ok_or_else(|| ReadError::invalid(line, "Expected nonempty string field: id"))?;
            if let Some((kind, body, tool_name)) = extract(kind, &record).map_err(field_error)?
                && !body.trim().is_empty()
            {
                entries.push(Entry {
                    id: entry_id.to_owned(),
                    kind: kind.to_owned(),
                    body,
                    tool_name,
                });
            }
        }
        entries.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        Ok(Self { id, entries })
    }
}

fn string<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value[key]
        .as_str()
        .ok_or_else(|| format!("Expected string field: {key}"))
}

fn text(value: &Value) -> Result<String, String> {
    if let Some(text) = value.as_str() {
        return Ok(text.to_owned());
    }
    let blocks = value
        .as_array()
        .ok_or("Expected text or a content block array")?;
    let mut parts = Vec::new();
    for block in blocks {
        if string(block, "type")? == "text" {
            parts.push(string(block, "text")?);
        }
    }
    Ok(parts.join("\n"))
}

type Content<'a> = (&'a str, String, Option<String>);

fn extract<'a>(kind: &'a str, record: &'a Value) -> Result<Option<Content<'a>>, String> {
    if kind == "branch_summary" || kind == "compaction" {
        return Ok(Some((kind, string(record, "summary")?.to_owned(), None)));
    }

    let message = if kind == "message" {
        &record["message"]
    } else {
        record
    };
    let role = if kind == "message" {
        string(message, "role")?
    } else {
        "custom"
    };
    let (kind, body, tool_name) = match role {
        "user" | "assistant" => (role, text(&message["content"])?, None),
        "toolResult" => (
            role,
            text(&message["content"])?,
            Some(string(message, "toolName")?.to_owned()),
        ),
        "bashExecution" => {
            let command = string(message, "command")?;
            let output = string(message, "output")?;
            (
                role,
                if output.is_empty() {
                    command.to_owned()
                } else {
                    format!("{command}\n{output}")
                },
                None,
            )
        }
        "custom" => {
            if !message["display"]
                .as_bool()
                .ok_or("Expected boolean field: display")?
            {
                return Ok(None);
            }
            ("custom_message", text(&message["content"])?, None)
        }
        _ => return Ok(None),
    };
    Ok(Some((kind, body, tool_name)))
}
