use std::{
    env, fs, io,
    path::{Path, PathBuf},
};

use serde::Deserialize;
use serde_json::json;

use crate::error::{Error, Result};

pub(crate) struct DataPaths {
    pub db: PathBuf,
    pub config: PathBuf,
}

impl DataPaths {
    pub fn resolve() -> Result<Self> {
        let dir = env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .ok_or_else(|| Error::new("CONFIG_ERROR", "LOCALAPPDATA must be an absolute path"))?
            .join("pi_session_rag");
        Ok(Self {
            db: dir.join("pi-rag.db"),
            config: dir.join("config.toml"),
        })
    }
}

#[derive(Deserialize)]
pub(crate) struct ModelPaths {
    pub onnx: PathBuf,
    pub tokenizer: PathBuf,
}

impl ModelPaths {
    pub fn read(config: &Path, section: &str) -> Result<Self> {
        let contents = fs::read_to_string(config).map_err(|err| {
            let code = if err.kind() == io::ErrorKind::NotFound {
                "CONFIG_NOT_FOUND"
            } else {
                "CONFIG_ERROR"
            };
            Error::new(code, err.to_string())
                .with_details(json!({"path": config.to_string_lossy()}))
        })?;
        let table: toml::Table = contents.parse().map_err(|_| {
            Error::new("CONFIG_ERROR", "Invalid TOML configuration")
                .with_details(json!({"path": config.to_string_lossy()}))
        })?;
        let paths: Self = table
            .get(section)
            .cloned()
            .ok_or_else(|| {
                Error::new("CONFIG_ERROR", format!("Missing config section: {section}"))
            })?
            .try_into()
            .map_err(|_| {
                Error::new(
                    "CONFIG_ERROR",
                    format!("Expected {section}.onnx and {section}.tokenizer paths"),
                )
            })?;
        let dir = config.parent().unwrap_or_else(|| Path::new("."));
        Ok(Self {
            onnx: model_file(dir, paths.onnx, &format!("{section}.onnx"))?,
            tokenizer: model_file(dir, paths.tokenizer, &format!("{section}.tokenizer"))?,
        })
    }
}

fn model_file(dir: &Path, path: PathBuf, setting: &str) -> Result<PathBuf> {
    let path = dir.join(path);
    let missing = || {
        Error::new(
            "MODEL_FILE_NOT_FOUND",
            format!("Model file not found: {setting}"),
        )
        .with_details(json!({"setting": setting, "path": path.to_string_lossy()}))
    };
    match fs::metadata(&path) {
        Ok(meta) if meta.is_file() => Ok(path),
        Ok(_) => Err(missing()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Err(missing()),
        Err(err) => Err(Error::new("MODEL_ERROR", err.to_string())
            .with_details(json!({"setting": setting, "path": path.to_string_lossy()}))),
    }
}
