use crate::artifact::{digest, Message};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::File,
    io::{BufRead, BufReader, Write},
    path::Path,
};
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Row {
    pub id: String,
    #[serde(default)]
    pub reference: bool,
    pub domain: String,
    pub source: String,
    #[serde(default)]
    pub split: String,
    #[serde(default)]
    pub messages: Vec<Message>,
    #[serde(default)]
    pub answer: String,
    #[serde(default)]
    pub rejected: String,
    #[serde(default)]
    pub document: String,
    #[serde(flatten)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}
pub fn read(path: &Path, assign: bool) -> Result<Vec<Row>> {
    read_sources(&[(path, false)], assign)
}
pub fn read_with_suite(train: &Path, suite: &Path) -> Result<Vec<Row>> {
    read_sources(&[(train, false), (suite, true)], false)
}
fn read_sources(inputs: &[(&Path, bool)], assign: bool) -> Result<Vec<Row>> {
    let mut ids = HashSet::new();
    let mut groups = HashMap::new();
    let mut prompts = HashSet::new();
    let mut rows = vec![];
    for &(path, held_out) in inputs {
        for (i, line) in BufReader::new(File::open(path)?).lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let mut row: Row =
                serde_json::from_str(&line).with_context(|| format!("row {}", i + 1))?;
            ensure!(
                !row.id.trim().is_empty()
                    && !row.domain.trim().is_empty()
                    && !row.source.trim().is_empty()
                    && ids.insert(row.id.clone()),
                "invalid metadata or duplicate id at line {}",
                i + 1
            );
            if inputs.len() > 1 {
                ensure!(
                    held_out != (row.split == "train"),
                    "unexpected split on {} in {}",
                    row.id,
                    path.display()
                );
            }
            row.source = row.source.trim().to_owned();
            row.domain = row.domain.trim().to_owned();
            if assign {
                let hash = digest(row.source.trim().as_bytes());
                let n = u32::from_str_radix(&hash[..8], 16)? % 100;
                row.split = if n < 80 {
                    "train"
                } else if n < 90 {
                    "validation"
                } else {
                    "test"
                }
                .into();
            }
            ensure!(
                matches!(row.split.as_str(), "train" | "validation" | "test"),
                "invalid split on {}",
                row.id
            );
            ensure!(
                groups
                    .insert(row.source.trim().to_owned(), row.split.clone())
                    .is_none_or(|s| s == row.split),
                "source crosses splits: {}",
                row.source
            );
            ensure!(
                row.document.trim().is_empty() != row.messages.is_empty(),
                "expected either document or messages: {}",
                row.id
            );
            let key = if row.messages.is_empty() {
                row.document
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                ensure!(
                    row.messages.last().unwrap().role == "user"
                        && row.messages.iter().all(|m| matches!(
                            m.role.as_str(),
                            "user" | "system" | "assistant"
                        ) && !m.content.trim().is_empty())
                        && !row.answer.trim().is_empty(),
                    "invalid conversation: {}",
                    row.id
                );
                serde_json::to_string(
                    &row.messages
                        .iter()
                        .map(|m| {
                            (
                                &m.role,
                                m.content.split_whitespace().collect::<Vec<_>>().join(" "),
                            )
                        })
                        .collect::<Vec<_>>(),
                )?
            };
            ensure!(prompts.insert(key), "duplicate example: {}", row.id);
            rows.push(row);
        }
    }
    ensure!(!rows.is_empty(), "empty dataset");
    Ok(rows)
}
pub fn split(input: &Path, out: &Path) -> Result<()> {
    let rows = read(input, true)?;
    let mut f = File::create_new(out)?;
    for row in rows {
        writeln!(f, "{}", serde_json::to_string(&row)?)?
    }
    Ok(())
}
