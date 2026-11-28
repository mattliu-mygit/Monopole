//! The run database, schema v12, as the run store writes it (`runs/store.py`). Reads open it
//! read-only, so a reader never takes the write lock or wakes the server's change watcher.

use std::collections::HashMap;
use std::path::Path;

use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags, params};
use serde_json::Value;

use crate::failure::{Failure, Result, configuration};

pub const SCHEMA_VERSION: i64 = crate::runs::store::SCHEMA_VERSION;
pub const STAGES: [&str; 3] = ["scoring", "judging", "reflecting"];

/// One result row, by column name, as JSON values: SQLite integers, reals, and text keep their
/// types, as Python's sqlite3 returns them.
pub type Row = HashMap<String, Value>;

/// A read-only connection to the run database, or None when no server has created it yet.
pub fn open_read(path: &Path) -> Result<Option<Connection>> {
    if !path.exists() {
        return Ok(None);
    }
    let connection = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    connection.busy_timeout(std::time::Duration::from_millis(5000))?;
    let version: i64 = connection.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if version == 0 {
        return Ok(None);
    }
    if version != SCHEMA_VERSION {
        return Err(configuration(format!(
            "unsupported run database schema: {version}; this Monopole reads schema \
             {SCHEMA_VERSION} ({})",
            path.display()
        )));
    }
    Ok(Some(connection))
}

/// Every row `sql` returns.
pub fn query(
    connection: &Connection,
    sql: &str,
    parameters: impl rusqlite::Params,
) -> Result<Vec<Row>> {
    let mut statement = connection.prepare(sql)?;
    let names: Vec<String> = statement.column_names().map(str::to_string).collect();
    let rows = statement.query_map(parameters, |row| {
        let mut found = Row::new();
        for (index, name) in names.iter().enumerate() {
            let value = match row.get_ref(index)? {
                ValueRef::Null | ValueRef::Blob(_) => Value::Null,
                ValueRef::Integer(number) => Value::from(number),
                ValueRef::Real(number) => crate::text::float(number),
                ValueRef::Text(text) => Value::from(String::from_utf8_lossy(text).into_owned()),
            };
            found.insert(name.clone(), value);
        }
        Ok(found)
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Deletes an inactive run with its judge calls and events in one transaction, as
/// `RunStore.delete` does; the error is the store's message.
pub fn delete(path: &Path, run_id: &str) -> Result<std::result::Result<(), String>> {
    let mut connection = Connection::open(path)?;
    connection.busy_timeout(std::time::Duration::from_millis(5000))?;
    let version: i64 = connection.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if version != SCHEMA_VERSION {
        return Err(configuration(format!(
            "unsupported run database schema: {version}; delete {} to start with an empty run \
             database",
            path.display()
        )));
    }
    let transaction =
        connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let status: Option<String> = transaction
        .query_row(
            "SELECT status FROM runs WHERE run_id = ?",
            params![run_id],
            |row| row.get(0),
        )
        .map(Some)
        .or_else(|error| match error {
            rusqlite::Error::QueryReturnedNoRows => Ok(None),
            other => Err(Failure::from(other)),
        })?;
    let Some(status) = status else {
        return Ok(Err(format!("Run {run_id} not found")));
    };
    if STAGES.contains(&status.as_str()) {
        return Ok(Err(format!(
            "Run {run_id} is {status}; cancel it before deleting"
        )));
    }
    for table in ["judge_calls", "run_events", "runs"] {
        transaction.execute(
            &format!("DELETE FROM {table} WHERE run_id = ?"),
            params![run_id],
        )?;
    }
    transaction.commit()?;
    Ok(Ok(()))
}

/// `value`, JSON that SQLite built from extracted reals (`json_object`, `json_group_array`),
/// with every float as the SQLite Python links renders it: 15 significant digits (`%!.15g`).
/// Python reads the text that SQLite printed, so its floats are these.
pub fn sqlite_rendered(value: Value) -> Value {
    match value {
        Value::Number(number) if number.is_f64() => {
            let real = number.as_f64().unwrap_or_default();
            crate::text::float(format!("{real:.14e}").parse().unwrap_or(real))
        }
        Value::Array(items) => Value::Array(items.into_iter().map(sqlite_rendered).collect()),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, item)| (key, sqlite_rendered(item)))
                .collect(),
        ),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run that became active, or went, after the user confirmed the delete keeps its rows,
    /// and the reason names it as the Python store does.
    #[test]
    fn delete_refuses_an_active_or_missing_run() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("runs.db");
        let connection = Connection::open(&path).unwrap();
        connection
            .execute_batch(include_str!("../tests/fixtures/schema-v12.sql"))
            .unwrap();
        connection
            .execute_batch(
                "INSERT INTO runs (run_id, status, created_at) VALUES ('run-1', 'judging', 'x'),
                 ('run-2', 'failed', 'x')",
            )
            .unwrap();
        assert_eq!(
            delete(&path, "run-1").unwrap(),
            Err("Run run-1 is judging; cancel it before deleting".to_string())
        );
        assert_eq!(
            delete(&path, "run-9").unwrap(),
            Err("Run run-9 not found".to_string())
        );
        assert_eq!(delete(&path, "run-2").unwrap(), Ok(()));
        let left: i64 = connection
            .query_row("SELECT count(*) FROM runs", [], |row| row.get(0))
            .unwrap();
        assert_eq!(left, 1);
    }
}
