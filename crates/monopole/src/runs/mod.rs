//! Evaluation runs: the run database's writes, the run inputs a new run pins, the scoring and
//! judging stages, and the daemon that executes them (the Monopole Rust design, phase 6).

pub mod actions;
pub mod cohort;
pub mod config;
pub mod daemon;
pub mod events;
pub mod judging;
#[allow(dead_code)] // Until the reflection stage replaces the Python subprocess.
pub mod reflection;
pub mod scoring;
pub mod service;
pub mod stage;
pub mod store;
