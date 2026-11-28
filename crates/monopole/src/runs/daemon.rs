//! `monopole daemon`, Prompting Time's start command (through bin/monopole-run): executes run
//! stages until stopped. Plugin actions start, continue, and cancel runs by writing the run
//! database; the daemon notices through SQLite's `data_version` and claims each active run whose
//! stage waits (`stage_claim` NULL), at most three at a time.
//!
//! - One daemon per state folder: it holds `<state>/run.lock`, as bin/monopole-run always has
//!   (mkdir, then its process ID in `run.lock/pid`; a lock whose process is gone or no longer
//!   runs monopole-run is stale and taken over), and one per run database: an exclusive `flock`
//!   on `<db>.daemon-lock`, which the OS drops even on SIGKILL.
//! - At start, active runs an earlier daemon claimed go through recovery: a persisted success
//!   is finalized, reflection resumes its review initialization, anything else fails, so no paid
//!   call repeats.
//! - A run cancelled in the database gets its stage's cancel token within one poll; the judge
//!   clients stop, and the Python reflection process gets SIGTERM, then SIGKILL after 30 s.
//! - Every commit by anyone touches `<state>/runs-changed`, which Prompting Time watches.
//! - SIGUSR1 (set-key) re-executes the daemon once no stage runs, so it reads saved keys and
//!   settings again; SIGTERM, SIGINT, or SIGHUP cancel in-flight stages and exit.

use std::collections::HashMap;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use rusqlite::Connection;

use super::service::{self, Recovered, Reflection};
use super::store::Store;
use crate::failure::{Failure, Result, configuration};

const POLL: Duration = Duration::from_millis(250);
const MAX_STAGES: usize = 3;
const KILL_AFTER: Duration = Duration::from_secs(30);

static STOP: AtomicBool = AtomicBool::new(false);
static RESTART: AtomicBool = AtomicBool::new(false);

extern "C" fn on_stop(_: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

extern "C" fn on_restart(_: libc::c_int) {
    RESTART.store(true, Ordering::SeqCst);
}

fn install_signals() {
    // SAFETY: the handlers only store to atomics, which is async-signal-safe.
    unsafe {
        for signal in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
            libc::signal(signal, on_stop as *const () as libc::sighandler_t);
        }
        libc::signal(libc::SIGUSR1, on_restart as *const () as libc::sighandler_t);
    }
}

/// Whether process `pid` runs monopole-run: a word of its command line ends in exactly
/// `monopole-run` (bin/monopole-run starts the daemon under that name).
fn runs_monopole_run(pid: i32) -> bool {
    let Ok(found) = std::process::Command::new("/bin/ps")
        .args(["-o", "command=", "-p", &pid.to_string()])
        .output()
    else {
        return false;
    };
    String::from_utf8_lossy(&found.stdout)
        .split_whitespace()
        .any(|word| {
            Path::new(word)
                .file_name()
                .is_some_and(|n| n == "monopole-run")
        })
}

fn lock_pid(lock: &Path) -> Option<i32> {
    std::fs::read_to_string(lock.join("pid"))
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// Takes `<state>/run.lock` as bin/monopole-run did; a re-executed daemon already holds it.
fn take_run_lock(state: &Path) -> Result<PathBuf> {
    std::fs::create_dir_all(state)?;
    let lock = state.join("run.lock");
    let me = std::process::id() as i32;
    if std::fs::create_dir(&lock).is_err() {
        let mut holder = lock_pid(&lock);
        for _ in 0..20 {
            if holder.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
            holder = lock_pid(&lock);
        }
        if holder != Some(me) {
            if let Some(pid) = holder
                && runs_monopole_run(pid)
            {
                return Err(Failure::Other(format!(
                    "process {pid} is already running Monopole; see {}/pid",
                    lock.display()
                )));
            }
            if lock_pid(&lock) == holder {
                let _ = std::fs::remove_dir_all(&lock);
            }
            if std::fs::create_dir(&lock).is_err() {
                return Err(Failure::Other(format!(
                    "another copy took {} first",
                    lock.display()
                )));
            }
        }
    }
    crate::state::write_atomic(&lock.join("pid"), &format!("{me}\n"))?;
    Ok(lock)
}

fn release_run_lock(lock: &Path) {
    if lock_pid(lock) == Some(std::process::id() as i32) {
        let _ = std::fs::remove_dir_all(lock);
    }
}

/// An exclusive lock beside the run database, held while the daemon runs.
fn lock_database(db: &Path) -> Result<std::fs::File> {
    let path = PathBuf::from(format!("{}.daemon-lock", db.display()));
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)?;
    // SAFETY: flock on a file descriptor this process owns.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(configuration(format!(
            "another Monopole daemon already uses the run database {}; stop it, or point this \
             one at another database with WEAVE_AGENT_SIGNALS_RUN_DB",
            db.display()
        )));
    }
    Ok(file)
}

struct Flight {
    cancel: Arc<AtomicBool>,
    child: Arc<Mutex<Option<u32>>>,
    terminated_at: Option<Instant>,
    handle: JoinHandle<()>,
}

fn new_instance() -> String {
    let mut bytes = [0u8; 4];
    super::store::getrandom(&mut bytes);
    format!("{}-{}", std::process::id(), hex::encode(bytes))
}

fn signal_group(pid: u32, signal: libc::c_int) {
    // SAFETY: signals the process group the reflection child leads.
    unsafe { libc::kill(-(pid as i32), signal) };
}

struct Daemon {
    store: Arc<Store>,
    instance: String,
    reflection: Arc<Reflection>,
    flights: HashMap<String, Flight>,
}

impl Daemon {
    /// Claims each waiting active run, oldest first, while fewer than MAX_STAGES run.
    fn claim_waiting(&mut self) {
        let Ok(active) = self.store.list_active() else {
            return;
        };
        for run in active {
            if self.flights.len() >= MAX_STAGES {
                break;
            }
            if run.stage_claim.is_some()
                || run.current_stage_succeeded()
                || self.flights.contains_key(&run.run_id)
            {
                continue;
            }
            let stage: &'static str = match run.status.as_str() {
                "scoring" => "scoring",
                "judging" => "judging",
                _ => "reflecting",
            };
            match self.store.claim(&run.run_id, stage, &self.instance) {
                Ok(true) => self.start(run.run_id.clone(), stage),
                Ok(false) => {}
                Err(error) => eprintln!("monopole daemon: claiming {}: {error}", run.run_id),
            }
        }
    }

    fn start(&mut self, run_id: String, stage: &'static str) {
        eprintln!("monopole daemon: {run_id} {stage}");
        let cancel = Arc::new(AtomicBool::new(false));
        let child = Arc::new(Mutex::new(None));
        let (store, reflection, token, slot, id) = (
            self.store.clone(),
            self.reflection.clone(),
            cancel.clone(),
            child.clone(),
            run_id.clone(),
        );
        let handle = std::thread::spawn(move || {
            let on_child = |pid: Option<u32>| *slot.lock().unwrap() = pid;
            service::execute_stage(&store, &id, stage, &token, &reflection, &on_child);
        });
        self.flights.insert(
            run_id,
            Flight {
                cancel,
                child,
                terminated_at: None,
                handle,
            },
        );
    }

    /// Sets the cancel token of each in-flight run cancelled in the database, and stops its
    /// reflection process; drops finished flights.
    fn propagate_cancels(&mut self, watcher: &Connection) -> usize {
        for (run_id, flight) in &mut self.flights {
            let status: Option<String> = watcher
                .query_row(
                    "SELECT status FROM runs WHERE run_id = ?",
                    [run_id],
                    |row| row.get(0),
                )
                .ok();
            if status.as_deref() == Some("cancelled") || status.is_none() {
                cancel(flight);
            }
            escalate(flight);
        }
        let before = self.flights.len();
        self.flights
            .retain(|_, flight| !flight.handle.is_finished());
        before - self.flights.len()
    }
}

fn cancel(flight: &mut Flight) {
    flight.cancel.store(true, Ordering::SeqCst);
    if flight.terminated_at.is_none()
        && let Some(pid) = *flight.child.lock().unwrap()
    {
        signal_group(pid, libc::SIGTERM);
        flight.terminated_at = Some(Instant::now());
    }
}

fn escalate(flight: &Flight) {
    if let (Some(at), Some(pid)) = (flight.terminated_at, *flight.child.lock().unwrap())
        && at.elapsed() > KILL_AFTER
    {
        signal_group(pid, libc::SIGKILL);
    }
}

/// Recovers the active runs earlier daemons claimed.
fn recover(store: &Store) -> Result<()> {
    for run in store
        .list_active()
        .map_err(|e| Failure::Other(e.to_string()))?
    {
        if run.stage_claim.is_none() {
            continue;
        }
        match service::recover(store, &run) {
            Ok(Recovered::Queued) => eprintln!("monopole daemon: resuming {}", run.run_id),
            Ok(Recovered::Settled) => {}
            Err(error) => eprintln!("monopole daemon: recovering {}: {error}", run.run_id),
        }
    }
    Ok(())
}

/// Re-executes this program with its own arguments, keeping its process ID and so the lock.
fn reexec() -> Failure {
    use std::os::unix::process::CommandExt;
    let mut args = std::env::args_os();
    let argv0 = args.next().unwrap_or_default();
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from(&argv0));
    let error = std::process::Command::new(exe)
        .arg0(argv0)
        .args(args)
        .exec();
    Failure::Other(format!("could not restart: {error}"))
}

/// Runs the daemon until a stop signal; returns its exit code.
pub fn run(db: &Path) -> Result<i32> {
    install_signals();
    let state = crate::state::state_dir();
    let lock = take_run_lock(&state)?;
    let outcome = serve(db);
    match outcome {
        Ok(true) => Err(reexec()),
        Ok(false) => {
            release_run_lock(&lock);
            Ok(130)
        }
        Err(error) => {
            release_run_lock(&lock);
            Err(error)
        }
    }
}

/// Serves until stopped; true when it should re-execute.
fn serve(db: &Path) -> Result<bool> {
    let _db_lock = lock_database(db)?;
    let store = Arc::new(Store::open(db).map_err(|e| configuration(e.to_string()))?);
    recover(&store)?;
    let watcher = Connection::open(db)?;
    watcher.busy_timeout(Duration::from_millis(5000))?;
    let mut daemon = Daemon {
        store,
        instance: new_instance(),
        reflection: Arc::new(Reflection::from_env()),
        flights: HashMap::new(),
    };
    eprintln!(
        "monopole daemon: serving {} as {}",
        db.display(),
        daemon.instance
    );
    let mut seen: Option<i64> = None;
    loop {
        if STOP.load(Ordering::SeqCst) {
            for flight in daemon.flights.values_mut() {
                cancel(flight);
            }
            let deadline = Instant::now() + Duration::from_secs(5);
            while daemon.flights.values().any(|f| !f.handle.is_finished())
                && Instant::now() < deadline
            {
                std::thread::sleep(Duration::from_millis(50));
            }
            return Ok(false);
        }
        let version: Option<i64> = watcher
            .query_row("PRAGMA data_version", [], |row| row.get(0))
            .ok();
        let ended = daemon.propagate_cancels(&watcher);
        if version != seen || ended > 0 {
            if seen.is_some() && version != seen {
                let _ = crate::notify_runs_changed();
            }
            seen = version;
            daemon.claim_waiting();
        }
        if RESTART.load(Ordering::SeqCst) && daemon.flights.is_empty() {
            eprintln!("monopole daemon: restarting to read keys and settings again");
            return Ok(true);
        }
        std::thread::sleep(POLL);
    }
}
