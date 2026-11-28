//! Serves the CES stand-in (`monopole_ces_fake`) for a Dataset file, for parity scripts that run
//! another client against it: `ces-fake <dataset.json> [--log <file>] [--port <n>]`. Prints the
//! URL on its first line, then serves until killed; `--log` appends each request as one JSON
//! line.

use std::io::Write;

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: ces-fake <dataset.json> [--log <file>]");
        std::process::exit(2);
    };
    let (mut log, mut port) = (None, 0);
    while let (Some(flag), Some(value)) = (args.next(), args.next()) {
        match flag.as_str() {
            "--log" => log = Some(value),
            "--port" => port = value.parse().expect("a port number"),
            _ => {}
        }
    }
    let text = std::fs::read_to_string(&path).expect("read the Dataset file");
    let fake =
        monopole_ces_fake::Fake::start_on(serde_json::from_str(&text).expect("Dataset JSON"), port);
    if let Some(file) = log {
        let file = std::sync::Mutex::new(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(file)
                .expect("open the log"),
        );
        fake.on_request(move |entry| {
            let _ = writeln!(file.lock().unwrap(), "{entry}");
        });
    }
    println!("{}", fake.url());
    std::io::stdout().flush().ok();
    loop {
        std::thread::park();
    }
}
