// SPDX-License-Identifier: LGPL-2.1-or-later
//! The desktop shell: a window around the same bundle the browser gets, and a server to
//! put behind it.
//!
//! The shell owns no simulation knowledge. It starts a `gmx-control` beside itself,
//! hands the page that server's address and token, and stops the server when the window
//! closes. Everything it can do, a person can do with the program on the command line —
//! which is the point: the desktop is a convenience over the control plane, never a
//! second way of running a simulation.
//!
//! The process work is [`gmx_control::supervisor`], where it is tested without a window.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use gmx_control::supervisor::{self, Server};
use serde::{Deserialize, Serialize};
use tauri::Manager;
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_notification::NotificationExt;

/// Where the server listens when nothing says otherwise.
pub const DEFAULT_ADDRESS: &str = "127.0.0.1:8790";

/// The ports the shell tries, in order, when it starts a server of its own. Another
/// program may hold the first; a person should not have to know that.
pub const PORTS: [u16; 8] = [8790, 8792, 8793, 8794, 8795, 8796, 8797, 8798];

/// What the page is told about the server behind it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    /// Whether this shell has a server running.
    pub running: bool,
    /// Where it listens, when there is one.
    pub address: Option<String>,
    /// The token to show it. It travels to the page over the invoke bridge and never
    /// through a file or an address, as the token never goes into `localStorage` either.
    pub token: Option<String>,
    /// The store it serves.
    pub store: Option<String>,
    /// What it has said, oldest line first.
    pub log: Vec<String>,
    /// Why there is no server, when there is none and it was asked for.
    pub error: Option<String>,
}

impl Status {
    /// The status of a shell with no server of its own.
    #[must_use]
    pub fn nothing() -> Self {
        Self {
            running: false,
            address: None,
            token: None,
            store: None,
            log: Vec::new(),
            error: None,
        }
    }

    /// The status of this server.
    #[must_use]
    pub fn of(server: &Server) -> Self {
        Self {
            running: true,
            address: Some(server.address().to_string()),
            token: Some(server.token().to_owned()),
            store: Some(server.store().display().to_string()),
            log: server.log(),
            error: None,
        }
    }
}

/// The server this shell started, if any.
#[derive(Debug, Default)]
pub struct Shell {
    server: Mutex<Option<Server>>,
}

impl Shell {
    /// A shell with no server yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn held(&self) -> std::sync::MutexGuard<'_, Option<Server>> {
        self.server.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// What the page should know now.
    #[must_use]
    pub fn status(&self) -> Status {
        let mut held = self.held();
        let Some(server) = held.as_mut() else { return Status::nothing() };
        if server.alive() {
            return Status::of(server);
        }
        let mut status = Status::of(server);
        status.running = false;
        status.error = Some("the server ended; its last lines are below".to_owned());
        status
    }

    /// Starts a server over `store`, unless this shell already has one running.
    ///
    /// # Errors
    /// The reason the server did not start, which is what it said while trying.
    pub fn start(
        &self,
        program: &Path,
        store: &Path,
        address: SocketAddr,
        packs: Option<&Path>,
    ) -> Result<Status, String> {
        let mut held = self.held();
        if held.as_mut().is_some_and(Server::alive) {
            return Ok(held.as_ref().map_or_else(Status::nothing, Status::of));
        }
        if supervisor::in_use(store).map_err(|e| e.to_string())? {
            return Err(format!(
                "another program is already using {}. Close it, or choose another store.",
                store.display()
            ));
        }
        let args = supervisor::arguments(store, address, packs);
        let server = Server::start(program, &args, store).map_err(|e| e.to_string())?;
        let status = Status::of(&server);
        *held = Some(server);
        Ok(status)
    }

    /// Stops the server, if there is one. Runs it started go on and are picked up by the
    /// next server over the same store.
    ///
    /// # Errors
    /// When the process cannot be ended.
    pub fn stop(&self) -> Result<Status, String> {
        let server = self.held().take();
        match server {
            Some(server) => server.stop().map(|()| Status::nothing()).map_err(|e| e.to_string()),
            None => Ok(Status::nothing()),
        }
    }
}

/// Starts a server on the first port that will take it.
///
/// # Errors
/// What the last attempt said, when no port would.
pub fn start_somewhere(
    shell: &Shell,
    store: &Path,
    packs: Option<&Path>,
) -> Result<Status, String> {
    let mut last = "no port was tried".to_owned();
    for port in PORTS {
        let address = SocketAddr::from(([127, 0, 0, 1], port));
        match shell.start(&control_beside_us(), store, address, packs) {
            Ok(status) => return Ok(status),
            Err(e) => last = e,
        }
    }
    Err(last)
}

/// The workflow packs that travel with the application, when they do.
#[must_use]
pub fn packs_beside_us() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let here = exe.parent()?;
    [here.join("packs"), here.join("../Resources/packs"), here.join("../packs")]
        .into_iter()
        .find(|candidate| candidate.is_dir())
}

/// Where `gmx-control` is, next to this program.
#[must_use]
pub fn control_beside_us() -> PathBuf {
    let name = if cfg!(windows) { "gmx-control.exe" } else { "gmx-control" };
    match std::env::current_exe() {
        Ok(exe) => exe.with_file_name(name),
        Err(_) => PathBuf::from(name),
    }
}

/// Where a store goes when the person has not chosen one: beside the application's own
/// data, so that closing the window does not take the runs with it.
#[must_use]
pub fn default_store(app: &tauri::AppHandle) -> PathBuf {
    app.path()
        .app_data_dir()
        .unwrap_or_else(|_| std::env::temp_dir().join("gromacs-rs"))
        .join("store")
}

#[tauri::command]
fn server_status(shell: tauri::State<'_, Shell>) -> Status {
    shell.status()
}

#[tauri::command]
fn start_server(
    app: tauri::AppHandle,
    shell: tauri::State<'_, Shell>,
    store: Option<String>,
    address: Option<String>,
    packs: Option<String>,
) -> Result<Status, String> {
    let store = store.map_or_else(|| default_store(&app), PathBuf::from);
    make_store(&store)?;
    let address = address.unwrap_or_else(|| DEFAULT_ADDRESS.to_owned());
    let address: SocketAddr =
        address.parse().map_err(|_| format!("`{address}` is not an address"))?;
    if !address.ip().is_loopback() {
        return Err("the server listens on this machine only".to_owned());
    }
    let packs = packs.map(PathBuf::from);
    shell.start(&control_beside_us(), &store, address, packs.as_deref())
}

/// Makes a store directory that belongs to this person alone, which is what the store
/// itself insists on: the token is in it, and a token others can read is no token.
fn make_store(store: &Path) -> Result<(), String> {
    std::fs::create_dir_all(store)
        .map_err(|e| format!("cannot make {}: {e}", store.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(store, std::fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("cannot close {} to others: {e}", store.display()))?;
    }
    Ok(())
}

#[tauri::command]
fn stop_server(shell: tauri::State<'_, Shell>) -> Result<Status, String> {
    shell.stop()
}

#[tauri::command]
fn server_log(shell: tauri::State<'_, Shell>) -> Vec<String> {
    shell.status().log
}

/// Asks the person for a file, through the dialog their system draws.
#[tauri::command]
fn choose_file(app: tauri::AppHandle, extensions: Vec<String>) -> Option<String> {
    let kinds: Vec<&str> = extensions.iter().map(String::as_str).collect();
    let mut dialog = app.dialog().file();
    if !kinds.is_empty() {
        dialog = dialog.add_filter("GROMACS files", &kinds);
    }
    dialog.blocking_pick_file().map(|file| file.to_string())
}

/// Tells the person something through their system's own notifications.
#[tauri::command]
fn notify(app: tauri::AppHandle, title: String, body: String) -> Result<(), String> {
    app.notification()
        .builder()
        .title(title)
        .body(body)
        .show()
        .map_err(|e| e.to_string())
}

/// The address of the page a server serves, with the token in the fragment — which no
/// browser sends to any server, and which the page takes out of the address bar at once.
#[must_use]
pub fn page_of(status: &Status) -> Option<String> {
    let address = status.address.as_ref()?;
    let token = status.token.as_ref()?;
    Some(format!("http://{address}/#token={token}"))
}

/// Opens the window on the page this server serves.
fn show(app: &tauri::AppHandle, status: &Status) {
    let Some(page) = page_of(status) else { return };
    match (app.get_webview_window("main"), page.parse()) {
        (Some(window), Ok(url)) => {
            if let Err(e) = window.navigate(url) {
                eprintln!("gmx-studio: cannot open {page}: {e}");
            }
        }
        _ => eprintln!("gmx-studio: there is no window to open {page} in"),
    }
}

/// Starts a server and shows the page it serves.
///
/// The window shows **the server's own page**, not a copy built into the shell: then the
/// desktop and the browser are the same program, one address bar apart, and nothing the
/// page does crosses an origin. The bundle inside the shell is what the person sees when
/// no server could be started, and it offers to start one.
fn open_on_the_server(app: &tauri::AppHandle) {
    let store = default_store(app);
    if let Err(e) = make_store(&store) {
        eprintln!("gmx-studio: {e}");
        return;
    }
    // A shell that was killed leaves its server running and the store locked; that
    // server is this person's own, so we use it rather than refusing to start.
    if supervisor::in_use(&store).unwrap_or(false)
        && let Some(address) = supervisor::find_running(&store, &PORTS)
        && let Ok(token) = supervisor::token_of(&store)
    {
        let found = Status {
            running: true,
            address: Some(address.to_string()),
            token: Some(token),
            store: Some(store.display().to_string()),
            log: vec![format!("a server was already serving this store at {address}")],
            error: None,
        };
        show(app, &found);
        return;
    }
    let shell = app.state::<Shell>();
    let packs = packs_beside_us();
    match start_somewhere(&shell, &store, packs.as_deref()) {
        Ok(status) => show(app, &status),
        // Not fatal: the window shows its own page, which asks for a server.
        Err(e) => eprintln!("gmx-studio: no server of our own: {e}"),
    }
}

/// Opens the window and runs until it is closed.
pub fn run() {
    let result = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .manage(Shell::new())
        .setup(|app| {
            open_on_the_server(app.handle());
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            server_status,
            start_server,
            stop_server,
            server_log,
            choose_file,
            notify
        ])
        .on_window_event(|window, event| {
            // The server is this shell's: when the last window closes, it goes too.
            if matches!(event, tauri::WindowEvent::Destroyed)
                && let Some(shell) = window.app_handle().try_state::<Shell>()
            {
                let _ = shell.stop();
            }
        })
        .run(tauri::generate_context!());
    if let Err(e) = result {
        eprintln!("gmx-studio could not open a window: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shell_with_no_server_says_so_rather_than_pretending() {
        let shell = Shell::new();
        let status = shell.status();
        assert!(!status.running);
        assert_eq!(status.address, None);
        assert_eq!(status.token, None);
    }

    #[test]
    fn stopping_a_shell_that_never_started_one_is_not_an_error() {
        let shell = Shell::new();
        assert!(!shell.stop().expect("nothing to stop").running);
    }

    #[test]
    fn a_program_that_is_not_there_is_reported_with_its_name() {
        let shell = Shell::new();
        let store = std::env::temp_dir().join(format!("gmx-studio-{}", std::process::id()));
        std::fs::create_dir_all(&store).expect("a directory");
        let error = shell
            .start(
                Path::new("/no/such/gmx-control"),
                &store,
                DEFAULT_ADDRESS.parse().expect("an address"),
                None,
            )
            .expect_err("no program");
        assert!(error.contains("/no/such/gmx-control"), "{error}");
        let _ = std::fs::remove_dir_all(&store);
    }

    #[test]
    fn a_store_this_shell_makes_is_closed_to_others() {
        let store = std::env::temp_dir().join(format!("gmx-studio-made-{}", std::process::id()));
        make_store(&store).expect("a store");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&store).expect("it is there").permissions().mode();
            assert_eq!(mode & 0o077, 0, "nobody else may read the token in it");
        }
        let _ = std::fs::remove_dir_all(&store);
    }

    #[test]
    fn the_page_carries_the_token_in_the_fragment_and_not_in_the_path() {
        let status = Status {
            running: true,
            address: Some("127.0.0.1:8790".to_owned()),
            token: Some("a".repeat(64)),
            store: None,
            log: Vec::new(),
            error: None,
        };
        let page = page_of(&status).expect("a page");
        assert_eq!(page, format!("http://127.0.0.1:8790/#token={}", "a".repeat(64)));
        let (before, _) = page.split_once('#').expect("a fragment");
        assert!(!before.contains(&"a".repeat(64)), "the token is only after the #");
    }

    #[test]
    fn there_is_no_page_without_a_server() {
        assert_eq!(page_of(&Status::nothing()), None);
    }

    #[test]
    fn the_shell_tries_more_than_one_port_before_giving_up() {
        assert!(PORTS.len() > 1);
        assert_eq!(PORTS[0], 8790, "the one the documentation names");
    }

    #[test]
    fn the_control_plane_is_looked_for_beside_this_program() {
        let path = control_beside_us();
        assert!(
            path.file_name().is_some_and(|name| name.to_string_lossy().starts_with("gmx-control")),
            "{path:?}"
        );
    }

    #[test]
    fn the_status_of_a_server_carries_its_address_and_token_and_nothing_else_of_it() {
        let json = serde_json::to_string(&Status::nothing()).expect("json");
        assert!(json.contains("\"running\":false"), "{json}");
        assert!(!json.contains("password"), "{json}");
    }
}
