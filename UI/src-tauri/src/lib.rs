use std::sync::Mutex;
use tauri::{Manager, RunEvent};
use tauri_plugin_shell::{process::CommandChild, process::CommandEvent, ShellExt};

struct BackendState(Mutex<Option<CommandChild>>);

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .manage(BackendState(Mutex::new(None)))
        .setup(|app| {
            // In production, spawn the bundled sidecar binary.
            // (For local dev before PyInstaller, swap this to `app.shell().command("uv").args(["run", "--no-sync", "python", "-m", "api.server"])`)
            let sidecar_cmd = app
                .shell()
                .sidecar("backend")
                .expect("Failed to create backend sidecar command");

            let (mut rx, child) = sidecar_cmd
                .spawn()
                .expect("Failed to spawn FastAPI backend");

            // Store the child handle so we can kill it on exit
            *app.state::<BackendState>().0.lock().unwrap() = Some(child);

            // Pipe backend logs to the Rust console without blocking startup
            tauri::async_runtime::spawn(async move {
                while let Some(event) = rx.recv().await {
                    match event {
                        CommandEvent::Stdout(line) => {
                            println!("[FastAPI] {}", String::from_utf8_lossy(&line));
                        }
                        CommandEvent::Stderr(line) => {
                            eprintln!("[FastAPI ERR] {}", String::from_utf8_lossy(&line));
                        }
                        _ => {}
                    }
                }
            });

            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("Error while building Tauri application")
        .run(|app_handle, event| {
            if let RunEvent::Exit = event {
                let state = app_handle.state::<BackendState>();
                let mut child_guard = state.0.lock().unwrap();
                if let Some(child) = child_guard.take() {
                    let pid = child.pid();
                    let _ = child.kill();

                    // Windows safety net: PyInstaller/uv can spawn nested python.exe workers.
                    // `taskkill /F /T` terminates the entire process tree so VRAM is freed.
                    #[cfg(target_os = "windows")]
                    {
                        let _ = std::process::Command::new("taskkill")
                            .args(["/F", "/T", "/PID", &pid.to_string()])
                            .output();
                    }
                }
            }
        });
}