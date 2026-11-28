use std::path::PathBuf;
use std::sync::Mutex;
use tauri::{Manager, RunEvent};
use tauri_plugin_shell::{process::CommandChild, process::CommandEvent, ShellExt};
use tauri::{
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    WindowEvent,
};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};
use tauri_plugin_window_state::StateFlags;


struct BackendState(Mutex<Option<CommandChild>>);

#[tauri::command] // SplashScreen
fn close_splashscreen(app: tauri::AppHandle) {
    if let Some(splash) = app.get_webview_window("splashscreen") {
        let _ = splash.close();
    }
    if let Some(main) = app.get_webview_window("main") {
        let _ = main.show();
        let _ = main.set_focus();
    }
}


#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .manage(BackendState(Mutex::new(None)))
        .invoke_handler(tauri::generate_handler![close_splashscreen])
        .setup(|app| {
            #[cfg(debug_assertions)]
            let (mut rx, child) = {
                // CARGO_MANIFEST_DIR = D:\Projects\EdgeLLM-with-MCP-server\UI\src-tauri
                // Go up two levels to reach the Python project root
                let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("..")
                    .join("..");

                app.shell()
                    .command("uv")
                    .args(["run", "--no-sync", "python", "-m", "api.server"])
                    .env("PYTHONUTF8", "1")
                    .env("PYTHONIOENCODING", "utf-8")
                    .current_dir(project_root)
                    .spawn()
                    .expect("Failed to spawn FastAPI via uv in dev mode")
            };

            #[cfg(not(debug_assertions))]
            let (mut rx, child) = app
                .shell()
                .sidecar("backend")
                .expect("Failed to create backend sidecar command")
                .env("PYTHONUTF8", "1")
                .env("PYTHONIOENCODING", "utf-8")
                .spawn()
                .expect("Failed to spawn FastAPI sidecar");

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
            let show_i = MenuItem::with_id(app, "show", "Show EdgeLLM", true, None::<&str>)?;
            let quit_i = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show_i, &quit_i])?;

            let _tray = TrayIconBuilder::new() //system tray button running in background
                .icon(app.default_window_icon().unwrap().clone())
                .tooltip("EdgeLLM with MCP Servers")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => {
                        if let Some(window) = app.get_webview_window("main") {
                            let _ = window.unminimize();
                            let _ = window.show();
                            let _ = window.set_focus();
                        }
                    }
                    "quit" => {
                        // Triggers RunEvent::Exit -> runs your Task 2 taskkill cleanup
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        let app = tray.app_handle();
                        if let Some(window) = app.get_webview_window("main") {
                            if window.is_visible().unwrap_or(false) {
                                let _ = window.hide();
                            } else {
                                let _ = window.unminimize();
                                let _ = window.show();
                                let _ = window.set_focus();
                            }
                        }
                    }
                })
                .build(app)?;
                #[cfg(desktop)]
                {
                    let alt_x = Shortcut::new(Some(Modifiers::ALT), Code::KeyX);

                    app.handle().plugin(
                        tauri_plugin_global_shortcut::Builder::new()
                            .with_handler(move |app, shortcut, event| {
                                if shortcut == &alt_x && event.state() == ShortcutState::Pressed {
                                    if let Some(window) = app.get_webview_window("main") {
                                        if window.is_visible().unwrap_or(false) {
                                            let _ = window.hide();
                                        } else {
                                            let _ = window.unminimize();
                                            let _ = window.show();
                                            let _ = window.set_focus();
                                        }
                                    }
                                }
                            })
                            .build(),
                    )?;

                    app.global_shortcut().register(alt_x)?;
                }
                { 
                    app.handle().plugin(
                        tauri_plugin_window_state::Builder::default()
                            .with_state_flags(StateFlags::all().difference(StateFlags::VISIBLE))
                            .build(),
                    )?;
                }
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                // Only hide the main window; let the splashscreen close normally
                if window.label() == "main" {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("Error while building Tauri application")
        .run(|app_handle, event| {
            if let RunEvent::Exit = event {
                let state = app_handle.state::<BackendState>();
                let mut child_guard = state.0.lock().unwrap();
                if let Some(child) = child_guard.take() {
                    let pid = child.pid();

                    #[cfg(target_os = "windows")]
                    {
                        // Kill the entire process tree (uv.exe + python.exe) BEFORE dropping the parent
                        let _ = std::process::Command::new("taskkill")
                            .args(["/F", "/T", "/PID", &pid.to_string()])
                            .output();
                    }

                    #[cfg(not(target_os = "windows"))]
                    {
                        let _ = child.kill();
                    }
                }
            }
        });
}