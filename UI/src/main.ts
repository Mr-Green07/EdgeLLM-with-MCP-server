// Multi Agent Server – Tauri Desktop App
// All chat logic is in the global <script> block of index.html.
// This file is the Vite entry point required by the build pipeline.

import "./styles.css";

// Expose a flag so the app JS can detect Tauri context
declare global {
  interface Window {
    __TAURI__?: unknown;
  }
}

console.log(
  "%c⚡ Multi Agent Server Desktop",
  "color: #00f2fe; font-weight: bold; font-size: 14px;"
);

if (window.__TAURI__) {
  console.log("Running inside Tauri desktop shell");
} else {
  console.log("Running in browser mode");
}
