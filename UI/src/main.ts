// Multi Agent Server – Tauri Desktop App
// All chat logic is in the global <script> block of index.html.
// This file is the Vite entry point required by the build pipeline.

import "./styles.css";

// Expose a flag so the app JS can detect Tauri context
import { isTauri } from "@tauri-apps/api/core";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { marked } from "marked";
import hljs from "highlight.js";
import "highlight.js/styles/github-dark.css";

if (isTauri()) {
  const titlebar = document.getElementById("custom-titlebar");
  if (titlebar) titlebar.style.display = "flex";

  const appWindow = getCurrentWindow();

  document.getElementById("titlebar-minimize")?.addEventListener("click", () => {
    appWindow.minimize();
  });

  document.getElementById("titlebar-maximize")?.addEventListener("click", () => {
    appWindow.toggleMaximize();
  });

  document.getElementById("titlebar-close")?.addEventListener("click", () => {
    // Triggers your Task 4 CloseRequested handler -> hides to System Tray
    appWindow.close();
  });
}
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


export interface McpTrace {
  route?: string;      // e.g., "DIRECT_MCP_BYPASS" or "AGENT_TOOL_CALL"
  tool?: string;       // e.g., "get_ram_usage"
  latency_ms?: number; // e.g., 0.4
  payload: unknown;    // raw tool input/output JSON
}

export function createMcpTracePill(trace: McpTrace): HTMLDetailsElement {
  const details = document.createElement("details");
  details.className = "mcp-trace";

  const summary = document.createElement("summary");
  const labelParts = [
    trace.route || trace.tool || "MCP_TRACE",
    trace.latency_ms !== undefined ? `${trace.latency_ms.toFixed(1)}ms` : null,
  ].filter(Boolean);

  summary.innerHTML = `<span class="trace-chevron">▶</span> ⚡ ${labelParts.join(" · ")}`;

  const pre = document.createElement("pre");
  pre.textContent =
    typeof trace.payload === "string"
      ? trace.payload
      : JSON.stringify(trace.payload, null, 2);

  details.appendChild(summary);
  details.appendChild(pre);
  return details;
}

function appendAssistantMessage(text: string, trace?: McpTrace) {
  const chatContainer = document.getElementById("chat-container");
  if (!chatContainer) return;

  const bubble = document.createElement("div");
  bubble.className = "message assistant";

  if (trace) {
    bubble.appendChild(createMcpTracePill(trace));
  }

  const content = document.createElement("div");
  content.className = "message-content";
  content.textContent = text; // (Will upgrade to Markdown in Task 12)
  bubble.appendChild(content);

  chatContainer.appendChild(bubble);
  chatContainer.scrollTop = chatContainer.scrollHeight;
}

Object.assign(window, {
  appendAssistantMessage,
  createMcpTracePill,
});



marked.setOptions({
  breaks: true,
  gfm: true,
});

function renderMarkdown(text: string): string {
  return marked.parse(text || "") as string;
}

function decorateCodeBlocks(container: HTMLElement) {
  container.querySelectorAll("pre code").forEach((codeEl) => {
    hljs.highlightElement(codeEl as HTMLElement);

    const pre = codeEl.parentElement;
    if (!pre || pre.querySelector(".copy-code-btn")) return;

    pre.style.position = "relative";

    const btn = document.createElement("button");
    btn.className = "copy-code-btn";
    btn.textContent = "Copy";
    btn.onclick = async () => {
      try {
        await navigator.clipboard.writeText(codeEl.textContent || "");
        btn.textContent = "Copied!";
        setTimeout(() => (btn.textContent = "Copy"), 1500);
      } catch {
        btn.textContent = "Failed";
        setTimeout(() => (btn.textContent = "Copy"), 1500);
      }
    };

    pre.appendChild(btn);
  });
}

Object.assign(window, { renderMarkdown, decorateCodeBlocks });

document.addEventListener("contextmenu", (e) => {
  const target = e.target as HTMLElement | null;
  const isEditable =
    target?.tagName === "INPUT" ||
    target?.tagName === "TEXTAREA" ||
    target?.isContentEditable;
  const hasSelection = (window.getSelection()?.toString().length ?? 0) > 0;

  if (!isEditable && !hasSelection) {
    e.preventDefault();
  }
});


if (!import.meta.env.DEV) {
  document.addEventListener("keydown", (e) => {
    if (e.key === "F5" || (e.ctrlKey && e.key.toLowerCase() === "r")) {
      e.preventDefault();
    }
  });
}