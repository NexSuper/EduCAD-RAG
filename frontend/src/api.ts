/** FastAPI 后端通信封装：支持原生 SSE 流式读取与 AbortController 中途停止 */

import type { CADModelItem, ChatResultPayload, HealthInfo, StepEvent } from "./types";

export interface StreamHandlers {
  onStep: (step: StepEvent) => void;
  onToken: (text: string) => void;
  onResult: (payload: ChatResultPayload) => void;
  onError: (message: string) => void;
}

export async function checkHealth(apiBase: string): Promise<HealthInfo | null> {
  try {
    const resp = await fetch(`${apiBase.replace(/\/$/, "")}/health`, {
      signal: AbortSignal.timeout(3000),
    });
    if (!resp.ok) return null;
    return (await resp.json()) as HealthInfo;
  } catch {
    return null;
  }
}

export async function streamChat(
  apiBase: string,
  params: { input: string; thread_id: string; top_k: number },
  handlers: StreamHandlers,
  signal?: AbortSignal
): Promise<void> {
  const resp = await fetch(`${apiBase.replace(/\/$/, "")}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });

  if (!resp.ok || !resp.body) {
    throw new Error(`HTTP ${resp.status} ${resp.statusText}`);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let currentEvent = "message";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() ?? "";

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) continue;
      if (line.startsWith("event:")) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        const jsonStr = line.slice(5).trim();
        if (!jsonStr) continue;
        try {
          const data = JSON.parse(jsonStr);
          if (currentEvent === "step") handlers.onStep(data as StepEvent);
          else if (currentEvent === "token") handlers.onToken(String(data.text ?? ""));
          else if (currentEvent === "result") handlers.onResult(data as ChatResultPayload);
          else if (currentEvent === "error") handlers.onError(String(data.message ?? "后端异常"));
        } catch {
          // 忽略非标准片段
        }
      }
    }
  }
}

export async function renderCadModel(
  apiBase: string,
  model: CADModelItem
): Promise<CADModelItem> {
  try {
    const resp = await fetch(`${apiBase.replace(/\/$/, "")}/api/models/render`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: model.model_id,
        json_rel_path: model.json_rel_path,
      }),
    });
    if (!resp.ok) {
      return { ...model, rendered: false, reason: `渲染接口返回 HTTP ${resp.status}` };
    }
    const info = await resp.json();
    return { ...model, ...info };
  } catch (err) {
    return { ...model, rendered: false, reason: `渲染请求失败：${String(err)}` };
  }
}

export async function fetchModelJson(
  apiBase: string,
  jsonRelPath: string
): Promise<Record<string, unknown> | null> {
  try {
    const url = `${apiBase.replace(/\/$/, "")}/api/models/json?json_rel_path=${encodeURIComponent(jsonRelPath)}`;
    const resp = await fetch(url);
    if (!resp.ok) return null;
    return (await resp.json()) as Record<string, unknown>;
  } catch {
    return null;
  }
}
