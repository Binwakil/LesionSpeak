// Typed client for frontend/server.py.

export interface Info {
  device: string;
  default_seed: number;
  seeds: { seed: number; repo_id: string | null; url: string | null }[];
  sequences: { key: string; label: string }[];
  citation: { text: string; doi: string };
  retention_minutes: number;
}

export interface Study {
  id: string;
  filename: string;
  shape: number[];
  orientation: string;
  planes: number[];
  canonical_shape: number[];
  extent: number[];
  spacing_mm: number[];
}

export interface Findings {
  side: string[];
  location: string[];
  size_mm: number[] | null;
  signal: string[];
  enhancement: string | null;
  edema: string | null;
  mass_effect: string | null;
  midline_shift: string | null;
  margins: string | null;
}

export interface Result {
  hemisphere: string;
  compartments: string;
  finding: string;
  seed: number;
  token_cap_reached: boolean;
  seconds: number;
  findings: Findings;
}

export type Event =
  | { type: "status"; message: string }
  | { type: "turn"; index: number; label: string; text: string }
  | ({ type: "done" } & Result)
  | { type: "error"; error: string };

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `${res.status} ${res.statusText}`);
  }
  return res.json();
}

export const api = {
  info: () => fetch("/api/info").then((r) => json<Info>(r)),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return fetch("/api/studies", { method: "POST", body: form }).then((r) => json<Study>(r));
  },
  remove: (id: string) => fetch(`/api/studies/${id}`, { method: "DELETE" }),
  volume: (id: string) => `/api/studies/${id}/volume.nii.gz`,
  montage: (id: string) => `/api/studies/${id}/montage.png`,
  async predict(id: string, sequence: string, seed: number, onEvent: (e: Event) => void) {
    const res = await fetch(`/api/studies/${id}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sequence, seed }),
    });
    if (!res.ok || !res.body) return json(res);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (line) onEvent(JSON.parse(line));
      }
    }
  },
};
