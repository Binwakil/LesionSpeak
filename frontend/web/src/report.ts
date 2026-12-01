// One report document, three outputs: plain text, PDF (jsPDF, built in the browser) and a
// print-ready HTML page. Every demo builds a ReportDoc from what the user saw on screen.
import { jsPDF } from "jspdf";

export interface ReportImage {
  url: string;
  caption: string;
}

export interface ReportSection {
  heading: string;
  rows?: [string, string][];
  text?: string;
  images?: ReportImage[];
  note?: string;
}

export interface ReportDoc {
  title: string;
  subtitle: string;
  accent: string; // hex
  fileName: string;
  sections: ReportSection[];
  disclaimer: string;
}

export function toText(doc: ReportDoc): string {
  const lines = [doc.title, doc.subtitle, `Generated ${new Date().toLocaleString()}`, ""];
  for (const s of doc.sections) {
    lines.push(s.heading.toUpperCase(), "-".repeat(s.heading.length));
    for (const [k, v] of s.rows ?? []) lines.push(`${k}: ${v}`);
    if (s.text) lines.push(s.text);
    for (const img of s.images ?? []) lines.push(`[figure] ${img.caption}`);
    if (s.note) lines.push(`(${s.note})`);
    lines.push("");
  }
  lines.push(doc.disclaimer);
  return lines.join("\n");
}

async function dataUrl(url: string): Promise<{ data: string; w: number; h: number } | null> {
  try {
    const blob = await (await fetch(url, { credentials: "same-origin" })).blob();
    const data = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result as string);
      reader.onerror = reject;
      reader.readAsDataURL(blob);
    });
    const size = await new Promise<{ w: number; h: number }>((resolve) => {
      const img = new Image();
      img.onload = () => resolve({ w: img.naturalWidth, h: img.naturalHeight });
      img.onerror = () => resolve({ w: 1, h: 1 });
      img.src = data;
    });
    return { data, ...size };
  } catch {
    return null;
  }
}

const hexToRgb = (hex: string): [number, number, number] => {
  const n = parseInt(hex.replace("#", ""), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};

// jsPDF's built-in Helvetica covers Latin-1 only: map the symbols we use to safe equivalents.
const pdfSafe = (t: string) =>
  t.replace(/→/g, "->").replace(/≥/g, ">=").replace(/≤/g, "<=").replace(/[–—]/g, "-").replace(/μ/g, "u").replace(/±/g, "+/-").replace(/[“”]/g, '"').replace(/[‘’]/g, "'");

export async function toPdf(input: ReportDoc): Promise<void> {
  const doc: ReportDoc = {
    ...input,
    title: pdfSafe(input.title),
    subtitle: pdfSafe(input.subtitle),
    disclaimer: pdfSafe(input.disclaimer),
    sections: input.sections.map((s) => ({
      ...s,
      heading: pdfSafe(s.heading),
      text: s.text && pdfSafe(s.text),
      note: s.note && pdfSafe(s.note),
      rows: s.rows?.map(([k, v]) => [pdfSafe(k), pdfSafe(v)] as [string, string]),
      images: s.images?.map((i) => ({ ...i, caption: pdfSafe(i.caption) })),
    })),
  };
  const pdf = new jsPDF({ unit: "mm", format: "a4" });
  const W = 210, M = 14, CW = W - 2 * M, BOTTOM = 282;
  const [r, g, b] = hexToRgb(doc.accent);
  let y = 0;

  const header = () => {
    pdf.setFillColor(r, g, b);
    pdf.rect(0, 0, W, 22, "F");
    pdf.setTextColor(255, 255, 255);
    pdf.setFont("helvetica", "bold");
    pdf.setFontSize(15);
    pdf.text(doc.title, M, 10);
    pdf.setFont("helvetica", "normal");
    pdf.setFontSize(9);
    pdf.text(doc.subtitle, M, 16.5);
    pdf.text(new Date().toLocaleString(), W - M, 16.5, { align: "right" });
    pdf.setTextColor(25, 30, 38);
    y = 30;
  };
  const ensure = (h: number) => {
    if (y + h > BOTTOM) {
      pdf.addPage();
      header();
    }
  };
  header();

  for (const s of doc.sections) {
    ensure(14);
    pdf.setFont("helvetica", "bold");
    pdf.setFontSize(11);
    pdf.setTextColor(r, g, b);
    pdf.text(s.heading, M, y);
    pdf.setDrawColor(r, g, b);
    pdf.line(M, y + 1.5, W - M, y + 1.5);
    pdf.setTextColor(25, 30, 38);
    y += 7;
    pdf.setFontSize(9.5);
    for (const [k, v] of s.rows ?? []) {
      const lines = pdf.splitTextToSize(v || "—", CW - 48);
      ensure(lines.length * 4.6 + 1);
      pdf.setFont("helvetica", "bold");
      pdf.setTextColor(95, 105, 120);
      pdf.text(k, M, y);
      pdf.setFont("helvetica", "normal");
      pdf.setTextColor(25, 30, 38);
      pdf.text(lines, M + 48, y);
      y += lines.length * 4.6 + 1;
    }
    if (s.text) {
      pdf.setFont("helvetica", "normal");
      pdf.setFontSize(10.5);
      const lines = pdf.splitTextToSize(s.text, CW);
      for (const line of lines) {
        ensure(5.4);
        pdf.text(line, M, y);
        y += 5.4;
      }
      y += 1;
      pdf.setFontSize(9.5);
    }
    if (s.images?.length) {
      const loaded = (await Promise.all(s.images.map((i) => dataUrl(i.url)))).map((d, i) => ({ d, cap: s.images![i].caption }));
      const per = Math.min(3, loaded.length);
      const cell = (CW - (per - 1) * 4) / per;
      for (let i = 0; i < loaded.length; i += per) {
        const row = loaded.slice(i, i + per);
        const heights = row.map(({ d }) => (d ? (cell * d.h) / d.w : cell));
        const h = Math.min(Math.max(...heights), 80);
        pdf.setFontSize(8);
        const capLines = Math.max(...row.map(({ cap }) => pdf.splitTextToSize(cap, cell).length));
        pdf.setFontSize(9.5);
        ensure(h + 5 + capLines * 3.4);
        row.forEach(({ d, cap }, j) => {
          const x = M + j * (cell + 4);
          if (d) {
            const iw = Math.min(cell, (h * d.w) / d.h);
            pdf.setFillColor(0, 0, 0);
            pdf.rect(x, y, cell, h, "F");
            pdf.addImage(d.data, "PNG", x + (cell - iw) / 2, y, iw, h);
          }
          pdf.setFontSize(8);
          pdf.setTextColor(95, 105, 120);
          pdf.text(pdf.splitTextToSize(cap, cell), x, y + h + 3.5);
          pdf.setTextColor(25, 30, 38);
          pdf.setFontSize(9.5);
        });
        y += h + 5 + capLines * 3.4;
      }
    }
    if (s.note) {
      pdf.setFontSize(8);
      pdf.setTextColor(110, 118, 130);
      const lines = pdf.splitTextToSize(s.note, CW);
      ensure(lines.length * 3.8);
      pdf.text(lines, M, y);
      y += lines.length * 3.8;
      pdf.setTextColor(25, 30, 38);
      pdf.setFontSize(9.5);
    }
    y += 4;
  }

  const pages = pdf.getNumberOfPages();
  for (let p = 1; p <= pages; p++) {
    pdf.setPage(p);
    pdf.setFontSize(7.5);
    pdf.setTextColor(150, 60, 60);
    pdf.text(doc.disclaimer, M, 290);
    pdf.setTextColor(120, 120, 120);
    pdf.text(`${p} / ${pages}`, W - M, 290, { align: "right" });
  }
  pdf.save(`${doc.fileName}.pdf`);
}

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);

export function toPrint(doc: ReportDoc): void {
  const origin = window.location.origin;
  const body = doc.sections
    .map(
      (s) => `<section><h2>${esc(s.heading)}</h2>
${s.rows?.length ? `<table>${s.rows.map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(v || "—")}</td></tr>`).join("")}</table>` : ""}
${s.text ? `<p class="text">${esc(s.text)}</p>` : ""}
${s.images?.length ? `<div class="imgs">${s.images.map((i) => `<figure><img src="${origin}${esc(i.url)}"><figcaption>${esc(i.caption)}</figcaption></figure>`).join("")}</div>` : ""}
${s.note ? `<p class="note">${esc(s.note)}</p>` : ""}</section>`,
    )
    .join("");
  const html = `<!doctype html><html><head><meta charset="utf-8"><title>${esc(doc.fileName)}</title><style>
body{font:12px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;color:#192026;margin:0}
header{background:${doc.accent};color:#fff;padding:14px 22px}header h1{margin:0;font-size:20px}header p{margin:2px 0 0;opacity:.9}
main{padding:10px 22px}section{break-inside:avoid;margin:14px 0}h2{font-size:13px;color:${doc.accent};border-bottom:1.5px solid ${doc.accent};padding-bottom:2px}
table{border-collapse:collapse;width:100%}th{text-align:left;color:#5f6978;width:30%;padding:3px 8px 3px 0;vertical-align:top}td{padding:3px 0}
.text{font-size:13px}.imgs{display:flex;gap:10px}figure{margin:0;flex:1}img{width:100%;background:#000}figcaption{font-size:10px;color:#5f6978}
.note{font-size:10px;color:#6e7682}footer{margin:18px 22px;color:#963c3c;font-size:10px}
@page{margin:12mm}</style></head><body><header><h1>${esc(doc.title)}</h1><p>${esc(doc.subtitle)} · ${esc(new Date().toLocaleString())}</p></header>
<main>${body}</main><footer>${esc(doc.disclaimer)}</footer>
<script>window.onload=()=>{Promise.all([...document.images].map(i=>i.complete?1:new Promise(r=>i.onload=i.onerror=r))).then(()=>{window.focus();window.print()})}</script></body></html>`;
  const w = window.open("", "_blank");
  if (!w) return;
  w.document.open();
  w.document.write(html);
  w.document.close();
}

export function downloadText(doc: ReportDoc) {
  const url = URL.createObjectURL(new Blob([toText(doc)], { type: "text/plain" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `${doc.fileName}.txt`;
  a.click();
  URL.revokeObjectURL(url);
}
