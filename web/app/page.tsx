"use client";

import Papa from "papaparse";
import { ChangeEvent, useState } from "react";

type Result = { text: string; label: string; score: number };

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const LABELS = ["problem", "feature", "irrelevant"];

export default function Home() {
  const [results, setResults] = useState<Result[]>([]);
  const [filter, setFilter] = useState("all");
  const [status, setStatus] = useState("");

  async function classify(texts: string[]) {
    const all: Result[] = [];
    for (let i = 0; i < texts.length; i += 500) {
      const res = await fetch(`${API}/predict-batch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ texts: texts.slice(i, i + 500) }),
      });
      if (!res.ok) throw new Error(`API returned ${res.status}`);
      all.push(...(await res.json()).results);
    }
    return all;
  }

  function onFile(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setResults([]);
    Papa.parse<Record<string, string>>(file, {
      header: true,
      skipEmptyLines: true,
      complete: async ({ data }) => {
        const texts = data.map((row) => row.text?.trim()).filter(Boolean);
        if (!texts.length) return setStatus("No 'text' column with content found.");
        setStatus(`Classifying ${texts.length} reviews...`);
        try {
          setResults(await classify(texts));
          setStatus("");
        } catch (err) {
          setStatus(err instanceof Error ? err.message : "Request failed");
        }
      },
    });
  }

  const shown = results.filter((r) => filter === "all" || r.label === filter);

  return (
    <main>
      <h1>Feedback Triage</h1>
      <p>Upload a CSV with a <code>text</code> column.</p>
      <input type="file" accept=".csv" onChange={onFile} />
      <p>{status}</p>
      {results.length > 0 && (
        <>
          <p>
            {["all", ...LABELS].map((label) => (
              <button key={label} onClick={() => setFilter(label)}
                style={{ marginRight: 8, fontWeight: filter === label ? 700 : 400 }}>
                {label} ({label === "all" ? results.length : results.filter((r) => r.label === label).length})
              </button>
            ))}
          </p>
          <table style={{ width: "100%", borderCollapse: "collapse" }}>
            <thead>
              <tr><th align="left">Review</th><th align="left">Label</th><th align="left">Confidence</th></tr>
            </thead>
            <tbody>
              {shown.map((r, i) => (
                <tr key={i} style={{ borderTop: "1px solid #ddd" }}>
                  <td style={{ padding: 6 }}>{r.text}</td>
                  <td>{r.label}</td>
                  <td>{Math.round(r.score * 100)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </main>
  );
}
