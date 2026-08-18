import { useEffect, useRef, useState } from "react";
import "./App.css";

const API = "http://localhost:8000";

export default function App() {
  const [patterns, setPatterns] = useState([]);
  const [selected, setSelected] = useState(null);
  const [input, setInput] = useState("hello agents");
  const [events, setEvents] = useState([]);
  const [running, setRunning] = useState(false);
  const [provider, setProvider] = useState("");
  const sourceRef = useRef(null);

  useEffect(() => {
    fetch(`${API}/api/patterns`)
      .then((r) => r.json())
      .then((list) => {
        setPatterns(list);
        if (list.length) setSelected(list[0].id);
      })
      .catch(() => setPatterns([]));
    return () => sourceRef.current?.close();
  }, []);

  async function startRun() {
    if (!selected || running) return;
    setEvents([]);
    setRunning(true);
    const res = await fetch(`${API}/api/patterns/${selected}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input_text: input, provider: provider || null }),
    });
    const { stream_url } = await res.json();
    const source = new EventSource(`${API}${stream_url}`);
    sourceRef.current = source;
    source.onmessage = (msg) => {
      const evt = JSON.parse(msg.data);
      setEvents((prev) => [...prev, evt]);
      if (evt.event_type === "run_finished" || evt.event_type === "run_error") {
        source.close();
        setRunning(false);
      }
    };
    source.onerror = () => {
      source.close();
      setRunning(false);
    };
  }

  return (
    <div className="app">
      <h1>MAS Patterns Showcase</h1>
      <div className="controls">
        <select value={selected ?? ""} onChange={(e) => setSelected(e.target.value)}>
          {patterns.map((p) => (
            <option key={p.id} value={p.id}>{p.name}</option>
          ))}
        </select>
        <select value={provider} onChange={(e) => setProvider(e.target.value)}>
          <option value="">provider: default</option>
          <option value="openai">OpenAI</option>
          <option value="anthropic">Anthropic</option>
        </select>
        <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="Task for the agents..." />
        <button onClick={startRun} disabled={running || !selected}>
          {running ? "Running..." : "Run"}
        </button>
      </div>
            <AgentTimeline events={events} />
            <ResultPanel events={events} />
    </div>
  );
}

function AgentTimeline({ events }) {
  if (!events.length) return <p className="empty">No events yet — fire a run.</p>;
  return (
    <ol className="timeline">
      {events.map((e, i) => (
        <li key={i} className={`evt evt-${e.event_type}`}>
          <span className="agent">{e.agent}</span>
          <span className="type">{e.event_type}</span>
          <span className="detail">{e.detail}</span>
        </li>
      ))}
    </ol>
  );
}

function ResultPanel({ events }) {
  const [selectedStage, setSelectedStage] = useState(null);
  const finished = events.filter(
    (e) => e.event_type === "agent_finished" && e.payload?.output
  );
  const runEnd = events.find((e) => e.event_type === "run_finished");
  if (!finished.length && !runEnd) return null;

  const shown =
    selectedStage !== null
      ? finished.find((e) => e.agent === selectedStage)?.payload.output
      : runEnd?.payload?.result ?? finished.at(-1)?.payload.output;

  return (
    <div className="result">
      <div className="stage-tabs">
        {finished.map((e) => (
          <button
            key={e.agent}
            className={selectedStage === e.agent ? "tab active" : "tab"}
            onClick={() => setSelectedStage(e.agent)}
          >
            {e.agent}
          </button>
        ))}
        <button
          className={selectedStage === null ? "tab active" : "tab"}
          onClick={() => setSelectedStage(null)}
        >
          final
        </button>
      </div>
      <pre className="artifact">{shown}</pre>
    </div>
  );
}