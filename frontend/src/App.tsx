import { useCallback, useEffect, useRef, useState, type ReactElement, type ReactNode } from "react";
import {
  api, connect, type Agent, type Approval, type State, type Box, type Config, type Event, type McpServer, type Message, type Model, type RoomInfo,
  type RegistryServer, type RouterStats, type Settings, type ShelfItem, type StatRow, type Task,
} from "./api";
import Markdown from "./Markdown";
import Room, { type Packet } from "./Room";

type Tab = "chat" | "tasks" | "comms" | "knowledge";
type Run = (fn: () => Promise<unknown>) => Promise<void>;
const TIERS = ["fast", "balanced", "smart"];

function upsert<T extends { id: string }>(list: T[], item: T): T[] {
  return list.some((x) => x.id === item.id) ? list.map((x) => (x.id === item.id ? item : x)) : [...list, item];
}

const ROOM_KEY = "atrium.room";
function savedRoom(): string | null {
  try { return localStorage.getItem(ROOM_KEY); } catch { return null; }
}
function rememberRoom(id: string) {
  try { localStorage.setItem(ROOM_KEY, id); } catch { /* private mode: just don't remember */ }
}

/** Switch, create, rename and delete rooms. Each room is its own team with its own Jarvis. */
function RoomMenu({ rooms, current, onSwitch, onCreate, onRename, onRemove }: {
  rooms: RoomInfo[]; current: RoomInfo | null; onSwitch: (id: string) => void;
  onCreate: (name: string) => void; onRename: (id: string, name: string) => void; onRemove: (id: string) => void;
}) {
  const [mode, setMode] = useState<"" | "new" | "rename">("");
  const [name, setName] = useState("");
  const close = () => { setMode(""); setName(""); };
  const submit = () => {
    const n = name.trim();
    if (!n) return;
    if (mode === "new") onCreate(n);
    else if (current) onRename(current.id, n);
    close();
  };
  const remove = () => {
    if (!current) return;
    if (!confirm(`Delete "${current.name}"? Its agents, tasks and conversation are deleted. Knowledge boxes are kept.`)) return;
    onRemove(current.id);
  };

  if (mode) {
    return (
      <div className="roommenu">
        <input autoFocus value={name} placeholder={mode === "new" ? "New room name" : "Rename room"} aria-label="Room name"
               onChange={(e) => setName(e.target.value)}
               onKeyDown={(e) => { if (e.key === "Enter") submit(); if (e.key === "Escape") close(); }} />
        <button className="primary" disabled={!name.trim()} onClick={submit}>{mode === "new" ? "Create" : "Save"}</button>
        <button onClick={close}>Cancel</button>
      </div>
    );
  }
  return (
    <div className="roommenu">
      <select value={current?.id ?? ""} onChange={(e) => onSwitch(e.target.value)} aria-label="Room">
        {rooms.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
      </select>
      <button onClick={() => setMode("new")} title="New room">+ Room</button>
      <button onClick={() => { setName(current?.name ?? ""); setMode("rename"); }} title="Rename room" aria-label="Rename room">✎</button>
      {rooms.length > 1 && <button className="danger" onClick={remove} title="Delete room" aria-label="Delete room">🗑</button>}
    </div>
  );
}

export default function App({ account }: { account: ReactNode }) {
  const [agents, setAgents] = useState<Agent[]>([]);
  const [boxes, setBoxes] = useState<Box[]>([]);
  const [servers, setServers] = useState<McpServer[]>([]);
  const [approvals, setApprovals] = useState<Approval[]>([]);
  const [tasks, setTasks] = useState<Task[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [config, setConfig] = useState<Config | null>(null);
  const [tab, setTab] = useState<Tab>("chat");
  const [selected, setSelected] = useState<string | null>(null);
  const [editing, setEditing] = useState<Agent | "new" | null>(null);
  const [showSettings, setShowSettings] = useState(false);
  const [bubbles, setBubbles] = useState<Record<string, string>>({});
  const [streams, setStreams] = useState<Record<string, string>>({});  // reply text arriving token by token
  const [packets, setPackets] = useState<Packet[]>([]);
  const [error, setError] = useState("");
  const [rooms, setRooms] = useState<RoomInfo[]>([]);
  const [room, setRoom] = useState<RoomInfo | null>(null);
  const roomId = useRef<string | null>(savedRoom());

  const roomCache = useRef(new Map<string, State>());  // each room's last state, shown at once when switching back

  const show = useCallback((s: State) => {
    setRoom(s.room);
    setAgents(s.agents); setBoxes(s.boxes); setServers(s.mcp_servers); setApprovals(s.approvals); setTasks(s.tasks); setMessages(s.messages);
    setSettings(s.settings); setConfig(s.config);
    setSelected((cur) => (cur && s.agents.some((a) => a.id === cur) ? cur : s.agents.find((a) => a.is_orchestrator)?.id ?? null));
  }, []);

  const refresh = useCallback(async () => {
    try {
      let s;
      const rooms = api.rooms();  // in parallel with the state, not after it
      try {
        s = await api.state(roomId.current);
      } catch {  // the remembered room was deleted (or belongs to another login): fall back to the first room
        roomId.current = null;
        s = await api.state(null);
      }
      roomCache.current.set(s.room.id, s);
      if (roomId.current && roomId.current !== s.room.id) return;  // the user switched rooms meanwhile
      roomId.current = s.room.id;
      rememberRoom(s.room.id);
      rooms.then(setRooms).catch(() => {});
      show(s);
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }, [show]);

  const refreshRef = useRef(refresh);
  refreshRef.current = refresh;

  useEffect(() => {
    const onEvent = (e: Event) => {
      if (e.type === "state") {
        setAgents((list) => list.map((a) => (a.id === e.agent_id ? { ...a, state: e.state, detail: e.detail, peer: e.peer } : a)));
        if (e.state === "idle") setStreams((s) => ({ ...s, [e.agent_id]: "" }));
      } else if (e.type === "delta") {
        setStreams((s) => ({ ...s, [e.agent_id]: (s[e.agent_id] ?? "") + e.text }));
      } else if (e.type === "refresh") {
        refreshRef.current();
      } else if (e.type === "task") {
        if (e.task.room_id === roomId.current) setTasks((list) => upsert(list, e.task));
      } else {
        const m = e.message;
        if (m.room_id !== roomId.current) return;  // events from your other rooms
        const snippet = m.content.slice(0, 90);
        setMessages((list) => upsert(list, m));
        if (m.sender !== "user") setStreams((s) => ({ ...s, [m.sender]: "" }));  // the finished reply replaces the stream
        setPackets((list) => [...list, { id: m.id, from: m.sender, to: m.recipient, kind: m.kind }]);
        setTimeout(() => setPackets((list) => list.filter((p) => p.id !== m.id)), 1200);
        if (m.sender !== "user") {
          setBubbles((b) => ({ ...b, [m.sender]: snippet }));
          setTimeout(() => setBubbles((b) => (b[m.sender] === snippet ? { ...b, [m.sender]: "" } : b)), 6000);
        }
      }
    };
    return connect(onEvent, refresh);
  }, [refresh]);

  const run: Run = async (fn) => {
    try { await fn(); await refresh(); } catch (e) { setError((e as Error).message); }
  };
  /** Optimistic update: change the screen now, send the request in the background, then sync with the
   *  server. If the request fails, the sync puts the screen back and the error is shown. */
  const act = (change: () => void, request: () => Promise<unknown>) => {
    change();
    request().then(() => refresh(), (e) => { setError((e as Error).message); refresh(); });
  };
  const tmp = () => `tmp-${Math.random().toString(36).slice(2, 10)}`;
  const switchRoom = (id: string) => {
    roomId.current = id;
    rememberRoom(id);
    setSelected(null); setTab("chat"); setBubbles({}); setPackets([]);
    const cached = roomCache.current.get(id);
    if (cached) show(cached);  // instant; the refresh below brings it up to date
    refresh();
  };

  const rooms_ = {
    create: async (n: string) => {
      // Open the new room at once (empty, with its orchestrator), then swap in the real one.
      const temp = { id: tmp(), name: n, created_at: new Date().toISOString() };
      const orchestrator = agents.find((a) => a.is_orchestrator);
      roomId.current = temp.id;
      setRooms((list) => [...list, temp]);
      setRoom(temp);
      setAgents(orchestrator ? [{ ...orchestrator, id: tmp(), state: "idle", detail: "", peer: null, box_ids: [], mcp_ids: [] }] : []);
      setTasks([]); setMessages([]); setApprovals([]); setSelected(null); setTab("chat"); setBubbles({}); setPackets([]);
      try { switchRoom((await api.createRoom(n)).id); }
      catch (e) { setError((e as Error).message); roomId.current = null; refresh(); }
    },
    rename: (id: string, n: string) => act(() => {
      setRooms((list) => list.map((r) => (r.id === id ? { ...r, name: n } : r)));
      setRoom((r) => (r && r.id === id ? { ...r, name: n } : r));
    }, () => api.renameRoom(id, n)),
    remove: (id: string) => {
      const next = rooms.find((r) => r.id !== id);
      if (!next) return;
      roomCache.current.delete(id);
      setRooms((list) => list.filter((r) => r.id !== id));
      switchRoom(next.id);
      api.deleteRoom(id).then(() => refresh(), (e) => { setError((e as Error).message); refresh(); });
    },
  };
  const boxes_ = {
    create: (n: string) => act(() => setBoxes((list) => [...list, { id: tmp(), name: n, description: "", documents: [] }]),
                               () => api.createBox(n, "")),
    remove: (id: string) => act(() => setBoxes((list) => list.filter((b) => b.id !== id)), () => api.deleteBox(id)),
  };
  const agents_ = {
    save: (agent: Agent | null, f: Partial<Agent>) => act(() => {
      if (agent) setAgents((list) => list.map((a) => (a.id === agent.id ? { ...a, ...f } as Agent : a)));
      else setAgents((list) => [...list, { ...f, id: tmp(), is_orchestrator: false, state: "idle", detail: "", peer: null,
                                           box_ids: f.box_ids ?? [], mcp_ids: f.mcp_ids ?? [], tools: f.tools ?? [] } as Agent]);
    }, () => api.saveAgent(agent?.id ?? null, agent ? f : { ...f, room_id: room?.id })),
    remove: (id: string) => act(() => setAgents((list) => list.filter((a) => a.id !== id)), () => api.deleteAgent(id)),
  };
  const name = (id: string) => (id === "user" ? "You" : agents.find((a) => a.id === id)?.name ?? "former agent");
  const current = agents.find((a) => a.id === selected);
  const openTasks = tasks.filter((t) => !["done", "failed", "paused"].includes(t.status)).length;
  const needsKey = settings && !settings.has_key;

  return (
    <div className="app">
      <Room agents={agents} packets={packets}
            bubbles={Object.fromEntries(agents.map((a) => [a.id, streams[a.id] ? "…" + streams[a.id].slice(-80) : bubbles[a.id]]))} tasks={tasks} selected={selected} openTasks={openTasks}
            onSelect={(id) => { setSelected(id); setTab("chat"); }} onEdit={setEditing} />

      <header className="hud top">
        <div className="logo">Atrium</div>
        <RoomMenu rooms={rooms} current={room} onSwitch={switchRoom}
                  onCreate={rooms_.create} onRename={rooms_.rename} onRemove={rooms_.remove} />
        {config?.langfuse && <span className="pill ok">Langfuse on</span>}
        <span className="grow" />
        {agents.length === 1 && !needsKey && <button onClick={() => room && run(() => api.demo(room.id))}>Load demo team</button>}
        <button className="primary" onClick={() => setEditing("new")}>+ New agent</button>
        <button onClick={() => setShowSettings(true)} aria-label="Settings">⚙ Settings</button>
        {account}
      </header>

      {needsKey && (
        <div className="hud banner">
          <b>Your team is asleep.</b> Add your OpenRouter API key to wake them up.
          <button className="primary" onClick={() => setShowSettings(true)}>Add key</button>
        </div>
      )}
      <Approvals items={approvals} name={name} run={run} />
      {error && <div className="hud banner bad" onClick={() => setError("")} role="alert">{error} <small>(click to dismiss)</small></div>}

      <aside className="hud panel">
        <nav>
          {(["chat", "tasks", "comms", "knowledge"] as Tab[]).map((t) => (
            <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>{t}</button>
          ))}
        </nav>
        {tab === "chat" && current && <Chat agent={current} messages={messages} stream={streams[current.id] ?? ""}
                                            onError={setError} langfuse={!!config?.langfuse} />}
        {tab === "tasks" && <Tasks tasks={tasks} name={name} run={run} />}
        {tab === "comms" && <Comms messages={messages} name={name} />}
        {tab === "knowledge" && <Knowledge boxes={boxes} agents={agents} run={run} onCreate={boxes_.create} onRemove={boxes_.remove} />}
      </aside>

      {editing && config && settings && (
        <AgentEditor agent={editing === "new" ? null : editing} agents={agents} boxes={boxes} servers={servers} config={config}
                     tiers={settings.tiers} onClose={() => setEditing(null)}
                     onSave={agents_.save} onRemove={agents_.remove} />
      )}
      {showSettings && settings && <SettingsModal settings={settings} servers={servers} onClose={() => setShowSettings(false)} run={run} />}
    </div>
  );
}

function Approvals({ items, name, run }: { items: Approval[]; name: (id: string) => string; run: Run }) {
  const [notes, setNotes] = useState<Record<string, string>>({});
  if (items.length === 0) return null;
  return (
    <div className="hud approvals" role="region" aria-label="Approvals needed">
      {items.map((a) => (
        <div key={a.id} className="approval">
          <div><b>{name(a.agent_id)}</b> wants to use <code>{a.tool}</code></div>
          <pre>{JSON.stringify(a.args, null, 2)}</pre>
          <div className="row">
            <input placeholder="Note for the agent (optional)" value={notes[a.id] ?? ""}
                   onChange={(e) => setNotes({ ...notes, [a.id]: e.target.value })} aria-label="Note for the agent" />
            <button className="danger" onClick={() => run(() => api.decide(a.id, false, notes[a.id] ?? ""))}>Reject</button>
            <button className="primary" onClick={() => run(() => api.decide(a.id, true, notes[a.id] ?? ""))}>Approve</button>
          </div>
        </div>
      ))}
    </div>
  );
}

function Chat({ agent, messages, stream, onError, langfuse }: {
  agent: Agent; messages: Message[]; stream: string; onError: (e: string) => void; langfuse: boolean;
}) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [rated, setRated] = useState<Record<string, number>>({});
  const end = useRef<HTMLDivElement>(null);
  const thread = messages.filter((m) => (m.kind === "reset" && m.recipient === agent.id) ||
    (m.sender === "user" && m.recipient === agent.id) || (m.sender === agent.id && m.recipient === "user"));
  const lastReset = thread.map((m) => m.kind).lastIndexOf("reset");  // messages before it are not sent as context
  // Braces matter: scrollIntoView returns a Promise in newer Chromium, and an effect must not return one.
  useEffect(() => { end.current?.scrollIntoView({ block: "end" }); }, [thread.length, agent.id, stream.length]);

  const send = async () => {
    const content = text.trim();
    if (!content || busy) return;
    setText(""); setBusy(true);
    try { await api.chat(agent.id, content); } catch (e) { onError((e as Error).message); setText(content); }
    setBusy(false);
  };
  const rate = (m: Message, value: number) => {
    setRated((r) => ({ ...r, [m.id]: value }));
    api.feedback(m.id, value).catch((e) => onError(e.message));
  };

  return (
    <section className="chat">
      <div className="who">
        <div className="whohead">
          <b>{agent.name}</b>
          <button className="newchat" disabled={busy || thread.length === 0 || thread[thread.length - 1].kind === "reset"}
                  title="Start fresh: earlier messages stay here but are no longer sent to the agent"
                  onClick={() => api.newConversation(agent.id).catch((e) => onError(e.message))}>New conversation</button>
        </div>
        <span>{agent.role}</span>
      </div>
      <div className="thread">
        {thread.length === 0 && (
          <p className="empty">
            {agent.is_orchestrator
              ? `Ask ${agent.name} for anything. It answers, or hands the work to the right agent and reports back. Try "what is everyone working on?"`
              : `Message ${agent.name} directly for a single reply.`}
          </p>
        )}
        {thread.map((m, i) => m.kind === "reset" ? (
          <div key={m.id} className="divider" role="separator">
            New conversation{i === lastReset && <small>: {agent.name} doesn't see the messages above</small>}
          </div>
        ) : (
          <div key={m.id} className={`msg ${m.sender === "user" ? "me" : ""} ${m.kind} ${i < lastReset ? "old" : ""}`}>
            {m.kind === "report" && <div className="label">final report</div>}
            {m.sender === "user" ? m.content : <Markdown text={m.content} />}
            {m.sender !== "user" && langfuse && m.trace_id && (
              <div className="rate">
                <button className={rated[m.id] === 1 ? "on" : ""} onClick={() => rate(m, 1)} aria-label="Good answer">👍</button>
                <button className={rated[m.id] === 0 ? "on" : ""} onClick={() => rate(m, 0)} aria-label="Bad answer">👎</button>
              </div>
            )}
          </div>
        ))}
        {stream ? <div className="msg streaming"><Markdown text={stream} /></div>
          : busy && <div className="msg typing">{agent.name} is working…</div>}
        <div ref={end} />
      </div>
      <div className="compose">
        <textarea value={text} placeholder={`Message ${agent.name}`} rows={2} onChange={(e) => setText(e.target.value)}
                  onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }} />
        <button className="primary" disabled={busy || !text.trim()} onClick={send}>Send</button>
      </div>
    </section>
  );
}

function Tasks({ tasks, name, run }: { tasks: Task[]; name: (id: string) => string; run: Run }) {
  const [open, setOpen] = useState<string | null>(null);
  const sorted = [...tasks].sort((a, b) => b.created_at.localeCompare(a.created_at));
  const roots = sorted.filter((t) => !t.parent_id);
  const row = (t: Task, depth: number): ReactElement => (
    <div key={t.id}>
      <div className="task" style={{ marginLeft: depth * 18 }} onClick={() => setOpen(open === t.id ? null : t.id)}>
        <span className={`chip s-${t.status}`}>{t.status.replace("_", " ")}</span>
        <span className="title">{t.title}</span>
        <span className="owner">
          {name(t.assignee_id)}{t.handoffs > 0 && ` · ${t.handoffs} handoff${t.handoffs > 1 ? "s" : ""}`}
          {t.status === "pending" && t.depends_on?.length > 0 &&
            ` · after ${t.depends_on.map((d) => tasks.find((x) => x.id === d)?.title ?? "another task").join(", ")}`}
        </span>
        {(t.status === "failed" || t.status === "paused" || sorted.some((c) => c.parent_id === t.id && c.status === "failed")) && (
          <button className="retry" title="Run only the failed work again; finished tasks keep their results"
                  onClick={(e) => { e.stopPropagation(); run(() => api.retryTask(t.id)); }}>Retry</button>
        )}
      </div>
      {open === t.id && <div className="detail" style={{ marginLeft: depth * 18 }}><Markdown text={t.result || t.brief} /></div>}
      {sorted.filter((c) => c.parent_id === t.id).reverse().map((c) => row(c, depth + 1))}
    </div>
  );
  return (
    <section className="scroll">
      {roots.length === 0 && <p className="empty">No tasks yet. Work the orchestrator delegates shows up here, with each subtask under its mission.</p>}
      {roots.map((t) => row(t, 0))}
    </section>
  );
}

function Comms({ messages, name }: { messages: Message[]; name: (id: string) => string }) {
  const feed = messages.filter((m) => m.sender !== "user" && m.recipient !== "user").reverse();
  return (
    <section className="scroll">
      {feed.length === 0 && <p className="empty">Everything agents say to each other (delegations, handoffs, consultations, results) is logged here.</p>}
      {feed.map((m) => (
        <div key={m.id} className="comm">
          <div><b>{name(m.sender)}</b> → <b>{name(m.recipient)}</b> <span className={`chip k-${m.kind}`}>{m.kind}</span></div>
          <Markdown text={m.content} />
        </div>
      ))}
    </section>
  );
}

function Knowledge({ boxes, agents, run, onCreate, onRemove }: {
  boxes: Box[]; agents: Agent[]; run: Run; onCreate: (name: string) => void; onRemove: (id: string) => void;
}) {
  const [name, setName] = useState("");
  return (
    <section className="scroll">
      <p className="empty">A box is a private document store. An agent can only search the boxes it is assigned (set this in the agent editor).</p>
      {boxes.map((b) => (
        <div key={b.id} className="box">
          <div className="boxhead">
            <b>{b.name}</b>
            <span className="grow" />
            <label className="btn">
              Upload
              <input type="file" hidden accept=".txt,.md,.csv,.pdf,.json" onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) run(() => api.upload(b.id, f));
                e.target.value = "";
              }} />
            </label>
            <button onClick={() => confirm(`Delete "${b.name}" and its documents?`) && onRemove(b.id)}>Delete</button>
          </div>
          {b.documents.map((d) => <div key={d.id} className="doc">{d.filename} <span>{d.n_chunks} chunks</span></div>)}
          {b.documents.length === 0 && <div className="doc"><span>empty</span></div>}
          <div className="access">
            Access: {agents.filter((a) => a.box_ids.includes(b.id)).map((a) => <span key={a.id} className="chip">{a.name}</span>)}
            {!agents.some((a) => a.box_ids.includes(b.id)) && <span>nobody yet</span>}
          </div>
        </div>
      ))}
      <div className="compose inline">
        <input value={name} placeholder="New box name" onChange={(e) => setName(e.target.value)} />
        <button disabled={!name.trim()} onClick={() => { onCreate(name.trim()); setName(""); }}>Create</button>
      </div>
    </section>
  );
}

function AgentEditor({ agent, agents, boxes, servers, config, tiers, onClose, onSave, onRemove }: {
  agent: Agent | null; agents: Agent[]; boxes: Box[]; servers: McpServer[]; config: Config; tiers: Record<string, string>; onClose: () => void;
  onSave: (agent: Agent | null, f: Partial<Agent>) => void; onRemove: (id: string) => void;
}) {
  const [f, setF] = useState({
    name: agent?.name ?? "", role: agent?.role ?? "", instructions: agent?.instructions ?? "", tier: agent?.tier ?? "auto",
    model: agent?.model ?? "", parent_id: agent?.parent_id ?? "", tools: agent?.tools ?? [], box_ids: agent?.box_ids ?? [], mcp_ids: agent?.mcp_ids ?? [],
  });
  const set = <K extends keyof typeof f>(k: K, v: (typeof f)[K]) => setF((cur) => ({ ...cur, [k]: v }));
  const toggle = (k: "tools" | "box_ids" | "mcp_ids", v: string) => set(k, f[k].includes(v) ? f[k].filter((x) => x !== v) : [...f[k], v]);
  const orch = agent?.is_orchestrator;
  const save = () => { onSave(agent, f as Partial<Agent>); onClose(); };

  return (
    <div className="overlay" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h2>{agent ? `Edit ${agent.name}` : "New agent"}</h2>
        <label>Name<input value={f.name} onChange={(e) => set("name", e.target.value)} autoFocus /></label>
        <label>Role <small>one line; the orchestrator routes work by this</small>
          <input value={f.role} onChange={(e) => set("role", e.target.value)} placeholder="Sales rep for the East region" /></label>
        <label>Instructions <small>how it should behave</small>
          <textarea rows={4} value={f.instructions} onChange={(e) => set("instructions", e.target.value)} /></label>
        <div className="cols">
          <label>Model tier
            <select value={f.tier} onChange={(e) => set("tier", e.target.value)}>
              <option value="auto">auto (by task difficulty)</option>
              {TIERS.map((t) => <option key={t} value={t}>{t} · {tiers[t]}</option>)}
            </select></label>
          <label>Model override <small>any OpenRouter id</small>
            <input value={f.model} onChange={(e) => set("model", e.target.value)} placeholder="openai/gpt-5.6-terra" /></label>
        </div>
        {!orch && (
          <label>Reports to
            <select value={f.parent_id} onChange={(e) => set("parent_id", e.target.value)}>
              <option value="">the orchestrator</option>
              {agents.filter((a) => !a.is_orchestrator && a.id !== agent?.id).map((a) => <option key={a.id} value={a.id}>{a.name}</option>)}
            </select></label>
        )}
        <fieldset><legend>Tools</legend>
          {config.optional_tools.map((t) => (
            <label key={t} className="check"><input type="checkbox" checked={f.tools.includes(t)} onChange={() => toggle("tools", t)} />{t}</label>
          ))}
        </fieldset>
        <fieldset><legend>Knowledge boxes</legend>
          {boxes.length === 0 && <small>Create a box in the Knowledge tab first.</small>}
          {boxes.map((b) => (
            <label key={b.id} className="check"><input type="checkbox" checked={f.box_ids.includes(b.id)} onChange={() => toggle("box_ids", b.id)} />{b.name}</label>
          ))}
        </fieldset>
        <fieldset><legend>Tool servers (MCP)</legend>
          {servers.length === 0 && <small>Add a server (web search, for example) in Settings first.</small>}
          {servers.map((s) => (
            <label key={s.id} className="check"><input type="checkbox" checked={f.mcp_ids.includes(s.id)} onChange={() => toggle("mcp_ids", s.id)} />{s.name}</label>
          ))}
        </fieldset>
        <div className="actions">
          {agent && !orch && <button className="danger" onClick={() => { if (confirm(`Delete ${agent.name}?`)) { onRemove(agent.id); onClose(); } }}>Delete</button>}
          <span className="grow" />
          <button onClick={onClose}>Cancel</button>
          <button className="primary" disabled={!f.name.trim()} onClick={save}>Save</button>
        </div>
      </div>
    </div>
  );
}

const usd = (n: number | null) => (n == null ? "–" : n < 0.01 ? `$${n.toFixed(4)}` : `$${n.toFixed(2)}`);

function StatTable({ title, rows }: { title: string; rows: StatRow[] }) {
  return (
    <table className="stats">
      <thead><tr><th>{title}</th><th>runs</th><th>judged</th><th>avg score</th><th>avg cost</th><th>total</th></tr></thead>
      <tbody>
        {rows.length === 0 && <tr><td colSpan={6}>No runs yet.</td></tr>}
        {rows.map((r) => (
          <tr key={r.key}><td>{r.key}</td><td>{r.runs}</td><td>{r.judged}</td>
            <td>{r.avg_score == null ? "–" : r.avg_score.toFixed(2)}</td><td>{usd(r.avg_cost)}</td><td>{usd(r.total_cost)}</td></tr>
        ))}
      </tbody>
    </table>
  );
}

function RegistrySearch({ onPick }: { onPick: (r: RegistryServer) => void }) {
  const [q, setQ] = useState("");
  const [results, setResults] = useState<RegistryServer[] | null>(null);
  const [error, setError] = useState("");
  const search = async () => {
    setError("");
    try { setResults(await api.mcpRegistry(q)); } catch (e) { setError((e as Error).message); }
  };
  return (
    <div className="registry">
      <div className="row">
        <input value={q} placeholder="Search the MCP Registry (e.g. notion, github, calendar)" aria-label="Search the MCP Registry"
               onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === "Enter" && search()} />
        <button onClick={search}>Search</button>
      </div>
      {error && <p className="help">{error}</p>}
      {results && (
        <>
          <p className="help">Community listings from the official MCP Registry. They are not vetted: only add servers you trust.</p>
          {results.length === 0 && <p className="help">No hosted servers found for that search.</p>}
          {results.map((r) => (
            <div key={r.registry_name + r.url} className="row">
              <span className="grow"><b>{r.name}</b> <small>{r.description}</small><br />
                <small>{r.url}{r.headers.length > 0 && ` · needs ${r.headers.map((h) => h.name).join(", ")}`}</small></span>
              <button onClick={() => onPick(r)}>Use</button>
            </div>
          ))}
        </>
      )}
    </div>
  );
}

function McpSection({ servers, run }: { servers: McpServer[]; run: Run }) {
  const [shelf, setShelf] = useState<ShelfItem[]>([]);
  const [custom, setCustom] = useState({ name: "", url: "", header: "Authorization", value: "" });
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { api.mcpShelf().then(setShelf).catch(() => {}); }, []);

  const add = async (data: Parameters<typeof api.addMcp>[0]) => {
    setBusy(true); setNote("Connecting…");
    try {
      const s = await api.addMcp(data);
      setNote(`Added ${s.name}: ${s.tools.length} tool${s.tools.length === 1 ? "" : "s"} (${s.tools.join(", ")}). Give it to agents in their editor.`);
      setCustom({ name: "", url: "", header: "Authorization", value: "" });
      await run(async () => {});
    } catch (e) { setNote((e as Error).message); }
    setBusy(false);
  };
  const signIn = async (s: McpServer) => {
    setNote(`Opening ${s.name} sign-in…`);
    // Open the window first (inside the click), so the browser does not block it as a pop-up.
    const win = window.open("", "atrium-oauth", "width=520,height=720");
    try {
      const { authorize_url } = await api.connectMcp(s.id);
      if (win) win.location.href = authorize_url; else window.open(authorize_url, "_blank");
      setNote(`Sign in to ${s.name} in the new window. This list updates when you are done.`);
    } catch (e) { win?.close(); setNote((e as Error).message); }
  };
  useEffect(() => {
    const done = (e: MessageEvent) => {
      if (e.data === "atrium-oauth-done") setTimeout(() => { run(async () => {}); setNote("Signed in."); }, 1500);
    };
    window.addEventListener("message", done);
    return () => window.removeEventListener("message", done);
  }, [run]);
  const test = async (s: McpServer) => {
    setNote(`Checking ${s.name}…`);
    try { const r = await api.testMcp(s.id); setNote(`${s.name} is up: ${r.tools.map((t) => t.name).join(", ")}`); }
    catch (e) { setNote((e as Error).message); }
  };
  const installed = new Set(servers.map((s) => s.catalog_id));

  return (
    <>
      <h3>Tool servers (MCP)</h3>
      <p className="help">Give agents tools from any MCP server: web search, your CRM, your calendar. Add a server here, then tick
        it in each agent's editor. Agents only see tools from servers you give them.</p>
      {shelf.map((c) => (
        <div key={c.id} className="row">
          <span className="grow"><b>{c.name}</b> <small>{c.description}</small></span>
          <button disabled={busy || installed.has(c.id)} onClick={() => add({ catalog_id: c.id })}>{installed.has(c.id) ? "Added" : "Add"}</button>
        </div>
      ))}
      <RegistrySearch onPick={(r) => setCustom({
        name: r.name, url: r.url, value: "",
        header: r.headers.find((h) => h.required)?.name ?? r.headers[0]?.name ?? "Authorization",
      })} />
      <div className="cols">
        <label>Name<input value={custom.name} onChange={(e) => setCustom({ ...custom, name: e.target.value })} placeholder="My CRM" /></label>
        <label>Server URL <small>https, streamable HTTP</small>
          <input value={custom.url} onChange={(e) => setCustom({ ...custom, url: e.target.value })} placeholder="https://…/mcp" /></label>
      </div>
      <div className="cols">
        <label>Auth header <small>optional</small><input value={custom.header} onChange={(e) => setCustom({ ...custom, header: e.target.value })} /></label>
        <label>Header value <small>stored encrypted</small>
          <input type="password" autoComplete="off" value={custom.value} onChange={(e) => setCustom({ ...custom, value: e.target.value })} placeholder="Bearer …" /></label>
      </div>
      <div className="row"><span className="grow" />
        <button disabled={busy || !custom.name.trim() || !custom.url.trim()}
                onClick={() => add({ name: custom.name, url: custom.url, headers: custom.value ? { [custom.header]: custom.value } : undefined })}>Add server</button>
      </div>
      {servers.map((s) => (
        <div key={s.id} className="row">
          <span className="grow"><b>{s.name}</b> <small>{s.url}{s.header_names.length > 0 && ` · ${s.header_names.join(", ")} set`}</small></span>
          <label className="check" title="Pause the mission and ask you before any of this server's tools runs">
            <input type="checkbox" checked={s.require_approval} onChange={(e) => run(() => api.setMcpApproval(s.id, e.target.checked))} />ask first
          </label>
          {s.oauth_status === "needs_sign_in" && <button className="primary" onClick={() => signIn(s)}>Sign in</button>}
          {s.oauth_status === "connected" && <span className="pill ok">signed in</span>}
          <button onClick={() => test(s)}>Test</button>
          <button className="danger" onClick={() => confirm(`Remove ${s.name}? Agents lose its tools.`) && run(() => api.deleteMcp(s.id))}>Remove</button>
        </div>
      ))}
      {note && <p className="help">{note}</p>}
    </>
  );
}

function SettingsModal({ settings, servers, onClose, run }: { settings: Settings; servers: McpServer[]; onClose: () => void; run: Run }) {
  const [key, setKey] = useState("");
  const [tiers, setTiers] = useState(settings.tiers);
  const [models, setModels] = useState<Model[]>([]);
  const [stats, setStats] = useState<RouterStats | null>(null);
  const [note, setNote] = useState("");

  const loadStats = useCallback(() => { api.routerStats().then(setStats).catch(() => {}); }, []);
  useEffect(() => { api.models().then(setModels).catch(() => {}); loadStats(); }, [loadStats]);

  const saveKey = async () => { await run(() => api.saveSettings({ openrouter_key: key.trim() })); setKey(""); };
  const saveTiers = () => run(() => api.saveSettings({ tier_fast: tiers.fast, tier_balanced: tiers.balanced, tier_smart: tiers.smart }));
  const train = async () => {
    try {
      const r = await api.trainRouter();
      setNote(r.usable
        ? `Trained on ${r.samples} judged runs. Switch routing to "learned" to use it.`
        : `Trained on ${r.samples} judged runs, but it needs at least ${stats?.min_samples ?? 15} on both the fast and balanced tiers before it can route.`);
      loadStats();
    } catch (e) { setNote((e as Error).message); }
  };

  return (
    <div className="overlay" onClick={onClose}>
      <div className="modal wide" onClick={(e) => e.stopPropagation()}>
        <h2>Settings</h2>

        <h3>OpenRouter API key</h3>
        <p className="help">
          Your agents run on your own key. It is encrypted on the server and never shown again.
          Get one at <a href="https://openrouter.ai/keys" target="_blank" rel="noreferrer">openrouter.ai/keys</a>.
        </p>
        <div className="row">
          <input type="password" value={key} autoComplete="off" onChange={(e) => setKey(e.target.value)}
                 placeholder={settings.has_key ? `saved · ends in ${settings.key_hint}` : "sk-or-…"} aria-label="OpenRouter API key" />
          <button className="primary" disabled={!key.trim()} onClick={saveKey}>Save key</button>
          {settings.has_key && <button className="danger" onClick={() => run(() => api.saveSettings({ openrouter_key: "" }))}>Remove</button>}
        </div>

        <h3>Models per tier</h3>
        <p className="help">Each agent uses one of these tiers, or "auto" to let the router pick per task. Any tool-capable OpenRouter model works.</p>
        <datalist id="models">
          {models.map((m) => <option key={m.id} value={m.id}>{`${m.name} · $${m.input.toFixed(2)} in / $${m.output.toFixed(2)} out per 1M`}</option>)}
        </datalist>
        <div className="cols three">
          {TIERS.map((t) => (
            <label key={t}>{t}<input list="models" value={tiers[t]} onChange={(e) => setTiers({ ...tiers, [t]: e.target.value })} /></label>
          ))}
        </div>
        <div className="row"><span className="grow" /><button onClick={saveTiers}>Save models</button></div>

        <McpSection servers={servers} run={run} />

        <h3>Quality scoring and routing</h3>
        <label className="check block">
          <input type="checkbox" checked={settings.judge_enabled} onChange={(e) => run(() => api.saveSettings({ judge_enabled: e.target.checked }))} />
          Score every finished task with an LLM judge <small>(one extra balanced-tier call per task; this is what the learned router trains on)</small>
        </label>
        <div className="cols">
          <label>Routing for "auto" agents
            <select value={settings.router_mode} onChange={(e) => run(() => api.saveSettings({ router_mode: e.target.value as Settings["router_mode"] }))}>
              <option value="heuristic">heuristic (keyword and length rules)</option>
              <option value="learned" disabled={!stats?.usable}>learned{stats?.usable ? "" : " (train it first)"}</option>
            </select></label>
          <label>Exploration <small>{Math.round(settings.explore_rate * 100)}% of auto tasks try a random tier</small>
            <input type="range" min={0} max={0.5} step={0.05} defaultValue={settings.explore_rate}
                   onMouseUp={(e) => run(() => api.saveSettings({ explore_rate: Number((e.target as HTMLInputElement).value) }))}
                   onKeyUp={(e) => run(() => api.saveSettings({ explore_rate: Number((e.target as HTMLInputElement).value) }))} /></label>
        </div>
        {stats && <StatTable title="tier" rows={stats.by_tier} />}
        {stats && <StatTable title="routed by" rows={stats.by_router} />}
        <div className="row">
          <span className="help grow">{note || `The learned router needs ${stats?.min_samples ?? 15}+ judged task runs on the fast and balanced tiers.`}</span>
          <button onClick={train}>Train router</button>
        </div>

        <div className="actions"><span className="grow" /><button className="primary" onClick={onClose}>Done</button></div>
      </div>
    </div>
  );
}
