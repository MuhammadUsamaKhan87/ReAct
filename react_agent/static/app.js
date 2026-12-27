"use strict";

const $ = (id) => document.getElementById(id);
const scroller = $("scroller"), messages = $("messages"), welcome = $("welcome");
const form = $("composer"), input = $("question"), send = $("send"), stop = $("stop");

let running = null; // AbortController of the request in progress
let chatId = localStorage.getItem("chatId") || newId();

function newId() {
  const id = crypto.randomUUID();
  localStorage.setItem("chatId", id);
  return id;
}

/** Create an element. Text is always set as text, never as HTML, so nothing in it can run. */
function el(tag, className = "", ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children);
  return node;
}

// ---------------------------------------------------------------- Markdown

/** Bold, italics, code and web links inside one line. */
function inline(text) {
  const nodes = [];
  const pattern = /`([^`]+)`|\*\*(.+?)\*\*|\*(?!\s)([^*]+?)(?<!\s)\*|\[([^\]]+)\]\((https?:\/\/(?:[^\s()]|\([^\s()]*\))+)\)/g;
  let end = 0;
  for (const match of text.matchAll(pattern)) {
    nodes.push(text.slice(end, match.index));
    const [, code, bold, italic, label, url] = match;
    if (code) nodes.push(el("code", "", code));
    else if (bold) nodes.push(el("strong", "", ...inline(bold)));
    else if (italic) nodes.push(el("em", "", italic));
    else {
      const link = el("a", "", label);
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      nodes.push(link);
    }
    end = match.index + match[0].length;
  }
  nodes.push(text.slice(end));
  return nodes;
}

function markdown(text) {
  const box = el("div", "answer");
  let paragraph = null, list = null, code = null;
  for (const line of text.split("\n")) {
    if (line.trim().startsWith("```")) {
      if (code) code = null;
      else {
        code = el("code");
        box.append(el("pre", "", code));
      }
      paragraph = list = null;
      continue;
    }
    if (code) {
      code.append(line + "\n");
      continue;
    }
    const heading = line.match(/^#{1,6}\s+(.*)/);
    const item = line.match(/^\s*(?:[-*•]|(\d+)[.)])\s+(.*)/);
    if (!line.trim()) {
      paragraph = null; // a list may continue after an empty line
    } else if (heading) {
      box.append(el("h3", "", ...inline(heading[1])));
      paragraph = list = null;
    } else if (item) {
      const tag = item[1] ? "OL" : "UL";
      if (list?.tagName !== tag) {
        list = el(tag);
        if (item[1]) list.start = Number(item[1]);
        box.append(list);
      }
      list.append(el("li", "", ...inline(item[2])));
      paragraph = null;
    } else if (paragraph) {
      paragraph.append(el("br"), ...inline(line));
    } else {
      paragraph = el("p", "", ...inline(line));
      box.append(paragraph);
      list = null;
    }
  }
  return box;
}

// ---------------------------------------------------------------- One turn

/** Draws a question and everything the agent does to answer it. */
class Turn {
  constructor(question) {
    this.count = 0;
    this.step = null;
    this.done = false;
    this.steps = el("div", "steps");
    this.label = el("summary", "", "Thinking");
    this.work = el("details", "work running", this.label, this.steps);
    this.work.open = true;
    this.steps.hidden = true;
    this.reply = el("div", "reply", this.work);
    messages.append(el("div", "mine", question), this.reply);
  }

  add(node) {
    this.steps.hidden = false;
    this.steps.append(node);
  }

  note(title, text) {
    this.add(el("div", "note", el("b", "", title), text));
  }

  show({ kind, text, status }) {
    if (kind === "thought") {
      this.count += 1;
      this.label.textContent = `Working on step ${this.count}`;
      this.step = el("div", "step", el("div", "thought", text));
      this.add(this.step);
    } else if (kind === "action") {
      const space = text.indexOf(" ");
      let details = text.slice(space + 1);
      try {
        details = Object.entries(JSON.parse(details)).map(([name, value]) => `${name}: ${value}`).join(", ");
      } catch { /* show it as it came */ }
      this.step.append(el("div", "action", el("b", "", text.slice(0, space)), " ", details));
    } else if (kind === "observation" || kind === "error") {
      this.step.classList.add(kind === "error" ? "bad" : "ok");
      this.step.append(this.result(text, kind === "error"));
    } else if (kind === "reflection") {
      this.note("Reflection", text);
    } else if (kind === "lesson") {
      this.note("Lesson saved", text);
    } else if (kind === "recall") {
      this.note("Lessons from earlier mistakes", text);
    } else if (kind === "stop") {
      this.note("Stopping early", text);
    } else if (kind === "answer") {
      this.finish(text, status);
    }
  }

  result(text, failed) {
    if (failed) {
      const names = {
        bad_input: "Wrong input", not_found: "Not found", api_failure: "Service failed",
        loop: "Repeated call", tool_crash: "Tool crashed",
      };
      const [, code, message] = text.match(/^(\w+): ([^]*)$/) || [null, "", text];
      return el("div", "result", `${names[code] || "Error"}: ${message}`);
    }
    if (text.length <= 160 && !text.includes("\n")) return el("div", "result", text);
    const preview = text.split("\n")[0].slice(0, 90);
    return el("details", "result", el("summary", "", el("span", "", preview)), el("pre", "", text));
  }

  finish(text, status = "answered") {
    this.done = true;
    this.work.classList.remove("running");
    this.label.textContent =
      this.count === 0 ? "No tools needed" : this.count === 1 ? "1 step" : `${this.count} steps`;
    this.work.open = false;
    if (this.steps.hidden) this.work.remove();
    if (status === "failed") this.reply.classList.add("failed");
    this.reply.append(markdown(text));
    if (status === "incomplete") {
      this.reply.append(el("div", "caption", "The agent ran out of steps, so this answer may be incomplete."));
    }
  }
}

// ---------------------------------------------------------------- Talking to the server

async function* readEvents(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) yield JSON.parse(line);
  }
}

/** Run a change to the page, then follow the newest content unless the user has scrolled up. */
function keepingScroll(change) {
  const atEnd = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 80;
  change();
  if (atEnd) scroller.scrollTop = scroller.scrollHeight;
}

function setRunning(controller) {
  running = controller;
  send.hidden = Boolean(controller);
  stop.hidden = !controller;
}

async function ask(question) {
  const controller = new AbortController();
  setRunning(controller);
  welcome.hidden = true;
  const turn = new Turn(question);
  scroller.scrollTop = scroller.scrollHeight;
  $("status").textContent = "Working on an answer";
  let failure = "The connection to the server was lost. Check that it is still running, then ask again.";
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: chatId, question }),
      signal: controller.signal,
    });
    if (!response.ok) failure = (await response.json()).error;
    else for await (const event of readEvents(response)) keepingScroll(() => turn.show(event));
  } catch (error) {
    if (controller.signal.aborted) failure = "Stopped.";
    else console.error(error);
  }
  if (running !== controller) return; // a new chat was started meanwhile
  if (!turn.done) keepingScroll(() => turn.finish(failure, "failed"));
  $("status").textContent = "Answer ready";
  setRunning(null);
  input.focus();
}

async function restore() {
  try {
    const response = await fetch(`/api/chat?id=${encodeURIComponent(chatId)}`);
    for (const { question, events } of (await response.json()).turns) {
      const turn = new Turn(question);
      events.forEach((event) => turn.show(event));
    }
  } catch (error) {
    console.error(error);
  }
  welcome.hidden = messages.childElementCount > 0;
  scroller.scrollTop = scroller.scrollHeight;
}

// ---------------------------------------------------------------- Controls

function fitInput() {
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
  send.disabled = !input.value.trim();
}

input.addEventListener("input", fitInput);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question || running) return;
  input.value = "";
  fitInput();
  ask(question);
});

stop.addEventListener("click", () => running?.abort());

$("examples").addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (button && !running) ask(button.textContent);
});

$("new-chat").addEventListener("click", () => {
  const old = running;
  setRunning(null);
  old?.abort();
  chatId = newId();
  messages.replaceChildren();
  welcome.hidden = false;
  input.focus();
});

$("lessons-button").addEventListener("click", async () => {
  const list = $("lesson-list");
  try {
    const lessons = await (await fetch("/api/lessons")).json();
    list.replaceChildren(...lessons.map((lesson) => {
      const seen = lesson.times_seen === 1 ? "seen once" : `seen ${lesson.times_seen} times`;
      return el("li", "", lesson.text, el("small", "", `${lesson.tool}, ${seen}`));
    }));
    if (!lessons.length) list.append(el("li", "", "Nothing yet. Lessons appear here after the agent recovers from a mistake."));
  } catch {
    list.replaceChildren(el("li", "", "Could not load the lessons. Check that the server is still running."));
  }
  $("lessons").showModal();
});

fitInput();
restore();
