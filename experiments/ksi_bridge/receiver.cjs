// Standalone consumer of the three-day handoff. Requires only Node built-ins.
"use strict";

const { createHash } = require("node:crypto");
const { readFileSync } = require("node:fs");
const { gunzipSync } = require("node:zlib");

const hash = input => createHash("sha256").update(input).digest("hex");
const trafficHash = "0b3679ac15173f79c6dc6c5ef8a0798d806fa5c5d7f05c84a5fa711bd1b05f07";

function readRule(file, expected) {
  const record = JSON.parse(readFileSync(file, "utf8"));
  const keys = Object.keys(record).sort();
  if (keys.join(",") !== "days,head,primary,scope,selected" ||
      hash(JSON.stringify(record, keys)) !== expected ||
      record.days !== 3 || record.scope !== "calendar-02/three-day" ||
      record.primary !== "2h-weekend" || !/^[0-9a-f]{64}$/.test(record.head) ||
      typeof record.selected !== "string") {
    throw new Error("Unrecognized or changed handoff");
  }
  if (record.selected === record.primary) return { limit: -1, hours: 1 };
  const match = /^pool_if_sparse\(([024]),([124])\)$/.exec(record.selected);
  if (!match) throw new Error("Unknown instruction");
  return { limit: Number(match[1]), hours: Number(match[2]) };
}

function observe(archive) {
  const raw = readFileSync(archive);
  if (hash(raw) !== trafficHash) throw new Error("Unexpected traffic source");
  const lines = gunzipSync(raw).toString("utf8").trimEnd().split(/\r?\n/);
  if (!lines.shift().endsWith("date_time,traffic_volume")) throw new Error("Unexpected columns");
  const unique = new Map();
  for (const line of lines) {
    const tail = /,(\d{4}-\d\d-\d\d \d\d:00:00),(\d+)$/.exec(line);
    if (!tail) throw new Error("Invalid observation");
    const key = tail[1], value = Number(tail[2]);
    unique.set(key, unique.has(key) && unique.get(key) !== value ? null : value);
  }
  const months = new Map();
  for (const [time, volume] of unique) {
    if (volume === null) continue;
    const name = time.slice(0, 7);
    if (!months.has(name)) months.set(name, []);
    const weekday = new Date(time.slice(0, 10) + "T00:00:00Z").getUTCDay();
    months.get(name).push({
      day: Number(time.slice(8, 10)), hour: Number(time.slice(11, 13)),
      weekend: weekday === 0 || weekday === 6, high: Number(volume >= 3000)
    });
  }
  return months;
}

function estimate(group) {
  return (1 + group.reduce((s, row) => s + row.high, 0)) / (2 + group.length);
}

function run(archive, rule) {
  const result = [];
  for (const [month, rows] of observe(archive)) {
    const [year, number] = month.split("-").map(Number);
    const days = new Date(Date.UTC(year, number, 0)).getUTCDate();
    const early = rows.filter(x => x.day <= 3);
    const late = rows.filter(x => x.day >= 8);
    if (early.length < 66 || late.length * 10 < 9 * (days - 7) * 24) continue;
    const global = estimate(early);
    let original = 0, received = 0, triggered = 0;
    for (const t of late) {
      const sameBlock = width => r => Math.floor(r.hour / width) === Math.floor(t.hour / width);
      const group = early.filter(sameBlock(2)).filter(r => r.weekend === t.weekend);
      const old = group.length ? estimate(group) : global;
      let prediction = old;
      if (group.length <= rule.limit) {
        const merged = early.filter(sameBlock(rule.hours));
        prediction = merged.length ? estimate(merged) : global;
        triggered++;
      }
      original += (old - t.high) ** 2;
      received += (prediction - t.high) ** 2;
    }
    result.push({ month, hours: late.length, triggered_hours: triggered,
                  original: original / late.length, combo: received / late.length });
  }
  return result.sort((a, b) => a.month.localeCompare(b.month));
}

const [file, expected, archive] = process.argv.slice(2);
if (!file || !expected || !archive) {
  throw new Error("Expected handoff.json, its trusted canonical SHA-256 and original .csv.gz");
}
const rule = readRule(file, expected);
console.log(JSON.stringify(run(archive, rule)));
