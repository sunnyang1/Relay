// Standalone read-only handoff. No repository, journal, training data, server or packages.
"use strict";

const {createHash} = require("node:crypto");
const {readFileSync} = require("node:fs");
const {createInterface} = require("node:readline");
const {gunzipSync} = require("node:zlib");

const sha = x => createHash("sha256").update(x).digest("hex");
const mix = [0, .1, .25, .5, 1, 2, 4];

function features(text) {
  const words = text.toLowerCase().match(/[a-z0-9]+/g) || [];
  const keys = new Set();
  for (const [i, word] of words.entries()) {
    keys.add("w/" + word);
    if (i) keys.add("b/" + words[i-1] + "/" + word);
    const wrapped = "^" + word + "$";
    for (let j = 0; j < word.length; j++) keys.add("c/" + wrapped.slice(j, j+3));
  }
  return Array.from(keys, key => sha(key).slice(0, 16)).sort();
}

function sum(values) {
  let total = 0, small = 0;
  for (const value of values) {
    const next = total + value;
    small += total >= value ? (total - next) + value : (value - next) + total;
    total = next;
  }
  return total + small;
}

function compile(rows) {
  const counts = new Map();
  for (const row of rows) {
    for (const [k] of row) counts.set(k, (counts.get(k) || 0) + 1);
  }
  const idf = new Map(Array.from(counts, ([key, f]) => [key, 1 + Math.log(6 / (1 + f))]));
  const units = rows.map(row => {
    const vals = row.map(([k, n]) => [k, n * idf.get(k)]);
    const norm = Math.sqrt(sum(vals.map(([, v]) => v*v))) || 1;
    return new Map(vals.map(([k, v]) => [k, v/norm]));
  });
  return keys => {
    const query = keys.filter(k => idf.has(k)).map(k => [k, idf.get(k)]);
    const norm = Math.sqrt(sum(query.map(([, v]) => v*v))) || 1;
    return units.map(unit => sum(query.map(([k, v]) => v * (unit.get(k) || 0))) / norm);
  };
}

function openPacket(path, expected, extra, extraDigest) {
  const data = gunzipSync(readFileSync(path), {maxOutputLength: 32*1024*1024});
  if (sha(data) !== expected) throw new Error("Unrecognized packet");
  const pkg = JSON.parse(data);
  if (pkg.schema !== "continuity-01/receiver-1") throw new Error("Unsupported schema");
  if (extra) {
    const source = readFileSync(extra);
    if (sha(source) !== extraDigest) throw new Error("Unexpected gate digest");
    const gate = JSON.parse(source);
    if (gate.study !== "continuity-01/switch" || gate.panel !== pkg.studies[1]) {
      throw new Error("Gate belongs to another panel");
    }
    for (const [scope, rule] of Object.entries(gate.rules)) {
      const index = rule.gate.option;
      if (!/^[01]\/(B|C|J|restore)$/.test(scope) || !Object.hasOwn(pkg.books, rule.book) ||
          !Number.isInteger(index) || index < 0 || index > mix.length) {
        throw new Error("Bad gate scope or action");
      }
      pkg.cards[scope + "/gate"] = {book: rule.book, w: pkg.groups.map(() => index)};
    }
  }
  const cache = new Map();
  return msg => {
    const {plan, desk, text, choice, scores} = msg;
    if (!Object.hasOwn(pkg.cards, plan) || !Number.isInteger(desk) ||
        desk < 0 || desk >= pkg.groups.length || typeof text !== "string") {
      throw new Error("Bad request, plan or service desk");
    }
    const {book, w} = pkg.cards[plan];
    const option = w[desk];
    if (option && (!Number.isInteger(choice) || choice<0 || choice>=5 ||
        !Array.isArray(scores) || scores.length!==5 || scores[choice]!==0 ||
        !scores.every(n => Number.isFinite(n) && n <= 0.001))) {
      throw new Error("This method needs one aligned executor proposal");
    }
    let result = choice;
    if (option !== mix.length) {
      const tag = book + "/" + desk;
      if (!cache.has(tag)) cache.set(tag, compile(pkg.books[book][desk]));
      const probs = option ? scores.map(Math.exp) : [0, 0, 0, 0, 0];
      const z = sum(probs) || 1;
      const similarity = cache.get(tag)(features(text));
      const values = similarity.map((v, j) => v + mix[option] * (probs[j] / z));
      result = values.indexOf(Math.max(...values));
    }
    return {choice: result, label: pkg.groups[desk][result], option};
  };
}

async function run() {
  const predict = openPacket(...process.argv.slice(2));
  const lines = createInterface({input: process.stdin, crlfDelay: Infinity});
  for await (const line of lines) {
    process.stdout.write(JSON.stringify(predict(JSON.parse(line))) + "\n");
  }
}

run().catch(error => {
  console.error(error instanceof SyntaxError ? "Invalid input" : error.message);
  process.exitCode = 1;
});
