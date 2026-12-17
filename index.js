import { defineTool } from '@deepseek-ai/dsh-tools';
import fs from 'node:fs';
import path from 'node:path';

export const name = 'rag-android';
export const inject = ['tools', 'fs', 'workingDirectory', 'agents', 'systemPrompt'];

export const Config = {
  type: 'object',
  properties: {
    apiKey: { type: 'string' },
    baseUrl: { type: 'string' },
    embedModel: { type: 'string' },
    chatModel: { type: 'string' },
    indexDir: { type: 'string' },
  },
};

const DEFAULT_EMBED_MODEL = 'nvidia/nemotron-3.5-embed-8b';
const DEFAULT_CHAT_MODEL = 'nvidia/nemotron-3.5-super-vl-120b-a12b';
const DEFAULT_BASE_URL = 'https://integrate.api.nvidia.com/v1';
const MAX_FILE_BYTES = 2 * 1024 * 1024;
const CHUNK_CHARS = 1200;
const CHUNK_OVERLAP = 150;
const MAX_INDEX_FILES = 500;
const BATCH = 32;
const TEXT_EXTS = new Set(['.txt', '.md', '.markdown', '.html', '.htm', '.csv', '.json', '.xml', '.yaml', '.yml', '.log', '.tex', '.rst']);

let API_KEY = '';
let BASE_URL = DEFAULT_BASE_URL;
let EMBED_MODEL = DEFAULT_EMBED_MODEL;
let CHAT_MODEL = DEFAULT_CHAT_MODEL;
let INDEX_DIR = '';

function slug(s) {
  return String(s || 'default').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 48) || 'default';
}

function collectionFile(collection) {
  return path.join(INDEX_DIR, `${slug(collection)}.json`);
}

function fileText(p) {
  try {
    const st = fs.statSync(p);
    if (!st.isFile()) return null;
    if (st.size > MAX_FILE_BYTES) return null;
    if (!TEXT_EXTS.has(path.extname(p).toLowerCase())) return null;
    return fs.readFileSync(p, 'utf8');
  } catch { return null; }
}

function expandInputs(inputs, cwd) {
  const out = [];
  const seen = new Set();
  const walk = (p, depth) => {
    if (out.length >= MAX_INDEX_FILES || depth > 8) return;
    let st;
    try { st = fs.statSync(p); } catch { return; }
    if (st.isDirectory()) {
      let entries = [];
      try { entries = fs.readdirSync(p); } catch { return; }
      entries.sort();
      for (const e of entries) {
        if (e.startsWith('.')) continue;
        walk(path.join(p, e), depth + 1);
        if (out.length >= MAX_INDEX_FILES) return;
      }
      return;
    }
    if (!st.isFile()) return;
    const key = path.resolve(p);
    if (seen.has(key)) return;
    seen.add(key);
    out.push({ abs: key, rel: path.relative(cwd, key) || path.basename(key) });
  };
  for (const raw of inputs || []) {
    const abs = path.isAbsolute(raw) ? raw : path.join(cwd, raw);
    walk(abs, 0);
  }
  return out;
}

function chunkText(text) {
  const clean = String(text).replace(/\r\n/g, '\n').replace(/[ \t]+/g, ' ').trim();
  if (!clean) return [];
  const chunks = [];
  let i = 0;
  while (i < clean.length) {
    let end = Math.min(clean.length, i + CHUNK_CHARS);
    if (end < clean.length) {
      const cut = clean.lastIndexOf('\n', end);
      if (cut > i + 200) end = cut;
    }
    chunks.push(clean.slice(i, end).trim());
    if (end >= clean.length) break;
    i = Math.max(i + 1, end - CHUNK_OVERLAP);
  }
  return chunks.filter(Boolean);
}

async function nimRequest(urlPath, body, signal) {
  const res = await fetch(`${BASE_URL}${urlPath}`, {
    method: 'POST',
    headers: {
      'Authorization': `Bearer ${API_KEY}`,
      'Content-Type': 'application/json',
      'Accept': 'application/json',
    },
    body: JSON.stringify(body),
    signal,
  });
  const txt = await res.text();
  let json = null;
  try { json = JSON.parse(txt); } catch {}
  if (!res.ok) {
    const detail = json?.error?.message || json?.detail || txt.slice(0, 200);
    throw new Error(`NVIDIA HTTP ${res.status}: ${detail}`);
  }
  return json;
}

async function embedTexts(texts, inputType, signal) {
  const out = [];
  for (let i = 0; i < texts.length; i += BATCH) {
    const batch = texts.slice(i, i + BATCH);
    const json = await nimRequest('/embeddings', {
      model: EMBED_MODEL,
      input: batch,
      input_type: inputType,
      encoding_format: 'float',
      truncate: 'END',
    }, signal);
    const data = (json?.data || []).slice().sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
    for (const d of data) out.push(d.embedding);
    if (out.length !== i + batch.length) throw new Error('NVIDIA embeddings: unexpected response shape');
  }
  return out;
}

function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (!na || !nb) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function loadCollection(collection) {
  const f = collectionFile(collection);
  if (!fs.existsSync(f)) return null;
  return JSON.parse(fs.readFileSync(f, 'utf8'));
}

function saveCollection(data) {
  fs.mkdirSync(INDEX_DIR, { recursive: true });
  fs.writeFileSync(collectionFile(data.collection), JSON.stringify(data), 'utf8');
}

function requireIndex(collection) {
  const data = loadCollection(collection);
  if (!data || !Array.isArray(data.chunks) || data.chunks.length === 0) {
    throw new Error(`Colección "${collection}" vacía o inexistente. Corre rag_index primero.`);
  }
  return data;
}

async function searchCollection(collection, query, topK, signal) {
  const data = requireIndex(collection);
  const [qv] = await embedTexts([query], 'query', signal);
  const scored = data.chunks.map((c) => ({ ...c, score: cosine(qv, c.embedding) }));
  scored.sort((a, b) => b.score - a.score);
  return { data, hits: scored.slice(0, Math.max(1, Math.min(Number(topK) || 5, 20))) };
}

export function apply(ctx) {
  const cfg = ctx.config || {};
  API_KEY = String(cfg.apiKey || process.env.NVIDIA_API_KEY || '');
  BASE_URL = String(cfg.baseUrl || process.env.NVIDIA_API_BASE || DEFAULT_BASE_URL).replace(/\/+$/, '');
  EMBED_MODEL = String(cfg.embedModel || DEFAULT_EMBED_MODEL);
  CHAT_MODEL = String(cfg.chatModel || DEFAULT_CHAT_MODEL);
  INDEX_DIR = String(cfg.indexDir || path.join(process.env.HOME || '/sdcard', 'DSH-RAG'));

  ctx.systemPrompt?.section?.({
    name: 'tool:rag-android',
    order: 4000,
    text: ({ scope }) => (ctx.tools.get('rag_ask', scope) === undefined ? '' : 'For questions answered from the user own files (prices, manuals, documents, notes), use rag_ask: it searches their indexed folder and answers citing the source file. If the collection does not exist yet, run rag_index on the folder the user pointed at first, then rag_ask. Never invent a price or fact that is not in the retrieved chunks; if rag_ask reports no evidence, say so plainly. Index files live under /sdcard so they stay openable from chat.'),
  });

  ctx.tools.register(defineTool({
    name: 'rag_index',
    description: 'Index a folder or files so questions can be answered from them. Reads text files, splits them into chunks, embeds with NVIDIA Nemotron, and stores the index on disk. Run this once per collection before asking.',
    parameters: {
      collection: { type: 'string', required: true, description: 'Name of the collection, e.g. "san-luis-pro" or "precios".' },
      paths: { type: 'array', required: true, description: 'Folder or file paths to index, absolute or workspace-relative.' },
      model: { type: 'string', description: 'Optional embedding model override, e.g. nvidia/nemotron-3.5-embed-1b for a lighter index.' },
    },
    output: {
      schema: { type: 'object', additionalProperties: false, properties: {
        collection: { type: 'string', required: true },
        files: { type: 'integer', required: true },
        chunks: { type: 'integer', required: true },
        model: { type: 'string', required: true },
        dim: { type: 'integer', required: true },
        index_path: { type: 'string', required: true },
      } },
      render: (_args, value) => [{ type: 'text', text: `Indexed "${value.collection}": ${value.files} files, ${value.chunks} chunks, model ${value.model} (dim ${value.dim}).\nIndex: ${value.index_path}` }],
    },
    async execute(args, exec) {
      if (!API_KEY) throw new Error('rag_index needs NVIDIA_API_KEY (env) or apiKey in plugin config');
      const prior = EMBED_MODEL;
      if (args.model) EMBED_MODEL = String(args.model);
      try {
        const collection = slug(args.collection);
        const cwd = exec.agent ? await ctx.workingDirectory.ensure(exec.agent, exec.signal) : process.cwd();
        const files = expandInputs(args.paths, cwd);
        const entries = [];
        for (const f of files) {
          const text = fileText(f.abs);
          if (text == null) continue;
          for (const ch of chunkText(text)) entries.push({ source: f.rel, text: ch });
        }
        if (entries.length === 0) throw new Error('rag_index: no readable text files found in the given paths');
        const vectors = await embedTexts(entries.map((e) => e.text), 'passage', exec.signal);
        const dim = vectors[0]?.length || 0;
        const data = {
          collection,
          model: EMBED_MODEL,
          dim,
          createdAt: new Date().toISOString(),
          chunks: entries.map((e, i) => ({ source: e.source, text: e.text, embedding: vectors[i] })),
        };
        saveCollection(data);
        return { collection, files: files.length, chunks: entries.length, model: EMBED_MODEL, dim, index_path: collectionFile(collection) };
      } finally {
        EMBED_MODEL = prior;
      }
    },
  }));

  ctx.tools.register(defineTool({
    name: 'rag_search',
    description: 'Semantic search over an indexed collection. Returns the closest chunks with score, text and source file. Use to inspect what the index finds before answering.',
    parameters: {
      collection: { type: 'string', required: true, description: 'Collection name.' },
      query: { type: 'string', required: true, description: 'Question or search text.' },
      top_k: { type: 'integer', description: 'How many chunks to return (default 5, max 20).' },
    },
    output: {
      schema: { type: 'object', additionalProperties: false, properties: {
        collection: { type: 'string', required: true },
        model: { type: 'string', required: true },
        hits: { type: 'array', required: true, items: { type: 'object', additionalProperties: false, properties: {
          source: { type: 'string', required: true },
          score: { type: 'number', required: true },
          text: { type: 'string', required: true },
        } } },
      } },
      render: (_args, value) => [{ type: 'text', text: value.hits.map((h, i) => `${i + 1}. [${h.score.toFixed(3)}] ${h.source}\n${h.text.slice(0, 400)}`).join('\n\n') || 'No hits.' }],
    },
    async execute(args, exec) {
      if (!API_KEY) throw new Error('rag_search needs NVIDIA_API_KEY (env) or apiKey in plugin config');
      const { data, hits } = await searchCollection(args.collection, String(args.query), args.top_k, exec.signal);
      return {
        collection: data.collection,
        model: data.model,
        hits: hits.map((h) => ({ source: h.source, score: Number(h.score.toFixed(4)), text: h.text })),
      };
    },
  }));

  ctx.tools.register(defineTool({
    name: 'rag_ask',
    description: 'Ask a question answered from an indexed collection. Searches first, then answers with a chat model citing the source chunks. If nothing relevant is found, it says so instead of inventing.',
    parameters: {
      collection: { type: 'string', required: true, description: 'Collection name.' },
      question: { type: 'string', required: true, description: 'The question to answer from the indexed files.' },
      top_k: { type: 'integer', description: 'Chunks to retrieve (default 5, max 20).' },
    },
    output: {
      schema: { type: 'object', additionalProperties: false, properties: {
        collection: { type: 'string', required: true },
        answer: { type: 'string', required: true },
        sources: { type: 'array', required: true, items: { type: 'string' } },
        grounded: { type: 'boolean', required: true },
      } },
      render: (_args, value) => [{ type: 'text', text: `${value.answer}\n\nSources: ${value.sources.join(', ') || 'none'}` }],
    },
    async execute(args, exec) {
      if (!API_KEY) throw new Error('rag_ask needs NVIDIA_API_KEY (env) or apiKey in plugin config');
      const { hits } = await searchCollection(args.collection, String(args.question), args.top_k, exec.signal);
      const sources = [...new Set(hits.map((h) => h.source))];
      const best = hits[0]?.score ?? 0;
      if (hits.length === 0 || best < 0.3) {
        return {
          collection: slug(args.collection),
          answer: 'No encontré evidencia suficiente en tus archivos para responder eso. Indexa la carpeta correcta con rag_index o reformula la pregunta.',
          sources,
          grounded: false,
        };
      }
      const context = hits.map((h, i) => `[Fuente ${i + 1}: ${h.source}]\n${h.text}`).join('\n\n');
      const json = await nimRequest('/chat/completions', {
        model: CHAT_MODEL,
        messages: [
          { role: 'system', content: 'Eres un asistente que responde SOLO con el contexto dado. Si el contexto no contiene la respuesta, dilo claramente. Cita la fuente entre corchetes. Responde en español, breve y directo.' },
          { role: 'user', content: `Contexto:\n${context}\n\nPregunta: ${args.question}` },
        ],
        temperature: 0.2,
        max_tokens: 1200,
        stream: false,
      }, exec.signal);
      const answer = String(json?.choices?.[0]?.message?.content || 'Sin respuesta del modelo.').trim();
      return { collection: slug(args.collection), answer, sources, grounded: true };
    },
  }));

  ctx.tools.register(defineTool({
    name: 'rag_status',
    description: 'List indexed collections with chunk counts, model and dimensions. No API call needed.',
    parameters: {},
    output: {
      schema: { type: 'object', additionalProperties: false, properties: {
        index_dir: { type: 'string', required: true },
        collections: { type: 'array', required: true, items: { type: 'object', additionalProperties: false, properties: {
          collection: { type: 'string', required: true },
          chunks: { type: 'integer', required: true },
          model: { type: 'string', required: true },
          dim: { type: 'integer', required: true },
        } } },
      } },
      render: (_args, value) => [{ type: 'text', text: value.collections.length ? value.collections.map((c) => `${c.collection}: ${c.chunks} chunks · ${c.model} · dim ${c.dim}`).join('\n') : `No collections yet. Index files are stored in ${value.index_dir}` }],
    },
    async execute() {
      let names = [];
      try { names = fs.readdirSync(INDEX_DIR).filter((f) => f.endsWith('.json')); } catch {}
      const collections = [];
      for (const f of names) {
        try {
          const d = JSON.parse(fs.readFileSync(path.join(INDEX_DIR, f), 'utf8'));
          collections.push({ collection: d.collection, chunks: (d.chunks || []).length, model: d.model, dim: d.dim });
        } catch {}
      }
      return { index_dir: INDEX_DIR, collections };
    },
  }));
}
