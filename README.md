# plugin-rag — Preguntar a mis archivos (RAG con NVIDIA Nemotron)

Proyecto #37 (`dsh-android/`). Plugin **host-only** para DSH-Android: indexa una
carpeta de documentos y responde preguntas desde ella, citando el archivo de
origen. Sin cliente web: en Android no corre superficie web (verificado en
`plugin-ui/README.md`, motor `0.2.2-rc.5-a8fe40e6d88`).

## Qué es

`@local/dsh-rag-android` v0.1.0 registra 4 tools:

| Tool | Qué hace |
|---|---|
| `rag_index` | Indexa carpeta/archivos: trocea el texto, embede con `input_type: "passage"` y guarda vectores + origen en disco. |
| `rag_search` | Búsqueda semántica: embede la consulta con `input_type: "query"` y regresa chunks con score y fuente. |
| `rag_ask` | Busca y luego genera la respuesta con un chat Nemotron, citando los chunks. Sin evidencia suficiente, lo dice en vez de inventar. |
| `rag_status` | Lista colecciones indexadas (chunks, modelo, dimensiones). Sin llamada a API. |

Modelo de embeddings por defecto: `nvidia/nemotron-3.5-embed-8b` (4096 dim);
ligero: `nvidia/nemotron-3.5-embed-1b` (2048 dim). Chat por defecto:
`nvidia/nemotron-3.5-super-vl-120b-a12b`. Verificado en vivo el 2026-12-16:
ambos embeddings HTTP 200 con `input` array + `input_type` passage/query.
Otros 5 modelos de embed del catálogo público devuelven 404 en esta cuenta
(listado ≠ funcionando).

## Cómo se instala

1. Empaqueta la carpeta o instálala desde la ruta local:
   **Plugins → Add plugin** → `/data/user/0/io.github.jackwener.dsh/files/home/OOAZ/1-proyectos/dsh-android/plugin-rag/`
   (lo instala OOAZ a mano; nadie afirma "ya quedó instalado" antes).
2. Crea una sesión nueva: una tool nueva no aparece en sesiones viejas.
3. Verifica en disco: `files/dsh-home/android/extensions-state.json` trae el
   paquete en `installedFrom`; `files/ext-list-cache.json` lo lista `active`
   con sus 4 tools; existe en
   `files/dsh-home/profiles/android/node_modules/@local/dsh-rag-android/`.
4. La key sale de `NVIDIA_API_KEY` del entorno o de `apiKey` en la config del
   plugin (fila del patch). Nunca se escribe en el bundle ni en el repo.
5. Los índices viven en `~/DSH-RAG/` por defecto (`indexDir` en config para
   cambiarlos): compartido, no en la carpeta privada del harness, para que las
   rutas de origen sigan siendo abribles desde el chat.

## Qué se verificó

- Contrato copiado de la base viva `@local/dsh-html-artifact-android` v0.2.0
  (instalada y activa): `defineTool` con `output.schema` + `output.render`,
  `inject` con `tools/fs/workingDirectory/agents/systemPrompt`, sección de
  prompt `order: 4000` que se suprime sola fuera de scope.
- Endpoints reales probados el 2026-12-16 desde este teléfono:
  `POST /v1/embeddings` con passage y query → HTTP 200, dim 4096/2048.
- El probe de validación temporal (`probe-nim-embed*.mjs`) quedó en `home/`;
  no forma parte del bundle.

## Límites honestos

- Sin cliente web en Android: no hay render inline ni tarjeta; la entrega es
  texto citado + ruta de origen.
- Free tier de NVIDIA: ~40 RPM reportado por la comunidad (sin cifra oficial);
  indexar miles de chunks exige lotes con espera.
- `rag_ask` usa un umbral de similitud 0.3 para declarar "sin evidencia";
  es un heurístico, no una garantía de recuperación en español.
