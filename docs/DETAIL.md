# dsh-rag-android — detalle del bundle

Plugin host-only para DSH-Android que expone búsqueda semántica (RAG) sobre
carpetas del usuario usando los embeddings Nemotron de la API hospedada de
NVIDIA.

Flujo: `rag_index` trocea los archivos de texto y guarda vectores; `rag_ask`
embede la pregunta, recupera los chunks más cercanos y genera la respuesta
con un modelo de chat citando la fuente. Sin evidencia suficiente, responde
que no encontró evidencia en vez de inventar.

La credencial se lee de `NVIDIA_API_KEY` del entorno o de la config del
plugin; nunca se empaca ni se escribe en disco dentro del bundle.
