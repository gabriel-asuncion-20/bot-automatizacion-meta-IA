import math
import os
import re
from dotenv import load_dotenv
from google import genai
from google.genai import types
from db import get_conn, prefer_ipv4

load_dotenv()
prefer_ipv4()

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768

_client: genai.Client | None = None


def get_genai_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY no está configurada en .env")
        _client = genai.Client(api_key=api_key)
    return _client


def _normalizar_l2(vector: list[float]) -> list[float]:
    """Normaliza el vector a longitud unitaria (recomendado en embeddings Matryoshka de 768 dims)."""
    norma = math.sqrt(sum(v * v for v in vector))
    if norma == 0.0:
        return vector
    return [v / norma for v in vector]


def generar_embedding(
    texto: str,
    task_type: str = "RETRIEVAL_QUERY",
    titulo: str | None = None,
) -> list[float]:
    """Genera un embedding denso de 768 dimensiones usando gemini-embedding-001."""
    client = get_genai_client()
    cfg_kwargs: dict = {
        "task_type": task_type,
        "output_dimensionality": EMBEDDING_DIM,
    }
    if titulo and task_type == "RETRIEVAL_DOCUMENT":
        cfg_kwargs["title"] = titulo

    respuesta = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texto,
        config=types.EmbedContentConfig(**cfg_kwargs),
    )
    valores = list(respuesta.embeddings[0].values)
    return _normalizar_l2(valores)


def dividir_markdown_en_chunks(
    texto_md: str,
    max_chars: int = 800,
    overlap_chars: int = 120,
) -> list[dict]:
    """
    Chunking semántico estructurado por encabezados Markdown (## y ###).
    Conserva la jerarquía del título en cada fragmento para maximizar la precisión del RAG.
    """
    lineas = texto_md.splitlines()
    categoria_actual = "Información General"
    subtitulo_actual = "General"
    buffer: list[str] = []
    secciones: list[tuple[str, str, str]] = []

    def _vaciar_buffer():
        contenido = "\n".join(buffer).strip()
        # Ignorar separadores vacíos como '---'
        contenido_limpio = re.sub(r"^-{3,}$", "", contenido, flags=re.MULTILINE).strip()
        if contenido_limpio:
            secciones.append((categoria_actual, subtitulo_actual, contenido_limpio))
        buffer.clear()

    for linea in lineas:
        if linea.startswith("# "):
            continue
        elif linea.startswith("## "):
            _vaciar_buffer()
            categoria_actual = linea[3:].strip()
            subtitulo_actual = categoria_actual
        elif linea.startswith("### "):
            _vaciar_buffer()
            subtitulo_actual = linea[4:].strip()
        else:
            buffer.append(linea)
    _vaciar_buffer()

    chunks: list[dict] = []
    for categoria, subtitulo, cuerpo in secciones:
        encabezado = f"[{categoria} - {subtitulo}]" if subtitulo != categoria else f"[{categoria}]"
        texto_completo = f"{encabezado}\n{cuerpo}"

        if len(texto_completo) <= max_chars:
            chunks.append({
                "categoria": categoria,
                "titulo": subtitulo,
                "contenido": texto_completo,
            })
        else:
            # Si una sección supera max_chars, dividir por párrafos con solapamiento (overlap)
            parrafos = [p.strip() for p in cuerpo.split("\n\n") if p.strip()]
            bloque_actual = ""
            for parrafo in parrafos:
                candidato = f"{bloque_actual}\n\n{parrafo}".strip() if bloque_actual else parrafo
                if len(encabezado) + 1 + len(candidato) <= max_chars:
                    bloque_actual = candidato
                else:
                    if bloque_actual:
                        chunks.append({
                            "categoria": categoria,
                            "titulo": subtitulo,
                            "contenido": f"{encabezado}\n{bloque_actual}",
                        })
                        cola = bloque_actual[-overlap_chars:] if overlap_chars > 0 else ""
                        bloque_actual = f"{cola}\n{parrafo}".strip()
                    else:
                        chunks.append({
                            "categoria": categoria,
                            "titulo": subtitulo,
                            "contenido": f"{encabezado}\n{parrafo[:max_chars]}",
                        })
                        bloque_actual = ""
            if bloque_actual:
                chunks.append({
                    "categoria": categoria,
                    "titulo": subtitulo,
                    "contenido": f"{encabezado}\n{bloque_actual}",
                })

    return chunks


def buscar_contexto_rag(consulta: str, top_k: int = 3) -> list[dict]:
    """
    Convierte la pregunta del usuario en embedding y recupera los Top-K fragmentos
    más cercanos en Neon PostgreSQL usando distancia coseno (<=>) con pgvector.
    """
    vector_consulta = generar_embedding(consulta, task_type="RETRIEVAL_QUERY")

    with get_conn(register_vec=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT titulo, categoria, contenido,
                   1 - (embedding <=> %s::vector) AS similitud
            FROM documentos_rag
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
            """,
            (vector_consulta, vector_consulta, top_k),
        )
        filas = cur.fetchall()

    resultados = []
    for titulo, categoria, contenido, similitud in filas:
        resultados.append({
            "titulo": titulo,
            "categoria": categoria,
            "contenido": contenido,
            "similitud": round(float(similitud), 4),
        })
    return resultados
