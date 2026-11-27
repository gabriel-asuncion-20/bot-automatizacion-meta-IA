import json
from pathlib import Path
from dotenv import load_dotenv
from db import db_configurada, get_conn, init_db, prefer_ipv4
from rag import buscar_contexto_rag, dividir_markdown_en_chunks, generar_embedding

load_dotenv()
prefer_ipv4()

BASE_DIR = Path(__file__).resolve().parent
CATALOGO_PATH = BASE_DIR / "data" / "catalogo_tienda.md"
INVENTARIO_PATH = BASE_DIR / "data" / "inventario_inicial.json"


def cargar_inventario() -> int:
    items = json.loads(INVENTARIO_PATH.read_text(encoding="utf-8"))
    with get_conn(register_vec=False) as conn, conn.cursor() as cur:
        for item in items:
            cur.execute(
                """
                INSERT INTO inventario (sku, modelo, color, talla, precio, stock)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (sku) DO UPDATE SET
                    modelo = EXCLUDED.modelo,
                    color = EXCLUDED.color,
                    talla = EXCLUDED.talla,
                    precio = EXCLUDED.precio,
                    stock = EXCLUDED.stock;
                """,
                (
                    item["sku"],
                    item["modelo"],
                    item["color"],
                    item["talla"],
                    item["precio"],
                    item["stock"],
                ),
            )
    return len(items)


def indexar_documentos_rag() -> int:
    texto_md = CATALOGO_PATH.read_text(encoding="utf-8")
    chunks = dividir_markdown_en_chunks(texto_md)

    print(f"📄 Documento dividido en {len(chunks)} chunks semánticos. Generando embeddings (768d)...")
    registros = []
    for idx, chunk in enumerate(chunks, start=1):
        emb = generar_embedding(
            texto=chunk["contenido"],
            task_type="RETRIEVAL_DOCUMENT",
            titulo=chunk["titulo"],
        )
        registros.append((chunk["titulo"], chunk["categoria"], chunk["contenido"], emb))
        print(f"   [{idx}/{len(chunks)}] Vectorizado: {chunk['categoria']} -> {chunk['titulo']}")

    with get_conn(register_vec=True) as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE documentos_rag RESTART IDENTITY;")
        for titulo, categoria, contenido, emb in registros:
            cur.execute(
                """
                INSERT INTO documentos_rag (titulo, categoria, contenido, embedding)
                VALUES (%s, %s, %s, %s);
                """,
                (titulo, categoria, contenido, emb),
            )
    return len(registros)


def main():
    if not db_configurada():
        print("❌ Falta configurar DATABASE_URL en tu archivo .env")
        print("   1. Crea un proyecto gratis en https://neon.tech")
        print("   2. Copia la Connection String (postgresql://...)")
        print("   3. Pégala en DATABASE_URL=\"...\" dentro de tu archivo .env y vuelve a ejecutar: python ingest.py")
        return

    print("🚀 Inicializando Neon PostgreSQL + extensión pgvector + índice HNSW...")
    init_db()

    total_skus = cargar_inventario()
    print(f"✅ Inventario cargado: {total_skus} SKUs sincronizados en la tabla 'inventario'.")

    total_chunks = indexar_documentos_rag()
    print(f"✅ Base vectorial lista: {total_chunks} chunks almacenados en 'documentos_rag' con pgvector.")

    # Prueba rápida de recuperación semántica
    pregunta_prueba = "¿Cuánto cuesta el envío a Quito y qué talla me queda si mido 1.78?"
    print(f"\n🔎 Probando búsqueda semántica en pgvector para: '{pregunta_prueba}'")
    resultados = buscar_contexto_rag(pregunta_prueba, top_k=2)
    for r in resultados:
        print(f"   -> [{r['similitud']}] {r['categoria']} ({r['titulo']})")


if __name__ == "__main__":
    main()
