import os
import socket
from contextlib import contextmanager
from dotenv import load_dotenv
import psycopg
from pgvector.psycopg import register_vector

load_dotenv()

_orig_getaddrinfo = socket.getaddrinfo


def prefer_ipv4() -> None:
    """Prioriza IPv4 cuando está disponible para evitar demoras de 21s en redes con IPv6 inestable."""
    def _ipv4_first(host, port, family=0, type=0, proto=0, flags=0):
        if family in (0, socket.AF_UNSPEC):
            try:
                res = _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
                if res:
                    return res
            except socket.gaierror:
                pass
        return _orig_getaddrinfo(host, port, family, type, proto, flags)

    socket.getaddrinfo = _ipv4_first


def get_database_url() -> str:
    return (os.getenv("DATABASE_URL") or "").strip()


def db_configurada() -> bool:
    url = get_database_url()
    return bool(url and url.startswith(("postgres://", "postgresql://")))


@contextmanager
def get_conn(register_vec: bool = True):
    """Abre una conexión a Neon PostgreSQL y registra el tipo vector de pgvector."""
    url = get_database_url()
    if not url:
        raise RuntimeError("DATABASE_URL no está configurada en el archivo .env")
    conn = psycopg.connect(url, autocommit=True)
    try:
        if register_vec:
            register_vector(conn)
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    """Habilita la extensión pgvector y crea las tablas e índices HNSW si no existen."""
    with get_conn(register_vec=False) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        register_vector(conn)
        with conn.cursor() as cur:
            # 1. Tabla vectorial para RAG (768 dimensiones con índice HNSW coseno)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS documentos_rag (
                    id SERIAL PRIMARY KEY,
                    titulo TEXT NOT NULL,
                    categoria TEXT NOT NULL,
                    contenido TEXT NOT NULL,
                    embedding VECTOR(768) NOT NULL,
                    creado_en TIMESTAMPTZ DEFAULT NOW()
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_documentos_rag_hnsw
                ON documentos_rag USING hnsw (embedding vector_cosine_ops);
            """)

            # 2. Tabla relacional de inventario exacto (evita alucinaciones de stock)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS inventario (
                    sku TEXT PRIMARY KEY,
                    modelo TEXT NOT NULL,
                    color TEXT NOT NULL,
                    talla TEXT NOT NULL,
                    precio NUMERIC(10, 2) NOT NULL,
                    stock INTEGER NOT NULL DEFAULT 0
                );
            """)

            # 3. Sesiones de WhatsApp (estado BOT_ACTIVO vs ATENCION_HUMANA)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS sesiones_chat (
                    numero_cliente TEXT PRIMARY KEY,
                    estado TEXT NOT NULL DEFAULT 'BOT_ACTIVO',
                    actualizado_en TIMESTAMPTZ DEFAULT NOW()
                );
            """)

            # 4. Historial persistente de mensajes por cliente
            cur.execute("""
                CREATE TABLE IF NOT EXISTS mensajes_chat (
                    id SERIAL PRIMARY KEY,
                    numero_cliente TEXT NOT NULL,
                    rol TEXT NOT NULL,
                    mensaje TEXT NOT NULL,
                    creado_en TIMESTAMPTZ DEFAULT NOW()
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_mensajes_cliente
                ON mensajes_chat (numero_cliente, id DESC);
            """)


def obtener_estado_cliente(numero_cliente: str) -> str:
    with get_conn(register_vec=False) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT estado FROM sesiones_chat WHERE numero_cliente = %s;",
            (numero_cliente,),
        )
        fila = cur.fetchone()
        return fila[0] if fila else "BOT_ACTIVO"


def cambiar_estado_cliente(numero_cliente: str, estado: str) -> None:
    with get_conn(register_vec=False) as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO sesiones_chat (numero_cliente, estado, actualizado_en)
            VALUES (%s, %s, NOW())
            ON CONFLICT (numero_cliente)
            DO UPDATE SET estado = EXCLUDED.estado, actualizado_en = NOW();
            """,
            (numero_cliente, estado),
        )


def limpiar_chat_cliente(numero_cliente: str) -> None:
    """Reinicia el estado e historial de un número (útil para pruebas con #reset)."""
    with get_conn(register_vec=False) as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM mensajes_chat WHERE numero_cliente = %s;", (numero_cliente,))
        cur.execute(
            """
            INSERT INTO sesiones_chat (numero_cliente, estado, actualizado_en)
            VALUES (%s, 'BOT_ACTIVO', NOW())
            ON CONFLICT (numero_cliente)
            DO UPDATE SET estado = 'BOT_ACTIVO', actualizado_en = NOW();
            """,
            (numero_cliente,),
        )


def guardar_mensaje(numero_cliente: str, rol: str, mensaje: str) -> None:
    with get_conn(register_vec=False) as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO mensajes_chat (numero_cliente, rol, mensaje) VALUES (%s, %s, %s);",
            (numero_cliente, rol, mensaje),
        )


def obtener_historial_reciente(numero_cliente: str, limite: int = 10) -> str:
    with get_conn(register_vec=False) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT rol, mensaje
            FROM (
                SELECT id, rol, mensaje
                FROM mensajes_chat
                WHERE numero_cliente = %s
                ORDER BY id DESC
                LIMIT %s
            ) sub
            ORDER BY id ASC;
            """,
            (numero_cliente, limite),
        )
        filas = cur.fetchall()
    return "\n".join(f"{rol}: {msg}" for rol, msg in filas)


def obtener_resumen_inventario() -> str:
    """Devuelve el inventario actual desde PostgreSQL para que el LLM nunca venda tallas agotadas."""
    with get_conn(register_vec=False) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT modelo, color, talla, precio, stock
            FROM inventario
            ORDER BY modelo, color,
                     CASE talla WHEN 'S' THEN 1 WHEN 'M' THEN 2 WHEN 'L' THEN 3 WHEN 'XL' THEN 4 ELSE 5 END;
            """
        )
        filas = cur.fetchall()

    if not filas:
        return "No hay inventario cargado en la base de datos."

    lineas = []
    for modelo, color, talla, precio, stock in filas:
        estado = f"DISPONIBLE ({stock} uds)" if stock > 0 else "AGOTADO (0 uds)"
        lineas.append(f"- {modelo} | Color: {color} | Talla: {talla} | Precio: ${precio:.2f} | {estado}")
    return "\n".join(lineas)


def reservar_stock(modelo: str, color: str, talla: str, cantidad: int) -> dict:
    """Descuenta atómicamente el stock en PostgreSQL cuando se confirma un pedido."""
    talla_norm = talla.strip().upper()
    with get_conn(register_vec=False) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT sku, modelo, color, talla, precio, stock
            FROM inventario
            WHERE UPPER(talla) = %s
              AND modelo ILIKE %s
              AND color ILIKE %s
            LIMIT 1;
            """,
            (talla_norm, f"%{modelo.strip()}%", f"%{color.strip()}%"),
        )
        item = cur.fetchone()

        if not item:
            return {
                "ok": False,
                "motivo": f"No se encontró en inventario la combinación '{modelo}' color '{color}' talla '{talla_norm}'.",
            }

        sku, mod_real, col_real, tal_real, precio, stock_actual = item
        if stock_actual < cantidad:
            return {
                "ok": False,
                "motivo": f"Stock insuficiente para {mod_real} ({col_real}, Talla {tal_real}). Disponible: {stock_actual} uds.",
            }

        cur.execute(
            """
            UPDATE inventario
            SET stock = stock - %s
            WHERE sku = %s AND stock >= %s
            RETURNING stock;
            """,
            (cantidad, sku, cantidad),
        )
        actualizado = cur.fetchone()
        if not actualizado:
            return {"ok": False, "motivo": "No fue posible reservar el stock de forma concurrente."}

        return {
            "ok": True,
            "sku": sku,
            "modelo": mod_real,
            "color": col_real,
            "talla": tal_real,
            "precio_unitario": float(precio),
            "stock_restante": actualizado[0],
        }
