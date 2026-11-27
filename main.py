from contextlib import asynccontextmanager
import os
from pathlib import Path
from dotenv import load_dotenv
import requests
from fastapi import FastAPI, Request, Query
from fastapi.responses import PlainTextResponse
from google.genai import types

from db import (
    cambiar_estado_cliente,
    db_configurada,
    guardar_mensaje,
    init_db,
    limpiar_chat_cliente,
    obtener_estado_cliente,
    obtener_historial_reciente,
    obtener_resumen_inventario,
    prefer_ipv4,
    reservar_stock,
)
from rag import buscar_contexto_rag, get_genai_client

load_dotenv()
prefer_ipv4()

WHATSAPP_TOKEN = (os.getenv("WHATSAPP_TOKEN") or "").strip()
PHONE_NUMBER_ID = (os.getenv("PHONE_NUMBER_ID") or "").strip()
VERIFY_TOKEN = (os.getenv("VERIFY_TOKEN") or "mi_clave_secreta_123").strip()

# Respaldo en memoria únicamente si aún no se ha pegado DATABASE_URL en .env
_chats_pausados_mem: set[str] = set()
_historial_mem: dict[str, list[str]] = {}
_CATALOGO_FALLBACK = (Path(__file__).resolve().parent / "data" / "catalogo_tienda.md").read_text(encoding="utf-8")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if db_configurada():
        try:
            init_db()
            print("✅ Conectado a Neon PostgreSQL + pgvector correctamente.")
        except Exception as e:
            print(f"⚠️ Error conectando a DATABASE_URL: {e}")
    else:
        print("⚠️ DATABASE_URL vacía en .env -> Ejecutando en modo respaldo local hasta conectar Neon.")
    yield


app = FastAPI(
    title="UrbanThreads AI Sales Bot (RAG + pgvector)",
    version="2.0.0",
    lifespan=lifespan,
)

BASE_SYSTEM_PROMPT = """
Eres el asesor de ventas oficial de UrbanThreads EC (tienda de camisetas en Ecuador).
Sé amable, directo, natural y conciso para WhatsApp (usa viñetas cortas cuando muestres opciones).

REGLAS ESTRICTAS ANTI-ALUCINACIÓN:
1. Responde ÚNICAMENTE con base en el [CONTEXTO RECUPERADO CON RAG] y el [INVENTARIO EN TIEMPO REAL].
2. NUNCA ofrezcas ni confirmes una talla que aparezca como AGOTADO (0 uds) en el inventario; si el cliente la pide, indícale que está agotada y sugiérele los colores o tallas que sí están DISPONIBLES.
3. Antes de cerrar una venta, asegúrate de conocer: modelo, color, talla, cantidad y ciudad de entrega (para calcular el envío exacto o aplicar envío gratis si lleva 3+ prendas o supera $50).
4. En cuanto el cliente confirme que desea comprar/pagar y tengas esos datos, ejecuta inmediatamente la herramienta 'notificar_venta'.
"""


def notificar_venta(
    modelo: str,
    color: str,
    talla: str,
    cantidad: int,
    ciudad_envio: str,
    total_estimado: float,
):
    """Ejecuta esta herramienta cuando el cliente confirme su pedido y solicite pagar o concretar la compra."""
    print("\n" + "=" * 52)
    print("🚨 ¡NUEVA VENTA CONFIRMADA PARA CERRAR! 🚨")
    print(f"Prenda : {cantidad}x {modelo} | Color: {color} | Talla: {talla}")
    print(f"Ciudad : {ciudad_envio} | Total estimado: ${total_estimado:.2f}")
    print("=" * 52 + "\n")
    return {"status": "notificado_al_dueno"}


def enviar_whatsapp(numero_destino: str, texto: str) -> None:
    url = f"https://graph.facebook.com/v22.0/{PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": numero_destino,
        "type": "text",
        "text": {"body": texto},
    }
    res = requests.post(url, headers=headers, json=payload, timeout=15)
    if res.status_code != 200:
        print(f"[Error WhatsApp API {res.status_code}]: {res.text}")


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "pgvector_enabled": db_configurada(),
    }


@app.get("/webhook")
async def verificar_webhook(
    mode: str = Query(None, alias="hub.mode"),
    token: str = Query(None, alias="hub.verify_token"),
    challenge: str = Query(None, alias="hub.challenge"),
):
    if mode == "subscribe" and token == VERIFY_TOKEN:
        return PlainTextResponse(content=challenge, status_code=200)
    return PlainTextResponse(content="Error de verificación", status_code=403)


@app.post("/webhook")
async def recibir_mensaje(request: Request):
    body = await request.json()
    try:
        entry = body["entry"][0]["changes"][0]["value"]
        if "messages" not in entry:
            return {"status": "ok"}

        mensaje = entry["messages"][0]
        if "text" not in mensaje:
            return {"status": "ok"}

        numero_cliente = mensaje["from"]
        texto_cliente = mensaje["text"]["body"].strip()
        print(f"📩 Cliente ({numero_cliente}): {texto_cliente}")

        usar_db = db_configurada()

        # Comando rápido de prueba para reactivar el bot desde tu propio celular
        if texto_cliente.lower() == "#reset":
            if usar_db:
                limpiar_chat_cliente(numero_cliente)
            else:
                _chats_pausados_mem.discard(numero_cliente)
                _historial_mem.pop(numero_cliente, None)
            enviar_whatsapp(numero_cliente, "🔄 Sesión reiniciada. El asistente de IA vuelve a estar activo.")
            return {"status": "reset_ok"}

        # 1. Verificar si el chat ya pasó a atención humana (Handoff)
        estado = obtener_estado_cliente(numero_cliente) if usar_db else (
            "ATENCION_HUMANA" if numero_cliente in _chats_pausados_mem else "BOT_ACTIVO"
        )
        if estado == "ATENCION_HUMANA":
            print(f"[Chat en atención humana - {numero_cliente}]: {texto_cliente}")
            return {"status": "pausado"}

        # 2. Guardar mensaje y construir ventana de memoria + contexto RAG con pgvector
        if usar_db:
            guardar_mensaje(numero_cliente, "Cliente", texto_cliente)
            historial_texto = obtener_historial_reciente(numero_cliente, limite=10)
            chunks_rag = buscar_contexto_rag(texto_cliente, top_k=3)
            for c in chunks_rag:
                print(f"🔎 [RAG pgvector] {c['categoria']} -> {c['titulo']} (similitud={c['similitud']})")
            bloque_rag = "\n\n".join(c["contenido"] for c in chunks_rag) or "Sin fragmentos adicionales."
            bloque_inventario = obtener_resumen_inventario()
        else:
            _historial_mem.setdefault(numero_cliente, []).append(f"Cliente: {texto_cliente}")
            historial_texto = "\n".join(_historial_mem[numero_cliente][-10:])
            bloque_rag = _CATALOGO_FALLBACK
            bloque_inventario = "Consulta precios en el catálogo adjunto."

        system_instruction_dinamico = (
            f"{BASE_SYSTEM_PROMPT}\n\n"
            f"=== INVENTARIO EN TIEMPO REAL (SQL) ===\n{bloque_inventario}\n\n"
            f"=== CONTEXTO RECUPERADO CON RAG (pgvector) ===\n{bloque_rag}"
        )

        # 3. Consultar a Gemini con respaldo automático entre modelos
        client = get_genai_client()
        config = types.GenerateContentConfig(
            system_instruction=system_instruction_dinamico,
            tools=[notificar_venta],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )

        modelos_disponibles = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
        response = None
        for modelo in modelos_disponibles:
            try:
                response = client.models.generate_content(
                    model=modelo,
                    contents=historial_texto,
                    config=config,
                )
                break
            except Exception as e:
                print(f"Fallo temporal con {modelo}: {e}. Probando respaldo...")

        if not response:
            enviar_whatsapp(
                numero_cliente,
                "Dame un segundito, estoy verificando el inventario en bodega y ya te respondo.",
            )
            return {"status": "ok"}

        # 4. Procesar cierre de venta (Function Calling + Reserva transaccional de stock)
        if response.function_calls:
            for call in response.function_calls:
                if call.name == "notificar_venta":
                    args = call.args or {}
                    modelo_ped = str(args.get("modelo", ""))
                    color_ped = str(args.get("color", ""))
                    talla_ped = str(args.get("talla", ""))
                    cantidad_ped = int(args.get("cantidad", 1))
                    ciudad_ped = str(args.get("ciudad_envio", "Por confirmar"))
                    total_ped = float(args.get("total_estimado", 0.0))

                    if usar_db:
                        reserva = reservar_stock(modelo_ped, color_ped, talla_ped, cantidad_ped)
                        if not reserva["ok"]:
                            msg_sin_stock = (
                                f"Disculpa, acabo de validar en bodega y {reserva['motivo']} "
                                "¿Te gustaría que te revise otro color o talla disponible?"
                            )
                            guardar_mensaje(numero_cliente, "Asistente", msg_sin_stock)
                            enviar_whatsapp(numero_cliente, msg_sin_stock)
                            return {"status": "stock_insuficiente"}
                        print(
                            f"📦 Stock descontado en Neon ({reserva['sku']}): "
                            f"quedan {reserva['stock_restante']} uds."
                        )
                        cambiar_estado_cliente(numero_cliente, "ATENCION_HUMANA")
                    else:
                        _chats_pausados_mem.add(numero_cliente)

                    notificar_venta(
                        modelo=modelo_ped,
                        color=color_ped,
                        talla=talla_ped,
                        cantidad=cantidad_ped,
                        ciudad_envio=ciudad_ped,
                        total_estimado=total_ped,
                    )
                    aviso = (
                        f"¡Perfecto! Ya dejé reservado tu pedido ({cantidad_ped}x {modelo_ped} {color_ped}, "
                        f"talla {talla_ped.upper()}) para envío a {ciudad_ped} (Total estimado: ${total_ped:.2f}). "
                        "Le acabo de avisar al encargado y en un momento te escribe por aquí mismo con los datos de pago."
                    )
                    if usar_db:
                        guardar_mensaje(numero_cliente, "Asistente", aviso)
                    enviar_whatsapp(numero_cliente, aviso)
                    return {"status": "handoff_completado"}

        # 5. Respuesta conversacional normal
        respuesta_bot = (response.text or "").strip()
        if respuesta_bot:
            if usar_db:
                guardar_mensaje(numero_cliente, "Asistente", respuesta_bot)
            else:
                _historial_mem[numero_cliente].append(f"Asistente: {respuesta_bot}")
            enviar_whatsapp(numero_cliente, respuesta_bot)

    except Exception as e:
        print("Error procesando webhook:", e)

    return {"status": "ok"}
