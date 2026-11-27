# Agente de Ventas en WhatsApp con RAG Híbrido (`pgvector` + Gemini API)

Asistente conversacional de comercio electrónico conectado a **WhatsApp Cloud API (Meta)** y **FastAPI**, diseñado con una arquitectura **RAG Híbrida (Vectorial + SQL Transaccional)** sobre **PostgreSQL Serverless (Neon + `pgvector`)** y **Google Gemini** con traspaso automático a humano (*Human-in-the-Loop Handoff*).

---

## Arquitectura del Sistema

```mermaid
flowchart LR
    WA["Cliente en WhatsApp"] <--> META["Meta Cloud API"]
    META <--> API["FastAPI Webhook (main.py)"]
    API --> EMB["Gemini Embeddings (768d Matryoshka)"]
    EMB --> PGV[("Neon PostgreSQL + pgvector (HNSW)")]
    API <--> SQL[("Inventario & Sesiones SQL")]
    PGV --> LLM["Gemini LLM + Function Calling"]
    SQL --> LLM
    LLM -->|"Consulta general"| API
    LLM -->|"notificar_venta()"| HANDOFF["Reserva Stock Atómica + Handoff Humano"]
```

## Decisiones de Ingeniería Destacadas

1. **RAG Híbrido (Búsqueda Semántica Vectorial + SQL Exacto):**
   - Los documentos no estructurados (guía de medidas en cm, gramaje de algodón, tarifas de envío por ciudad, cuidados de lavado y políticas de garantía en `data/catalogo_tienda.md`) se procesan con *chunking* semántico jerárquico por encabezados Markdown y solapamiento contextual.
   - Se vectorizan usando `gemini-embedding-001` con **Matryoshka Representation Learning (`output_dimensionality=768`)**, normalización L2 y tipos de tarea asimétricos (`RETRIEVAL_DOCUMENT` en ingesta vs. `RETRIEVAL_QUERY` en inferencia).
   - Búsqueda por similitud coseno (`<=>`) acelerada mediante índice **`HNSW` (`vector_cosine_ops`)** en `pgvector`.
   - El stock y los precios viven en una tabla relacional `inventario` para eliminar alucinaciones sobre disponibilidad y descontar unidades de forma atómica al cerrar pedidos.
2. **Handoff Humano con *Function Calling* y Estado Persistente:**
   - Cuando Gemini detecta confirmación de compra con datos completos, invoca `notificar_venta(...)`.
   - El backend valida y descuenta stock en PostgreSQL, cambia el estado de la sesión de `BOT_ACTIVO` a `ATENCION_HUMANA` y silencia al agente para que el vendedor cierre el pago sin interrupciones.
3. **Resiliencia en Producción:**
   - Cadena de respaldo automática (*model fallback*) ante picos de demanda (`503 UNAVAILABLE`).
   - Gestión segura de secretos mediante variables de entorno (`.env`).

---

## Estructura del Proyecto

```text
├── data/
│   ├── catalogo_tienda.md       # Base de conocimiento para chunking y vectorización RAG
│   └── inventario_inicial.json  # Catálogo de SKUs, precios y stock real inicial
├── db.py                        # Conexión a Neon PostgreSQL, esquema pgvector (HNSW) y transacciones SQL
├── rag.py                       # Chunking semántico, embeddings 768d y recuperación por similitud coseno
├── ingest.py                    # Pipeline ETL de ingesta hacia PostgreSQL + pgvector
├── main.py                      # Servidor FastAPI, Webhook de Meta y orquestación con Gemini
├── .env.example                 # Plantilla de variables de entorno
└── requirements.txt             # Dependencias del proyecto
```

---

## Puesta en Marcha Paso a Paso

### 1. Configurar Variables de Entorno y Neon (`pgvector`)
1. Copia `.env.example` a `.env`:
   ```cmd
   copy .env.example .env
   ```
2. Crea una clave gratuita en [Google AI Studio](https://aistudio.google.com/) y pégala en `GEMINI_API_KEY`.
3. Crea un proyecto gratuito en [Neon](https://neon.tech), haz clic en **Connect**, selecciona **Connection string** y pega la URL (`postgresql://...`) en `DATABASE_URL` dentro de `.env`.

### 2. Instalar Dependencias e Indexar la Base Vectorial
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
python ingest.py
```
`ingest.py` habilitará automáticamente la extensión `vector`, creará el índice `HNSW`, cargará los 21 SKUs de inventario y vectorizará los fragmentos del catálogo en `pgvector`.

### 3. Configurar Meta for Developers (WhatsApp Cloud API)

#### A. Crear la App y obtener credenciales
1. Ingresa a [Meta for Developers](https://developers.facebook.com/), ve a **Mis apps** $\rightarrow$ **Crear app**.
2. Selecciona el caso de uso **"Conectar con clientes a través de WhatsApp"** y completa la creación.
3. En el menú lateral izquierdo entra a **WhatsApp > Configuración de la API** (o **Paso 1. Pruébalo**):
   - Haz clic en **Generar token de acceso** y pégalo en `WHATSAPP_TOKEN` dentro de `.env`. *(Nota: el token de prueba dura 24 horas; para producción real se genera un Token Permanente de Usuario del Sistema en Meta Business Suite).*
   - Copia el **Phone Number ID** (*Identificador de número de teléfono*) y pégalo en `PHONE_NUMBER_ID` en `.env`.
   - Anota también el **Identificador de la cuenta de mensajes (WABA ID)** que aparece al lado.
4. En esa misma pantalla, en el campo **Para / Destinatario**, despliega *"Administrar lista de números de teléfono"*, registra tu número personal de WhatsApp con código de país (ej. `+593...`) y verifícalo con el código de 5 dígitos.
5. Presiona el botón azul **Enviar mensaje** para recibir la plantilla `Hello World` y abrir la ventana de conversación gratuita de 24 horas.

#### B. Levantar el servidor local y el túnel HTTPS
Meta exige una URL pública con HTTPS para entregar los eventos del Webhook. Abre **dos terminales**:

* **Terminal 1 (Servidor FastAPI):**
  ```cmd
  venv\Scripts\python -m uvicorn main:app --port 8000
  ```
* **Terminal 2 (Túnel ngrok):**
  ```cmd
  ngrok http 8000 --url https://tu-dominio-fijo.ngrok-free.dev
  ```
  *(O simplemente `ngrok http 8000` si no usas dominio estático).*

#### C. Conectar el Webhook y suscribir mensajes
1. En Meta for Developers ve a **Paso 2: Configuración de producción** (o **WhatsApp > Configuración**) $\rightarrow$ sección **Webhook** $\rightarrow$ **Editar**:
   - **URL de devolución de llamada:** `https://tu-dominio-fijo.ngrok-free.dev/webhook`
   - **Token de verificación:** el mismo valor de `VERIFY_TOKEN` en tu `.env` (por defecto `mi_clave_secreta_123`).
   - Haz clic en **Verificar y guardar** (en `uvicorn` verás `GET /webhook 200 OK`).
2. Haz clic en **Administrar** (junto a *Campos de webhook*), busca la fila **`messages`** y activa el interruptor **Suscribirse**.

---

## Solución de Problemas Frecuentes (Meta Cloud API)

* **Llegan las pruebas del panel, pero no entran los mensajes reales desde el celular (`ngrok` en 0 peticiones):**
  En algunas cuentas nuevas de Meta, el panel visual guarda la URL del Webhook pero no vincula la cuenta WABA a `subscribed_apps`. Para forzar la suscripción vía Graph API, ejecuta en PowerShell reemplazando `<TU_WABA_ID>` y `<TU_WHATSAPP_TOKEN>`:
  ```powershell
  Invoke-RestMethod -Method Post -Uri "https://graph.facebook.com/v22.0/<TU_WABA_ID>/subscribed_apps" -Headers @{ Authorization = "Bearer <TU_WHATSAPP_TOKEN>" }
  ```
  Si devuelve `{"success": true}`, los mensajes de WhatsApp empezarán a fluir al instante.
* **Error `[Error WhatsApp API 401]` (`code: 190`):**
  El token temporal de 24 horas de Meta caducó. Genera uno nuevo en **Paso 1. Pruébalo**, actualízalo en `.env` y reinicia `uvicorn`.
* **Reactivar el bot tras confirmar una compra de prueba:**
  Cuando confirmas un pedido, tu número pasa a estado `ATENCION_HUMANA` en PostgreSQL para no interrumpir al vendedor. Envía **`#reset`** desde tu WhatsApp para volver a activar el asistente de IA inmediatamente.
* **Consola de Windows congelada:**
  Evita hacer clic dentro del área negra del CMD donde corre `uvicorn` (el *Modo de Edición Rápida* de Windows pausa el proceso si aparece un rectángulo blanco; presiona `Esc` para liberarlo).
