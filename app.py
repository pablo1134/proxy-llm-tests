from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import requests
import time
import re
from datetime import datetime
from typing import NamedTuple, Optional, Union

app = FastAPI(title="Proxy Inteligente LLM", version="1.0")

LM_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL = "gemma-4-e4b"
TEMPERATURE = 0
TIMEOUT_SECONDS = 60

# ─────────────────────────────────────────────
# DOP — estructuras inmutables para comunicación interna
# ─────────────────────────────────────────────

class CodeRequest(NamedTuple):
    lenguaje: str
    codigo: str


class InferenceResult(NamedTuple):
    content: str
    latencia_ms: int


class ProxyError(NamedTuple):
    status_code: int
    message: str
    latencia_ms: int


SYSTEM_PROMPT = """\
You are a strict unit test generator.

Your task:
Generate ONLY the unit test for the given function.

Rules:
- DO NOT include the original function
- DO NOT include explanations
- DO NOT include markdown
- ONLY return test code
- Use standard testing libraries:
    Python → pytest
    Java → JUnit
    JavaScript → Jest\
"""

# ─────────────────────────────────────────────
# INPUT / OUTPUT models
# ─────────────────────────────────────────────

class RequestBody(BaseModel):
    lenguaje: str
    codigo: str


# ─────────────────────────────────────────────
# Helpers (funciones puras, sin estado)
# ─────────────────────────────────────────────

def _validate_input(req: CodeRequest) -> Optional[str]:
    """Devuelve un mensaje de error o None si la entrada es válida."""
    if not req.lenguaje.strip():
        return "El campo 'lenguaje' no puede estar vacío"
    if not req.codigo.strip():
        return "El campo 'codigo' no puede estar vacío"
    return None


def _strip_markdown(text: str) -> str:
    """Elimina bloques de código markdown que el modelo incluye pese a las instrucciones."""
    cleaned = re.sub(r"```[a-zA-Z]*\n?", "", text)
    cleaned = cleaned.replace("```", "")
    return cleaned.strip()


def _validate_output(content: str, req: CodeRequest) -> Optional[str]:
    """Devuelve un mensaje de error o None si la salida es válida."""
    if len(content.strip()) < 10:
        return "Respuesta del modelo demasiado corta"

    lenguaje = req.lenguaje.lower()

    # Patrones que indican código de test por lenguaje
    test_patterns = {
        "python":     [r"\bdef\s+test_", r"\bassert\b"],
        "java":       [r"@Test\b", r"\bassertEquals\b", r"\bassertTrue\b"],
        "javascript": [r"\btest\s*\(", r"\bdescribe\s*\(", r"\bexpect\s*\(", r"\bit\s*\("],
    }

    patterns = test_patterns.get(lenguaje, [])
    if patterns:
        matched = any(re.search(p, content) for p in patterns)
        if not matched:
            return f"La salida no parece un test de {req.lenguaje}"

    return None


def _call_model(req: CodeRequest) -> Union[InferenceResult, ProxyError]:
    """Llama al LLM y devuelve el resultado o un error estructurado."""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Language: {req.lenguaje}\n\nCode:\n{req.codigo}"},
        ],
        "temperature": TEMPERATURE,
    }

    try:
        inicio = time.time()
        response = requests.post(LM_URL, json=payload, timeout=TIMEOUT_SECONDS)
        latencia_ms = int((time.time() - inicio) * 1000)

        if response.status_code != 200:
            return ProxyError(500, "Error en la respuesta del modelo", latencia_ms)

        data = response.json()
        content = data["choices"][0]["message"].get("content", "").strip()
        return InferenceResult(content=content, latencia_ms=latencia_ms)

    except requests.exceptions.Timeout:
        return ProxyError(500, "Timeout: el modelo no respondió a tiempo", 0)

    except requests.exceptions.ConnectionError:
        return ProxyError(500, "Modelo no disponible", 0)

    except Exception as exc:
        return ProxyError(500, f"Error interno: {exc}", 0)


def _log(req: CodeRequest, latencia_ms: Union[int, str], status: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lat = f"{latencia_ms}ms" if isinstance(latencia_ms, int) else latencia_ms
    print(f"{ts} | {req.lenguaje} | {lat} | {status}")


# ─────────────────────────────────────────────
# Endpoint
# ─────────────────────────────────────────────

@app.post("/api/generar-test")
def generar_test(body: RequestBody):
    req = CodeRequest(lenguaje=body.lenguaje, codigo=body.codigo)

    # Validación de entrada
    input_error = _validate_input(req)
    if input_error:
        _log(req, "N/A", "Fallo — input inválido")
        return JSONResponse(
            status_code=400,
            content={"error": input_error, "code": 400},
        )

    # Inferencia
    result = _call_model(req)

    if isinstance(result, ProxyError):
        _log(req, result.latencia_ms or "N/A", f"Fallo — {result.message}")
        return JSONResponse(
            status_code=result.status_code,
            content={"error": result.message, "code": result.status_code},
        )

    # Limpiar markdown residual
    contenido = _strip_markdown(result.content)

    # Validación de salida
    output_error = _validate_output(contenido, req)
    if output_error:
        _log(req, result.latencia_ms, f"Fallo — {output_error}")
        return JSONResponse(
            status_code=500,
            content={"error": output_error, "code": 500},
        )

    _log(req, result.latencia_ms, "Éxito")
    return {"test": contenido}
