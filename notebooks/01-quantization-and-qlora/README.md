# Gemma 4 2B + QLoRA en local (un solo notebook, Docker + RTX 3050)

Versión simplificada del notebook `huggingface_vision_finetune_qlora.ipynb`, adaptada
para correr en tu **RTX 3050 (6 GB)** con **Docker**. Todo (preparación, entrenamiento e
inferencia) está en **un único notebook**: `Notebooks/_example/gemma_qlora_local.ipynb`.

> Este es un **ejemplo de referencia** del flujo QLoRA en local. La estructura real del
> proyecto (adaptadores del framework LTV) está descrita en el `README.md` de la raíz.

| | Notebook original | Este ejemplo |
|---|---|---|
| Tarea | Imagen + texto → descripción | **Solo texto** (nombre + categoría → descripción) |
| Modelo | `google/gemma-4-E2B` (visión) | `google/gemma-4-E2B-it` (texto) |
| Técnica | QLoRA 4-bit + LoRA | QLoRA 4-bit + LoRA (igual) |
| VRAM | >16 GB (L4/A100) | **~5 GB**, cabe en 6 GB |
| Entorno | Colab | Docker local con tu GPU (Jupyter Lab) |

> ⚠️ La parte de **visión** del notebook NO cabe en 6 GB (el modelo pesa 10 GB en fp16
> y los tokens de imagen disparan la memoria). Por eso esta versión es **solo texto**.

---

## Requisitos previos

1. **Driver NVIDIA** en Windows → ya lo tienes (581 / CUDA 13). ✅
2. **Docker Desktop** con backend WSL2 → ya lo tienes. ✅
3. **Token de Hugging Face** y aceptar la licencia de Gemma:
   - Entra a https://huggingface.co/google/gemma-4-E2B-it y pulsa *Agree/Accept*.
   - Crea un token (`read`) en https://huggingface.co/settings/tokens

### Comprueba que Docker ve tu GPU
```powershell
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```
Si muestra tu RTX 3050, todo listo. Si falla, abre Docker Desktop →
*Settings → Resources → WSL Integration* y habilita Ubuntu-24.04.

---

## Pasos

```powershell
# 1) Ve a la raiz del proyecto
cd C:\Users\cdap0\Documents\ltv-LoRa-adapters

# 2) Crea tu .env con el token
copy .env.example .env
notepad .env          # pega tu HF_TOKEN

# 3) Construye la imagen (la primera vez tarda: baja PyTorch + CUDA)
docker compose build

# 4) Arranca Jupyter Lab con tu GPU
docker compose up
```

Abre en el navegador: **http://localhost:8888** → abre `Notebooks/_example/gemma_qlora_local.ipynb`
y ejecuta las celdas de arriba a abajo. El `HF_TOKEN` del `.env` se usa
automáticamente en la celda de login.

Lo que generes (adaptador LoRA en `outputs/`) queda en tu carpeta porque está montada
como volumen. Los pesos del modelo se cachean para no descargarlos otra vez.

Para parar: `Ctrl+C` y luego `docker compose down`.

---

## Ajustes (dentro del notebook o por variable de entorno)

| Variable | Default | Para qué |
|---|---|---|
| `MODEL_ID` | `google/gemma-4-E2B-it` | Modelo base |
| `N_SAMPLES` | `500` | Cuántos ejemplos usar |
| `EPOCHS` | `1` | Épocas |
| `MAX_SEQ_LEN` | `384` | Longitud máx. (bájala si hay OOM) |

Puedes cambiarlas editando la celda de **Configuración** del notebook, o pasándolas al
contenedor, p. ej.: `docker compose run -e N_SAMPLES=200 gemma`.

---

## Si te quedas sin memoria (CUDA out of memory)

1. Cierra todo lo que use la GPU (juegos, Chrome con aceleración, etc.).
2. En la celda de configuración baja `MAX_SEQ_LEN` a `256`.
3. Usa un modelo más pequeño: `MODEL_ID = "google/gemma-2-2b-it"` (también gated).

> Nota: `google/gemma-4-E2B-it` es un modelo nuevo. Si al cargarlo como *CausalLM* diera
> error de arquitectura en tu versión de `transformers`, cambia a `google/gemma-2-2b-it`,
> que sigue exactamente el mismo flujo y va sobrado en 6 GB.
