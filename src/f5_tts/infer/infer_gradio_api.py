# ruff: noqa: E402
import io
import os
import re
import tempfile
from pathlib import Path
from typing import Optional

import click
import gradio as gr
import numpy as np
import soundfile as sf
import torchaudio
import torch
from cached_path import cached_path
from num2words import num2words
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, JSONResponse
from pydantic import BaseModel, Field, field_validator

try:
    import spaces
    USING_SPACES = True
except ImportError:
    USING_SPACES = False


def gpu_decorator(func):
    if USING_SPACES:
        return spaces.GPU(func)
    else:
        return func


from f5_tts.model import DiT, UNetT
from f5_tts.infer.utils_infer import (
    load_vocoder,
    load_model,
    preprocess_ref_audio_text,
    infer_process,
    remove_silence_for_generated_wav,
    save_spectrogram,
    initialize_asr_pipeline,
)

print("Loading vocoder...")
vocoder = load_vocoder()

print("Loading F5-TTS model...")
F5TTS_model_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
F5TTS_ema_model = load_model(
    DiT, F5TTS_model_cfg, str(cached_path("hf://jpgallegoar/F5-Spanish/model_1200000.safetensors"))
)
print("Model loaded!")

print("Pre-loading ASR model (Whisper)...")
initialize_asr_pipeline()
print("ASR model loaded!")

ENV = {
    "model_id": os.getenv("F5_MODEL_ID", "jpgallegoar/F5-Spanish"),
    "default_speed": float(os.getenv("F5_DEFAULT_SPEED", "1.0")),
    "ref_audio_es": os.getenv("F5_REF_AUDIO_ES", ""),
    "ref_text_es": os.getenv("F5_REF_TEXT_ES", ""),
    "ref_audio_en": os.getenv("F5_REF_AUDIO_EN", ""),
    "ref_text_en": os.getenv("F5_REF_TEXT_EN", ""),
}


class Prosody(BaseModel):
    speed: Optional[float] = None
    pitch: Optional[float] = None
    energy: Optional[float] = None
    pause_ms: Optional[int] = None


class Generation(BaseModel):
    temperature: Optional[float] = None
    stability: Optional[float] = None
    seed: Optional[int] = None
    model: Optional[str] = None
    provider_voice: Optional[str] = None


class AudioConfig(BaseModel):
    format: Optional[str] = "wav"
    sample_rate: Optional[int] = 24000


class Constraints(BaseModel):
    max_chars: Optional[int] = Field(default=340, ge=1, le=1200)


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1200)
    lang: Optional[str] = "es-AR"
    provider: Optional[str] = "hf"
    voice: Optional[str] = "es"
    instance_id: Optional[str] = None
    style: Optional[str] = None
    prosody: Optional[Prosody] = None
    generation: Optional[Generation] = None
    audio: Optional[AudioConfig] = None
    constraints: Optional[Constraints] = None
    length_scale: Optional[float] = None
    noise_scale: Optional[float] = None
    noise_w: Optional[float] = None
    sentence_silence: Optional[float] = None
    speed: Optional[float] = None

    @field_validator('voice')
    @classmethod
    def validate_voice(cls, v):
        if v not in ['es', 'en']:
            raise ValueError('voice must be "es" or "en"')
        return v


def traducir_numero_a_texto(texto):
    texto_separado = re.sub(r'([A-Za-z])(\d)', r'\1 \2', texto)
    texto_separado = re.sub(r'(\d)([A-Za-z])', r'\1 \2', texto_separado)
    
    def reemplazar_numero(match):
        numero = match.group()
        return num2words(int(numero), lang='es')

    texto_traducido = re.sub(r'\b\d+\b', reemplazar_numero, texto_separado)
    return texto_traducido


def get_effective_speed(req: SpeakRequest) -> float:
    speed = None
    if req.speed is not None:
        speed = req.speed
    elif req.prosody and req.prosody.speed is not None:
        speed = req.prosody.speed
    else:
        speed = ENV["default_speed"]
    return max(0.6, min(1.4, speed))


def get_ref_audio_text(voice: str) -> tuple:
    if voice == "es":
        return ENV["ref_audio_es"], ENV["ref_text_es"]
    return ENV["ref_audio_en"], ENV["ref_text_en"]


def truncate_text(text: str, max_chars: int) -> str:
    return text[:max_chars] if len(text) > max_chars else text


@gpu_decorator
def infer_tts(
    ref_audio_orig, ref_text, gen_text, speed=1.0, cross_fade_duration=0.15
):
    ref_audio, ref_text = preprocess_ref_audio_text(ref_audio_orig, ref_text, show_info=print)

    ema_model = F5TTS_ema_model

    if not gen_text.startswith(" "):
        gen_text = " " + gen_text
    if not gen_text.endswith(". "):
        gen_text += ". "

    gen_text = gen_text.lower()
    gen_text = traducir_numero_a_texto(gen_text)

    final_wave, final_sample_rate, combined_spectrogram = infer_process(
        ref_audio,
        ref_text,
        gen_text,
        ema_model,
        vocoder,
        cross_fade_duration=cross_fade_duration,
        speed=speed,
        show_info=print,
    )

    return final_wave, final_sample_rate


@gpu_decorator
def infer_for_api(text: str, ref_audio: str, ref_text: str, speed: float, target_sr: int) -> bytes:
    audio, sample_rate = infer_tts(ref_audio, ref_text, text, speed)
    
    if isinstance(audio, np.ndarray):
        audio_tensor = torch.from_numpy(audio).float()
    else:
        audio_tensor = audio
    
    if audio_tensor.dim() == 1:
        audio_tensor = audio_tensor.unsqueeze(0)
    
    if sample_rate != target_sr:
        resampler = torchaudio.transforms.Resample(sample_rate, target_sr)
        audio_tensor = resampler(audio_tensor)
        sample_rate = target_sr
    
    buffer = io.BytesIO()
    sf.write(buffer, audio_tensor.squeeze().numpy(), sample_rate, format='WAV')
    buffer.seek(0)
    
    return buffer.read(), sample_rate


with gr.Blocks() as app_credits:
    gr.Markdown("""
# Créditos

* [mrfakename](https://github.com/fakerybakery) por el demo original
* [jpgallegoar](https://github.com/jpgallegoar) por la afinación en español
* **API personalizada** con endpoints /health, /instances, /speak
""")


with gr.Blocks() as app_tts:
    gr.Markdown("# TTS por Lotes")
    ref_audio_input = gr.Audio(label="Audio de Referencia", type="filepath")
    gen_text_input = gr.Textbox(label="Texto para Generar", lines=10)
    model_choice = gr.Radio(choices=["F5-TTS"], label="Modelo", value="F5-TTS")
    generate_btn = gr.Button("Sintetizar", variant="primary")
    with gr.Accordion("Configuraciones Avanzadas", open=False):
        ref_text_input = gr.Textbox(
            label="Texto de Referencia",
            info="Deja en blanco para transcripción automática",
            lines=2,
        )
        remove_silence = gr.Checkbox(label="Eliminar Silencios", value=False)
        speed_slider = gr.Slider(
            label="Velocidad",
            minimum=0.3,
            maximum=2.0,
            value=1.0,
            step=0.1,
        )
        cross_fade_duration_slider = gr.Slider(
            label="Duración del Cross-Fade (s)",
            minimum=0.0,
            maximum=1.0,
            value=0.15,
            step=0.01,
        )

    audio_output = gr.Audio(label="Audio Sintetizado")
    spectrogram_output = gr.Image(label="Espectrograma")

    @gpu_decorator
    def infer_ui(ref_audio_orig, ref_text, gen_text, model, remove_silence_flag, cross_fade_duration, speed):
        ref_audio, ref_text = preprocess_ref_audio_text(ref_audio_orig, ref_text, show_info=gr.Info)
        ema_model = F5TTS_ema_model

        if not gen_text.startswith(" "):
            gen_text = " " + gen_text
        if not gen_text.endswith(". "):
            gen_text += ". "

        gen_text = gen_text.lower()
        gen_text = traducir_numero_a_texto(gen_text)

        final_wave, final_sample_rate, combined_spectrogram = infer_process(
            ref_audio, ref_text, gen_text, ema_model, vocoder,
            cross_fade_duration=cross_fade_duration, speed=speed,
            show_info=gr.Info, progress=gr.Progress(),
        )

        if remove_silence_flag:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                sf.write(f.name, final_wave, final_sample_rate)
                remove_silence_for_generated_wav(f.name)
                final_wave, _ = torchaudio.load(f.name)
            final_wave = final_wave.squeeze().cpu().numpy()

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_spectrogram:
            spectrogram_path = tmp_spectrogram.name
            save_spectrogram(combined_spectrogram, spectrogram_path)

        return (final_sample_rate, final_wave), spectrogram_path

    generate_btn.click(
        infer_ui,
        inputs=[
            ref_audio_input, ref_text_input, gen_text_input, model_choice,
            remove_silence, cross_fade_duration_slider, speed_slider,
        ],
        outputs=[audio_output, spectrogram_output],
    )


with gr.Blocks() as app_api_docs:
    gr.Markdown("""
# API Endpoints

Esta API expone los siguientes endpoints HTTP:

## GET /health
Estado del servicio y modelo.

```bash
curl https://TU_SPACE.hf.space/health
```

## GET /instances
Lista de instancias disponibles.

```bash
curl https://TU_SPACE.hf.space/instances
```

## POST /speak
Sintetizar texto a audio WAV.

```bash
curl -X POST https://TU_SPACE.hf.space/speak \\
  -H "Content-Type: application/json" \\
  -d '{"text": "Hola mundo", "voice": "es", "speed": 1.0}' \\
  --output output.wav
```

### Payload completo
```json
{
  "text": "Texto a sintetizar",
  "voice": "es",
  "speed": 1.0,
  "audio": {"sample_rate": 24000},
  "constraints": {"max_chars": 340}
}
```
""")


with gr.Blocks(title="F5-TTS Spanish API") as app:
    gr.Markdown(
        """
# F5-TTS Spanish API

Síntesis de voz en español (incluye rioplatense) con API HTTP.

**Modelo**: jpgallegoar/F5-Spanish
"""
    )
    gr.TabbedInterface(
        [app_tts, app_api_docs, app_credits],
        ["TTS", "API Docs", "Créditos"],
    )


fastapi_app = FastAPI(title="F5-TTS Spanish API", version="1.0.0")


@fastapi_app.get("/health")
async def health():
    ref_audio_es = ENV["ref_audio_es"]
    ref_audio_en = ENV["ref_audio_en"]
    
    instances = [
        {"id": "f5-es-default", "lang": "es", "modelPath": ENV["model_id"], "source": "configured"}
    ]
    if ref_audio_en:
        instances.append({"id": "f5-en-default", "lang": "en", "modelPath": ENV["model_id"], "source": "configured"})
    
    return {
        "ok": True,
        "model_id": ENV["model_id"],
        "model_local_path": "",
        "model_loaded": True,
        "model_path": "jpgallegoar/F5-Spanish/model_1200000.safetensors",
        "load_error": None,
        "device": "cuda" if USING_SPACES else "cpu",
        "ref_audio_es": ref_audio_es,
        "ref_audio_es_exists": bool(ref_audio_es and Path(ref_audio_es).exists()),
        "ref_text_es_present": bool(ENV["ref_text_es"]),
        "ref_audio_en": ref_audio_en,
        "ref_audio_en_exists": bool(ref_audio_en and Path(ref_audio_en).exists()),
        "ref_text_en_present": bool(ENV["ref_text_en"]),
        "instances": instances,
    }


@fastapi_app.get("/instances")
async def instances():
    ref_audio_en = ENV["ref_audio_en"]
    
    instance_list = [
        {"id": "f5-es-default", "lang": "es", "modelPath": ENV["model_id"], "source": "configured"}
    ]
    if ref_audio_en:
        instance_list.append({"id": "f5-en-default", "lang": "en", "modelPath": ENV["model_id"], "source": "configured"})
    
    return {"ok": True, "instances": instance_list}


@fastapi_app.post("/speak")
async def speak(request: SpeakRequest):
    try:
        max_chars = request.constraints.max_chars if request.constraints else 340
        text = truncate_text(request.text, max_chars)
        
        if not text.strip():
            raise HTTPException(status_code=400, detail="text is empty after processing")
        
        voice = request.voice or "es"
        speed = get_effective_speed(request)
        target_sr = request.audio.sample_rate if request.audio else 24000
        
        ref_audio, ref_text = get_ref_audio_text(voice)
        
        print(f"TTS API request: voice={voice}, speed={speed}, text_len={len(text)}, sr={target_sr}")
        
        audio_bytes, sample_rate = infer_for_api(text, ref_audio, ref_text, speed, target_sr)
        
        print(f"TTS API response: {len(audio_bytes)} bytes, sr={sample_rate}")
        
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={
                "X-Sample-Rate": str(sample_rate),
                "X-Duration": f"{len(audio_bytes)/(sample_rate*2):.2f}",
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@fastapi_app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


fastapi_app = gr.mount_gradio_app(fastapi_app, app, path="/")


@click.command()
@click.option("--port", "-p", default=7860, type=int, help="Port")
@click.option("--host", "-H", default="0.0.0.0", help="Host")
@click.option("--share", "-s", default=False, is_flag=True, help="Share link")
@click.option("--api", "-a", default=True, is_flag=True, help="Enable API")
def main(port, host, share, api):
    global fastapi_app
    print("Starting F5-TTS Spanish API...")
    import uvicorn
    uvicorn.run(fastapi_app, host=host, port=port)


if __name__ == "__main__":
    if not USING_SPACES:
        main()
    else:
        fastapi_app.queue().launch()
