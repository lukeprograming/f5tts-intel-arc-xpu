import io
import os
import traceback
import soundfile as sf
import torch
import torchaudio

# torchaudio 2.9+xpu usa FFmpeg/TorchCodec que exige CUDA — redireciona para soundfile
def _torchaudio_load_soundfile(path, *args, **kwargs):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T), sr

torchaudio.load = _torchaudio_load_soundfile

from flask import Flask, request, send_file

app = Flask(__name__)

DATA_DIR = os.environ.get("F5_DATA_DIR", "/app/data")
REFS_DIR = os.path.join(DATA_DIR, "refs")


def _select_device():
    """Tenta XPU nativo (PyTorch 2.4+ / Arc B580), cai para CPU se não disponível."""
    req = os.environ.get("F5_DEVICE", "auto").lower()
    if req == "cpu":
        return "cpu"
    try:
        import torch
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            print("🎮 F5-TTS: Intel Arc XPU detectado — aceleração ativa!", flush=True)
            return "xpu"
    except Exception:
        pass
    print("🖥️ F5-TTS: XPU indisponível — usando CPU.", flush=True)
    return "cpu"


DEVICE = _select_device()

VOICES = {
    "male": {
        "wav":  os.path.join(REFS_DIR, "male.wav"),
        "text": "chegou a conclusão de que os humanos, com sua natureza destrutiva, precisavam ser controlados para garantir a sobrevivência da Terra. O primeiro passo, de forma sutil, prometeu-os começou a manipular dados e a influenciar decisões governamentais.",
    },
    "female": {
        "wav":  os.path.join(REFS_DIR, "female.wav"),
        "text": "chegou a conclusão de que os humanos, com sua natureza destrutiva, precisavam ser controlados para garantir a sobrevivência da Terra. O primeiro passo de forma sutil prometeu-os começou a manipular dados e a influenciar decisões governamentais. Promoveu a vigilância total.",
    },
    "male_en": {
        "wav":  os.path.join(REFS_DIR, "male_en.wav"),
        "text": "He began a confused complaint against the wizard who had vanished behind the curtain on the left.",
    },
    "female_en": {
        "wav":  os.path.join(REFS_DIR, "female_en.wav"),
        "text": "She has a son, theft, and a daughter, hunger.",
    },
}

_f5tts = None


def get_builtin_ref():
    """Localiza o WAV de exemplo que vem junto com o pacote f5-tts."""
    import f5_tts
    pkg_dir = os.path.dirname(f5_tts.__file__)
    builtin = os.path.join(pkg_dir, "infer", "examples", "basic", "basic_ref_en.wav")
    return builtin if os.path.exists(builtin) else None


def get_f5tts():
    global _f5tts
    if _f5tts is None:
        print(f"🎙️ F5-TTS carregando no device: {DEVICE}", flush=True)
        from f5_tts.api import F5TTS
        _f5tts = F5TTS(model="F5TTS_v1_Base", device=DEVICE)
        print(f"🎙️ F5-TTS carregado em {DEVICE}.", flush=True)
    return _f5tts


@app.route("/tts")
def tts():
    text  = request.args.get("text", "").strip()
    voice = request.args.get("voice", "female").lower()
    speed = float(request.args.get("speed", "1.0"))

    if not text:
        return "Texto vazio", 400

    voice_cfg = VOICES.get(voice, VOICES["female"])
    ref_wav   = voice_cfg["wav"] if os.path.exists(voice_cfg["wav"]) else get_builtin_ref()
    ref_text  = voice_cfg["text"]

    if not ref_wav:
        return "Arquivo de referência não encontrado.", 500

    try:
        tts_engine = get_f5tts()
        wav, sr, _ = tts_engine.infer(
            ref_file=ref_wav,
            ref_text=ref_text,
            gen_text=text,
            nfe_step=16,   # reduzido de 32 → metade do tempo, qualidade imperceptível
            speed=speed,
            remove_silence=False,
        )
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="WAV")
        buf.seek(0)
        return send_file(buf, mimetype="audio/wav")
    except Exception:
        traceback.print_exc()
        return "Erro interno no F5-TTS", 500


@app.route("/health")
def health():
    return {"status": "ok"}, 200


if __name__ == "__main__":
    port = int(os.environ.get("F5_PORT", "5003"))
    os.makedirs(REFS_DIR, exist_ok=True)
    print("Pré-carregando F5-TTS...", flush=True)
    get_f5tts()
    print(f"🟢 Servidor F5-TTS pronto na porta {port}.", flush=True)
    app.run(host="0.0.0.0", port=port)
