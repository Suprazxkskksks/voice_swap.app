"""
Voice Swap Backend
====================
هاد السيرفر كيدير تبديل الصوت (voice conversion) باستعمال OpenVoice V2.
- /register_voice : كتسجل عينة صوت جديدة (مثلا صوت مرا) وكتحفظ "بصمتها"
- /convert         : كتاخد رسالة صوتية + اسم البصمة المسجلة، وكترجع الصوت مبدل
- /voices          : كتعطي لائحة الأصوات المسجلة

يخدم فوق FastAPI. تصميمو باش يتشغل فوق Google Colab (فيه GPU مجاني).
"""

import os
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

import torch

from openvoice import se_extractor
from openvoice.api import ToneColorConverter

# ------------------------------------------------------------------
# الإعدادات
# ------------------------------------------------------------------
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

CHECKPOINT_DIR = "checkpoints_v2/converter"
CONFIG_PATH = f"{CHECKPOINT_DIR}/config.json"
CKPT_PATH = f"{CHECKPOINT_DIR}/checkpoint.pth"

VOICES_DIR = Path("voices")          # فين غادي تتخزن البصمات ديال كل صوت مسجل
UPLOADS_DIR = Path("uploads")        # فين غادي تتخزن التسجيلات المؤقتة
OUTPUT_DIR = Path("outputs")         # فين غادي يتخزن الصوت النهائي المبدل

for d in (VOICES_DIR, UPLOADS_DIR, OUTPUT_DIR):
    d.mkdir(exist_ok=True)

# ------------------------------------------------------------------
# تحميل الموديل (يوقع مرة وحدة فبداية تشغيل السيرفر)
# ------------------------------------------------------------------
print(f"[INIT] كنحمل موديل ToneColorConverter على {DEVICE} ...")
tone_color_converter = ToneColorConverter(CONFIG_PATH, device=DEVICE)
tone_color_converter.load_ckpt(CKPT_PATH)
print("[INIT] الموديل جاهز ✅")

# بصمة الصوت "المصدر" الافتراضية (صوتك أنت، اللي كتهضر بيه).
# إلا ماعندكش وحدة خاصة، غادي نستعملو بصمة عامة اسمها 'default_source'
BASE_SPEAKER_SE_PATH = "checkpoints_v2/base_speakers/ses/en-default.pth"

app = FastAPI(title="Voice Swap API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def extract_speaker_embedding(audio_path: str, tmp_dir: str):
    """كتستخرج البصمة الصوتية (tone color) من ملف صوتي."""
    target_se, audio_name = se_extractor.get_se(
        audio_path, tone_color_converter, target_dir=tmp_dir, vad=True
    )
    return target_se


@app.get("/")
def health():
    return {"status": "ok", "device": DEVICE}


@app.post("/register_voice")
async def register_voice(
    voice_name: str = Form(...),
    sample_audio: UploadFile = File(...),
):
    """
    كتسجل عينة صوت جديدة (مثلا 10-30 ثانية ديال شخص كيهضر) وكتخزن البصمة ديالها
    تحت اسم `voice_name`. من بعد تقدر تستعمل هاد الاسم فـ /convert.
    """
    voice_id = voice_name.strip().replace(" ", "_")
    tmp_path = UPLOADS_DIR / f"{uuid.uuid4()}_{sample_audio.filename}"

    with open(tmp_path, "wb") as f:
        shutil.copyfileobj(sample_audio.file, f)

    try:
        se = extract_speaker_embedding(str(tmp_path), tmp_dir=str(UPLOADS_DIR / "processed"))
        se_path = VOICES_DIR / f"{voice_id}.pth"
        torch.save(se, se_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"ماقدرش يقرا الصوت: {e}")
    finally:
        tmp_path.unlink(missing_ok=True)

    return {"voice_id": voice_id, "message": "الصوت تسجل بنجاح ✅"}


@app.get("/voices")
def list_voices():
    voices = [p.stem for p in VOICES_DIR.glob("*.pth")]
    return {"voices": voices}


@app.post("/convert")
async def convert_voice(
    voice_id: str = Form(...),
    message_audio: UploadFile = File(...),
):
    """
    كتاخد رسالة صوتية (message_audio) وكتبدلها لصوت `voice_id` المسجل من قبل.
    """
    target_se_path = VOICES_DIR / f"{voice_id}.pth"
    if not target_se_path.exists():
        raise HTTPException(status_code=404, detail="هاد الصوت ماكاينش، سجلو أولا ب /register_voice")

    target_se = torch.load(target_se_path, map_location=DEVICE)

    in_path = UPLOADS_DIR / f"{uuid.uuid4()}_{message_audio.filename}"
    with open(in_path, "wb") as f:
        shutil.copyfileobj(message_audio.file, f)

    try:
        # بصمة صوت المتكلم الأصلي (اللي جا فالرسالة)
        source_se = extract_speaker_embedding(str(in_path), tmp_dir=str(UPLOADS_DIR / "processed"))

        out_path = OUTPUT_DIR / f"{uuid.uuid4()}.wav"
        tone_color_converter.convert(
            audio_src_path=str(in_path),
            src_se=source_se,
            tgt_se=target_se,
            output_path=str(out_path),
            message="@VoiceSwapApp",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"فشل التحويل: {e}")
    finally:
        in_path.unlink(missing_ok=True)

    return FileResponse(out_path, media_type="audio/wav", filename="converted.wav")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
