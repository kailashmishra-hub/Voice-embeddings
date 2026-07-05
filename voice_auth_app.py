from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
import wave
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import streamlit as st


APP_TITLE = "Voice Auth"
DATA_DIR = Path("voice_auth_data")
USERS_FILE = DATA_DIR / "users.json"
OTP_TTL_MINUTES = 5
VOICE_MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
VOICE_TOKEN_VERSION = 3
DEFAULT_THRESHOLD = 0.55
RECORDING_SAMPLE_RATE = 16000
RECORDING_SECONDS = 10


st.set_page_config(page_title=APP_TITLE, page_icon="VA", layout="centered")


def init_state() -> None:
    defaults = {
        "registration_step": "phone",
        "login_step": "phone",
        "pending_registration_phone": "",
        "pending_login_phone": "",
        "registration_otp": "",
        "registration_otp_expires_at": "",
        "login_otp": "",
        "login_otp_expires_at": "",
        "last_demo_otp": "",
        "registration_form_nonce": 0,
        "login_form_nonce": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def load_users() -> dict[str, dict[str, Any]]:
    if not USERS_FILE.exists():
        return {}
    try:
        data = json.loads(USERS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def save_users(users: dict[str, dict[str, Any]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = USERS_FILE.with_suffix(".tmp")
    temp_path.write_text(json.dumps(users, indent=2), encoding="utf-8")
    temp_path.replace(USERS_FILE)


def normalize_phone(phone: str) -> str:
    cleaned = "".join(ch for ch in phone.strip() if ch.isdigit() or ch == "+")
    if cleaned.startswith("+"):
        return "+" + "".join(ch for ch in cleaned[1:] if ch.isdigit())
    return "".join(ch for ch in cleaned if ch.isdigit())


def valid_phone(phone: str) -> bool:
    digits = phone[1:] if phone.startswith("+") else phone
    return 10 <= len(digits) <= 15 and digits.isdigit()


def generate_otp() -> str:
    return f"{secrets.randbelow(1_000_000):06d}"


def set_otp(kind: str, phone: str) -> str:
    otp = generate_otp()
    st.session_state[f"{kind}_otp"] = otp
    st.session_state[f"{kind}_otp_expires_at"] = (now_utc() + timedelta(minutes=OTP_TTL_MINUTES)).isoformat()
    st.session_state[f"pending_{kind}_phone"] = phone
    st.session_state.last_demo_otp = otp
    return otp


def otp_is_valid(kind: str, otp: str) -> bool:
    expected = st.session_state.get(f"{kind}_otp", "")
    expires_at = st.session_state.get(f"{kind}_otp_expires_at", "")
    if not expected or not expires_at:
        return False
    try:
        expiry = datetime.fromisoformat(expires_at)
    except ValueError:
        return False
    return otp.strip() == expected and now_utc() <= expiry


def reset_otp(kind: str) -> None:
    st.session_state[f"{kind}_otp"] = ""
    st.session_state[f"{kind}_otp_expires_at"] = ""


def reset_form(kind: str) -> None:
    st.session_state[f"{kind}_form_nonce"] = int(st.session_state.get(f"{kind}_form_nonce", 0)) + 1


def read_audio(uploaded_file: Any) -> tuple[np.ndarray, int]:
    if isinstance(uploaded_file, dict):
        data = uploaded_file.get("bytes", b"")
    elif isinstance(uploaded_file, (bytes, bytearray)):
        data = bytes(uploaded_file)
    else:
        data = uploaded_file.getvalue()
    if not data:
        raise ValueError("No audio was captured.")
    try:
        with wave.open(BytesIO(data), "rb") as audio:
            channels = audio.getnchannels()
            sample_width = audio.getsampwidth()
            sample_rate = audio.getframerate()
            frames = audio.readframes(audio.getnframes())
    except wave.Error as exc:
        raise ValueError("Please use a WAV recording. The browser microphone recorder should create one automatically.") from exc

    if sample_width == 1:
        samples = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        samples = (samples - 128.0) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        samples = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError("Unsupported microphone audio format.")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    samples = np.nan_to_num(samples)
    if samples.size == 0:
        raise ValueError("No audio was captured.")
    return samples, sample_rate


def samples_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16)
    output = BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(pcm.tobytes())
    return output.getvalue()


def record_from_local_microphone(duration_seconds: float) -> tuple[np.ndarray, int, bytes]:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise ValueError("The sounddevice package is required for live microphone recording.") from exc

    frame_count = int(RECORDING_SAMPLE_RATE * duration_seconds)
    recording = sd.rec(frame_count, samplerate=RECORDING_SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    samples = np.asarray(recording, dtype=np.float32).reshape(-1)
    return samples, RECORDING_SAMPLE_RATE, samples_to_wav_bytes(samples, RECORDING_SAMPLE_RATE)


@st.cache_resource(show_spinner=False)
def load_speaker_model() -> Any:
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    model_dir = DATA_DIR / "speechbrain_models" / "spkrec-ecapa-voxceleb"
    model_dir.mkdir(parents=True, exist_ok=True)
    return EncoderClassifier.from_hparams(
        source=VOICE_MODEL_SOURCE,
        savedir=str(model_dir),
        local_strategy=LocalStrategy.COPY,
    )


def trim_silence(samples: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(samples)))
    if peak <= 0:
        return samples
    threshold = max(0.015, peak * 0.04)
    active = np.flatnonzero(np.abs(samples) > threshold)
    if active.size == 0:
        return samples
    pad = min(1600, samples.size // 20)
    start = max(0, int(active[0]) - pad)
    end = min(samples.size, int(active[-1]) + pad)
    return samples[start:end]


def frame_audio(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    frame_length = max(256, int(sample_rate * 0.030))
    hop_length = max(128, int(sample_rate * 0.015))
    if samples.size < frame_length:
        samples = np.pad(samples, (0, frame_length - samples.size))

    frame_count = 1 + (samples.size - frame_length) // hop_length
    frames = np.lib.stride_tricks.sliding_window_view(samples, frame_length)[::hop_length][:frame_count]
    return frames * np.hanning(frame_length)


def hz_to_mel(freq: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(freq) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_filterbank(sample_rate: int, fft_size: int, filters: int = 32) -> np.ndarray:
    low_mel = hz_to_mel(80.0)
    high_mel = hz_to_mel(sample_rate / 2.0)
    mel_points = np.linspace(low_mel, high_mel, filters + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((fft_size + 1) * hz_points / sample_rate).astype(int)
    bank = np.zeros((filters, fft_size // 2 + 1), dtype=np.float32)
    for idx in range(1, filters + 1):
        left, center, right = bins[idx - 1], bins[idx], bins[idx + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for bin_idx in range(left, min(center, bank.shape[1])):
            bank[idx - 1, bin_idx] = (bin_idx - left) / float(center - left)
        for bin_idx in range(center, min(right, bank.shape[1])):
            bank[idx - 1, bin_idx] = (right - bin_idx) / float(right - center)
    return bank


def estimate_pitch_per_frame(frames: np.ndarray, sample_rate: int) -> np.ndarray:
    min_lag = max(1, int(sample_rate / 350))
    max_lag = min(frames.shape[1] - 1, int(sample_rate / 60))
    pitches: list[float] = []
    for frame in frames:
        frame = frame - float(np.mean(frame))
        energy = float(np.sum(frame**2))
        if energy <= 1e-6:
            pitches.append(0.0)
            continue
        autocorr = np.correlate(frame, frame, mode="full")[frame.size - 1 :]
        search = autocorr[min_lag:max_lag]
        if search.size == 0:
            pitches.append(0.0)
            continue
        lag = int(np.argmax(search) + min_lag)
        confidence = float(autocorr[lag] / max(autocorr[0], 1e-8))
        pitches.append(float(sample_rate / lag) if confidence >= 0.28 else 0.0)
    return np.asarray(pitches, dtype=np.float32)


def mean_std(values: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    return [float(np.mean(values)), float(np.std(values))]


def extract_voice_token(uploaded_file: Any) -> tuple[list[float], str, float]:
    samples, sample_rate = read_audio(uploaded_file)
    return extract_voice_token_from_samples(samples, sample_rate)


def extract_voice_token_from_samples(samples: np.ndarray, sample_rate: int) -> tuple[list[float], str, float]:
    samples = trim_silence(samples)
    duration = samples.size / float(sample_rate)
    if duration < 1.0:
        raise ValueError("Please record at least one second of clear speech.")

    peak = float(np.max(np.abs(samples)))
    if peak < 0.02:
        raise ValueError("The recording is too quiet. Please move closer to the microphone.")

    import torch

    samples = (samples / max(peak, 1e-8)).astype(np.float32)
    waveform = torch.from_numpy(samples).unsqueeze(0)
    with torch.no_grad():
        embedding = load_speaker_model().encode_batch(waveform).squeeze().detach().cpu().numpy()
    token = np.asarray(embedding, dtype=np.float32)
    token = token / max(float(np.linalg.norm(token)), 1e-8)
    token_bytes = np.round(token, 6).tobytes()
    token_hash = hashlib.sha256(token_bytes).hexdigest()
    return token.round(6).astype(float).tolist(), token_hash, duration


def similarity_score(current: list[float], enrolled: list[float]) -> float:
    current_vector = np.asarray(current, dtype=np.float32)
    enrolled_vector = np.asarray(enrolled, dtype=np.float32)
    if current_vector.shape != enrolled_vector.shape:
        return 0.0
    denominator = float(np.linalg.norm(current_vector) * np.linalg.norm(enrolled_vector))
    if denominator <= 0:
        return 0.0
    cosine = float(np.dot(current_vector, enrolled_vector) / denominator)
    return max(-1.0, min(1.0, cosine))


def mask_phone(phone: str) -> str:
    if len(phone) <= 4:
        return "*" * len(phone)
    return f"{phone[:3]}{'*' * max(2, len(phone) - 7)}{phone[-4:]}"


def token_preview(token_hash: str) -> str:
    raw = bytes.fromhex(token_hash[:24])
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def voice_sample_input(label: str, key: str, recording_seconds: int = RECORDING_SECONDS) -> Any:
    st.caption(f"Recording time: {recording_seconds} seconds")
    if st.button(f"Record {label}", key=f"{key}_record", type="primary"):
        countdown = st.empty()
        countdown.metric("Recording ends in", f"{recording_seconds}s")
        start_time = time.monotonic()
        recording_error = None
        samples = None
        sample_rate = None
        wav_bytes = None
        try:
            import sounddevice as sd

            frame_count = int(RECORDING_SAMPLE_RATE * recording_seconds)
            recording = sd.rec(frame_count, samplerate=RECORDING_SAMPLE_RATE, channels=1, dtype="float32")
            while True:
                elapsed = time.monotonic() - start_time
                remaining = max(0, recording_seconds - int(elapsed))
                countdown.metric("Recording ends in", f"{remaining}s")
                if elapsed >= recording_seconds:
                    break
                time.sleep(0.2)
            sd.wait()
            samples = np.asarray(recording, dtype=np.float32).reshape(-1)
            sample_rate = RECORDING_SAMPLE_RATE
            wav_bytes = samples_to_wav_bytes(samples, sample_rate)
        except ImportError:
            recording_error = "The sounddevice package is required for live microphone recording."
        except Exception as exc:
            recording_error = f"Could not access the local microphone: {exc}"

        if recording_error:
            countdown.empty()
            st.error(recording_error)
            return None

        countdown.metric("Recording complete", "0s")
        if samples is None or sample_rate is None or wav_bytes is None:
            st.error("No audio was captured.")
            return None

        st.session_state[f"{key}_audio"] = {
            "samples": samples,
            "sample_rate": sample_rate,
            "wav_bytes": wav_bytes,
        }
        st.success("Recording captured.")

    audio = st.session_state.get(f"{key}_audio")
    if audio:
        st.audio(audio["wav_bytes"], format="audio/wav")
    return audio


def render_demo_otp_notice() -> None:
    if st.session_state.last_demo_otp:
        st.info(f"Demo OTP: {st.session_state.last_demo_otp}")


def render_register() -> None:
    users = load_users()
    st.subheader("Register")

    if st.session_state.registration_step == "phone":
        nonce = st.session_state.registration_form_nonce
        with st.form("registration_phone_form"):
            phone = normalize_phone(
                st.text_input(
                    "Mobile number",
                    key=f"registration_phone_{nonce}",
                    autocomplete="off",
                )
            )
            submitted = st.form_submit_button("Send OTP", type="primary")
        if submitted:
            if not valid_phone(phone):
                st.error("Enter a valid mobile number with 10 to 15 digits.")
            elif phone in users:
                st.warning("This mobile number is already registered. Use Login instead.")
            else:
                set_otp("registration", phone)
                st.session_state.registration_step = "otp"
                st.rerun()

    elif st.session_state.registration_step == "otp":
        st.write(f"OTP sent to {mask_phone(st.session_state.pending_registration_phone)}.")
        render_demo_otp_notice()
        with st.form("registration_otp_form"):
            otp = st.text_input("Enter OTP", max_chars=6, autocomplete="off")
            verified = st.form_submit_button("Verify OTP", type="primary")
        if verified:
            if otp_is_valid("registration", otp):
                reset_otp("registration")
                st.session_state.registration_step = "voice"
                st.rerun()
            else:
                st.error("OTP is invalid or expired.")
        if st.button("Start over", key="registration_start_over"):
            st.session_state.registration_step = "phone"
            reset_form("registration")
            st.rerun()

    else:
        phone = st.session_state.pending_registration_phone
        nonce = st.session_state.registration_form_nonce
        name = st.text_input("Name", key=f"registration_name_{nonce}", autocomplete="off")
        age = st.number_input("Age", min_value=1, max_value=120, value=None, step=1, key=f"registration_age_{nonce}")
        place = st.text_input("Place", key=f"registration_place_{nonce}", autocomplete="off")

        clean_name = name.strip()
        clean_place = place.strip()
        phrase = (
            f"My name is {clean_name or 'your name'}, "
            f"I am {age or 'your age'} years old, "
            f"and I am from {clean_place or 'your place'}."
        )
        st.caption("Record yourself saying this exact sentence. This sentence will be used again during login:")
        st.markdown(f"**{phrase}**")
        audio = voice_sample_input("Voice sample", "registration_voice")
        if audio and st.button("Tokenize and register", type="primary"):
            if not clean_name or not age or not clean_place:
                st.error("Enter Name, Age, and Place before registering the voice token.")
                return
            try:
                with st.spinner("Generating SpeechBrain speaker embedding..."):
                    token, token_hash, duration = extract_voice_token_from_samples(audio["samples"], audio["sample_rate"])
            except ValueError as exc:
                st.error(str(exc))
                return

            users[phone] = {
                "name": clean_name,
                "age": int(age),
                "place": clean_place,
                "phrase": phrase,
                "voice_model": VOICE_MODEL_SOURCE,
                "voice_token_version": VOICE_TOKEN_VERSION,
                "voice_token": token,
                "voice_token_hash": token_hash,
                "created_at": now_utc().isoformat(),
            }
            save_users(users)
            registered_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.success(f"Registration successfully done with phone number {phone} at {registered_at}.")
            st.code(token_preview(token_hash), language="text")
            st.session_state.registration_step = "phone"
            st.session_state.pending_registration_phone = ""
            st.session_state.pop("registration_voice_audio", None)
            reset_form("registration")


def render_login() -> None:
    users = load_users()
    st.subheader("Login")

    if st.session_state.login_step == "phone":
        nonce = st.session_state.login_form_nonce
        with st.form("login_phone_form"):
            phone = normalize_phone(
                st.text_input(
                    "Registered mobile number",
                    key=f"login_phone_{nonce}",
                    autocomplete="off",
                )
            )
            submitted = st.form_submit_button("Continue", type="primary")
        if submitted:
            if phone not in users:
                st.error("No account was found for this mobile number.")
            else:
                set_otp("login", phone)
                st.session_state.login_step = "otp"
                st.rerun()

    elif st.session_state.login_step == "otp":
        st.write(f"OTP sent to {mask_phone(st.session_state.pending_login_phone)}.")
        render_demo_otp_notice()
        with st.form("login_otp_form"):
            otp = st.text_input("Enter OTP", max_chars=6, autocomplete="off")
            verified = st.form_submit_button("Verify OTP", type="primary")
        if verified:
            if otp_is_valid("login", otp):
                reset_otp("login")
                st.session_state.login_step = "voice"
                st.rerun()
            else:
                st.error("OTP is invalid or expired.")
        if st.button("Start over", key="login_start_over"):
            st.session_state.login_step = "phone"
            reset_form("login")
            st.rerun()

    else:
        phone = st.session_state.pending_login_phone
        user = users.get(phone)
        if not user:
            st.error("Account no longer exists.")
            st.session_state.login_step = "phone"
            return
        if user.get("voice_token_version") != VOICE_TOKEN_VERSION:
            st.error("This voice profile was created with an older verifier. Please reset it and register again.")
            if st.button("Reset this voice profile"):
                users.pop(phone, None)
                save_users(users)
                st.session_state.login_step = "phone"
                st.session_state.pending_login_phone = ""
                reset_form("login")
                st.success("Profile reset. Register again with the stronger voice verifier.")
                st.rerun()
            return

        st.caption("Say the same phrase that was saved during registration:")
        st.markdown(f"**{user['phrase']}**")
        threshold = DEFAULT_THRESHOLD
        audio = voice_sample_input("Login voice sample", "login_voice")
        if audio and st.button("Verify voice", type="primary"):
            try:
                with st.spinner("Generating SpeechBrain speaker embedding..."):
                    current_token, current_hash, duration = extract_voice_token_from_samples(audio["samples"], audio["sample_rate"])
            except ValueError as exc:
                st.error(str(exc))
                return

            score = similarity_score(current_token, user["voice_token"])
            st.metric("Voice match score", f"{score:.3f}", help="1.000 is the closest possible match.")
            if score >= threshold:
                st.success(f"Welcome, {user['name']}. Voice verification passed using a {duration:.1f}s sample.")
                st.code(token_preview(current_hash), language="text")
            else:
                st.error("Voice verification failed. Try again with a clearer recording.")

        if st.button("Use another number"):
            st.session_state.login_step = "phone"
            st.session_state.pending_login_phone = ""
            reset_form("login")
            st.rerun()


def render_admin() -> None:
    users = load_users()
    with st.expander("Local demo storage", expanded=False):
        st.write(f"Registered users: {len(users)}")
        st.write(f"Storage file: `{USERS_FILE}`")
        for phone, user in users.items():
            st.write(f"- {mask_phone(phone)}: {user.get('name', 'Unknown')}")
        if users and st.button("Clear all local registrations"):
            save_users({})
            st.success("Local voice registration data cleared.")
            st.rerun()


def main() -> None:
    init_state()
    st.title(APP_TITLE)
    st.caption("Register with mobile OTP, create a local voice token, then verify future logins with your voice.")

    register_tab, login_tab = st.tabs(["Register", "Login"])
    with register_tab:
        render_register()
    with login_tab:
        render_login()


if __name__ == "__main__":
    main()
