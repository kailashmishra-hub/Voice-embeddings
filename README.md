# Voice Auth Streamlit App

This project is a Streamlit voice-authentication app. Users register with a mobile number, verify a demo OTP, enter profile details, record a generated sentence, and then log in by matching a fresh voice sample against a stored speaker embedding.

Speaker verification uses the pretrained SpeechBrain ECAPA model:

```text
speechbrain/spkrec-ecapa-voxceleb
```

No OpenAI API key or OpenAI tokens are required.

## Run locally

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

## Current Flow

- Register with mobile number.
- Verify the demo OTP shown in the UI.
- Enter Name, Age, and Place.
- Record the generated sentence for 10 seconds.
- Store the SpeechBrain speaker embedding locally.
- Log in with phone number, OTP, and a fresh voice recording of the same sentence.

The demo stores user records in `voice_auth_data/users.json`. Raw audio is not stored.

## Production Notes

- Replace demo OTP with a real SMS provider.
- Replace local JSON storage with a database.
- Store embeddings securely.
- Add phrase verification if the full sentence must be enforced.
- For remote hosting, browser-side recording is needed. The current local app records through the server machine's microphone with `sounddevice`.
