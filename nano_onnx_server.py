"""Persistent, CPU-only Chatterbox Nano ONNX speech server for Windows."""
import argparse
import io
from pathlib import Path
import threading
import time
import textwrap
import re
import nano_helpers as helpers

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent

class SpeechRequest(BaseModel):
    model: str = 'chatterbox-nano'
    input: str
    voice: str = 'default'
    response_format: str = 'wav'

class Nano:
    def __init__(self, backend, model_dir, threads, voice_file, voices_dir):
        self.backend = backend
        self.root = model_dir.resolve()
        self.lock = threading.Lock()
        self.helpers = helpers
        h = helpers
        dtype = 'q8' if backend == 'v2' else 'q4f16'
        self.sessions = {}
        started = time.perf_counter()
        for name in ('embed_tokens', 'speech_encoder', 'language_model', 'conditional_decoder'):
            path = h.graph_path(self.root, name, dtype, backend)
            if threads:
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.intra_op_num_threads = threads
                opts.inter_op_num_threads = 1
                self.sessions[name] = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
            else:
                self.sessions[name] = h.make_session(path, 'cpu')
        print(f'Loaded four {backend} sessions in {time.perf_counter()-started:.2f}s', flush=True)
        if backend == 'v2':
            from tokenizers import Tokenizer
            self.tokenizer = Tokenizer.from_file(str(self.root / 'tokenizer.json'))
        else:
            from transformers import GPT2TokenizerFast
            self.tokenizer = GPT2TokenizerFast.from_pretrained(self.root, local_files_only=True)
        self.voice_files = {"default": voice_file.resolve()}
        if voices_dir.is_dir():
            for path in sorted(voices_dir.glob("*.wav")):
                if path.stem != "default" and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", path.stem):
                    self.voice_files[path.stem] = path.resolve()
        self.conditions = {"default": self.encode_voice(self.voice_files["default"])}
        print("Reference voice encoded and cached. Ready.", flush=True)
        print("Voices:", ", ".join(self.voice_files), flush=True)

    def encode_voice(self, path):
        voice, _ = librosa.load(path, sr=self.helpers.SAMPLE_RATE, mono=True, duration=20.0)
        if voice.size < self.helpers.SAMPLE_RATE or not np.isfinite(voice).all() or not np.any(voice):
            raise ValueError("Reference must contain at least one second of non-silent, finite audio")
        return self.sessions['speech_encoder'].run(None, {'audio_values': voice[None,:].astype(np.float32)})

    def generate(self, text, condition):
        h = self.helpers
        features, audio_tokens, speaker_embeddings, speaker_features = condition
        if self.backend == 'v2':
            ids = self.tokenizer.encode(text, add_special_tokens=True).ids
            if not ids or ids[-1] != 50256:
                raise RuntimeError('V2 tokenizer did not append EOT')
            input_ids = np.array([ids], dtype=np.int64)
        else:
            input_ids = self.tokenizer(text, return_tensors='np')['input_ids'].astype(np.int64)
        generated = np.full((input_ids.shape[0], 1), h.START_SPEECH_TOKEN, dtype=np.int64)
        lm = self.sessions['language_model']
        rng = np.random.default_rng()
        reached_eos = False
        for step in range(600):
            embeds = self.sessions['embed_tokens'].run(None, {'input_ids': input_ids})[0]
            if step == 0:
                embeds = np.concatenate((features, embeds), axis=1)
                batch, seq, _ = embeds.shape
                cache = h.empty_cache(lm, batch)
                attention = np.ones((batch, seq), dtype=np.int64)
                positions = np.arange(seq, dtype=np.int64)[None,:].repeat(batch, axis=0)
            outputs = lm.run(None, {'inputs_embeds': embeds, 'attention_mask': attention, 'position_ids': positions, **cache})
            logits = h.repetition_penalty(outputs[0][:,-1,:], generated, 1.2)
            input_ids = h.sample_token(logits, rng, 0.8, 1000, 0.95, False)
            generated = np.concatenate((generated, input_ids), axis=-1)
            if np.all(input_ids == h.STOP_SPEECH_TOKEN):
                reached_eos = True
                break
            attention = np.concatenate((attention, np.ones((attention.shape[0],1), dtype=np.int64)), axis=1)
            positions = positions[:,-1:] + 1
            for index, name in enumerate(cache):
                cache[name] = outputs[index+1]
        if not reached_eos:
            # Retry smaller chunks rather than silently return cut-off speech.
            words = text.split()
            if len(words) < 2:
                raise RuntimeError('Speech token limit reached')
            mid = len(words)//2
            return np.concatenate((self.generate(' '.join(words[:mid]), condition), self.generate(' '.join(words[mid:]), condition)))
        audio = generated[:,1:-1]
        silence = np.full((audio.shape[0],3), h.SILENCE_TOKEN, dtype=np.int64)
        tokens = np.concatenate((audio_tokens, audio, silence), axis=1)
        waveform = self.sessions['conditional_decoder'].run(None, {'speech_tokens': tokens, 'speaker_embeddings': speaker_embeddings, 'speaker_features': speaker_features})[0]
        return waveform.reshape(-1)

    def speech(self, text, voice="default"):
        started = time.perf_counter()
        chunks = textwrap.wrap(text, width=240, break_long_words=False, break_on_hyphens=False)
        with self.lock:
            if voice not in self.conditions:
                self.conditions[voice] = self.encode_voice(self.voice_files[voice])
            audio = np.concatenate([self.generate(chunk, self.conditions[voice]) for chunk in chunks])
        buffer = io.BytesIO()
        sf.write(buffer, audio, self.helpers.SAMPLE_RATE, format='WAV', subtype='PCM_16')
        elapsed = time.perf_counter() - started
        duration = audio.size / self.helpers.SAMPLE_RATE
        print(f'Audio {duration:.2f}s | Total {elapsed:.2f}s | {duration/max(elapsed,0.001):.2f}x realtime | {len(chunks)} chunks', flush=True)
        return buffer.getvalue()

def build_app(engine):
    app = FastAPI(title='Chatterbox Nano ONNX local TTS')
    @app.get('/v1/models')
    def models():
        return {'object':'list','data':[{'id':'chatterbox-nano','object':'model','owned_by':'local'}]}
    @app.get('/health')
    def health():
        return {'status': 'ready', 'backend': engine.backend}
    @app.get('/v1/voices')
    def voices():
        return {'voices': list(engine.voice_files)}
    @app.post('/v1/audio/speech')
    def speech(request: SpeechRequest):
        if not request.input.strip():
            raise HTTPException(400, 'Empty text')
        if request.response_format.lower() != 'wav':
            raise HTTPException(400, 'Use WAV response format')
        if len(request.input) > 12000:
            raise HTTPException(400, 'Text exceeds 12000 characters; split it into smaller requests')
        if request.voice not in engine.voice_files:
            raise HTTPException(400, 'Unknown voice; see GET /v1/voices')
        try:
            return Response(engine.speech(request.input, request.voice), media_type='audio/wav')
        except Exception as exc:
            print(f'TTS error: {exc}', flush=True)
            raise HTTPException(500, 'Speech generation failed; see server console') from exc
    return app

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['v2','owensong'], default='v2')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--voice-file', type=Path, default=ROOT / 'voices' / 'default.wav')
    parser.add_argument('--voices-dir', type=Path, default=ROOT / 'voices')
    parser.add_argument('--threads', type=int, default=0, help='0 uses original ONNX thread defaults')
    parser.add_argument('--port', type=int, default=8012)
    args = parser.parse_args()
    if args.threads < 0:
        parser.error('--threads must be nonnegative')
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    model_dir = args.model_dir or ROOT / 'models' / args.backend
    if not model_dir.is_dir():
        parser.error(f'Model directory not found: {model_dir}. Run Install.bat first.')
    if not args.voice_file.is_file():
        parser.error(f'Voice reference not found: {args.voice_file}. Run Install.bat or supply --voice-file.')
    engine = Nano(args.backend, model_dir, args.threads, args.voice_file, args.voices_dir)
    uvicorn.run(build_app(engine), host='127.0.0.1', port=args.port)

if __name__ == '__main__':
    main()
