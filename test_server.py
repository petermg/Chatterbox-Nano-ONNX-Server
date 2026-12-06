"""Smoke test an already-running localhost speech server and play a WAV on Windows."""
import argparse
import io
import json
from pathlib import Path
import urllib.request
import wave


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=8012)
    p.add_argument('--voice', default='default')
    p.add_argument('--no-play', action='store_true')
    args = p.parse_args()
    base = f'http://127.0.0.1:{args.port}'
    with urllib.request.urlopen(base + '/v1/models', timeout=10) as r:
        print(json.load(r))
    request = urllib.request.Request(base + '/v1/audio/speech', data=json.dumps({
        'model':'chatterbox-nano', 'voice':args.voice, 'response_format':'wav',
        'input':'Hello! Your local Chatterbox Nano speech server is working.'
    }).encode(), headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request, timeout=180) as r:
        audio = r.read()
    with wave.open(io.BytesIO(audio)) as wav:
        assert wav.getnframes() > 0 and wav.getframerate() == 24000
        print(f'Valid WAV: {wav.getnframes()/wav.getframerate():.2f} seconds, {wav.getframerate()} Hz')
    output = Path(__file__).resolve().parent / 'api_test.wav'
    output.write_bytes(audio)
    print('Saved', output)
    if not args.no_play:
        import sys
        if sys.platform == 'win32':
            import winsound
            winsound.PlaySound(str(output), winsound.SND_FILENAME)

if __name__ == '__main__':
    main()
