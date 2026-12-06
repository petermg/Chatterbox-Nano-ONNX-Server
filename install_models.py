"""Download model assets from pinned upstream revisions, not from this repository."""
import argparse
from pathlib import Path
import shutil
from huggingface_hub import snapshot_download, hf_hub_download
from nano_helpers import COMPONENTS, graph_path

ROOT = Path(__file__).resolve().parent
MODELS = {
    'v2': ('KitsuMate/chatterbox-nano-v2-onnx', '851210533a5bcb4ad78e3ada6d527482dd1a31e7'),
    'owensong': ('owensong/chatterbox-nano-ONNX', '4a66d7dab72a9e98f24b515d49a1d7a81632df2e'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend', choices=['v2', 'owensong', 'both'])
    parser.add_argument('--no-default-voice', action='store_true')
    args = parser.parse_args()
    for backend in MODELS if args.backend == 'both' else (args.backend,):
        repo, revision = MODELS[backend]
        dest = ROOT / 'models' / backend
        print(f'Downloading {repo} at {revision} into {dest}', flush=True)
        snapshot_download(repo_id=repo, revision=revision, local_dir=dest,
                          allow_patterns=['onnx/*', 'tokenizer*', '*config.json', 'LICENSE', 'README.md', 'NOTICE.md', 'manifest.json', 'SHA256SUMS'])
        for component in COMPONENTS:
            graph_path(dest, component, 'q8' if backend == 'v2' else 'q4f16', backend)
        if not (dest / 'tokenizer.json').is_file():
            raise FileNotFoundError('Missing tokenizer.json')
        print(f'{backend} graph files present.', flush=True)
    voice = ROOT / 'voices' / 'default.wav'
    if not args.no_default_voice and not voice.exists():
        voice.parent.mkdir(exist_ok=True)
        print('Downloading upstream public MIT-licensed default reference.', flush=True)
        downloaded = hf_hub_download(repo_id='onnx-community/chatterbox-ONNX', filename='default_voice.wav',
                                     revision='3cab09af388d3f02bba43443fce88c1f4525ac43')
        shutil.copyfile(downloaded, voice)
    print('Model download complete. Existing custom voice files were not overwritten.')

if __name__ == '__main__':
    main()
