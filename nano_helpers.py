"""ONNX graph and sampling helpers, adapted from owensong's MIT-licensed runner.
See LICENSE and THIRD_PARTY.md for upstream attribution.
"""
from pathlib import Path
import numpy as np

SAMPLE_RATE = 24000
START_SPEECH_TOKEN = 6561
STOP_SPEECH_TOKEN = 6562
SILENCE_TOKEN = 4299

V2_GRAPHS = {
    'speech_encoder': 'speech_encoder.onnx',
    'embed_tokens': 'embed_tokens.onnx',
    'language_model': 'language_model_int8_mixed.onnx',
    'conditional_decoder': 'conditional_decoder_int8.onnx',
}
COMPONENTS = tuple(V2_GRAPHS)


def graph_path(model_dir, component, dtype, backend):
    folder = Path(model_dir) / 'onnx'
    if backend == 'v2':
        candidates = [folder / V2_GRAPHS[component]]
    else:
        suffix = '' if dtype == 'fp32' else '_quantized' if dtype == 'q8' else f'_{dtype}'
        candidates = [folder / f'{component}{suffix}.onnx']
        if dtype == 'q4f16' and component == 'embed_tokens':
            candidates.append(folder / 'embed_tokens_fp16.onnx')
        if dtype == 'q4f16' and component == 'conditional_decoder':
            candidates.append(folder / 'conditional_decoder_q4.onnx')
        candidates.append(folder / f'{component}.onnx')
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError('Missing graph: ' + ', '.join(map(str, candidates)))


def make_session(path, provider='cpu'):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])


def empty_cache(session, batch_size):
    cache = {}
    for value in session.get_inputs():
        if not value.name.startswith('past_key_values.'):
            continue
        dtype = np.float16 if value.type == 'tensor(float16)' else np.float32
        heads = value.shape[1] if isinstance(value.shape[1], int) else 12
        dim = value.shape[3] if isinstance(value.shape[3], int) else 64
        cache[value.name] = np.zeros((batch_size, heads, 0, dim), dtype=dtype)
    if len(cache) != 24:
        raise RuntimeError(f'Expected 24 Nano KV-cache inputs, found {len(cache)}')
    return cache


def repetition_penalty(logits, generated, penalty):
    if penalty == 1.0:
        return logits
    result = logits.copy()
    ids = np.unique(generated)
    values = result[:, ids]
    result[:, ids] = np.where(values < 0, values * penalty, values / penalty)
    return result


def sample_token(logits, rng, temperature, top_k, top_p, greedy):
    if greedy or temperature <= 0:
        return np.argmax(logits, axis=-1, keepdims=True).astype(np.int64)
    scores = logits.astype(np.float64) / temperature
    if 0 < top_k < scores.shape[-1]:
        cutoff = np.partition(scores, -top_k, axis=-1)[:, -top_k][:, None]
        scores = np.where(scores < cutoff, -np.inf, scores)
    order = np.argsort(scores, axis=-1)[:, ::-1]
    ordered = np.take_along_axis(scores, order, axis=-1)
    ordered -= np.max(ordered, axis=-1, keepdims=True)
    probs = np.exp(ordered)
    probs /= probs.sum(axis=-1, keepdims=True)
    if 0 < top_p < 1:
        cumulative = np.cumsum(probs, axis=-1)
        probs = np.where(cumulative - probs >= top_p, 0., probs)
        probs /= probs.sum(axis=-1, keepdims=True)
    indices = [rng.choice(order.shape[1], p=probs[row]) for row in range(order.shape[0])]
    return np.take_along_axis(order, np.asarray(indices)[:, None], axis=-1).astype(np.int64)
