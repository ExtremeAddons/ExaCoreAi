#   #
#    This program is free software; you can redistribute it and/or
#    modify it under the terms of the GNU General Public License
#    as published by the Free Software Foundation; either version
#    of the License, or (at your option) any later version.
#   #
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#   #
#    You should have received a copy of the GNU General Public License
#    along with this program; if not, write to the Free Software Foundation,
#    Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301, USA.
#   #
#   Copyright 2019-2026(C) Andrea Donati

_TREE_DESC = "SdxlInpaintingEngine (BaseAIEngine): unico motore inpainting, SDXL 1.0 Inpainting 0.1 FP16 ONNX T27 (1024, 9 canali, DPM++ 2M Karras, CFG reale, stadi in processi figli)."

"""Motore di inpainting SDXL 1.0 Inpainting 0.1 FP16 (riferimento T27, docs/inpaint_lab/).

Moduli ONNX installati (ExaCoreAi/models/inpainting/):
  sdxl_inpaint_01_unet     unet.onnx + unet.bin (statico batch 1, 128x128 latent, 9 canali)
  sdxl_vae_fp16            vae_encoder_fp16.onnx + vae_decoder_fp16.onnx (scaling 0.13025 integrato)
  sdxl_inpaint_01_prompts  sdxl_inpaint_prompts.safetensors (embedding positivi/negativi T27)
  sdxl_text_encoders_fp16  text_encoder_1_fp16.onnx, text_encoder_2_fp16.onnx + w01.bin,
                           tokenizer/, tokenizer_2/

Ogni stadio pesante gira in un processo figlio isolato (sdxl_stage_runner) che termina
subito dopo lo stadio, restituendo la VRAM al driver. La matematica replica gli script
di laboratorio: GRAY_FILL 0.5, mask_lat BOX>0 (128x128), latenti da add_noise(z_img, noise,
timesteps[t_start]), 19 step a steps=20/strength=0.98, CFG reale batch 1, VAE senza
doppia scalatura 0.13025, decodifica clip((img+1)*127.5, 0, 255).
"""

import json
import os
import sys
import time

import numpy as np

from image_pipeline.base_engine import BaseAIEngine
from ort_session import resolve_hardware_policy
from sdxl_stage_runner import StageRunner
from sdxl_tokenizer import ClipBpeTokenizer

# Etichetta unica del motore in UI.
SDXL_INPAINT_LABEL = 'SDXL 1.0 Inpainting 0.1 FP16'

DEFAULT_STEPS = 20
MIN_STEPS = 10
MAX_STEPS = 35
DEFAULT_GUIDANCE = 5.5
MIN_GUIDANCE = 1.0
MAX_GUIDANCE = 10.0
DEFAULT_STRENGTH = 0.98
MIN_STRENGTH = 0.20
MAX_STRENGTH = 0.99
DEFAULT_SEED = 65
DEFAULT_FEATHER_PX = 12
DEFAULT_EDGE_BAND_PX = 64
MIN_EDGE_BAND_PX = 16
MAX_EDGE_BAND_PX = 256
NATIVE_SIZE = (1024, 1024)
LATENT_SIZE = (128, 128)
TIME_IDS = (1024.0, 1024.0, 0.0, 0.0, 1024.0, 1024.0)
TOTAL_STEPS_UI = 7
UNET_STEP_INDEX_UI = 4

_MODULE_NAMES = {
    'unet': 'sdxl_inpaint_01_unet',
    'vae': 'sdxl_vae_fp16',
    'prompts': 'sdxl_inpaint_01_prompts',
    'text_encoders': 'sdxl_text_encoders_fp16',
}

_MODULE_REQUIRED = {
    'unet': ('unet.onnx', 'unet.bin'),
    'vae': ('vae_encoder_fp16.onnx', 'vae_decoder_fp16.onnx'),
    'prompts': ('sdxl_inpaint_prompts.safetensors',),
    'text_encoders': ('text_encoder_1_fp16.onnx', 'text_encoder_2_fp16.onnx', 'text_encoder_2_fp16_w01.bin',
                      os.path.join('tokenizer', 'vocab.json'), os.path.join('tokenizer', 'merges.txt'),
                      os.path.join('tokenizer_2', 'vocab.json'), os.path.join('tokenizer_2', 'merges.txt')),
}

_MODULE_ALIASES = {
    'unet': ('unet', 'unet_dir', 'sdxl_inpaint_01_unet', 'model'),
    'vae': ('vae', 'vae_dir', 'sdxl_vae_fp16', 'vae_fp16'),
    'prompts': ('prompts', 'prompts_dir', 'prompt', 'sdxl_inpaint_01_prompts', 'sdxl_inpaint_prompts'),
    'text_encoders': ('text_encoders', 'text_encoders_dir', 'text_encoder', 'te', 'sdxl_text_encoders_fp16'),
}

_SAFETENSORS_DTYPES = {
    'F16': np.float16,
    'F32': np.float32,
    'F64': np.float64,
    'I64': np.int64,
    'I32': np.int32,
}


def _load_safetensors_dict(path):
    """Legge un .safetensors in dict NumPy (usa safetensors se presente, altrimenti parser puro)."""
    try:
        from safetensors import safe_open
        with safe_open(path, framework='np') as f:
            return {k: np.asarray(f.get_tensor(k)) for k in f.keys()}
    except ImportError:
        pass
    with open(path, 'rb') as fp:
        header_len = int.from_bytes(fp.read(8), 'little')
        header = json.loads(fp.read(header_len).decode('utf-8'))
        data_offset = 8 + header_len
        tensors = {}
        for key, meta in header.items():
            if key == '__metadata__':
                continue
            dtype_str = meta.get('dtype')
            if dtype_str not in _SAFETENSORS_DTYPES:
                raise ValueError(f"Dtype safetensors non supportato: {dtype_str} per chiave '{key}'")
            np_dtype = _SAFETENSORS_DTYPES[dtype_str]
            start, end = int(meta['data_offsets'][0]), int(meta['data_offsets'][1])
            fp.seek(data_offset + start)
            raw = fp.read(end - start)
            tensors[key] = np.frombuffer(raw, dtype=np_dtype).reshape(meta['shape']).copy()
        return tensors


def _dir_has_required(path, required):
    if not path or not os.path.isdir(path):
        return False
    return all(os.path.isfile(os.path.join(path, name)) for name in required)


def _resolve_module_dir(path, required):
    """Cartella del modulo (file o directory, anche con sottocartella versione) o None."""
    if not path:
        return None
    path = os.path.abspath(str(path))
    if os.path.isfile(path):
        path = os.path.dirname(path)
    if not os.path.isdir(path):
        return None
    if _dir_has_required(path, required):
        return path
    try:
        entries = sorted(os.listdir(path))
    except OSError:
        return None
    for entry in entries:
        candidate = os.path.join(path, entry)
        if _dir_has_required(candidate, required):
            return candidate
    return None


def _normalize_bundle(model_path):
    """Risolve i 4 moduli SDXL da un dict di percorsi o da una cartella modello."""
    result = {key: None for key in _MODULE_NAMES}
    if isinstance(model_path, dict):
        lowered = {str(k).lower(): v for k, v in model_path.items()}
        for key, aliases in _MODULE_ALIASES.items():
            value = None
            for alias in aliases:
                if alias.lower() in lowered and lowered[alias.lower()]:
                    value = lowered[alias.lower()]
                    break
            if value is not None:
                result[key] = _resolve_module_dir(value, _MODULE_REQUIRED[key])
        return result

    root = os.path.abspath(str(model_path or ''))
    if os.path.isfile(root):
        root = os.path.dirname(root)
    candidates = [root]
    cur = root
    for _ in range(3):
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        candidates.append(parent)
        cur = parent
    # Anche i layout models/inpainting/<asset>/<versione>
    for cand in list(candidates):
        sub = os.path.join(cand, 'models', 'inpainting')
        if os.path.isdir(sub):
            candidates.append(sub)
    for cand in candidates:
        for key, module_name in _MODULE_NAMES.items():
            if result[key] is not None:
                continue
            if _dir_has_required(cand, _MODULE_REQUIRED[key]):
                result[key] = cand
                continue
            resolved = _resolve_module_dir(os.path.join(cand, module_name), _MODULE_REQUIRED[key])
            if resolved is not None:
                result[key] = resolved
    return result


def _missing_files(bundle):
    missing = []
    for key, required in _MODULE_REQUIRED.items():
        folder = bundle.get(key) if isinstance(bundle, dict) else None
        if not folder:
            missing.append(f'{_MODULE_NAMES[key]}:/')
            continue
        for name in required:
            if not os.path.isfile(os.path.join(folder, name)):
                missing.append(f'{_MODULE_NAMES[key]}/{name}')
    return missing


class SdxlInpaintingEngine(BaseAIEngine):
    """Unico motore di inpainting: SDXL 1.0 Inpainting 0.1 FP16 ONNX (T27)."""

    supports_rectangular = False
    dilate_mask_for_feather = False

    def __init__(self, model_path, provider=None, config=None):
        self.model_path = model_path
        self.config = dict(config or {})
        self.bundle = _normalize_bundle(model_path)
        missing = _missing_files(self.bundle)
        if missing:
            raise FileNotFoundError('Pacchetto SDXL Inpainting 0.1 FP16 incompleto: mancano ' + ', '.join(missing))
        self._unet_path = os.path.join(self.bundle['unet'], 'unet.onnx')
        self._vae_encoder_path = os.path.join(self.bundle['vae'], 'vae_encoder_fp16.onnx')
        self._vae_decoder_path = os.path.join(self.bundle['vae'], 'vae_decoder_fp16.onnx')
        self._prompts_path = os.path.join(self.bundle['prompts'], 'sdxl_inpaint_prompts.safetensors')
        self._te1_path = os.path.join(self.bundle['text_encoders'], 'text_encoder_1_fp16.onnx')
        self._te2_path = os.path.join(self.bundle['text_encoders'], 'text_encoder_2_fp16.onnx')
        self._tok1_dir = os.path.join(self.bundle['text_encoders'], 'tokenizer')
        self._tok2_dir = os.path.join(self.bundle['text_encoders'], 'tokenizer_2')
        self._provider = provider
        self._hardware_profile, self._execution_policy = resolve_hardware_policy()
        self._stage_runner = StageRunner(persistent=self._execution_policy.persistent_stage_worker)
        self._ort_info = None
        self._prompt_cache = None
        self._encoded_prompt_cache = None
        self._tokenizer_cache = {}
        self.last_used_seed = None

    @classmethod
    def can_handle(cls, model_path):
        try:
            return not _missing_files(_normalize_bundle(model_path))
        except Exception:
            return False

    @property
    def native_size(self):
        return NATIVE_SIZE

    @property
    def stage_runner(self):
        return self._stage_runner

    def resolve_infer_size(self, crop_wh, engine_options=None):
        """SDXL Inpainting 0.1 opera a risoluzione fissa 1024x1024."""
        return NATIVE_SIZE

    def release_models(self):
        """Nessuna sessione residente nel processo Blender (gli stadi vivono nel figlio).

        Non distrugge il processo figlio persistente: il figlio resta attivo durante il
        singolo job (tra infer e upscaler/finish) e viene chiuso da close_stage_worker().
        """
        return None

    def close_stage_worker(self):
        """Termina fisicamente il processo figlio ONNX (rilascia al driver il 100% della VRAM)."""
        try:
            self._stage_runner.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ option / prompt
    @staticmethod
    def _clip_int(value, default, lo, hi):
        try:
            return int(np.clip(int(value), lo, hi))
        except (TypeError, ValueError):
            return int(default)

    @staticmethod
    def _clip_float(value, default, lo, hi):
        try:
            return float(np.clip(float(value), lo, hi))
        except (TypeError, ValueError):
            return float(default)

    def _resolve_options(self, prompt, engine_options):
        opts = dict(engine_options or {})
        cfg = self.config
        prompt_text = opts.get('prompt') if opts.get('prompt') is not None else (prompt or '')
        prompt_text = str(prompt_text or '')
        steps = self._clip_int(opts.get('steps', cfg.get('steps', DEFAULT_STEPS)),
                               DEFAULT_STEPS, MIN_STEPS, MAX_STEPS)
        guidance = self._clip_float(opts.get('guidance', cfg.get('guidance', DEFAULT_GUIDANCE)),
                                    DEFAULT_GUIDANCE, MIN_GUIDANCE, MAX_GUIDANCE)
        # T27: strength massimo 0.99 (1.0 = rumore puro, distrugge l'esposizione globale).
        strength = self._clip_float(opts.get('strength', cfg.get('strength', DEFAULT_STRENGTH)),
                                    DEFAULT_STRENGTH, MIN_STRENGTH, MAX_STRENGTH)
        seed_raw = opts.get('seed')
        if seed_raw is None:
            seed_raw = cfg.get('seed', DEFAULT_SEED)
        try:
            seed = int(seed_raw)
        except (TypeError, ValueError):
            seed = 0
        if seed <= 0:
            seed = int(np.random.default_rng().integers(1, 2147483647))
        return {'prompt': prompt_text, 'steps': steps, 'guidance': guidance, 'strength': strength, 'seed': seed}

    def _load_prompt_embeddings(self):
        """Embedding T27 precalcolati (prompt vuoto): 4 tensori da sdxl_inpaint_prompts.safetensors."""
        if self._prompt_cache is not None:
            return self._prompt_cache
        tensors = _load_safetensors_dict(self._prompts_path)
        pos_hidden = pos_pooled = neg_hidden = neg_pooled = None
        for key, value in tensors.items():
            arr = np.asarray(value)
            low = str(key).lower()
            is_neg = ('negative' in low) or low.startswith('neg') or ('uncond' in low)
            is_pooled = arr.ndim == 2 or ('pooled' in low) or ('text_embeds' in low)
            if is_pooled:
                if is_neg:
                    neg_pooled = arr
                else:
                    pos_pooled = arr
            else:
                if is_neg:
                    neg_hidden = arr
                else:
                    pos_hidden = arr
        for name, arr, shape in (('prompt_embeds', pos_hidden, (1, 77, 2048)),
                                 ('pooled_prompt_embeds', pos_pooled, (1, 1280)),
                                 ('negative_prompt_embeds', neg_hidden, (1, 77, 2048)),
                                 ('negative_pooled_prompt_embeds', neg_pooled, (1, 1280))):
            if arr is None:
                raise RuntimeError(f'{name} mancante in {self._prompts_path}')
            if tuple(np.asarray(arr).shape) != shape:
                raise RuntimeError(f'{name} shape inattesa {np.asarray(arr).shape}, attesa {shape}')
            if not np.isfinite(np.asarray(arr, dtype=np.float32)).all():
                raise RuntimeError(f'{name} contiene NaN/Inf')
        cache = {
            'pos_hidden': np.ascontiguousarray(pos_hidden, dtype=np.float16),
            'pos_pooled': np.ascontiguousarray(pos_pooled, dtype=np.float16),
            'neg_hidden': np.ascontiguousarray(neg_hidden, dtype=np.float16),
            'neg_pooled': np.ascontiguousarray(neg_pooled, dtype=np.float16),
        }
        self._prompt_cache = cache
        return cache

    def _read_pad_id(self, tok_dir, tokenizer, default_id):
        try:
            cfg_path = os.path.join(tok_dir, 'tokenizer_config.json')
            with open(cfg_path, 'r', encoding='utf-8') as fp:
                cfg = json.load(fp)
            pad = cfg.get('pad_token')
            if isinstance(pad, dict):
                pad = pad.get('content')
            if pad and pad in tokenizer.encoder:
                return int(tokenizer.encoder[pad])
        except (OSError, ValueError, TypeError):
            pass
        return int(default_id)

    def _get_tokenizer(self, key):
        tok = self._tokenizer_cache.get(key)
        if tok is not None:
            return tok
        if key == 'tokenizer':
            tok_dir, default_pad = self._tok1_dir, 49407
        else:
            tok_dir, default_pad = self._tok2_dir, 0
        tok = ClipBpeTokenizer(tok_dir, pad_id=default_pad)
        tok.pad_id = self._read_pad_id(tok_dir, tok, default_pad)
        self._tokenizer_cache[key] = tok
        return tok

    def _stage_params(self, reporter, **extra):
        params = {'total_steps': TOTAL_STEPS_UI, 'unet_step_index': UNET_STEP_INDEX_UI}
        if reporter is not None:
            progress_file = getattr(reporter, 'progress_file', None)
            if progress_file:
                params['progress_file'] = progress_file
            log_path = getattr(reporter, 'log_path', '') or ''
            if log_path:
                params['log_path'] = log_path
        if self._provider:
            params['provider'] = self._provider
        policy = getattr(self, '_execution_policy', None)
        if policy is not None:
            params.update({
                'preferred_providers': list(policy.preferred_providers),
                'device_id': int(policy.device_id),
                'coreml_compute_units': policy.coreml_compute_units,
                'disable_mem_pattern': bool(policy.disable_mem_pattern),
                'arena_shrinkage': bool(policy.arena_shrinkage),
            })
        params.update(extra)
        return params

    @staticmethod
    def _report(reporter, **fields):
        if reporter is None:
            return
        try:
            reporter.update(**fields)
        except Exception:
            pass

    @staticmethod
    def _record_timing(reporter, key, seconds):
        if reporter is None:
            return
        try:
            reporter.record_timing(key, seconds)
        except Exception:
            pass

    def _apply_stage_ort_info(self, reporter, result):
        info = (result or {}).get('ort_info') if isinstance(result, dict) else None
        if not isinstance(info, dict) or not info:
            return
        self._ort_info = dict(info)
        if reporter is not None:
            try:
                reporter.publish_ort_info(info)
            except Exception:
                pass
        if info.get('is_cpu_fallback'):
            self._provider = 'CPUExecutionProvider'

    def _encode_prompt_embeddings(self, prompt_text, reporter):
        """Prompt compilato: tokenizer CLIP puro + text encoder 1/2 ONNX in processi figli."""
        prompt_cache = self._load_prompt_embeddings()
        tok1 = self._get_tokenizer('tokenizer')
        tok2 = self._get_tokenizer('tokenizer_2')
        ids1 = np.array(tok1.encode(prompt_text), dtype=np.int64)
        ids2 = np.array(tok2.encode(prompt_text), dtype=np.int64)

        self._report(reporter, phase='inference', stage='sdxl_text_enc', label='Encoding prompt (text encoder 1)...',
                     step=1, total_steps=TOTAL_STEPS_UI)
        res1 = self._stage_runner.run(
            'sdxl_text_encoder_1',
            inputs={'input_ids': ids1},
            params={'model_path': self._te1_path, **self._stage_params(reporter)},
        )
        hidden1 = res1['outputs']['hidden'].astype(np.float16)
        self._apply_stage_ort_info(reporter, res1)

        self._report(reporter, phase='inference', stage='sdxl_text_enc', label='Encoding prompt (text encoder 2)...',
                     step=2, total_steps=TOTAL_STEPS_UI)
        res2 = self._stage_runner.run(
            'sdxl_text_encoder_2',
            inputs={'input_ids': ids2},
            params={'model_path': self._te2_path, **self._stage_params(reporter)},
        )
        hidden2 = res2['outputs']['hidden'].astype(np.float16)
        pooled = res2['outputs']['pooled'].astype(np.float16)
        self._apply_stage_ort_info(reporter, res2)

        if hidden1.shape != (1, 77, 768):
            raise RuntimeError(f'Text encoder 1 hidden shape inattesa: {hidden1.shape}')
        if hidden2.shape != (1, 77, 1280):
            raise RuntimeError(f'Text encoder 2 hidden shape inattesa: {hidden2.shape}')
        if pooled.shape != (1, 1280):
            raise RuntimeError(f'Text encoder 2 pooled shape inattesa: {pooled.shape}')
        prompt_embeds = np.ascontiguousarray(np.concatenate([hidden1, hidden2], axis=-1).astype(np.float16))
        if not np.isfinite(prompt_embeds.astype(np.float32)).all():
            raise RuntimeError('prompt_embeds contiene NaN/Inf')
        if not np.isfinite(pooled.astype(np.float32)).all():
            raise RuntimeError('pooled_prompt_embeds contiene NaN/Inf')
        return {
            'pos_hidden': prompt_embeds,
            'pos_pooled': np.ascontiguousarray(pooled),
            'neg_hidden': prompt_cache['neg_hidden'],
            'neg_pooled': prompt_cache['neg_pooled'],
        }

    def _get_prompt_embeddings(self, prompt_text, reporter):
        """Embedding del prompt: T27 precalcolati se vuoto, cache dell'ultimo prompt codificato."""
        if not prompt_text.strip():
            return self._load_prompt_embeddings()
        cache = self._encoded_prompt_cache
        if cache is not None and cache[0] == prompt_text:
            return cache[1]
        embeddings = self._encode_prompt_embeddings(prompt_text, reporter)
        self._encoded_prompt_cache = (prompt_text, embeddings)
        return embeddings

    # ------------------------------------------------------------------ infer
    def infer(self, image_u8=None, mask_u8=None, prompt='', **kwargs):
        """Inpainting T27 1024x1024: VAE enc -> UNet 9ch multi-step CFG -> VAE dec (stadi isolati)."""
        from PIL import Image

        if image_u8 is None:
            raise ValueError('SdxlInpaintingEngine richiede image_u8 (nessuna generazione da zero).')
        reporter = kwargs.get('reporter')
        resolved = self._resolve_options(prompt, kwargs.get('engine_options'))
        prompt_text = resolved['prompt']
        steps = resolved['steps']
        guidance = resolved['guidance']
        strength = resolved['strength']
        seed = resolved['seed']
        self.last_used_seed = int(seed)

        img = np.asarray(image_u8)
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        if img.ndim == 3 and img.shape[2] > 3:
            img = img[..., :3]
        if img.dtype != np.uint8:
            img = np.clip(np.rint(img.astype(np.float32)), 0, 255).astype(np.uint8)
        mask = np.asarray(mask_u8) if mask_u8 is not None else np.full(img.shape[:2], 255, dtype=np.uint8)
        if mask.ndim == 3:
            mask = mask[..., 0]
        if mask.dtype != np.uint8:
            mask = np.clip(np.rint(mask.astype(np.float32)), 0, 255).astype(np.uint8)
        if (img.shape[1], img.shape[0]) != NATIVE_SIZE:
            img = np.array(Image.fromarray(img).resize(NATIVE_SIZE, Image.LANCZOS))
        if (mask.shape[1], mask.shape[0]) != NATIVE_SIZE:
            mask = np.array(Image.fromarray(mask).resize(NATIVE_SIZE, Image.NEAREST))
        img = np.ascontiguousarray(img)
        mask = np.ascontiguousarray(mask)

        t0 = time.monotonic()
        self._report(reporter, phase='inference', stage='sdxl_text_emb', label='Preparing prompt embeddings...',
                     step=1, total_steps=TOTAL_STEPS_UI)
        embeddings = self._get_prompt_embeddings(prompt_text, reporter)
        self._record_timing(reporter, 'sdxl_text_emb', time.monotonic() - t0)

        # Stadio VAE encoder (processo figlio dedicato): z_img (sorgente) + z_masked (GRAY_FILL 0.5).
        t0 = time.monotonic()
        self._report(reporter, phase='inference', stage='sdxl_vae_enc', label='Encoding image (VAE)...',
                     step=2, total_steps=TOTAL_STEPS_UI)
        vae_res = self._stage_runner.run(
            'sdxl_vae_encoder',
            inputs={'image': img, 'mask': mask},
            params={'model_path': self._vae_encoder_path, **self._stage_params(reporter)},
        )
        self._apply_stage_ort_info(reporter, vae_res)
        image_latent = vae_res['outputs']['image_latent']
        masked_latent = vae_res['outputs']['masked_image_latent']
        self._record_timing(reporter, 'sdxl_vae_enc', time.monotonic() - t0)

        # mask_lat T27: maschera 1024 -> 128 con PIL.Image.BOX, soglia binaria > 0, [1,1,128,128] fp16.
        mask_lat_u8 = np.array(Image.fromarray(mask).resize((LATENT_SIZE[0], LATENT_SIZE[1]), Image.BOX))
        mask_lat = (mask_lat_u8 > 0).astype(np.float16)[None, None]
        mask_lat = np.ascontiguousarray(mask_lat)

        # Stadio UNet (processo figlio dedicato): 19 step, CFG reale (2 chiamate batch 1 per step).
        t0 = time.monotonic()
        self._report(reporter, phase='inference', stage='sdxl_unet',
                     label=f'Running SDXL UNet ({steps} steps, CFG {guidance:.1f})...',
                     step=UNET_STEP_INDEX_UI, total_steps=TOTAL_STEPS_UI)
        unet_res = self._stage_runner.run(
            'sdxl_unet',
            inputs={
                'image_latent': image_latent.astype(np.float32),
                'masked_image_latent': masked_latent.astype(np.float32),
                'mask_lat': mask_lat,
                'pos_hidden': embeddings['pos_hidden'],
                'pos_pooled': embeddings['pos_pooled'],
                'neg_hidden': embeddings['neg_hidden'],
                'neg_pooled': embeddings['neg_pooled'],
            },
            params={'model_path': self._unet_path, 'steps': steps, 'guidance': guidance,
                    'strength': strength, 'seed': seed, **self._stage_params(reporter)},
        )
        self._apply_stage_ort_info(reporter, unet_res)
        final_latent = unet_res['outputs']['latent']
        self._record_timing(reporter, 'sdxl_unet', time.monotonic() - t0)

        # Stadio VAE decoder (processo figlio dedicato): latente -> uint8 RGB.
        t0 = time.monotonic()
        self._report(reporter, phase='inference', stage='sdxl_vae_dec', label='Decoding patch (VAE)...',
                     step=6, total_steps=TOTAL_STEPS_UI)
        dec_res = self._stage_runner.run(
            'sdxl_vae_decoder',
            inputs={'latent': final_latent.astype(np.float32)},
            params={'model_path': self._vae_decoder_path, **self._stage_params(reporter)},
        )
        self._apply_stage_ort_info(reporter, dec_res)
        out_u8 = dec_res['outputs']['image']
        self._record_timing(reporter, 'sdxl_vae_dec', time.monotonic() - t0)

        if out_u8.ndim != 3 or out_u8.shape[2] < 3:
            raise RuntimeError(f'Output VAE decoder inatteso: shape {out_u8.shape}')
        out_u8 = np.ascontiguousarray(out_u8[..., :3].astype(np.uint8))
        prompt_label = '<default T27>' if not prompt_text.strip() else repr(prompt_text[:120])
        print(f'[SDXL] {SDXL_INPAINT_LABEL} {out_u8.shape[1]}x{out_u8.shape[0]} steps={steps} '
              f'guidance={guidance:.2f} strength={strength:.3f} seed={seed} prompt={prompt_label}',
              file=sys.stderr, flush=True)
        return out_u8

    def infer_tiles(self, tiles_u8, masks_u8=None, prompt='', phase='finishing',
                    tile_label='Refining HD details', seeds=None, update_last_seed=False, **kwargs):
        """Rifinitura a tasselli 1024x1024 con UNA sessione ONNX per stadio (batch 1 per tassello).

        Tutti i tasselli sono forzati a 1024x1024 e processati uno alla volta dentro lo stesso
        processo figlio di stadio: il picco VRAM resta quello del caso singolo e i pesi vengono
        caricati una sola volta per tutto il gruppo. Gli embedding del prompt sono calcolati o
        caricati una sola volta e il seed di ogni tassello deriva deterministicamente da quello
        del job (seed base + indice tassello) oppure dalla sequenza `seeds`.

        Args:
            tiles_u8: sequenza (lista o array N,H,W,C) di tasselli uint8.
            masks_u8: sequenza di maschere uint8 N,H,W (None = tassello intero).
            prompt (str): prompt testuale (riusato per tutti i tasselli).
            phase (str): fase di progresso (es. 'inference'/'finishing').
            tile_label (str): etichetta dei tasselli per reporter e stadio UNet.
            seeds (sequence | None): seed per-tassello espliciti (lunghezza N).
            update_last_seed (bool): se True aggiorna self.last_used_seed.
            **kwargs: reporter e engine_options (steps, strength, guidance, seed, ...).

        Returns:
            list[np.ndarray]: tasselli uint8 HxWx3 nell'ordine di ingresso.
        """
        from PIL import Image

        reporter = kwargs.get('reporter')
        resolved = self._resolve_options(prompt, kwargs.get('engine_options'))
        prompt_text = resolved['prompt']
        steps = resolved['steps']
        guidance = resolved['guidance']
        strength = resolved['strength']
        seed = resolved['seed']
        if update_last_seed:
            self.last_used_seed = int(seed)

        if isinstance(tiles_u8, np.ndarray) and tiles_u8.ndim == 4:
            tile_list = [tiles_u8[i] for i in range(tiles_u8.shape[0])]
        else:
            tile_list = list(tiles_u8)
        if not tile_list:
            return []
        if masks_u8 is None:
            mask_list = [None] * len(tile_list)
        elif isinstance(masks_u8, np.ndarray) and masks_u8.ndim == 3:
            mask_list = [masks_u8[i] for i in range(masks_u8.shape[0])]
        else:
            mask_list = list(masks_u8)
        if len(mask_list) != len(tile_list):
            raise ValueError(f'tiles_u8 ({len(tile_list)}) e masks_u8 ({len(mask_list)}) hanno lunghezze diverse')

        imgs = []
        masks = []
        for tile, mask in zip(tile_list, mask_list):
            img = np.asarray(tile)
            if img.ndim == 2:
                img = np.repeat(img[..., None], 3, axis=2)
            if img.ndim == 3 and img.shape[2] > 3:
                img = img[..., :3]
            if img.dtype != np.uint8:
                img = np.clip(np.rint(img.astype(np.float32)), 0, 255).astype(np.uint8)
            if (img.shape[1], img.shape[0]) != NATIVE_SIZE:
                img = np.array(Image.fromarray(img).resize(NATIVE_SIZE, Image.LANCZOS))
            if mask is None:
                m = np.full(NATIVE_SIZE[::-1], 255, dtype=np.uint8)
            else:
                m = np.asarray(mask)
                if m.ndim == 3:
                    m = m[..., 0]
                if m.dtype != np.uint8:
                    m = np.clip(np.rint(m.astype(np.float32)), 0, 255).astype(np.uint8)
                if (m.shape[1], m.shape[0]) != NATIVE_SIZE:
                    m = np.array(Image.fromarray(m).resize(NATIVE_SIZE, Image.NEAREST))
            imgs.append(np.ascontiguousarray(img))
            masks.append(np.ascontiguousarray(m))
        n = len(imgs)
        tiles_np = np.ascontiguousarray(np.stack(imgs, axis=0))
        masks_np = np.ascontiguousarray(np.stack(masks, axis=0))

        t0 = time.monotonic()
        self._report(reporter, phase=phase, stage='sdxl_text_emb',
                     label=f'{tile_label}: preparing prompt embeddings...',
                     step=1, total_steps=TOTAL_STEPS_UI)
        embeddings = self._get_prompt_embeddings(prompt_text, reporter)
        self._record_timing(reporter, 'sdxl_text_emb', time.monotonic() - t0)

        t0 = time.monotonic()
        self._report(reporter, phase=phase, stage='sdxl_vae_enc',
                     label=f'{tile_label}: encoding {n} tiles (VAE)...',
                     step=2, total_steps=TOTAL_STEPS_UI)
        vae_res = self._stage_runner.run(
            'sdxl_vae_encoder',
            inputs={'image': tiles_np, 'mask': masks_np},
            params={'model_path': self._vae_encoder_path, **self._stage_params(reporter)},
        )
        self._apply_stage_ort_info(reporter, vae_res)
        image_latent = vae_res['outputs']['image_latent']
        masked_latent = vae_res['outputs']['masked_image_latent']
        self._record_timing(reporter, 'sdxl_vae_enc', time.monotonic() - t0)

        mask_lats = []
        for mask in masks:
            mask_lat_u8 = np.array(Image.fromarray(mask).resize(LATENT_SIZE, Image.BOX))
            mask_lats.append((mask_lat_u8 > 0).astype(np.float16)[None, :, :])
        mask_lat = np.ascontiguousarray(np.stack(mask_lats, axis=0))
        if seeds is not None:
            tile_seeds = [int(s) for s in seeds]
            if len(tile_seeds) != n:
                raise ValueError(f'seeds ({len(tile_seeds)}) e tasselli ({n}) hanno lunghezze diverse')
        else:
            tile_seeds = [((int(seed) + i) % 2147483647) or 1 for i in range(n)]

        t0 = time.monotonic()
        self._report(reporter, phase=phase, stage='sdxl_unet',
                     label=f'{tile_label} ({n} tiles, {steps} steps, CFG {guidance:.1f})...',
                     step=UNET_STEP_INDEX_UI, total_steps=TOTAL_STEPS_UI)
        unet_res = self._stage_runner.run(
            'sdxl_unet',
            inputs={
                'image_latent': image_latent.astype(np.float32),
                'masked_image_latent': masked_latent.astype(np.float32),
                'mask_lat': mask_lat,
                'pos_hidden': embeddings['pos_hidden'],
                'pos_pooled': embeddings['pos_pooled'],
                'neg_hidden': embeddings['neg_hidden'],
                'neg_pooled': embeddings['neg_pooled'],
            },
            params={'model_path': self._unet_path, 'steps': steps, 'guidance': guidance,
                    'strength': strength, 'seed': seed, 'seeds': tile_seeds, 'tile_count': n,
                    'tile_label': tile_label, 'phase': phase,
                    **self._stage_params(reporter)},
        )
        self._apply_stage_ort_info(reporter, unet_res)
        final_latent = unet_res['outputs']['latent']
        self._record_timing(reporter, 'sdxl_unet', time.monotonic() - t0)

        t0 = time.monotonic()
        self._report(reporter, phase=phase, stage='sdxl_vae_dec',
                     label=f'{tile_label}: decoding {n} tiles (VAE)...',
                     step=6, total_steps=TOTAL_STEPS_UI)
        dec_res = self._stage_runner.run(
            'sdxl_vae_decoder',
            inputs={'latent': final_latent.astype(np.float32)},
            params={'model_path': self._vae_decoder_path, 'batch_tiles': True, 'tile_count': n,
                    **self._stage_params(reporter)},
        )
        self._apply_stage_ort_info(reporter, dec_res)
        out = dec_res['outputs']['image']
        self._record_timing(reporter, 'sdxl_vae_dec', time.monotonic() - t0)
        out_tiles = [out] if out.ndim == 3 else [out[i] for i in range(out.shape[0])]
        if len(out_tiles) != n:
            raise RuntimeError(f'Output VAE decoder tasselli inatteso: {len(out_tiles)} invece di {n}')
        result = []
        for tile in out_tiles:
            if tile.ndim != 3 or tile.shape[2] < 3:
                raise RuntimeError(f'Output VAE decoder inatteso: shape {tile.shape}')
            result.append(np.ascontiguousarray(tile[..., :3].astype(np.uint8)))
        prompt_label = '<default T27>' if not prompt_text.strip() else repr(prompt_text[:120])
        print(f'[SDXL] {tile_label} tiles={n} steps={steps} guidance={guidance:.2f} strength={strength:.3f} '
              f'seed={seed} prompt={prompt_label}', file=sys.stderr, flush=True)
        return result
