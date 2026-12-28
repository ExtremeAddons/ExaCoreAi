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


_TREE_DESC = 'OsorSdxlEngine (BaseAIEngine): inference multi-pass SDXL inpaint ONNX a risoluzione rettangolare dinamica (VAE enc/dec + UNet + prompt safetensors).'
import gc
import json
import os
import sys
import time
import numpy as np
from image_pipeline.base_engine import BaseAIEngine
from ort_session import create_ort_session, resolve_ort_cache_dir, run_oom_safe

_SAFETENSORS_DTYPES = {
    'F16': np.float16,
    'F32': np.float32,
    'BF16': np.uint16,
    'I64': np.int64,
    'I32': np.int32,
}

_ORT_TYPE_TO_NP = {
    'tensor(float16)': np.float16,
    'tensor(float)': np.float32,
    'tensor(double)': np.float64,
    'tensor(int64)': np.int64,
    'tensor(int32)': np.int32,
}


def _load_safetensors_dict(path: str) -> dict:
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
            dtype_str = meta['dtype']
            if dtype_str not in _SAFETENSORS_DTYPES:
                raise ValueError(f"Dtype safetensors non supportato: {dtype_str} per chiave '{key}'")
            np_dtype = _SAFETENSORS_DTYPES[dtype_str]
            start, end = int(meta['data_offsets'][0]), int(meta['data_offsets'][1])
            fp.seek(data_offset + start)
            raw = fp.read(end - start)
            tensors[key] = np.frombuffer(raw, dtype=np_dtype).reshape(meta['shape']).copy()
        return tensors


def _cast_to_ort_input(arr: np.ndarray, ort_input) -> np.ndarray:
    target_dtype = _ORT_TYPE_TO_NP.get(ort_input.type, np.float32)
    return np.ascontiguousarray(arr.astype(target_dtype))


def _ddpm_noise_ratios(timestep, num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012):
    """Rapporti DDPM (scaled_linear) di SDXL-Inpainting 0.1 per il timestep OSOR one-step.

    Restituisce (sqrt_alpha_prod, sqrt_one_minus_alpha_prod), gli stessi valori usati da
    add_noise() e step() del DDPMScheduler di diffusers per il timestep indicato.
    """
    betas = np.linspace(beta_start ** 0.5, beta_end ** 0.5, num_train_timesteps, dtype=np.float64) ** 2
    alphas_cumprod = np.cumprod(1.0 - betas)
    alpha_prod = float(alphas_cumprod[int(timestep)])
    return float(np.sqrt(alpha_prod)), float(np.sqrt(1.0 - alpha_prod))


class OsorSdxlEngine(BaseAIEngine):
    REQUIRED_FILES = ('vae_encoder.onnx', 'unet.onnx', 'vae_decoder.onnx', 'osor-prompt.safetensors')

    # Sessione UNet shared tra le inference di uno stesso job (default di classe: funziona
    # anche su istanze costruite via __new__, es. unit test); azzerata da release_models().
    _unet_session_cache = None
    # Risoluzione reale di addestramento/inferenza di OSOR SDXL Inpainting Phase II;
    # sovrascrivibile via 'native_size' in model_manifest.json
    DEFAULT_NATIVE_SIZE = (512, 512)
    # Il motore accetta crop rettangolari: la risoluzione di inferenza è derivata
    # dall'area target e dall'aspect ratio del crop (resolve_infer_size)
    supports_rectangular = True
    dilate_mask_for_feather = False
    PREFERRED_PROVIDERS = [
        'CUDAExecutionProvider',
        'DmlExecutionProvider',
        'ROCMExecutionProvider',
        'CoreMLExecutionProvider',
        'CPUExecutionProvider',
    ]

    @classmethod
    def can_handle(cls, model_path: str) -> bool:
        target_dir = model_path if os.path.isdir(model_path) else os.path.dirname(model_path)
        if not os.path.isdir(target_dir):
            return False
        return all(os.path.isfile(os.path.join(target_dir, f)) for f in cls.REQUIRED_FILES)

    def __init__(self, model_dir: str, provider=None, config=None):
        self.model_dir = model_dir if os.path.isdir(model_dir) else os.path.dirname(model_dir)
        self.config = config or {}

        missing = [f for f in self.REQUIRED_FILES if not os.path.isfile(os.path.join(self.model_dir, f))]
        if missing:
            raise FileNotFoundError(f'Modello OSOR SDXL incompleto in {self.model_dir}: mancano {missing}')

        native_cfg = self.config.get('native_size')
        if isinstance(native_cfg, (list, tuple)) and len(native_cfg) == 2:
            self._native_size = (int(native_cfg[0]), int(native_cfg[1]))
        else:
            self._native_size = self.DEFAULT_NATIVE_SIZE

        self._passes = max(1, int(self.config.get('passes', 1)))
        self._min_side = max(512, int(self.config.get('min_side', 512)))
        self._max_side = max(self._min_side, int(self.config.get('max_side', 1024)))
        self._timestep_val = int(self.config.get('timestep', 400))
        self._sqrt_alpha_prod, self._sqrt_one_minus_alpha_prod = _ddpm_noise_ratios(self._timestep_val)

        self._provider = provider
        self._cache_dir = resolve_ort_cache_dir(self.model_dir)
        # I tre modelli ONNX NON vengono aperti qui: infer() li carica in sequenza
        # liberando la VRAM tra uno stadio e l'altro (mai 3 sessioni aperte insieme)
        self._encoder_path = os.path.join(self.model_dir, 'vae_encoder.onnx')
        self._unet_path = os.path.join(self.model_dir, 'unet.onnx')
        self._decoder_path = os.path.join(self.model_dir, 'vae_decoder.onnx')
        self._prompt_tensors = _load_safetensors_dict(os.path.join(self.model_dir, 'osor-prompt.safetensors'))

        # Mappa alpha predetta dall'ultima inferenza (OSOR Phase II), None se assente
        self.last_pred_alpha = None
        # Seed effettivamente usato dall'ultima inference (deterministico per il rebuild),
        # None finché infer() non ha risolto/generato il seed del job corrente.
        self.last_used_seed = None
        # Sessione UNet tenuta in vita tra le inference di uno stesso job multi-regione
        # (così il modello grande è caricato 1 volta sola); azzerata da release_models().
        self._unet_session_cache = None

    @staticmethod
    def _pick_input(names, keywords, required=True):
        lowered = {n.lower(): n for n in names}
        for kw in keywords:
            if kw in lowered:
                return lowered[kw]
        for kw in keywords:
            for low, orig in lowered.items():
                if kw in low:
                    return orig
        if required:
            raise RuntimeError(f'Nessun input UNet compatibile con {keywords}; input disponibili: {names}')
        return None

    def _pick_prompt_tensor(self, keywords):
        lowered = {k.lower(): v for k, v in self._prompt_tensors.items()}
        for kw in keywords:
            if kw in lowered:
                return lowered[kw]
        for kw in keywords:
            for low, val in lowered.items():
                if kw in low:
                    return val
        return None

    @property
    def native_size(self):
        return self._native_size

    def release_models(self):
        """Rilascia la sessione UNet tenuta in cache tra le inference del job multi-regione.

        I VAE encoder/decoder sono già per-stadio (aperti e chiusi dentro ogni infer):
        qui si libera l'unico peso tenuto resident fra una regione e l'altra.
        """
        if self._unet_session_cache is not None:
            self._unet_session_cache = None
            gc.collect()

    @staticmethod
    def _align_64(val: float, min_v: int, max_v: int) -> int:
        clamped = max(float(min_v), min(float(max_v), float(val)))
        aligned = int(round(clamped / 64.0)) * 64
        return max(min_v, min(max_v, aligned))

    def resolve_infer_size(self, crop_wh, engine_options=None) -> tuple[int, int]:
        """Risoluzione rettangolare dinamica; engine_options override min/max side (locali, mai mutati sull'istanza)."""
        opts = dict(engine_options or {})
        min_side = max(512, int(opts.get('min_side', self._min_side)))
        max_side = max(min_side, int(opts.get('max_side', self._max_side)))
        cw = max(1, int(crop_wh[0]))
        ch = max(1, int(crop_wh[1]))
        aspect = max(0.5, min(2.0, float(cw) / float(ch)))
        # Parte dal lato lungo (max_side): crop quadrato 1:1 -> 1024x1024, crop 2:1 -> 1024x512.
        if aspect >= 1.0:
            raw_w = float(max_side)
            raw_h = raw_w / aspect
        else:
            raw_h = float(max_side)
            raw_w = raw_h * aspect
        tw = self._align_64(raw_w, min_side, max_side)
        th = self._align_64(raw_h, min_side, max_side)
        return (tw, th)

    def _mark_cpu_fallback(self, info, timing_key, reporter):
        """Sticky CPU: on the first ORT runtime OOM every later stage of the job
        (encoder/UNet/decoder and, via self._provider, any future session) uses the CPU."""
        self._provider = 'CPUExecutionProvider'
        if isinstance(info, dict):
            info['is_cpu_fallback'] = True
            info['fallback_reason'] = 'ORT runtime OOM -> CPU (sticky per job)'
        self._publish_ort_info(reporter, info, timing_key)

    @staticmethod
    def _publish_ort_info(reporter, info, timing_key):
        """Pubblica device/provider/fallback del caricamento ORT nel reporter (se presente)."""
        if reporter is None or not isinstance(info, dict) or not info:
            return
        try:
            reporter.publish_ort_info(info)
            reporter.record_timing(timing_key, info.get('load_seconds') or 0.0)
        except Exception:
            pass

    def infer(self, image_u8=None, mask_u8=None, prompt='', **kwargs):
        from PIL import Image

        self.last_pred_alpha = None
        self.last_used_seed = None
        reporter = kwargs.get('reporter')

        # Parametri manuali (override provvisorio): risolti in variabili LOCALI,
        # nessun attributo di istanza viene mutato.
        opts = dict(kwargs.get('engine_options') or {})
        min_side = max(512, int(opts.get('min_side', self._min_side)))
        max_side = max(min_side, int(opts.get('max_side', self._max_side)))
        passes = max(1, int(opts.get('passes', self._passes)))
        timestep_val = int(opts.get('timestep', self._timestep_val))
        seed_opt = opts.get('seed')
        if seed_opt is None:
            seed_opt = self.config.get('seed')
        mask_cond_mode = str(opts.get('mask_cond_mode', 'ORIGINAL')).upper()
        alpha_mode = str(opts.get('alpha_mode', 'MAX_ALPHA_MASK')).upper()
        mask_resize = str(opts.get('mask_resize', 'CONSERVATIVE')).upper()
        sqrt_alpha_prod, sqrt_one_minus_alpha_prod = _ddpm_noise_ratios(timestep_val)

        # Risoluzione rettangolare dinamica dalle dimensioni effettive del crop
        if image_u8 is not None:
            in_h, in_w = int(image_u8.shape[0]), int(image_u8.shape[1])
            w = self._align_64(in_w, min_side, max_side)
            h = self._align_64(in_h, min_side, max_side)
            if (in_w, in_h) != (w, h):
                img = np.array(Image.fromarray(image_u8).resize((w, h), Image.LANCZOS)).astype(np.float32) / 255.0
            else:
                img = image_u8.astype(np.float32) / 255.0

            # Condizionamento della regione mascherata (prima di normalizzazione e VAE encoder)
            if mask_u8 is not None and mask_cond_mode in ('MEAN_BORDER', 'GRAY_FILL'):
                mask_px = np.array(Image.fromarray(mask_u8).resize((w, h), Image.NEAREST))
                masked = mask_px > 127
                if bool(masked.any()):
                    img = img.copy()
                    if mask_cond_mode == 'MEAN_BORDER':
                        unmasked = ~masked
                        if bool(unmasked.any()):
                            fill = np.mean(img[unmasked], axis=0)
                        else:
                            fill = np.full(img.shape[-1], 0.5, dtype=np.float32)
                        img[masked] = fill
                    else:  # GRAY_FILL: neutro 0.5 in [0..1] (= 128 uint8 = 0.0 in [-1..1])
                        img[masked] = 0.5
            img_norm = (img - 0.5) * 2.0
            img_nchw = np.transpose(img_norm, (2, 0, 1))[None]
        else:
            w, h = self._native_size
            img_nchw = np.zeros((1, 3, h, w), dtype=np.float32)

        # Stadio 1/3: VAE encoder (sessione aperta solo per questo stadio)
        if reporter is not None:
            reporter.update(phase='inference', stage='vae_enc_load', label='Loading VAE Encoder...', step=2, total_steps=7)
        enc_info = {}
        enc_sess = create_ort_session(self._encoder_path, provider=self._provider, cache_dir=self._cache_dir, info_out=enc_info)
        self._publish_ort_info(reporter, enc_info, 'vae_enc_load')
        if reporter is not None:
            reporter.update(phase='inference', stage='vae_enc_run', label='Encoding image (VAE)...')
        _t0 = time.monotonic()
        enc_in = enc_sess.get_inputs()[0]
        enc_outs, enc_sess, fb = run_oom_safe(
            self._encoder_path, enc_sess, {enc_in.name: _cast_to_ort_input(img_nchw, enc_in)})
        if fb:
            self._mark_cpu_fallback(enc_info, 'vae_enc_load', reporter)
        z_lq = enc_outs[0].astype(np.float32)
        if reporter is not None:
            reporter.record_timing('vae_enc_run', time.monotonic() - _t0)
        del enc_sess
        gc.collect()
        # Il fattore di scala SDXL 0.13025 è già integrato nei grafi ONNX
        # vae_encoder.onnx/vae_decoder.onnx (z_lq.std atteso ~0.8..1.2):
        # nessuna moltiplicazione/divisione manuale del latente.

        if mask_u8 is not None:
            if mask_resize == 'CONSERVATIVE':
                # BOX > 0.0: nessuna erosione del bordo (massima copertura)
                mask_lat_u8 = np.array(
                    Image.fromarray(mask_u8).resize((w // 8, h // 8), Image.BOX)
                ).astype(np.float32) / 255.0
                mask_lat = (mask_lat_u8 > 0.0).astype(np.float32)[None, None]
            else:
                mask_lat_u8 = np.array(
                    Image.fromarray(mask_u8).resize((w // 8, h // 8), Image.BILINEAR)
                ).astype(np.float32) / 255.0
                mask_lat = (mask_lat_u8 > 0.5).astype(np.float32)[None, None]
        else:
            mask_lat = np.zeros((1, 1, h // 8, w // 8), dtype=np.float32)

        # Maschere estese (>20% dei pixel attivi): doppio pass automatico contro il
        # ghosting, solo se 'passes' non è stato forzato esplicitamente.
        if 'passes' not in opts and float(mask_lat.mean()) > 0.20:
            passes = 2

        # OSOR multi-pass: a ogni passaggio l'UNet riceve il latente NOISY
        # z = add_noise(z_cur, noise, t=model_t); il terzo canale è z_cur (pulito).
        if isinstance(seed_opt, int) and seed_opt > 0:
            used_seed = seed_opt
        else:
            # Seed esplicito e riproducibile: generato qui e pubblicato su
            # self.last_used_seed perché il chiamante lo registri nel job
            # (riuso deterministico per il rebuild a risoluzione diversa).
            used_seed = int(np.random.default_rng().integers(1, 2147483647))
        self.last_used_seed = used_seed
        rng = np.random.default_rng(used_seed)

        z_orig = z_lq
        z_cur = z_lq
        alpha_total = np.zeros_like(mask_lat, dtype=np.float32)
        has_alpha_ch = False

        # Stadio 2/3: UNet (caricato 1 volta sola per job: la sessione è cacheata e
        # riusata tra le inference delle varie regioni; i VAE restano per-stadio)
        if reporter is not None:
            reporter.update(phase='inference', stage='unet_load', label='Loading UNet SDXL...', step=3, total_steps=7)
        unet_info = None
        if self._unet_session_cache is not None:
            unet_sess = self._unet_session_cache
        else:
            unet_info = {}
            unet_sess = create_ort_session(self._unet_path, provider=self._provider, cache_dir=self._cache_dir, info_out=unet_info)
            self._publish_ort_info(reporter, unet_info, 'unet_load')
            self._unet_session_cache = unet_sess
        unet_inputs_by_name = {inp.name: inp for inp in unet_sess.get_inputs()}
        unet_names = list(unet_inputs_by_name.keys())
        in_sample = self._pick_input(unet_names, ('sample', 'latent', 'hidden', 'x'))
        in_timestep = self._pick_input(unet_names, ('timestep', 't_emb', 't'))
        in_encoder_hidden = self._pick_input(
            unet_names, ('encoder_hidden_states', 'prompt', 'context', 'caption'), required=False
        )
        in_text_embeds = self._pick_input(
            unet_names, ('text_embeds', 'pooled', 'add_text_embeds'), required=False
        )
        in_time_ids = self._pick_input(
            unet_names, ('time_ids', 'add_time_ids'), required=False
        )

        # Input fissi per tutti i passaggi; l'input sample viene ricalcolato a ogni pass.
        unet_inputs = {
            in_timestep: _cast_to_ort_input(
                np.array([timestep_val], dtype=np.int64),
                unet_inputs_by_name[in_timestep],
            ),
        }

        if in_encoder_hidden is not None:
            prompt_emb = self._pick_prompt_tensor(('prompt_embeds', 'encoder_hidden_states', 'prompt'))
            if prompt_emb is None:
                raise RuntimeError(f"Tensore prompt_embeds non trovato in osor-prompt.safetensors. Chiavi: {list(self._prompt_tensors.keys())}")
            unet_inputs[in_encoder_hidden] = _cast_to_ort_input(
                prompt_emb, unet_inputs_by_name[in_encoder_hidden]
            )

        if in_text_embeds is not None:
            pooled_emb = self._pick_prompt_tensor(('pooled_prompt_embeds', 'text_embeds', 'pooled'))
            if pooled_emb is None:
                raise RuntimeError(f"Tensore pooled_prompt_embeds non trovato in osor-prompt.safetensors. Chiavi: {list(self._prompt_tensors.keys())}")
            unet_inputs[in_text_embeds] = _cast_to_ort_input(
                pooled_emb, unet_inputs_by_name[in_text_embeds]
            )

        if in_time_ids is not None:
            time_ids = np.array([[h, w, 0, 0, h, w]], dtype=np.float32)
            unet_inputs[in_time_ids] = _cast_to_ort_input(
                time_ids, unet_inputs_by_name[in_time_ids]
            )

        # Output UNet OSOR: [eps(4)] + opzionalmente alpha head (1 canale, Phase II).
        # Multi-pass: a ogni iterazione si re-noisa il latente corrente e si rinfra la
        # predizione verso z_orig; l'alpha totale è il massimo cumulativo dei blend.
        _t0 = time.monotonic()
        for pass_idx in range(passes):
            if reporter is not None:
                pass_label = f'Running UNet SDXL ({w}x{h}) pass {pass_idx + 1}/{passes}...'
                # Percent esplicita: avanza fluidamente tra il confine step 4/7 e 5/7.
                pass_percent = round(100.0 * (4 + (pass_idx + 1) / max(1, passes)) / 7)
                reporter.update(phase='inference', stage='unet_run', label=pass_label,
                                step=4, total_steps=7, percent=min(99, pass_percent))
            if rng is not None:
                noise = rng.standard_normal(z_cur.shape).astype(np.float32)
            else:
                noise = np.random.randn(*z_cur.shape).astype(np.float32)
            z = sqrt_alpha_prod * z_cur + sqrt_one_minus_alpha_prod * noise
            if mask_cond_mode == 'NOISE_Z':
                # Dentro la maschera il latente è puro rumore (nessun condizionamento immagine)
                z = np.where(mask_lat > 0.5, noise, z)
            sample_in = np.concatenate([z, mask_lat, z_cur], axis=1)
            unet_inputs[in_sample] = _cast_to_ort_input(sample_in, unet_inputs_by_name[in_sample])

            unet_outs, unet_sess, fb = run_oom_safe(self._unet_path, unet_sess, unet_inputs)
            if fb:
                # The recreated CPU session replaces the GPU one both locally (subsequent
                # passes) and in the job cache (subsequent regions).
                self._unet_session_cache = unet_sess
                self._mark_cpu_fallback(unet_info, 'unet_run', reporter)
            unet_out = unet_outs[0].astype(np.float32)
            eps = unet_out[:, :4, :, :]

            # Denoise one-step: pred_original_sample = (z - sqrt(1-alpha_prod) * eps) / sqrt(alpha_prod).
            z0_pred = (z - sqrt_one_minus_alpha_prod * eps) / sqrt_alpha_prod
            if unet_out.shape[1] >= 5:
                has_alpha_ch = True
                alpha_logits = np.clip(unet_out[:, 4:5, :, :], -30.0, 30.0)
                alpha_lat = 1.0 / (1.0 + np.exp(-alpha_logits))
                if alpha_mode == 'RAW_Z0':
                    z_cur = z0_pred
                elif alpha_mode == 'HARD_MASK':
                    z_cur = mask_lat * z0_pred + (1.0 - mask_lat) * z_orig
                elif alpha_mode == 'ALPHA_ONLY':
                    z_cur = alpha_lat * z0_pred + (1.0 - alpha_lat) * z_orig
                else:  # MAX_ALPHA_MASK (default OSOR)
                    alpha_blend = np.maximum(alpha_lat, mask_lat)
                    z_cur = alpha_blend * z0_pred + (1.0 - alpha_blend) * z_orig
                alpha_total = np.maximum(alpha_total, alpha_lat)
            else:
                z_cur = z0_pred

        if reporter is not None:
            reporter.record_timing('unet_run', time.monotonic() - _t0)
        # La sessione UNet NON viene chiusa qui: resta in cache (_unet_session_cache) per
        # essere riusata dalle inference delle altre regioni dello stesso job; la libera
        # release_models(), invocato dall'orchestratore al confine infer->finish.

        # Log unico dei parametri effettivamente usati in questa inference (diagnostica)
        inside = mask_lat[0, 0] > 0.5
        alpha_stats = ''
        if has_alpha_ch:
            a_all = alpha_total[0, 0]
            if bool(inside.any()):
                a_in = a_all[inside]
                a_out = a_all[~inside]
                alpha_stats = (f" alpha_in(min={a_in.min():.3f} mean={a_in.mean():.3f} max={a_in.max():.3f}) "
                               f"alpha_out(mean={float(a_out.mean()):.3f})")
        seed_desc = str(used_seed)
        print(
            f"[OSOR] {w}x{h} t={timestep_val} passes={passes} seed={seed_desc} "
            f"mask_cond={mask_cond_mode} alpha={alpha_mode} mask_resize={mask_resize} "
            f"z_lq.std={float(z_lq.std()):.4f}{alpha_stats}",
            file=sys.stderr,
        )

        z_out = z_cur
        if has_alpha_ch:
            self.last_pred_alpha = alpha_total[0, 0].astype(np.float32)

        # Stadio 3/3: VAE decoder (sessione aperta solo per questo stadio)
        if reporter is not None:
            reporter.update(phase='inference', stage='vae_dec_load', label='Loading VAE Decoder...', step=5, total_steps=7)
        dec_info = {}
        dec_sess = create_ort_session(self._decoder_path, provider=self._provider, cache_dir=self._cache_dir, info_out=dec_info)
        self._publish_ort_info(reporter, dec_info, 'vae_dec_load')
        if reporter is not None:
            reporter.update(phase='inference', stage='vae_dec_run', label='Decoding patch (VAE)...', step=6, total_steps=7)
        _t0 = time.monotonic()
        dec_in = dec_sess.get_inputs()[0]
        dec_outs, dec_sess, fb = run_oom_safe(
            self._decoder_path, dec_sess, {dec_in.name: _cast_to_ort_input(z_out, dec_in)})
        if fb:
            self._mark_cpu_fallback(dec_info, 'vae_dec_load', reporter)
        img_out = dec_outs[0].astype(np.float32)
        if reporter is not None:
            reporter.record_timing('vae_dec_run', time.monotonic() - _t0)
        del dec_sess
        gc.collect()
        if img_out.ndim == 4:
            img_out = np.transpose(img_out[0], (1, 2, 0))
        img_out = np.clip((img_out + 1.0) * 127.5, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img_out)
