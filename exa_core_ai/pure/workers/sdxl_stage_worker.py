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

_TREE_DESC = "sdxl_stage_worker: uno stadio pesante SDXL (text encoder, VAE encoder, UNet, VAE decoder, upscaler) in processo figlio isolato."

"""Worker di stadio isolato per la pipeline SDXL 1.0 Inpainting 0.1 FP16 (T27).

Eseguito come processo figlio da sdxl_stage_runner.StageRunner: carica UNA sessione
ONNX, esegue lo stadio richiesto, pubblica gli output (SharedMemory quando richiesto da
`use_shm`, altrimenti .npy) e termina subito (la VRAM torna al driver all'uscita del
processo). La matematica replica alla lettera gli script di laboratorio validati in
docs/inpaint_lab/.
"""

import gc
import json
import os
import pickle
import sys
import tempfile
import time
import traceback

import numpy as np
import onnxruntime as ort

from ort_session import create_ort_session, is_oom_error, resolve_ort_cache_dir, run_oom_safe
from sdxl_scheduler import DPMpp2MKarrasScheduler, DPMSolverState
from shm_utils import ShmKeeper, read_shm_array, write_shm_array

_OUTPUT_SHM_KEEPER = ShmKeeper()

_ORT_TYPE_TO_NP = {
    'tensor(float16)': np.float16,
    'tensor(float)': np.float32,
    'tensor(double)': np.float64,
    'tensor(int64)': np.int64,
    'tensor(int32)': np.int32,
}

_UNET_ROLES = {
    'sample': ('sample', ('sample', 'latent', 'hidden')),
    'timestep': ('timestep', ('timestep', 't_emb')),
    'encoder_hidden_states': ('encoder_hidden_states', ('encoder_hidden_states', 'prompt', 'context')),
    'text_embeds': ('text_embeds', ('text_embeds', 'pooled')),
    'time_ids': ('time_ids', ('time_ids', 'add_time_ids')),
}


def _cast_input(arr, ort_input):
    """Cast di un array NumPy al dtype dichiarato dall'input ONNX (contiguo)."""
    target = _ORT_TYPE_TO_NP.get(ort_input.type, np.float32)
    return np.ascontiguousarray(np.asarray(arr).astype(target, copy=False))


def _load_input(entry):
    """Carica un input: descrittore SharedMemory (dict) oppure percorso .npy (legacy)."""
    if isinstance(entry, dict) and entry.get('name'):
        return read_shm_array(entry, copy=True)
    return np.load(entry)


def _pick_name(names, exact, substrings):
    """Trova il nome input per match esatto, poi per sottostringa (case-insensitive)."""
    lowered = {n.lower(): n for n in names}
    for key in exact:
        if key in lowered:
            return lowered[key]
    for key in substrings:
        for low, orig in lowered.items():
            if key in low:
                return orig
    return None


def _create_session(model_path, info_out, provider=None, params=None):
    """Apre una sessione ONNX con le opzioni SDXL (VRAM/piattaforma) e chiude il processo a fine stadio."""
    params = params or {}
    cache_dir = resolve_ort_cache_dir(model_path)
    return create_ort_session(
        model_path,
        provider=provider,
        preferred=params.get('preferred_providers'),
        cache_dir=cache_dir,
        info_out=info_out,
        platform_preferred=True,
        disable_mem_pattern=bool(params.get('disable_mem_pattern', False)),
        cudnn_conv_algo='HEURISTIC',
        arena_shrinkage=bool(params.get('arena_shrinkage', False)),
        device_id=int(params.get('device_id') or 0),
        coreml_compute_units=str(params.get('coreml_compute_units') or 'CPUAndGPU'),
    )


def _run_session(model_path, session, feeds, info_out=None):
    """Esegue la sessione con fallback CPU sticky su OOM (restituisce outputs e sessione adottata)."""
    outputs, session_used, fell_back = run_oom_safe(model_path, session, feeds)
    if fell_back:
        print(f'[SDXL stage] OOM a runtime su {os.path.basename(model_path)}: fallback CPU nello stadio.',
              file=sys.stderr, flush=True)
        if isinstance(info_out, dict):
            info_out['is_cpu_fallback'] = True
            info_out['fallback_reason'] = 'ORT runtime OOM -> CPU (sticky per job)'
            info_out['active_provider'] = 'CPUExecutionProvider'
            info_out['active_providers'] = ['CPUExecutionProvider']
    return outputs, session_used


def _stage_provider(params):
    return (params or {}).get('provider') or None


def _make_progress_reporter(params):
    """ProgressReporter figlio (scrive nel progress file del job) oppure None."""
    progress_file = (params or {}).get('progress_file')
    if not progress_file:
        return None
    try:
        from progress_reporter import ProgressReporter
        return ProgressReporter(progress_file, log_path=str((params or {}).get('log_path') or ''))
    except Exception:
        return None


def _publish_ort_info(info_out, params, reporter=None):
    """Pubblica i dati ORT nel progress file del job (non deve mai far fallire lo stadio)."""
    try:
        if reporter is None:
            reporter = _make_progress_reporter(params)
        if reporter is not None and isinstance(info_out, dict) and info_out:
            reporter.publish_ort_info(info_out)
    except Exception:
        pass


def _reporter_update(reporter, **fields):
    if reporter is None:
        return
    try:
        reporter.update(**fields)
    except Exception:
        pass


def _select_hidden_state(outputs, output_metas, hidden_dim):
    """Seleziona l'output hidden state penultimo [1,77,hidden_dim] tra gli output ONNX."""
    best = None
    for idx, arr in enumerate(outputs):
        a = np.asarray(arr)
        if a.ndim != 3:
            continue
        name = ''
        try:
            name = str(output_metas[idx].name).lower() if output_metas else ''
        except Exception:
            name = ''
        score = 0
        if a.shape[-1] == hidden_dim:
            score += 4
        if a.shape[1] == 77:
            score += 2
        if 'hidden' in name:
            score += 3
        if 'last' in name:
            score += 1
        if best is None or score > best[0]:
            best = (score, a)
    if best is None:
        raise RuntimeError(f'Nessun hidden state [1,77,{hidden_dim}] trovato negli output: '
                           f'{[list(np.asarray(o).shape) for o in outputs]}')
    return best[1]


def _select_pooled(outputs, output_metas):
    """Seleziona l'output pooled text_embeds [1,1280] tra gli output ONNX."""
    best = None
    for idx, arr in enumerate(outputs):
        a = np.asarray(arr)
        if a.ndim != 2:
            continue
        name = ''
        try:
            name = str(output_metas[idx].name).lower() if output_metas else ''
        except Exception:
            name = ''
        score = 0
        if a.shape[-1] == 1280:
            score += 4
        if 'embeds' in name or 'pooled' in name:
            score += 3
        if best is None or score > best[0]:
            best = (score, a)
    if best is None:
        raise RuntimeError(f'Nessun pooled text_embeds [1,1280] trovato negli output: '
                           f'{[list(np.asarray(o).shape) for o in outputs]}')
    return best[1]


def _text_encoder_feeds(session, input_ids):
    """Prepara il feed dell'input_ids (shape [1,77] int64) per il text encoder."""
    inp = session.get_inputs()[0]
    ids = np.asarray(input_ids, dtype=np.int64).reshape(1, 77)
    return {inp.name: _cast_input(ids, inp)}


def run_text_encoder_1(request):
    """Stadio: CLIP-L -> penultimate hidden state [1,77,768] fp16."""
    params = request.get('params') or {}
    model_path = params['model_path']
    input_ids = _load_input(request['inputs']['input_ids'])
    info_out = {}
    session = _create_session(model_path, info_out, provider=_stage_provider(params), params=params)
    reporter = _make_progress_reporter(params)
    _publish_ort_info(info_out, params, reporter)
    try:
        outputs, session = _run_session(model_path, session, _text_encoder_feeds(session, input_ids), info_out)
        hidden = _select_hidden_state(outputs, session.get_outputs(), 768)
        return {'hidden': np.ascontiguousarray(np.asarray(hidden, dtype=np.float16))}, info_out
    finally:
        del session
        gc.collect()


def run_text_encoder_2(request):
    """Stadio: OpenCLIP bigG -> penultimate hidden [1,77,1280] + pooled [1,1280] fp16."""
    params = request.get('params') or {}
    model_path = params['model_path']
    input_ids = _load_input(request['inputs']['input_ids'])
    info_out = {}
    session = _create_session(model_path, info_out, provider=_stage_provider(params), params=params)
    reporter = _make_progress_reporter(params)
    _publish_ort_info(info_out, params, reporter)
    try:
        outputs, session = _run_session(model_path, session, _text_encoder_feeds(session, input_ids), info_out)
        metas = session.get_outputs()
        hidden = _select_hidden_state(outputs, metas, 1280)
        pooled = _select_pooled(outputs, metas)
        return ({'hidden': np.ascontiguousarray(np.asarray(hidden, dtype=np.float16)),
                 'pooled': np.ascontiguousarray(np.asarray(pooled, dtype=np.float16))}, info_out)
    finally:
        del session
        gc.collect()


def _nchw_normalized(img01):
    """Immagine HWC in [0,1] -> NCHW float32 in [-1,1] (nessuno scaling 0.13025: integrato nel grafo)."""
    norm = (img01.astype(np.float32) - 0.5) * 2.0
    return np.transpose(norm, (2, 0, 1))[None]


def _extract_encoder_mean(outputs, output_metas):
    """Output 'mean' del VAE encoder (scalato in-script dal grafo) -> float32 [1,4,128,128]."""
    idx = 0
    for i, meta in enumerate(output_metas):
        try:
            if 'mean' in str(meta.name).lower():
                idx = i
                break
        except Exception:
            pass
    return np.ascontiguousarray(np.asarray(outputs[idx], dtype=np.float32))


def _vae_encode_tile(session, model_path, image_u8, mask_u8, info_out):
    """VAE encoder su un singolo tassello (z_img + z_masked GRAY_FILL 0.5); ritorna latenti e sessione."""
    img_f = image_u8[..., :3].astype(np.float32) / 255.0
    mask_bool = np.asarray(mask_u8) > 127
    masked_f = img_f.copy()
    # GRAY_FILL: pixel mascherati = 0.5 in [0,1] (nel guscio [-1,1] diventano 0.0).
    masked_f[mask_bool] = 0.5

    image_nchw = _nchw_normalized(img_f)
    masked_nchw = _nchw_normalized(masked_f)

    inp = session.get_inputs()[0]
    outs_image, session = _run_session(model_path, session,
                                       {inp.name: _cast_input(image_nchw, inp)}, info_out)
    image_latent = _extract_encoder_mean(outs_image, session.get_outputs())
    inp = session.get_inputs()[0]
    outs_masked, session = _run_session(model_path, session,
                                        {inp.name: _cast_input(masked_nchw, inp)}, info_out)
    masked_latent = _extract_encoder_mean(outs_masked, session.get_outputs())
    return image_latent, masked_latent, session


def run_vae_encoder(request):
    """Stadio: VAE encoder fp16 su immagine 1024 (z_img) e su immagine GRAY_FILL 0.5 (z_masked).

    Con input immagine (N,H,W,3) e maschera (N,H,W) esegue i tasselli uno alla volta sulla
    stessa sessione ONNX (batch 1) e restituisce i latenti impilati (N,4,128,128).
    """
    params = request.get('params') or {}
    model_path = params['model_path']
    image_u8 = _load_input(request['inputs']['image'])
    mask_u8 = _load_input(request['inputs']['mask'])
    if mask_u8.ndim == 4:
        mask_u8 = mask_u8[..., 0]
    elif mask_u8.ndim == 3 and image_u8.ndim == 3:
        mask_u8 = mask_u8[..., 0]
    batched = image_u8.ndim == 4
    info_out = {}
    session = _create_session(model_path, info_out, provider=_stage_provider(params), params=params)
    reporter = _make_progress_reporter(params)
    _publish_ort_info(info_out, params, reporter)
    try:
        if not batched:
            image_latent, masked_latent, session = _vae_encode_tile(
                session, model_path, image_u8, mask_u8, info_out)
            return ({'image_latent': image_latent, 'masked_image_latent': masked_latent}, info_out)
        image_latents = []
        masked_latents = []
        for idx in range(image_u8.shape[0]):
            tile_mask = mask_u8[idx] if mask_u8.ndim == 3 else mask_u8
            image_latent, masked_latent, session = _vae_encode_tile(
                session, model_path, image_u8[idx], tile_mask, info_out)
            image_latents.append(image_latent)
            masked_latents.append(masked_latent)
        return ({'image_latent': np.ascontiguousarray(np.concatenate(image_latents, axis=0)),
                 'masked_image_latent': np.ascontiguousarray(np.concatenate(masked_latents, axis=0))}, info_out)
    finally:
        del session
        gc.collect()


def _extract_unet_eps(outputs):
    """Output UNet -> epsilon [1,4,128,128] (accetta anche layout HWC difensivo)."""
    arr = np.asarray(outputs[0])
    if arr.ndim != 4:
        raise RuntimeError(f'Output UNet inatteso (rank {arr.ndim}): shape {arr.shape}')
    if arr.shape[1] >= 4:
        eps = arr[:, :4]
    elif arr.shape[-1] >= 4:
        eps = np.transpose(arr[..., :4], (0, 3, 1, 2))
    else:
        raise RuntimeError(f'Output UNet senza 4 canali: shape {arr.shape}')
    return np.ascontiguousarray(eps.astype(np.float16))


def _unet_input_map(session):
    """Mappa ruolo -> nome input UNet (static batch 1): sample/timestep/hidden/text_embeds/time_ids."""
    names = [inp.name for inp in session.get_inputs()]
    mapping = {}
    used = set()
    for role, (exact, substrings) in _UNET_ROLES.items():
        name = _pick_name([n for n in names if n not in used], (exact,), substrings)
        if name is not None:
            mapping[role] = name
            used.add(name)
    for required in ('sample', 'timestep', 'encoder_hidden_states', 'text_embeds', 'time_ids'):
        if required not in mapping:
            raise RuntimeError(f'Input UNet mancante: {required}. Input disponibili: {names}')
    return mapping


def run_sdxl_unet(request):
    """Stadio: loop denoise CFG reale (2 chiamate batch 1 per step) DPM++ 2M Karras T27.

    Accetta piu' tasselli impilati (N,4,128,128 / N,1,128,128): li elabora uno alla volta
    sulla stessa sessione ONNX (batch 1, stesso picco VRAM del caso singolo) con seed
    per-tassello (`seeds`) ed embedding del prompt condivisi.
    """
    params = request.get('params') or {}
    model_path = params['model_path']
    steps = int(params.get('steps', 20))
    guidance = float(params.get('guidance', 5.5))
    strength = float(params.get('strength', 0.98))
    seed = int(params.get('seed', 0))

    inputs = request['inputs']
    image_latent = _load_input(inputs['image_latent']).astype(np.float16)
    masked_latent = _load_input(inputs['masked_image_latent']).astype(np.float16)
    mask_lat = _load_input(inputs['mask_lat']).astype(np.float16)
    pos_hidden = _load_input(inputs['pos_hidden']).astype(np.float16)
    pos_pooled = _load_input(inputs['pos_pooled']).astype(np.float16)
    neg_hidden = _load_input(inputs['neg_hidden']).astype(np.float16)
    neg_pooled = _load_input(inputs['neg_pooled']).astype(np.float16)

    tile_count = int(params.get('tile_count') or image_latent.shape[0] or 1)
    tile_count = max(1, tile_count)
    raw_seeds = params.get('seeds')
    if isinstance(raw_seeds, (list, tuple)) and len(raw_seeds) >= tile_count:
        tile_seeds = [int(s) for s in raw_seeds[:tile_count]]
    else:
        tile_seeds = [int(seed)] * tile_count
    tile_label = str(params.get('tile_label') or 'Running SDXL UNet')
    has_tile_label = bool(params.get('tile_label'))
    phase = str(params.get('phase') or ('inference' if tile_count == 1 else 'finishing'))

    scheduler = DPMpp2MKarrasScheduler()
    plan = scheduler.make_plan(steps, strength)
    sigmas = plan['sigmas']
    timesteps = plan['timesteps']

    time_ids = np.array([[1024, 1024, 0, 0, 1024, 1024]], dtype=np.float16)

    info_out = {}
    reporter = _make_progress_reporter(params)
    session = _create_session(model_path, info_out, provider=_stage_provider(params), params=params)
    _publish_ort_info(info_out, params, reporter)
    total_steps = int(params.get('total_steps') or 7)
    unet_step_index = int(params.get('unet_step_index') or 4)
    n_steps = max(1, len(timesteps))
    guidance_h = np.float16(guidance)
    t_start = time.monotonic()
    try:
        in_map = _unet_input_map(session)
        input_by_name = {inp.name: inp for inp in session.get_inputs()}
        sample_inp = input_by_name[in_map['sample']]
        timestep_inp = input_by_name[in_map['timestep']]
        hidden_inp = input_by_name[in_map['encoder_hidden_states']]
        embeds_inp = input_by_name[in_map['text_embeds']]
        time_ids_inp = input_by_name[in_map['time_ids']]

        neg_hidden_in = _cast_input(neg_hidden, hidden_inp)
        neg_pooled_in = _cast_input(neg_pooled, embeds_inp)
        pos_hidden_in = _cast_input(pos_hidden, hidden_inp)
        pos_pooled_in = _cast_input(pos_pooled, embeds_inp)
        time_ids_in = _cast_input(time_ids, time_ids_inp)

        sample_dtype = _ORT_TYPE_TO_NP.get(sample_inp.type, np.float32)
        sample9 = np.empty((1, 9, int(image_latent.shape[2]), int(image_latent.shape[3])),
                           dtype=sample_dtype)

        try:
            providers = session.get_providers() or ['']
        except Exception:
            providers = ['']
        active_provider = providers[0] if providers else ''
        iobinding_device = None
        if active_provider == 'CUDAExecutionProvider':
            iobinding_device = 'cuda'
        elif active_provider == 'ROCMExecutionProvider':
            iobinding_device = 'rocm'
        iobinding_device_id = int(params.get('device_id') or 0)
        gpu_const = None
        if iobinding_device and hasattr(getattr(ort, 'OrtValue', None), 'ortvalue_from_numpy'):
            try:
                gpu_const = {
                    'neg_hidden': ort.OrtValue.ortvalue_from_numpy(neg_hidden_in, iobinding_device, iobinding_device_id),
                    'neg_pooled': ort.OrtValue.ortvalue_from_numpy(neg_pooled_in, iobinding_device, iobinding_device_id),
                    'pos_hidden': ort.OrtValue.ortvalue_from_numpy(pos_hidden_in, iobinding_device, iobinding_device_id),
                    'pos_pooled': ort.OrtValue.ortvalue_from_numpy(pos_pooled_in, iobinding_device, iobinding_device_id),
                    'time_ids': ort.OrtValue.ortvalue_from_numpy(time_ids_in, iobinding_device, iobinding_device_id),
                }
            except Exception:
                gpu_const = None
        iobinding_enabled = gpu_const is not None
        main_out_name = None
        if iobinding_enabled:
            try:
                main_out_name = session.get_outputs()[0].name
            except Exception:
                iobinding_enabled = False
                gpu_const = None

        # IOBinding riusati per tutto il loop: i 3 input costanti (hidden/pooled/time_ids)
        # restano legati una sola volta; per step si lega solo sample9 + timestep.
        io_u = io_c = None
        timestep_buf = None
        if iobinding_enabled:
            try:
                io_u = session.io_binding()
                io_c = session.io_binding()
                for io_binding, ov_hidden, ov_pooled in (
                        (io_u, gpu_const['neg_hidden'], gpu_const['neg_pooled']),
                        (io_c, gpu_const['pos_hidden'], gpu_const['pos_pooled'])):
                    io_binding.bind_ortvalue_input(hidden_inp.name, ov_hidden)
                    io_binding.bind_ortvalue_input(embeds_inp.name, ov_pooled)
                    io_binding.bind_ortvalue_input(time_ids_inp.name, gpu_const['time_ids'])
                    io_binding.bind_output(main_out_name, 'cpu')
                timestep_buf = np.empty((1,), dtype=_ORT_TYPE_TO_NP.get(timestep_inp.type, np.int64))
            except Exception:
                iobinding_enabled = False
                gpu_const = None
                io_u = io_c = None
                timestep_buf = None

        def _run_unet_pass(io_binding, hidden_np, pooled_np, timestep_arr):
            nonlocal session, iobinding_enabled
            if iobinding_enabled and io_binding is not None:
                try:
                    session.run_with_iobinding(io_binding)
                    return io_binding.copy_outputs_to_cpu()
                except Exception as err:
                    iobinding_enabled = False
                    kind = 'OOM' if is_oom_error(err) else 'errore'
                    print(f'[SDXL] UNet IOBinding disabilitato ({kind}): fallback _run_session.',
                          file=sys.stderr, flush=True)
            feeds = {
                sample_inp.name: sample9,
                timestep_inp.name: timestep_arr,
                time_ids_inp.name: time_ids_in,
                hidden_inp.name: hidden_np,
                embeds_inp.name: pooled_np,
            }
            outs, session_used = _run_session(model_path, session, feeds, info_out)
            if session_used is not session:
                session = session_used
            return outs

        tile_results = []
        for tile_idx in range(tile_count):
            tile_latent = image_latent[tile_idx:tile_idx + 1]
            tile_masked = masked_latent[tile_idx:tile_idx + 1]
            tile_mask = mask_lat[tile_idx:tile_idx + 1]
            solver = DPMSolverState(sigmas, lower_order_final=True)
            rng = np.random.default_rng(max(int(tile_seeds[tile_idx]), 0))
            noise = rng.standard_normal(tile_latent.shape).astype(np.float16)
            latents = scheduler.add_noise(tile_latent, noise, plan['start_sigma'])

            sample9[:, 4:5] = _cast_input(tile_mask, sample_inp)
            sample9[:, 5:9] = _cast_input(tile_masked, sample_inp)

            for i, t_val in enumerate(timesteps):
                sample9[:, 0:4] = _cast_input(latents, sample_inp)
                if iobinding_enabled:
                    timestep_buf[0] = int(t_val)
                    ov_sample = ort.OrtValue.ortvalue_from_numpy(sample9, iobinding_device, iobinding_device_id)
                    ov_timestep = ort.OrtValue.ortvalue_from_numpy(timestep_buf, iobinding_device, iobinding_device_id)
                    io_u.bind_ortvalue_input(sample_inp.name, ov_sample)
                    io_u.bind_ortvalue_input(timestep_inp.name, ov_timestep)
                    io_c.bind_ortvalue_input(sample_inp.name, ov_sample)
                    io_c.bind_ortvalue_input(timestep_inp.name, ov_timestep)
                    timestep_cast = timestep_buf
                else:
                    timestep_cast = _cast_input(np.array([int(t_val)], dtype=np.int64), timestep_inp)

                outs_u = _run_unet_pass(io_u, neg_hidden_in, neg_pooled_in, timestep_cast)
                eps_uncond = _extract_unet_eps(outs_u)

                outs_c = _run_unet_pass(io_c, pos_hidden_in, pos_pooled_in, timestep_cast)
                eps_cond = _extract_unet_eps(outs_c)

                eps = (eps_uncond + guidance_h * (eps_cond - eps_uncond)).astype(np.float16)
                latents = solver.step(latents, eps, step_index=i).astype(np.float16)

                if tile_count > 1:
                    done_slot = max(0, unet_step_index) + (
                        (tile_idx + (i + 1) / float(n_steps)) / float(tile_count))
                    label = f'{tile_label} (tile {tile_idx + 1}/{tile_count}) step {i + 1}/{n_steps}...'
                else:
                    done_slot = max(0, unet_step_index) + (i + 1) / float(n_steps)
                    if has_tile_label:
                        label = f'{tile_label} step {i + 1}/{n_steps}...'
                    else:
                        label = f'Running SDXL UNet step {i + 1}/{n_steps}...'
                pct = min(95, round(100.0 * done_slot / max(1, total_steps)))
                _reporter_update(
                    reporter,
                    phase=phase, stage='unet_run',
                    label=label,
                    step=unet_step_index, total_steps=total_steps, percent=pct,
                )
            tile_results.append(np.ascontiguousarray(latents.astype(np.float32)))
        latent_out = np.ascontiguousarray(np.concatenate(tile_results, axis=0))
        elapsed = time.monotonic() - t_start
        print(f'[SDXL] UNet loop done in {elapsed:.2f}s (steps={len(timesteps)}/{steps} '
              f'strength={strength:.3f} guidance={guidance:.2f} tiles={tile_count})',
              file=sys.stderr, flush=True)
        return {'latent': latent_out}, info_out
    finally:
        del session
        gc.collect()


def _vae_decode_tile(session, model_path, latent_tile, info_out):
    """Decodifica un singolo tassello latente (1,4,128,128) -> uint8 HxWx3; ritorna immagine e sessione."""
    inp = session.get_inputs()[0]
    outputs, session = _run_session(model_path, session,
                                    {inp.name: _cast_input(latent_tile, inp)}, info_out)
    arr = np.asarray(outputs[0])
    if arr.ndim == 4:
        if arr.shape[1] in (3, 4):
            img = np.transpose(arr[0], (1, 2, 0))
        else:
            img = arr[0]
    else:
        img = arr
    img = img[..., :3].astype(np.float32)
    if not np.isfinite(img).all():
        img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    out_u8 = np.clip((img + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(out_u8), session


def run_vae_decoder(request):
    """Stadio: VAE decoder fp16 latente -> immagine uint8 RGB (clip((img+1)*127.5, 0, 255)).

    Con input (N,4,128,128) (`batch_tiles` o N>1) decodifica i tasselli uno alla volta sulla
    stessa sessione ONNX (batch 1) e restituisce (N,H,W,3).
    """
    params = request.get('params') or {}
    model_path = params['model_path']
    latent = _load_input(request['inputs']['latent']).astype(np.float32)
    batched = bool(params.get('batch_tiles')) or (latent.ndim == 4 and latent.shape[0] > 1)
    info_out = {}
    session = _create_session(model_path, info_out, provider=_stage_provider(params), params=params)
    reporter = _make_progress_reporter(params)
    _publish_ort_info(info_out, params, reporter)
    try:
        if not batched:
            out_u8, session = _vae_decode_tile(session, model_path, latent, info_out)
            return {'image': out_u8}, info_out
        tile_count = int(params.get('tile_count') or latent.shape[0])
        out_tiles = []
        for idx in range(tile_count):
            out_u8, session = _vae_decode_tile(session, model_path, latent[idx:idx + 1], info_out)
            out_tiles.append(out_u8)
        return {'image': np.ascontiguousarray(np.stack(out_tiles, axis=0))}, info_out
    finally:
        del session
        gc.collect()


def run_onnx_upscaler(request):
    """Stadio: RealESRGAN 2x/4x a tasselli in processo isolato (VRAM restituita all'uscita).

    Accetta il singolo array `image_u8` (retrocompatibile) oppure un gruppo di immagini
    `image_0`, `image_1`, ... con `image_count` = N: in entrambi i casi apre UNA sola
    sessione OnnxUpscaler e la chiude prima di restituire gli output.
    """
    params = request.get('params') or {}
    model_path = params['model_path']
    scale = int(params.get('scale') or 2)
    inputs = request.get('inputs') or {}
    image_count = int(params.get('image_count') or 0)
    from upscaler_handler import OnnxUpscaler
    upscaler = OnnxUpscaler(model_path, scale=scale, provider=_stage_provider(params), sdxl_tuned=True)
    if image_count > 1 or ('image_0' in inputs and 'image_u8' not in inputs):
        n = image_count or len([k for k in inputs if k.startswith('image_')])
        images = [np.ascontiguousarray(_load_input(inputs[f'image_{i}'])) for i in range(n)]
        outs = upscaler.run_tiled_batch(images)
        return {f'image_{i}': np.ascontiguousarray(out) for i, out in enumerate(outs)}, {}
    img_u8 = _load_input(inputs['image_u8'])
    out = upscaler.run_tiled(np.ascontiguousarray(img_u8))
    return {'image_u8': np.ascontiguousarray(out)}, {}


_STAGE_HANDLERS = {
    'sdxl_text_encoder_1': run_text_encoder_1,
    'sdxl_text_encoder_2': run_text_encoder_2,
    'sdxl_vae_encoder': run_vae_encoder,
    'sdxl_unet': run_sdxl_unet,
    'sdxl_vae_decoder': run_vae_decoder,
    'onnx_upscaler': run_onnx_upscaler,
}


def _save_outputs(outputs, out_dir, use_shm=False, keeper=None):
    meta = {}
    for name, arr in outputs.items():
        arr = np.ascontiguousarray(arr)
        if use_shm:
            info = keeper.write(arr) if keeper is not None else write_shm_array(arr)
            meta[name] = {'shm': info, 'shape': list(np.asarray(arr).shape), 'dtype': str(np.asarray(arr).dtype)}
        else:
            filename = f'{name}.npy'
            path = os.path.join(out_dir, filename)
            np.save(path, arr)
            meta[name] = {'path': path, 'shape': list(np.asarray(arr).shape), 'dtype': str(np.asarray(arr).dtype)}
    return meta


_IPC_CHUNK = 16 * 1024 * 1024


def _read_exact(stream, size):
    """Legge esattamente `size` byte dal flusso a blocchi (None su EOF)."""
    chunks = []
    remaining = int(size)
    while remaining > 0:
        chunk = stream.read(min(remaining, _IPC_CHUNK))
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b''.join(chunks)


def _read_frame(stream):
    """Legge un frame binario: 8 byte uint64 big-endian di lunghezza + payload pickle."""
    header = _read_exact(stream, 8)
    if header is None:
        return None, True
    length = int.from_bytes(header, 'big', signed=False)
    if length <= 0:
        return None, False
    payload = _read_exact(stream, length)
    if payload is None:
        return None, True
    return pickle.loads(payload), False


def _write_frame(stream, header_bytes, payload):
    """Scrive un frame binario a blocchi (8 byte lunghezza big-endian + payload) e fa flush."""
    stream.write(header_bytes)
    for offset in range(0, len(payload), _IPC_CHUNK):
        stream.write(payload[offset:offset + _IPC_CHUNK])
    stream.flush()


def _run_daemon():
    """Modalita' persistente: un solo processo figlio per job, un frame per stadio su stdin/stdout.

    Il protocollo binario vive su stdout.buffer: sys.stdout viene rediretto su stderr così
    eventuali print degli handler non corrompono i frame di risposta.
    """
    ipc_out = sys.stdout.buffer
    ipc_in = sys.stdin.buffer
    sys.stdout = sys.stderr
    try:
        while True:
            try:
                payload, eof = _read_frame(ipc_in)
            except Exception as err:
                print(f'[SDXL daemon] lettura frame fallita: {err}', file=sys.stderr, flush=True)
                return 0
            if eof:
                return 0
            if not isinstance(payload, dict) or payload.get('action') == 'shutdown':
                return 0
            # Gli output dello stadio precedente sono gia' stati letti dal padre:
            # si rilasciano gli handle (Windows) all'inizio della richiesta successiva.
            _OUTPUT_SHM_KEEPER.release_all()
            stage = payload.get('stage')
            try:
                handler = _STAGE_HANDLERS.get(stage)
                if handler is None:
                    raise ValueError(f"Stadio sconosciuto: {stage}")
                outputs, info = handler(payload)
                out_dir = payload.get('out_dir') or os.path.join(
                    tempfile.gettempdir(), 'ExaCoreAi', 'sdxl_stage')
                meta = _save_outputs(outputs, out_dir, use_shm=True, keeper=_OUTPUT_SHM_KEEPER)
                response = {'ok': True, 'outputs': meta, 'ort_info': info or {}}
            except Exception as err:
                response = {'ok': False, 'error': str(err), 'trace': traceback.format_exc()[-2000:]}
            body = pickle.dumps(response, protocol=pickle.HIGHEST_PROTOCOL)
            header = len(body).to_bytes(8, 'big', signed=False)
            try:
                _write_frame(ipc_out, header, body)
            except Exception as err:
                print(f'[SDXL daemon] scrittura risposta fallita: {err}', file=sys.stderr, flush=True)
                return 0
    finally:
        _OUTPUT_SHM_KEEPER.release_all()


def main(argv):
    if len(argv) >= 2 and argv[1] == 'daemon':
        return _run_daemon()
    if len(argv) < 2:
        print('Uso: sdxl_stage_worker.py <request.json> | sdxl_stage_worker.py daemon',
              file=sys.stderr, flush=True)
        return 2
    request_path = argv[1]
    with open(request_path, 'r', encoding='utf-8') as fp:
        request = json.load(fp)
    result_path = request['result_path']
    out_dir = request['out_dir']
    result = {'ok': False}
    try:
        handler = _STAGE_HANDLERS.get(request.get('stage'))
        if handler is None:
            raise ValueError(f"Stadio sconosciuto: {request.get('stage')}")
        outputs, info = handler(request)
        os.makedirs(out_dir, exist_ok=True)
        use_shm = bool(request.get('use_shm'))
        result = {'ok': True, 'outputs': _save_outputs(outputs, out_dir, use_shm=use_shm), 'ort_info': info or {}}
    except Exception as err:
        result = {'ok': False, 'error': str(err), 'trace': traceback.format_exc()[-2000:]}
    try:
        with open(result_path, 'w', encoding='utf-8') as fp:
            json.dump(result, fp)
    except OSError:
        pass
    return 0 if result.get('ok') else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
