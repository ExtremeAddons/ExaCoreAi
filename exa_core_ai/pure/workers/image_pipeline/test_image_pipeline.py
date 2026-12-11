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

_TREE_DESC = "test_image_pipeline: test pure Python (senza bpy) di ToneMapper, RegionCropper e ImageAIOrchestrator."


import os
import sys

import numpy as np

# workers/ deve essere importabile come package root (image_pipeline.*, lama_handler, ...)
_WORKERS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _WORKERS_DIR not in sys.path:
    sys.path.insert(0, _WORKERS_DIR)

from image_pipeline.context import PipelineContext
from image_pipeline.tone_mapper import ToneMapper
from image_pipeline.cropper import RegionCropper
from image_pipeline.base_engine import BaseAIEngine
from image_pipeline.orchestrator import ImageAIOrchestrator


class StubEngine(BaseAIEngine):
    """Engine finto: restituisce un grigio alla dimensione nativa (valida solo il flusso)."""

    def __init__(self, size=(1024, 1024)):
        self._size = size

    @property
    def native_size(self):
        return self._size

    def infer(self, image_u8=None, mask_u8=None, prompt="", **kwargs):
        out = np.full((self._size[1], self._size[0], 3), 200, dtype=np.uint8)
        if mask_u8 is not None:
            h, w = mask_u8.shape[:2]
            out[..., :min(8, w)] = 255  # marker per verificare che il flusso sia passato
        return out


def test_tone_mapper_hdr_roundtrip():
    rng = np.random.default_rng(42)
    orig = rng.random((64, 96, 3)).astype(np.float32) * 0.5 + 0.01
    orig[0, 0, 0] = 50.0  # picco HDR

    ctx = PipelineContext()
    u8 = ToneMapper().forward(orig, ctx)
    assert ctx.is_hdr is True
    assert u8.dtype == np.uint8 and u8.max() <= 255

    inv = ToneMapper().inverse(u8, ctx)
    assert inv.dtype == np.float32

    # Errore di quantizzazione 8 bit: la compressione c = x/(1+x) diverge verso x elevato,
    # quindi il picco (50.0) ha uno scarto relativo di ~±30% (limitato dal clip a c < 0.9999),
    # mentre i valori medi/bassi restano fedeli (< 0.05 assoluto)
    mid_err = float(np.abs(inv[1:] - orig[1:]).max())
    assert mid_err < 0.05, f"errore su valori <= 1.0 troppo alto: {mid_err}"
    peak_err = abs(float(inv[0, 0, 0]) - 50.0)
    assert peak_err < 0.30 * 50.0, f"errore sul picco HDR troppo alto: {peak_err}"
    print(f"[OK] ToneMapper roundtrip HDR (picco 50.0) — mid_err={mid_err:.4f}, peak_err={peak_err:.2f}")


def test_tone_mapper_ldr_passthrough():
    u8 = np.random.default_rng(1).integers(0, 256, (32, 48, 3), dtype=np.uint8)
    ctx = PipelineContext()
    out = ToneMapper().forward(u8, ctx)
    assert ctx.is_hdr is False
    assert np.array_equal(out, u8)
    assert np.array_equal(ToneMapper().inverse(u8, ctx), u8)  # inverse invariato su LDR
    print("[OK] ToneMapper pass-through LDR uint8")


def test_cropper_small_mask():
    h, w = 2048, 4096
    img = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[1000:1200, 2000:2200] = 255  # maschera 200x200 al centro

    ctx = PipelineContext()
    crop_img, crop_mask, work = RegionCropper().extract(img, mask, ctx)
    assert crop_img.shape == (1024, 1024, 3), f"crop atteso 1024x1024, ottenuto {crop_img.shape}"
    assert ctx.crop_size == (1024, 1024)
    assert crop_mask.max() == 255
    print("[OK] RegionCropper maschera piccola -> crop 1024x1024")


def test_cropper_large_mask():
    h, w = 8192, 16384
    img = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[3000:5000, 7000:9000] = 255  # maschera 2000x2000

    ctx = PipelineContext()
    crop_img, crop_mask, work = RegionCropper().extract(img, mask, ctx)
    side = crop_img.shape[0]
    assert side > 1024 and crop_img.shape[1] == side, f"crop quadrato >1024 atteso, ottenuto {crop_img.shape}"
    assert crop_mask.max() == 255
    print(f"[OK] RegionCropper maschera grande -> crop quadrato {side}x{side}")


def test_cropper_wrap_x():
    h, w = 1024, 4096
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = np.arange(w)[None, :] % 256  # gradiente X per verificare la rotazione
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[400:600, 0:100] = 255     # tocca il bordo sinistro
    mask[400:600, w - 100:w] = 255  # e quello destro (giunzione 360)

    ctx = PipelineContext()
    crop_img, crop_mask, work = RegionCropper().extract(img, mask, ctx, wrap_x=True)
    assert ctx.shift_x == w // 2, f"shift_x atteso {w // 2}, ottenuto {ctx.shift_x}"
    # Dopo la rotazione la maschera non tocca più i bordi dell'immagine di lavoro
    rolled_mask = np.roll(mask, w // 2, axis=1)
    assert not (np.any(rolled_mask[:, 0]) or np.any(rolled_mask[:, -1]))

    # Stitch con patch identica al contenuto originale: il roll avanti/indietro è invertibile,
    # quindi l'output deve coincidere esattamente con l'immagine di partenza (nessuna cucitura)
    out = RegionCropper().stitch(work, crop_img.copy(), crop_mask, ctx, feather_px=4)
    assert out.shape == img.shape
    assert np.array_equal(out, img), "wrap_x: il ripristino della posizione non è invertibile"
    print(f"[OK] RegionCropper wrap_x: shift={ctx.shift_x}, crop={crop_img.shape}")


def test_cropper_stitch_feather():
    h, w = 2048, 4096
    base = np.zeros((h, w, 3), dtype=np.float32) + 0.18  # float32 frazionario
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[1000:1200, 2000:2200] = 255

    ctx = PipelineContext()
    crop_img, crop_mask, work = RegionCropper().extract(base, mask, ctx)
    patch = np.full(crop_img.shape, 12.37, dtype=np.float32)
    out = RegionCropper().stitch(work, patch, crop_mask, ctx, feather_px=16)
    assert out.dtype == np.float32
    # Centro della maschera (alpha=1): valore del patch con la parte decimale intatta
    x0, y0, x1, y1 = ctx.crop_coords
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    assert abs(float(out[cy, cx, 0]) - 12.37) < 1e-4, f"centro patch: {out[cy, cx, 0]} (arrotondamento a intero?)"
    # Fuori dal crop deve restare invariato, decimale incluso
    assert abs(float(out[100, 100, 0]) - 0.18) < 1e-6, f"fuori crop: {out[100, 100, 0]}"
    print("[OK] RegionCropper stitch feathered: decimali float32 preservati senza arrotondamento")


def test_cropper_stitch_resize_hdr():
    """Il resize di fallback (patch con shape diversa dal crop) non deve troncare i picchi HDR."""
    h, w = 1024, 2048
    base = np.zeros((h, w, 3), dtype=np.float32) + 0.25
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[400:600, 900:1100] = 255

    ctx = PipelineContext()
    crop_img, crop_mask, work = RegionCropper().extract(base, mask, ctx)
    side = crop_img.shape[0]
    # Patch più piccola del crop -> forza il ramo resize di stitch(); picchi HDR > 1.0
    patch = np.full((side // 2, side // 2, 3), 50.0, dtype=np.float32)
    out = RegionCropper().stitch(work, patch, crop_mask, ctx, feather_px=8)
    assert out.dtype == np.float32
    cy, cx = (ctx.crop_coords[1] + ctx.crop_coords[3]) // 2, (ctx.crop_coords[0] + ctx.crop_coords[2]) // 2
    center = float(out[cy, cx, 0])
    assert abs(center - 50.0) < 1.0, f"picco HDR dopo resize: {center} (atteso ~50.0)"
    print(f"[OK] RegionCropper stitch resize fallback: picco HDR preservato (centro={center:.2f})")


def test_tone_mapper_float32_ldr_roundtrip():
    """float32 lineare con picco <= 1.0: inverse restituisce float32 in scala 0..1."""
    rng = np.random.default_rng(9)
    orig = rng.random((48, 64, 3)).astype(np.float32) * 0.9  # max < 1.0
    ctx = PipelineContext()
    u8 = ToneMapper().forward(orig, ctx)
    assert ctx.is_float is True
    assert ctx.is_hdr is False, "picco <= 1.0 non deve essere classificato HDR"

    inv = ToneMapper().inverse(u8, ctx)
    assert inv.dtype == np.float32
    assert inv.max() <= 1.0, f"scala 0..1 violata: max={inv.max()}"
    err = float(np.abs(inv - orig).max())
    assert err < 0.02, f"errore LDR float roundtrip troppo alto: {err}"
    print(f"[OK] ToneMapper float32 LDR roundtrip (err={err:.4f})")


def test_upscaler_run_tiled():
    from image_pipeline.upscaler import BaseUpscaler

    class UpscalerStub(BaseUpscaler):
        def run(self, img_u8):
            return np.repeat(np.repeat(img_u8, 2, axis=0), 2, axis=1).astype(np.uint8)

    rng = np.random.default_rng(11)
    h, w = 600, 900
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    out = UpscalerStub().run_tiled(img, tile_size=512, overlap=64)

    assert out.shape == (h * 2, w * 2, 3), f"shape atteso ({h * 2}, {w * 2}, 3), ottenuto {out.shape}"
    assert out.dtype == np.uint8
    # L'upscaler stub è deterministico e locale: l'output deve coincidere col 2x esatto,
    # quindi le giunzioni orizzontali/verticali non possono mostrare cuciture
    expected = np.repeat(np.repeat(img, 2, axis=0), 2, axis=1)
    assert np.array_equal(out, expected), "giunzioni di tile: differenze rispetto al 2x esatto"
    print("[OK] BaseUpscaler.run_tiled: forma esatta, dtype uint8, zero cuciture")


def test_orchestrator_full_generation():
    engine = StubEngine(size=(512, 512))
    out = ImageAIOrchestrator(engine).run(image_arr=None, mask_arr=None, target_size=(4096, 2048))
    assert out.shape == (2048, 4096, 3), f"shape atteso (2048, 4096, 3), ottenuto {out.shape}"
    assert out.dtype == np.uint8
    print("[OK] Orchestrator generazione intera -> target (4096, 2048)")


def test_orchestrator_local_inpainting():
    engine = StubEngine(size=(1024, 1024))
    h, w = 2048, 4096
    img = np.random.default_rng(7).integers(0, 255, (h, w, 3), dtype=np.uint8)
    img_before = img.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[1000:1200, 2000:2200] = 255

    out = ImageAIOrchestrator(engine).run(image_arr=img, mask_arr=mask)
    assert out.shape == (h, w, 4) and out.dtype == np.uint8
    # Fuori dalla regione di lavoro: completamente trasparente (alpha 0)
    assert np.all(out[0:100, 0:100] == 0)
    # Nella regione mascherata l'alpha è opaco (255)
    assert out[1100, 2100, 3] == 255
    # L'array in ingresso non deve essere mai mutato dalla pipeline
    assert np.array_equal(img, img_before), "image_arr di ingresso è stato mutato da run()"
    print("[OK] Orchestrator inpainting locale -> pezza RGBA trasparente, input non mutato")


def test_orchestrator_float32_below_one():
    """Sorgente float32 con picco <= 1.0: l'output resta float32 in scala 0..1 (mai uint8)."""
    engine = StubEngine(size=(512, 512))
    h, w = 1024, 2048
    img = np.random.default_rng(21).random((h, w, 3)).astype(np.float32) * 0.8
    img_before = img.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[400:600, 900:1100] = 255

    out = ImageAIOrchestrator(engine).run(image_arr=img, mask_arr=mask)
    assert out.shape == (h, w, 4), f"shape atteso (h, w, 4), ottenuto {out.shape}"
    assert out.dtype == np.float32, f"dtype atteso float32, ottenuto {out.dtype}"
    assert out.max() <= 1.0, f"scala 0..1 violata: max={out.max()} (sovracodifica 0..255?)"
    # Fuori dal crop l'alpha è 0 (trasparente)
    assert float(out[10, 10, 3]) == 0.0, "alpha fuori crop non trasparente"
    assert np.array_equal(img, img_before), "image_arr di ingresso è stato mutato da run()"
    print("[OK] Orchestrator float32 <= 1.0: pezza RGBA float32 in scala 0..1, input non mutato")


def test_orchestrator_empty_mask():
    engine = StubEngine()
    img = np.random.default_rng(3).integers(0, 255, (512, 512, 3), dtype=np.uint8)
    out = ImageAIOrchestrator(engine).run(image_arr=img, mask_arr=np.zeros((512, 512), dtype=np.uint8))
    assert out.shape == (512, 512, 4)
    assert np.all(out == 0)
    print("[OK] Orchestrator maschera vuota -> pezza completamente trasparente")


def test_orchestrator_three_steps_matches_run():
    """prepare + infer + finish (3 chiamate separate) deve coincidere byte-a-byte con run() unico."""
    engine = StubEngine(size=(1024, 1024))
    h, w = 2048, 4096
    img = np.random.default_rng(7).integers(0, 255, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[1000:1200, 2000:2200] = 255

    one_shot = ImageAIOrchestrator(engine).run(image_arr=img, mask_arr=mask, prompt='p')

    orch = ImageAIOrchestrator(engine)
    state = orch.prepare_local_inpainting(img, mask, wrap_x=False)
    assert state['empty'] is False and state['in_img'] is not None
    orch.infer_local_inpainting(state, prompt='p')
    assert state['out_u8'] is not None
    three_steps = orch.finish_local_inpainting(state, target_size=None, feather_px=16)

    assert three_steps.dtype == one_shot.dtype
    assert np.array_equal(three_steps, one_shot), "3-step diverge da run() byte-a-byte"
    print("[OK] Orchestrator 3-step (prepare/infer/finish) == run() byte-a-byte")


def test_orchestrator_three_steps_empty_mask():
    """Con maschera vuota: infer è no-op e finish restituisce la pezza trasparente."""
    engine = StubEngine(size=(512, 512))
    img = np.random.default_rng(3).integers(0, 255, (512, 512, 3), dtype=np.uint8)
    mask = np.zeros((512, 512), dtype=np.uint8)

    one_shot = ImageAIOrchestrator(engine).run(image_arr=img, mask_arr=mask)

    orch = ImageAIOrchestrator(engine)
    state = orch.prepare_local_inpainting(img, mask)
    assert state['empty'] is True
    orch.infer_local_inpainting(state)
    assert state['out_u8'] is None, "infer con maschera vuota deve essere no-op"
    three_steps = orch.finish_local_inpainting(state)
    assert np.array_equal(three_steps, one_shot), "3-step (maska vuota) diverge da run()"
    print("[OK] Orchestrator 3-step con maschera vuota == run()")


def test_outward_feather_preserves_opaque_interior():
    """Con feather_px=20 l'interno della maschera è 100% opaco e la sfumatura decresce solo verso l'esterno."""
    from image_pipeline.cropper import _build_outward_alpha

    h, w = 512, 512
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[200:300, 200:300] = 255

    alpha = _build_outward_alpha(mask, 20)
    assert alpha.dtype == np.float32 and alpha.shape == (h, w)

    # Tutti i pixel dentro la maschera binaria: zero semitrasparenza interna
    inner = mask > 127
    assert np.all(alpha[inner] == 1.0), f"interno non opaco: min={float(alpha[inner].min())}"

    # Sfumatura esterna: decrescita dolce e monotona tra 1 e 20 px dal bordo
    row = 250
    xs = np.arange(301, 321)  # distanze 1..20 dal bordo destro (x=300)
    vals = alpha[row, xs]
    assert np.all(vals >= 0.0), f"alpha negativa: min={float(vals.min())}"
    assert np.all(vals < 1.0), "esterno subito al bordo non deve essere opaco"
    assert np.all(np.diff(vals) <= 1e-6), f"la sfumatura deve decrescere verso l'esterno: {vals}"

    try:
        import cv2
        have_cv2 = True
    except ImportError:
        have_cv2 = False
    at_edge = float(alpha[row, 320])
    if have_cv2:
        # Con distanceTransform la caduta è esatta a zero a feather_px dal bordo
        assert at_edge == 0.0, f"a d=feather_px atteso 0.0, ottenuto {at_edge}"
    else:
        # Fallback PIL (coda gaussiana): valore residuo piccolo ma non nullo
        assert at_edge < 0.25, f"fallback: a d=feather_px atteso ~0, ottenuto {at_edge}"
    print(f"[OK] Feather esterno: interno opaco, decrescita 1..20px (a(20)={at_edge:.4f}, cv2={have_cv2})")


def test_match_exposure_ignores_masked_object():
    """_match_exposure non deve scurire la pezza verso la mediana dell'oggetto mascherato."""
    from image_pipeline.orchestrator import _match_exposure

    h, w = 256, 256
    # Pavimento chiaro (0.6) con oggetto quasi nero (0.02) dentro la maschera
    base = np.full((h, w, 3), 0.6, dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[100:156, 100:156] = 255
    base[mask > 127] = 0.02

    # La pezza generata è pavimento chiaro coerente (0.6) su tutto il crop
    patch = np.full((h, w, 3), 0.6, dtype=np.float32)
    ctx = PipelineContext()

    out = _match_exposure(base, patch, mask, (0, 0, w, h), infer_mask=mask, ctx=ctx)
    med = float(np.median(out))
    assert 0.4 < med < 0.8, f"pezza scurita verso l'oggetto: mediana={med} (atteso ~0.6)"
    print(f"[OK] _match_exposure ignora l'oggetto mascherato (mediana out={med:.3f})")


def test_worker_three_steps_matches_run():
    """A livello worker: prepare_step + infer_step + finish_step == run() su byte grezzi."""
    from pipeline_worker import ImagePipelineWorker

    engine = StubEngine(size=(1024, 1024))
    h, w = 2048, 4096
    img = np.random.default_rng(7).integers(0, 255, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[1000:1200, 2000:2200] = 255

    class WorkerStub(ImagePipelineWorker):
        def __init__(self):
            self.model_path = 'stub'
            self.engine = engine
            from image_pipeline.upscaler import AdaptiveUpscaler
            from progress_reporter import ProgressReporter
            self.orchestrator = ImageAIOrchestrator(engine, AdaptiveUpscaler())
            self._job_state = None
            self.reporter = ProgressReporter()

    one_shot = WorkerStub().run(img.tobytes(), mask.tobytes(), shape=(h, w, 3), prompt='p')

    worker = WorkerStub()
    worker.prepare_step(img.tobytes(), mask.tobytes(), shape=(h, w, 3))
    assert worker._job_state is not None
    worker.infer_step(prompt='p')
    three_steps = worker.finish_step()
    assert worker._job_state is None, "finish_step deve pulire lo stato del job"

    assert one_shot[1] == three_steps[1] and one_shot[2] == three_steps[2]
    assert one_shot[0] == three_steps[0], "worker 3-step diverge da run() byte-a-byte"
    print("[OK] Worker 3-step (prepare/infer/finish_step) == run() byte-a-byte")


def test_lama_dynamic_resize_no_tiling():
    """Modello dinamico (model_height=None): pre_elaborazione limita il lato lungo a
    max_dynamic_side (512) in multipli di 8 e infer restituisce la dimensione originale
    senza attivare il tiling."""
    from lama_handler import LamaInpainter

    class StubInput:
        def __init__(self, name):
            self.name = name

        def __repr__(self):
            return f"Stub({self.name})"

    class StubSession:
        def __init__(self):
            self.runs = 0
            self.last_hw = None

        def get_inputs(self):
            return [StubInput('image'), StubInput('mask')]

        def get_outputs(self):
            return [StubInput('output')]

        def run(self, output_names, inputs):
            self.runs += 1
            h, w = inputs['image'].shape[2], inputs['image'].shape[3]
            self.last_hw = (h, w)
            return [np.full((1, 3, h, w), 0.5, dtype=np.float32)]

    session = StubSession()
    inpainter = LamaInpainter.__new__(LamaInpainter)
    inpainter.config = {}
    inpainter.max_dynamic_side = 512
    inpainter.session = session
    inpainter.input_name_image = 'image'
    inpainter.input_name_mask = 'mask'
    inpainter.output_name = 'output'
    inpainter.model_height = None
    inpainter.model_width = None

    h, w = 1024, 1024
    img = np.random.default_rng(5).integers(0, 256, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[462:562, 462:562] = 255

    # pre_elaborazione: lato lungo limitato a 512 (multiplo di 8)
    t_img, t_mask = inpainter.pre_elaborazione(img, mask)
    assert t_img.shape == (1, 3, 512, 512), f"shape atteso (1,3,512,512), ottenuto {t_img.shape}"
    assert t_mask.shape == (1, 1, 512, 512)

    # infer: una sola chiamata di sessione (nessun tiling), output alla dimensione originale
    out = inpainter.infer(image_u8=img, mask_u8=mask)
    assert session.runs == 1, f"attesa 1 chiamata (no tiling), ottenute {session.runs}"
    assert session.last_hw == (512, 512), f"input modello atteso 512x512, ottenuto {session.last_hw}"
    assert out.shape == (h, w, 3) and out.dtype == np.uint8, f"out atteso ({h},{w},3) uint8, ottenuto {out.shape} {out.dtype}"

    # max_dynamic_side <= 0 disabilita il limite: pre_elaborazione usa la dimensione in ingresso
    inpainter.max_dynamic_side = 0
    t_img2, _ = inpainter.pre_elaborazione(img, mask)
    assert t_img2.shape == (1, 3, h, w), f"limite disabilitato: atteso (1,3,{h},{w}), ottenuto {t_img2.shape}"
    print("[OK] LamaInpainter dinamico: 1024x1024 -> modello 512x512 (multipli di 8), no tiling, out 1024x1024")


def main():
    tests = [
        test_tone_mapper_hdr_roundtrip,
        test_tone_mapper_ldr_passthrough,
        test_tone_mapper_float32_ldr_roundtrip,
        test_cropper_small_mask,
        test_cropper_large_mask,
        test_cropper_wrap_x,
        test_cropper_stitch_feather,
        test_cropper_stitch_resize_hdr,
        test_upscaler_run_tiled,
        test_orchestrator_full_generation,
        test_orchestrator_local_inpainting,
        test_orchestrator_float32_below_one,
        test_orchestrator_empty_mask,
        test_orchestrator_three_steps_matches_run,
        test_orchestrator_three_steps_empty_mask,
        test_outward_feather_preserves_opaque_interior,
        test_match_exposure_ignores_masked_object,
        test_worker_three_steps_matches_run,
        test_lama_dynamic_resize_no_tiling,
    ]
    failures = 0
    for t in tests:
        try:
            t()
        except AssertionError as err:
            failures += 1
            print(f"[FAIL] {t.__name__}: {err}")
        except Exception as err:
            failures += 1
            import traceback
            traceback.print_exc()
            print(f"[ERROR] {t.__name__}: {err}")
    if failures:
        print(f"\n{failures} test falliti su {len(tests)}")
        sys.exit(1)
    print(f"\nTutti i {len(tests)} test superati.")


if __name__ == '__main__':
    main()
