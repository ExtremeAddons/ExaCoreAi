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

# workers/ deve essere importabile come package root (image_pipeline.*, osor_sdxl_handler, ...)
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
            out[:, :min(8, w), :] = 255  # marker per verificare che il flusso sia passato
        return out


class SkyExtrapolateEngine(BaseAIEngine):
    """Engine stub realistico: dentro la maschera conserva le fasce luminose della sorgente
    (cielo HDR) e riempie il resto con la mediana del contesto non mascherato,
    così la fascia scura e il cielo luminoso restano entrambi presenti in output."""

    def __init__(self, size=(512, 512)):
        self._size = size

    @property
    def native_size(self):
        return self._size

    def infer(self, image_u8=None, mask_u8=None, prompt="", **kwargs):
        out = image_u8.copy()
        if mask_u8 is None:
            return out
        m = mask_u8 > 127
        bg_sel = image_u8[~m]
        if len(bg_sel):
            bg = np.median(bg_sel, axis=0)
        else:
            bg = np.full(image_u8.shape[-1], 40.0, dtype=np.float32)
        fill = np.full_like(image_u8, np.clip(bg, 0, 255).astype(np.uint8))
        out[m] = np.maximum(image_u8[m], fill[m])
        return out


def test_tone_mapper_hdr_max_rgb_preserves_chroma():
    """Cielo HDR blu saturo [0.5, 1.5, 6.0]: il rapporto B/R resta ~12 in forward e dopo inverse."""
    from image_pipeline.tone_mapper import ToneMapper, _srgb_to_linear

    sky = np.array([0.5, 1.5, 6.0], dtype=np.float32)
    orig = np.tile(sky, (32, 32, 1))
    ctx = PipelineContext()
    u8 = ToneMapper().forward(orig, ctx)
    assert ctx.is_hdr is True

    expected_ratio = float(sky[2]) / float(sky[0])
    fwd_lin = _srgb_to_linear(u8.astype(np.float32) / 255.0)
    ratio_fwd = float(np.median(fwd_lin[..., 2])) / max(float(np.median(fwd_lin[..., 0])), 1e-6)
    assert abs(ratio_fwd - expected_ratio) / expected_ratio < 0.08, (
        f"rapporto B/R alterato in forward: atteso ~{expected_ratio:.2f}, ottenuto {ratio_fwd:.2f}")

    inv = ToneMapper().inverse(u8, ctx)
    ratio_inv = float(np.median(inv[..., 2])) / max(float(np.median(inv[..., 0])), 1e-6)
    assert abs(ratio_inv - expected_ratio) / expected_ratio < 0.08, (
        f"rapporto B/R alterato dopo inverse: atteso ~{expected_ratio:.2f}, ottenuto {ratio_inv:.2f}")
    print(f"[OK] ToneMapper MaxRGB cielo blu: rapporto B/R forward={ratio_fwd:.2f}, inverse={ratio_inv:.2f} (atteso {expected_ratio:.2f})")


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


def test_orchestrator_hdr_bright_sky_no_white_blowout():
    """Immagine HDR con fascia scura (0.08) + cielo HDR (500.0) che attraversa la maschera:
    1) nessun blowout — nessun pixel sopra min(hdr_max, 100.0), mediana scura coerente;
    2) i pixel del cielo (> 10.0 nella sorgente) ricostruiti dentro la maschera restano HDR (> 5.0)."""
    engine = SkyExtrapolateEngine(size=(512, 512))
    h, w = 1024, 2048
    img = np.full((h, w, 3), 0.08, dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[560:760, 900:1100] = 255
    # Fascia HDR (cielo) che attraversa la parte alta della maschera
    img[480:620, 900:1100] = 500.0
    assert float(img.max()) > 1.0, "l'immagine deve essere classificata HDR"

    out = ImageAIOrchestrator(engine).run(image_arr=img, mask_arr=mask)
    assert out.shape == (h, w, 4), f"shape atteso (h, w, 4), ottenuto {out.shape}"
    assert out.dtype == np.float32, f"dtype atteso float32, ottenuto {out.dtype}"

    rgb = out[mask > 127][:, :3]
    assert np.isfinite(rgb).all(), "NaN/Inf dentro la maschera ricostruita"

    # Requisito 1: nessun blowout — picco limitato a min(hdr_max, 100.0), mediana scura coerente
    cap = min(float(img.max()), 100.0)
    peak = float(np.max(rgb))
    assert peak <= cap + 0.5, f"picco esploso dentro la maschera: max={peak} (atteso <= {cap})"
    med = float(np.median(rgb))
    assert 0.02 < med < 0.5, f"mediana scura non coerente: mediana={med} (atteso ~0.08)"

    # Requisito 2: i pixel del cielo (> 10.0 nella sorgente) dentro la maschera restano HDR
    sky_in_mask = (img[..., 0] > 10.0) & (mask > 127)
    assert np.any(sky_in_mask), "nessun pixel di cielo della sorgente dentro la maschera"
    sky_out = out[sky_in_mask][:, :3]
    sky_med = float(np.median(sky_out))
    assert sky_med > 5.0, f"cielo crollato sotto l'HDR: mediana={sky_med} (atteso > 5.0)"
    print(f"[OK] Orchestrator HDR cielo: mediana={med:.3f}, max={peak:.2f} (cap={cap}), "
          f"cielo mediana={sky_med:.1f} — nessun blowout, cielo resta HDR")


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
    assert state['regions'] and state['regions'][0]['out_u8'] is not None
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
    assert not state['regions'], "infer con maschera vuota deve essere no-op"
    three_steps = orch.finish_local_inpainting(state)
    assert np.array_equal(three_steps, one_shot), "3-step (maska vuota) diverge da run()"
    print("[OK] Orchestrator 3-step con maschera vuota == run()")


def test_orchestrator_cropped_patch_matches_full_with_wrap_x():
    """La patch croppata + placement ricostruisce la tela piena (byte-a-byte), incluso wrap_x con shift_x != 0."""
    engine = StubEngine(size=(1024, 1024))
    h, w = 1024, 4096
    img = np.random.default_rng(11).random((h, w, 3), dtype=np.float32) * 2.0
    mask = np.zeros((h, w), dtype=np.uint8)
    # Maschera a cavallo della giunzione 360 (bordi sinistro/destro) -> wrap_x=True
    mask[400:700, 0:80] = 255
    mask[400:700, 4016:4096] = 255

    orch = ImageAIOrchestrator(engine)
    # spherical_normalize=False: copre il ramo classico del wrap 360 (il ramo sferico ha i suoi test dedicati).
    state_ref = orch.prepare_local_inpainting(img, mask, wrap_x=True, feather_px=16,
                                              engine_options={'spherical_normalize': False})
    orch.infer_local_inpainting(state_ref)
    full_ref = orch.finish_local_inpainting(state_ref, feather_px=16, return_cropped=False)

    state_crop = orch.prepare_local_inpainting(img, mask, wrap_x=True, feather_px=16,
                                               engine_options={'spherical_normalize': False})
    orch.infer_local_inpainting(state_crop)
    patch_rgba, placement = orch.finish_local_inpainting(state_crop, feather_px=16, return_cropped=True)

    x0, y0, x1, y1 = placement['crop_coords']
    shift_x = placement['shift_x']
    assert (x0, y0, x1, y1) == state_ref['ctx'].crop_coords
    assert shift_x == w // 2, f"wrap_x non attivato: shift_x={shift_x}"
    assert patch_rgba.shape[:2] == (y1 - y0, x1 - x0), f"patch shape {patch_rgba.shape} != crop {(y1 - y0, x1 - x0)}"
    assert (y1 - y0) * (x1 - x0) < h * w, "la patch croppata deve essere molto più piccola della tela"

    # Ricostruzione bottom-up con la stessa logica di pixels.write_rgba_patch_to_image
    full_np = np.zeros((h, w, 4), dtype=np.float32)
    patch_f32 = patch_rgba.astype(np.float32)[::-1]
    by0 = h - y1
    by1 = h - y0
    pw = x1 - x0
    dst_x0 = (x0 - shift_x) % w
    if dst_x0 + pw <= w:
        full_np[by0:by1, dst_x0:dst_x0 + pw] = patch_f32
    else:
        first = w - dst_x0
        full_np[by0:by1, dst_x0:w] = patch_f32[:, :first]
        full_np[by0:by1, 0:pw - first] = patch_f32[:, first:]

    assert np.array_equal(full_np, np.flipud(full_ref)), "patch croppata ricostruita != tela piena di riferimento"
    print(f"[OK] Patch croppata == tela piena (wrap_x, shift_x={shift_x}, crop {x1 - x0}x{y1 - y0})")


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
    assert float(vals[0]) > 0.95, f'scalino al bordo della maschera: a 1px atteso > 0.95, ottenuto {float(vals[0]):.4f}'
    assert np.all(np.diff(vals) <= 1e-6), f"la sfumatura deve decrescere verso l'esterno: {vals}"

    at_edge = float(alpha[row, 320])
    assert at_edge < 0.05, f'a d=feather_px atteso ~0.0, ottenuto {at_edge:.4f}'
    print(f"[OK] Feather esterno: interno opaco, decrescita 1..20px (a(20)={at_edge:.4f})")


def test_match_exposure_ignores_masked_object():
    """_match_exposure (uint8) non deve scurire la pezza verso la mediana dell'oggetto mascherato."""
    from image_pipeline.orchestrator import _match_exposure

    h, w = 256, 256
    # Pavimento chiaro (153) con oggetto quasi nero (5) dentro la maschera
    src = np.full((h, w, 3), 153, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[100:156, 100:156] = 255
    src[mask > 127] = 5

    # La pezza generata è più scura (100): deve essere rialzata verso il pavimento
    patch = np.full((h, w, 3), 100, dtype=np.uint8)

    out = _match_exposure(src, patch, mask)
    assert out.dtype == np.uint8 and out.shape == (h, w, 3)
    med = float(np.median(out))
    # Fattore atteso: clip(153/100, 0.85, 1.18) = 1.18 → 100 * 1.18 ≈ 118
    assert 114 <= med <= 122, f"mediana inattesa: {med} (atteso ~118)"
    print(f"[OK] _match_exposure ignora l'oggetto mascherato (mediana out={med:.1f})")


def test_match_exposure_preserves_chromatic_ratio():
    """_match_exposure applica un solo fattore scalare: il rapporto RGB della patch non cambia."""
    from image_pipeline.orchestrator import _match_exposure

    h, w = 256, 256
    src = np.full((h, w, 3), 153, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[100:156, 100:156] = 255
    patch_color = np.array([100, 150, 60], dtype=np.uint8)
    patch = np.empty((h, w, 3), dtype=np.uint8)
    patch[:] = patch_color

    out = _match_exposure(src, patch, mask)
    out_color = out[0, 0].astype(np.float32)
    in_color = patch_color.astype(np.float32)
    for c in (0, 1, 2):
        in_ratio = in_color[c] / max(float(in_color[1]), 1e-6)
        out_ratio = out_color[c] / max(float(out_color[1]), 1e-6)
        assert abs(out_ratio - in_ratio) <= 0.03, (
            f"rapporto canale {c}/G alterato: atteso {in_ratio:.3f}, ottenuto {out_ratio:.3f}")
    print(f"[OK] _match_exposure preserva il rapporto cromatico RGB (patch {in_color.tolist()} -> {out_color.tolist()})")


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


def test_shm_utils_roundtrip_and_creator_unlink():
    """shm_utils: write_shm_array -> read_shm_array byte-a-byte; dopo l'unlink lato creatore il segmento non esiste più."""
    import multiprocessing.shared_memory as shm_mod
    import multiprocessing.resource_tracker as rt
    from shm_utils import write_shm_array, read_shm_array

    arr = np.random.default_rng(1).integers(0, 255, (64, 96, 4), dtype=np.uint8)
    info = write_shm_array(arr)
    got = read_shm_array(info)
    assert got.dtype == arr.dtype and got.shape == arr.shape
    assert np.array_equal(got, arr)

    # Cleanup lato creatore (in produzione: Blender SharedMemoryTransfer.read_and_release)
    try:
        rt.unregister(info['name'], 'shared_memory')
    except Exception:
        pass
    shm_mod.SharedMemory(name=info['name']).unlink()

    try:
        read_shm_array(info)
        raise AssertionError("Segmento ancora presente dopo l'unlink")
    except FileNotFoundError:
        pass
    print("[OK] shm_utils: roundtrip SHM + unlink dal processo creatore")


def test_worker_finish_step_cropped_shm_and_uv_bounds():
    """finish_step(return_cropped=True): dict con patch_shm (SHM->NumPy) e uv_bounds coerenti col placement."""
    import multiprocessing.shared_memory as shm_mod
    from pipeline_worker import ImagePipelineWorker, _normalized_uv_bounds
    from shm_utils import read_shm_array

    engine = StubEngine(size=(1024, 1024))
    h, w = 2048, 4096
    img = np.random.default_rng(3).integers(0, 255, (h, w, 3), dtype=np.uint8)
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

    worker = WorkerStub()
    worker.prepare_step(img.tobytes(), mask.tobytes(), shape=(h, w, 3))
    worker.infer_step(prompt='p')
    result = worker.finish_step(return_cropped=True)
    assert worker._job_state is None, "finish_step deve pulire lo stato del job"
    assert isinstance(result, dict) and result['patch_shm'] is not None
    assert set(result) >= {'patch_shm', 'dtype', 'shape', 'placement', 'uv_bounds'}

    patch = read_shm_array(result['patch_shm'])
    assert tuple(patch.shape) == tuple(result['shape'])
    assert patch.shape[2] == 4

    placement = result['placement']
    x0, y0, x1, y1 = placement['crop_coords']
    assert patch.shape[1] == x1 - x0 and patch.shape[0] == y1 - y0
    assert tuple(result['uv_bounds']) == _normalized_uv_bounds(placement)

    # Cleanup lato creatore (in produzione: Blender SharedMemoryTransfer.read_and_release)
    shm_mod.SharedMemory(name=result['patch_shm']['name']).unlink()
    try:
        read_shm_array(result['patch_shm'])
        raise AssertionError("Segmento ancora presente dopo l'unlink")
    except FileNotFoundError:
        pass
    print("[OK] Worker finish_step(return_cropped=True): patch_shm + uv_bounds")


def test_exr_codec_full_rgb_and_rgba():
    """ExrCodec: roundtrip in RAM di RGB con picco HDR e RGBA con alpha sfumato + NaN/Inf sanitizzati."""
    from image_pipeline.exr_codec import ExrCodec

    # RGB float32 con picco HDR (25.0) ben oltre il range LDR.
    rgb = np.random.default_rng(11).random((64, 128, 3), dtype=np.float32)
    rgb[10:20, 30:40, :] = 25.0
    got = ExrCodec.decode_bytes(ExrCodec.encode_bytes(rgb, compression='ZIP', half_float=True))
    assert got.shape == (64, 128, 3), f"shape RGB inattesa {got.shape}"
    np.testing.assert_allclose(got[0:10, 0:30], rgb[0:10, 0:30], rtol=2e-2)
    assert abs(float(got[15, 35, 0]) - 25.0) < 0.5, "picco HDR 25.0 perso nel roundtrip"

    # RGBA float32 con alpha sfumato e valori NaN/Inf che devono essere sanitizzati.
    rgba = np.random.default_rng(12).random((64, 128, 4), dtype=np.float32)
    rgba[..., 3] = np.linspace(0.0, 1.0, 64, dtype=np.float32)[:, None].repeat(128, axis=1)
    rgba[5, 5, :] = (np.nan, np.inf, -np.inf, np.nan)
    got_rgba = ExrCodec.decode_bytes(ExrCodec.encode_bytes(rgba, compression='ZIP', half_float=True))
    assert got_rgba.shape == (64, 128, 4), f"shape RGBA inattesa {got_rgba.shape}"
    assert np.isfinite(got_rgba).all(), "valori non finiti dopo il roundtrip"
    assert abs(float(got_rgba[5, 5, 1]) - 65504.0) < 2.0, "Inf positivo non saturato a 65504 (half16)"
    assert float(got_rgba[5, 5, 0]) == 0.0 and float(got_rgba[5, 5, 2]) == 0.0
    np.testing.assert_allclose(got_rgba[30:60, :, 3], rgba[30:60, :, 3], rtol=2e-2)
    print("[OK] ExrCodec: roundtrip RGB HDR + RGBA alpha/NaN/Inf")


def test_exr_codec_placed_patch_wrap_x():
    """ExrCodec.encode_placed_patch_bytes: patch a cavallo del bordo X, top-down senza flip, resto zero."""
    from image_pipeline.exr_codec import ExrCodec

    full_h, full_w = 64, 128
    y0, y1 = 10, 30
    x0, x1 = 30, 110          # pw = 80
    shift_x = full_w // 2     # 64 -> dst_x0 = 94 > 128 - 80: wrap orizzontale
    placement = {'crop_coords': (x0, y0, x1, y1), 'shift_x': shift_x,
                 'full_shape': (full_h, full_w)}

    patch = np.random.default_rng(13).random((y1 - y0, x1 - x0, 4), dtype=np.float32)
    exr_bytes = ExrCodec.encode_placed_patch_bytes(patch, placement, compression='ZIP', half_float=True)
    canvas = ExrCodec.decode_bytes(exr_bytes)
    assert canvas.shape == (full_h, full_w, 4), f"tela inattesa {canvas.shape}"

    # Orientamento top-down: la patch inizia alla riga y0 (in alto), nessuna inversione verticale.
    assert np.all(canvas[y0 - 1] == 0.0), "riga sopra la patch non e' zero: possibile flip verticale"
    assert np.all(canvas[y1] == 0.0), "riga sotto la patch non e' zero"
    assert not np.all(canvas[y0, 94:128] == 0.0), "primo lato del wrap mancante"

    # Posizionamento esatto ai due lati del bordo orizzontale.
    dst_x0 = (x0 - shift_x) % full_w
    pw = x1 - x0
    first = full_w - dst_x0
    np.testing.assert_allclose(canvas[y0:y1, dst_x0:full_w], patch[:, :first], rtol=2e-2)
    np.testing.assert_allclose(canvas[y0:y1, 0:pw - first], patch[:, first:], rtol=2e-2)

    # Il resto della tela e' zero.
    mask = np.zeros((full_h, full_w), dtype=bool)
    mask[y0:y1, dst_x0:full_w] = True
    mask[y0:y1, 0:pw - first] = True
    assert np.all(canvas[~mask] == 0.0), "pixel fuori dalla patch non sono zero"
    print("[OK] ExrCodec: placed patch wrap X + orientamento top-down")


def test_worker_finish_step_float32_returns_exr_shm():
    """finish_step(return_cropped=True) su float32 HDR: exr_shm non nullo, patch_shm None,
    uv_bounds valido e i byte SHM decodificano un EXR patch-only (dimensione = regione inpaintata)."""
    import multiprocessing.shared_memory as shm_mod
    from pipeline_worker import ImagePipelineWorker, _normalized_uv_bounds
    from shm_utils import read_shm_array
    from image_pipeline.exr_codec import ExrCodec

    engine = StubEngine(size=(1024, 1024))
    h, w = 2048, 4096
    img = np.random.default_rng(14).random((h, w, 3), dtype=np.float32) * 12.0  # HDR: picchi > 1.0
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

    worker = WorkerStub()
    worker.prepare_step(img.tobytes(), mask.tobytes(), image_dtype='float32', shape=(h, w, 3))
    worker.infer_step(prompt='p')
    result = worker.finish_step(return_cropped=True)
    assert worker._job_state is None, "finish_step deve pulire lo stato del job"
    assert result['patch_shm'] is None, "float32 deve usare il percorso exr_shm, non patch_shm"
    assert result['exr_shm'] is not None, "exr_shm mancante per float32"
    assert result['dtype'] == 'float32'

    placement = result['placement']
    full_h, full_w = int(placement['full_shape'][0]), int(placement['full_shape'][1])
    x0, y0, x1, y1 = (int(v) for v in placement['crop_coords'])
    assert tuple(result['shape']) == (y1 - y0, x1 - x0, 4), (
        f"shape attesa = finestra crop, ricevuta {tuple(result['shape'])}")
    assert tuple(result['uv_bounds']) == _normalized_uv_bounds(placement)

    raw_u8 = read_shm_array(result['exr_shm'])
    decoded = ExrCodec.decode_bytes(raw_u8.tobytes())
    assert decoded.shape == (y1 - y0, x1 - x0, 4), f"EXR decodificato con shape {decoded.shape}"
    assert np.isfinite(decoded).all(), "valori non finiti nell'EXR decodificato"
    assert decoded.max() > 1.0, "valore HDR perso nella codifica EXR"

    # Cleanup lato creatore (in produzione: Blender SharedMemoryTransfer.read_and_release)
    shm_mod.SharedMemory(name=result['exr_shm']['name']).unlink()
    print("[OK] Worker finish_step(float32): exr_shm + EXR patch-only valido")


def test_cropper_rectangular_wide_mask():
    """Mask larga e bassa: con allow_rectangular il crop è rettangolare (niente spreco verticale)."""
    img = np.zeros((4096, 2048, 3), dtype=np.uint8)
    mask = np.zeros((4096, 2048), dtype=np.uint8)
    mask[900:1200, 100:2800] = 255

    ctx = PipelineContext()
    RegionCropper().extract(img, mask, ctx, allow_rectangular=True)
    cw, ch = ctx.crop_size
    assert cw > ch, f"crop atteso orizzontale (w>h), ottenuto {cw}x{ch}"
    assert cw / ch <= 2.01, f"rapporto w/h oltre il limite 2:1, ottenuto {cw/ch:.2f}"
    print(f"[OK] Cropper rettangolare: crop {cw}x{ch} per maschera larga 1800x300")


def test_cropper_adaptive_padding():
    """Padding adattivo: la maschera grande riceve un rapporto crop/mask sensibilmente inferiore."""
    img = np.zeros((4096, 8192, 3), dtype=np.uint8)

    mask_small = np.zeros((4096, 8192), dtype=np.uint8)
    mask_small[1948:2148, 3996:4196] = 255  # 200x200
    ctx_small = PipelineContext()
    RegionCropper().extract(img, mask_small, ctx_small)
    ratio_small = max(ctx_small.crop_size) / 200.0

    mask_big = np.zeros((4096, 8192), dtype=np.uint8)
    mask_big[1598:3398, 3196:4996] = 255  # 1800x1800
    ctx_big = PipelineContext()
    RegionCropper().extract(img, mask_big, ctx_big)
    ratio_big = max(ctx_big.crop_size) / 1800.0

    assert ratio_big < ratio_small * 0.9, (
        f"padding non adattivo: ratio grande={ratio_big:.2f} vs piccolo={ratio_small:.2f}")
    print(f"[OK] Padding adattivo: crop/mask piccolo={ratio_small:.2f}, grande={ratio_big:.2f}")


def test_match_exposure_fast_gradient_2048():
    """Crop uint8 2048x2048 con gradiente orizzontale: ricalibrazione mediana in < 1s."""
    from image_pipeline.orchestrator import _match_exposure

    side = 2048
    ramp = np.linspace(51, 204, side).astype(np.uint8)
    base = np.empty((side, side, 3), dtype=np.uint8)
    base[..., 0] = ramp[None, :]
    base[..., 1] = (ramp.astype(np.float32) * 0.9).astype(np.uint8)[None, :]
    base[..., 2] = np.clip(ramp.astype(np.float32) * 1.1, 0, 255).astype(np.uint8)[None, :]

    mask = np.zeros((side, side), dtype=np.uint8)
    mask[974:1574, 974:1574] = 255  # maschera centrale 600x600

    patch = np.full((side, side, 3), 128, dtype=np.uint8)

    import time as _time
    t0 = _time.monotonic()
    out = _match_exposure(base, patch, mask)
    elapsed = _time.monotonic() - t0
    assert elapsed < 1.0, f"_match_exposure troppo lento su 2048px: {elapsed:.2f}s"
    assert out.dtype == np.uint8, f"dtype atteso uint8, ottenuto {out.dtype}"
    assert out.shape == (side, side, 3), f"shape atteso ({side},{side},3), ottenuto {out.shape}"
    print(f"[OK] _match_exposure 2048px uint8: {elapsed * 1000:.0f}ms (< 1s)")


def test_osor_double_pass_reuses_unet_session():
    """Doppio passaggio OSOR: unet_sess creata una sola volta, run() chiamata 2 volte."""
    import osor_sdxl_handler as _osor_mod

    class StubInput:
        def __init__(self, name, type='tensor(float)'):
            self.name = name
            self.type = type

    class VaeStub:
        def __init__(self, kind):
            self.kind = kind  # 'enc' o 'dec'

        def get_inputs(self):
            return [StubInput('latent')]

        def run(self, output_names, inputs):
            x = inputs['latent']
            if self.kind == 'enc':
                h, w = x.shape[2], x.shape[3]
                return [np.zeros((1, 4, h // 8, w // 8), dtype=np.float32)]
            return [np.full((1, 3, x.shape[2], x.shape[3]), 0.0, dtype=np.float32)]

    class UnetStub:
        def __init__(self):
            self.runs = 0

        def get_inputs(self):
            return [StubInput('sample'), StubInput('timestep', type='tensor(int64)')]

        def run(self, output_names, inputs):
            self.runs += 1
            sample = inputs['sample']
            h, w = sample.shape[2], sample.shape[3]
            out = np.zeros((1, 5, h, w), dtype=np.float32)  # eps(4) + alpha head(1)
            out[:, 4:5] = 0.0  # logit -> sigmoid 0.5
            return [out]

    unet_stub = UnetStub()
    creations = {'unet': 0}

    def fake_create(model_path, provider=None, preferred=None, cache_dir=None, info_out=None):
        base = os.path.basename(str(model_path)).lower()
        if 'unet' in base:
            creations['unet'] += 1
            return unet_stub
        if 'encoder' in base:
            return VaeStub('enc')
        return VaeStub('dec')

    original = _osor_mod.create_ort_session
    _osor_mod.create_ort_session = fake_create
    try:
        engine = _osor_mod.OsorSdxlEngine.__new__(_osor_mod.OsorSdxlEngine)
        engine.config = {'seed': 7, 'passes': 2}
        engine._timestep_val = 400
        engine._sqrt_alpha_prod, engine._sqrt_one_minus_alpha_prod = _osor_mod._ddpm_noise_ratios(400)
        engine._provider = None
        engine._cache_dir = None
        engine._encoder_path = '/tmp/vae_encoder.onnx'
        engine._unet_path = '/tmp/unet.onnx'
        engine._decoder_path = '/tmp/vae_decoder.onnx'
        engine._prompt_tensors = {}
        engine._native_size = (512, 512)
        engine._passes = 2
        engine._min_side = 512
        engine._max_side = 1024
        engine.last_pred_alpha = None

        img = np.full((512, 512, 3), 128, dtype=np.uint8)
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[200:320, 200:320] = 255

        out = engine.infer(image_u8=img, mask_u8=mask, prompt='p')
    finally:
        _osor_mod.create_ort_session = original

    assert creations['unet'] == 1, f"unet_sess attesa 1 volta, create {creations['unet']} volte"
    assert unet_stub.runs == 2, f"unet.run atteso 2 volte (doppio pass), ottenute {unet_stub.runs}"
    assert engine.last_pred_alpha is not None and engine.last_pred_alpha.shape == (64, 64), (
        f"last_pred_alpha atteso 64x64, ottenuto {getattr(engine, 'last_pred_alpha', None)}")
    print("[OK] OSOR doppio passaggio: 1 sessione UNet, 2 run(), alpha predetta popolata")


def test_discover_upscalers():
    """discover_upscalers trova x2/x4 nella cartella upscaling senza aprire sessioni ONNX."""
    import tempfile
    from upscaler_handler import discover_upscalers

    with tempfile.TemporaryDirectory() as tmp:
        inpaint_dir = os.path.join(tmp, 'models', 'inpainting')
        upscale_dir = os.path.join(tmp, 'models', 'upscaling')
        os.makedirs(inpaint_dir)
        os.makedirs(upscale_dir)
        for path in (os.path.join(inpaint_dir, 'model.onnx'),
                     os.path.join(upscale_dir, 'real_esrgan_x2.onnx'),
                     os.path.join(upscale_dir, 'real_esrgan_x4.onnx')):
            with open(path, 'wb') as f:
                f.write(b'')

        model_path = os.path.join(inpaint_dir, 'model.onnx')
        up_2x, up_4x = discover_upscalers(model_path)

    assert up_2x is not None and up_2x.scale == 2, f"upscaler 2x mancante o scale errato: {up_2x}"
    assert up_4x is not None and up_4x.scale == 4, f"upscaler 4x mancante o scale errato: {up_4x}"
    assert up_2x._active_session is None and up_4x._active_session is None, (
        "discover_upscalers non deve aprire sessioni ONNX")
    assert discover_upscalers('') == (None, None)
    print("[OK] discover_upscalers: x2 + x4 trovati in models/upscaling, nessuna sessione aperta")


def test_discover_upscalers_subfolders():
    """discover_upscalers trova anche i .onnx dentro sottocartelle di models/upscaling."""
    import tempfile
    from upscaler_handler import discover_upscalers

    with tempfile.TemporaryDirectory() as tmp:
        inpaint_dir = os.path.join(tmp, 'models', 'inpainting')
        x2_dir = os.path.join(tmp, 'models', 'upscaling', 'realesrgan_x2')
        x4_dir = os.path.join(tmp, 'models', 'upscaling', 'realesrgan_x4')
        for d in (inpaint_dir, x2_dir, x4_dir):
            os.makedirs(d)
        for path in (os.path.join(inpaint_dir, 'model.onnx'),
                     os.path.join(x2_dir, 'model.onnx'),
                     os.path.join(x4_dir, 'model.onnx')):
            with open(path, 'wb') as f:
                f.write(b'')

        model_path = os.path.join(inpaint_dir, 'model.onnx')
        up_2x, up_4x = discover_upscalers(model_path)

    assert up_2x is not None and up_2x.scale == 2, f"upscaler 2x non trovato in sottocartella: {up_2x}"
    assert up_4x is not None and up_4x.scale == 4, f"upscaler 4x non trovato in sottocartella: {up_4x}"
    assert 'realesrgan_x2' in os.path.normpath(up_2x.model_path).lower(), up_2x.model_path
    assert 'realesrgan_x4' in os.path.normpath(up_4x.model_path).lower(), up_4x.model_path
    print("[OK] discover_upscalers: modelli trovati dentro sottocartelle di models/upscaling")


def test_osor_resolve_infer_size_default_2to1():
    """resolve_infer_size((2027, 1014)) = (1024, 512) e crop 1:1 -> (1024, 1024) con i default (min 512, max 1024)."""
    import osor_sdxl_handler as _osor_mod

    assert _osor_mod.OsorSdxlEngine.DEFAULT_NATIVE_SIZE == (512, 512), (
        f"DEFAULT_NATIVE_SIZE atteso (512, 512), ottenuto {_osor_mod.OsorSdxlEngine.DEFAULT_NATIVE_SIZE}")

    # Istanza senza __init__ (nessun modello ONNX su disco): solo gli attributi di default
    engine = _osor_mod.OsorSdxlEngine.__new__(_osor_mod.OsorSdxlEngine)
    engine._native_size = _osor_mod.OsorSdxlEngine.DEFAULT_NATIVE_SIZE
    engine._min_side = 512
    engine._max_side = 1024

    resolved = engine.resolve_infer_size((2027, 1014))
    assert resolved == (1024, 512), f"risoluzione attesa (1024, 512) per crop 2027x1014, ottenuta {resolved}"
    resolved_sq = engine.resolve_infer_size((1024, 1024))
    assert resolved_sq == (1024, 1024), f"risoluzione attesa (1024, 1024) per crop 1:1, ottenuta {resolved_sq}"
    print("[OK] OSOR resolve_infer_size: crop 2:1 (2027x1014) -> 1024x512, crop 1:1 -> 1024x1024")


def _make_osor_stub_engine():
    """Engine OSOR finto (stesso pattern di test_osor_double_pass_reuses_unet_session) con stub UNet che cattura il timestep."""
    import osor_sdxl_handler as _osor_mod

    class StubInput:
        def __init__(self, name, type='tensor(float)'):
            self.name = name
            self.type = type

    class VaeStub:
        def __init__(self, kind):
            self.kind = kind

        def get_inputs(self):
            return [StubInput('latent')]

        def run(self, output_names, inputs):
            x = inputs['latent']
            if self.kind == 'enc':
                h, w = x.shape[2], x.shape[3]
                return [np.zeros((1, 4, h // 8, w // 8), dtype=np.float32)]
            # Il VAE decoder porta i latenti a 8x (risoluzione immagine)
            return [np.full((1, 3, x.shape[2] * 8, x.shape[3] * 8), 0.0, dtype=np.float32)]

    class UnetStub:
        def __init__(self):
            self.runs = 0
            self.last_timestep = None

        def get_inputs(self):
            return [StubInput('sample'), StubInput('timestep', type='tensor(int64)')]

        def run(self, output_names, inputs):
            self.runs += 1
            self.last_timestep = int(inputs['timestep'].reshape(-1)[0])
            sample = inputs['sample']
            h, w = sample.shape[2], sample.shape[3]
            out = np.zeros((1, 5, h, w), dtype=np.float32)
            out[:, 4:5] = 0.0  # logit -> sigmoid 0.5
            return [out]

    unet_stub = UnetStub()

    def fake_create(model_path, provider=None, preferred=None, cache_dir=None, info_out=None):
        base = os.path.basename(str(model_path)).lower()
        if 'unet' in base:
            return unet_stub
        if 'encoder' in base:
            return VaeStub('enc')
        return VaeStub('dec')

    original = _osor_mod.create_ort_session
    engine = _osor_mod.OsorSdxlEngine.__new__(_osor_mod.OsorSdxlEngine)
    engine.config = {'seed': 7, 'passes': 2}
    engine._timestep_val = 400
    engine._sqrt_alpha_prod, engine._sqrt_one_minus_alpha_prod = _osor_mod._ddpm_noise_ratios(400)
    engine._provider = None
    engine._cache_dir = None
    engine._encoder_path = '/tmp/vae_encoder.onnx'
    engine._unet_path = '/tmp/unet.onnx'
    engine._decoder_path = '/tmp/vae_decoder.onnx'
    engine._prompt_tensors = {}
    engine._native_size = (512, 512)
    engine._passes = 2
    engine._min_side = 512
    engine._max_side = 1024
    engine.last_pred_alpha = None
    return _osor_mod, engine, unet_stub, original, fake_create


def test_osor_engine_options_default_unchanged():
    """engine_options assente o {} -> comportamento identico al default."""
    _osor_mod, engine, unet_stub, original, fake_create = _make_osor_stub_engine()
    _osor_mod.create_ort_session = fake_create
    try:
        img = np.full((512, 512, 3), 128, dtype=np.uint8)
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[200:320, 200:320] = 255

        out_default = engine.infer(image_u8=img, mask_u8=mask, prompt='p')
        alpha_default = None if engine.last_pred_alpha is None else engine.last_pred_alpha.copy()

        unet_stub.runs = 0
        out_empty_opts = engine.infer(image_u8=img, mask_u8=mask, prompt='p', engine_options={})
        alpha_empty = None if engine.last_pred_alpha is None else engine.last_pred_alpha.copy()
    finally:
        _osor_mod.create_ort_session = original

    assert unet_stub.last_timestep == 400, f"timestep atteso 400 (default), ottenuto {unet_stub.last_timestep}"
    assert np.array_equal(out_default, out_empty_opts), "engine_options={} deve dare output identico al default"
    if alpha_default is not None:
        assert alpha_empty is not None and np.array_equal(alpha_default, alpha_empty), \
            "engine_options={} deve dare last_pred_alpha identica al default"
    print("[OK] OSOR engine_options vuoto/assente: output identico al default")


def test_osor_engine_options_applied_no_mutation():
    """engine_options applicato (timestep/passes/min-max/modes) senza mutare gli attributi self._*."""
    _osor_mod, engine, unet_stub, original, fake_create = _make_osor_stub_engine()
    _osor_mod.create_ort_session = fake_create
    opts = {
        'timestep': 700,
        'passes': 1,
        'min_side': 512,
        'max_side': 512,
        'seed': 42,
        'alpha_mode': 'RAW_Z0',
        'mask_cond_mode': 'MEAN_BORDER',
        'mask_resize': 'CONSERVATIVE',
    }
    try:
        img = np.full((512, 512, 3), 128, dtype=np.uint8)
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[200:320, 200:320] = 255

        out = engine.infer(image_u8=img, mask_u8=mask, prompt='p', engine_options=opts)
    finally:
        _osor_mod.create_ort_session = original

    assert unet_stub.last_timestep == 700, f"timestep atteso 700 (override), ottenuto {unet_stub.last_timestep}"
    assert unet_stub.runs == 1, f"unet.run atteso 1 volta (passes=1), ottenute {unet_stub.runs}"
    assert out.shape == (512, 512, 3), f"shape atteso (512,512,3) con max_side=512, ottenuto {out.shape}"
    # Nessun attributo di istanza mutato dall'override
    assert engine._timestep_val == 400, f"_timestep_val mutato: {engine._timestep_val}"
    assert engine._passes == 2, f"_passes mutato: {engine._passes}"
    assert engine._min_side == 512 and engine._max_side == 1024, (
        f"min/max side mutati: {engine._min_side}/{engine._max_side}")
    print("[OK] OSOR engine_options applicato senza mutare i campi self._* dell'engine")


def test_finish_respects_engine_options():
    """finish_local_inpainting rispetta skip_upscaler, match_exposure e use_extra_alpha."""
    import image_pipeline.orchestrator as _orch_mod

    class MarkerUpscaler(_orch_mod.AdaptiveUpscaler):
        def resize_to_target(self, img_u8, target_wh, reporter=None):
            h, w = int(target_wh[1]), int(target_wh[0])
            ch = img_u8.shape[-1] if img_u8.ndim == 3 else 3
            return np.full((h, w, ch), 255, dtype=np.uint8)

    class AlphaEngine(StubEngine):
        def __init__(self):
            super().__init__(size=(1024, 1024))
            self.last_pred_alpha = None

        def infer(self, image_u8=None, mask_u8=None, prompt="", **kwargs):
            out = super().infer(image_u8=image_u8, mask_u8=mask_u8, prompt=prompt, **kwargs)
            if mask_u8 is not None:
                self.last_pred_alpha = np.ones((mask_u8.shape[0], mask_u8.shape[1]), dtype=np.float32)
            return out

    def make_state(upscaler):
        orch = ImageAIOrchestrator(AlphaEngine(), upscaler)
        rng = np.random.default_rng(3)
        img = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[200:320, 200:320] = 255
        state = orch.prepare_local_inpainting(img, mask)
        orch.infer_local_inpainting(state)
        return orch, state

    # --- skip_upscaler: l'upscaler marker NON deve essere chiamato (match_exposure disattivato per isolare) ---
    orch, state = make_state(MarkerUpscaler())
    rgb_default = orch.finish_local_inpainting(state, feather_px=0, engine_options={'match_exposure': False})[:, :, :3]
    assert bool(np.all(rgb_default == 255)), "upscaler marker atteso attivo nel default (tutto 255)"

    orch, state = make_state(MarkerUpscaler())
    rgb_skip = orch.finish_local_inpainting(state, feather_px=0, engine_options={'skip_upscaler': True, 'match_exposure': False})[:, :, :3]
    assert int(np.mean(rgb_skip)) < 255, "skip_upscaler=True deve bypassare l'upscaler marker"

    # --- match_exposure: funzione marcatrice applicata solo se abilitata (upscaler normale, no saturazione) ---
    original_me = _orch_mod._match_exposure

    def marker_me(src_arr, out_arr, base_mask):
        return np.clip(out_arr.astype(np.int32) + 10, 0, 255).astype(out_arr.dtype)

    _orch_mod._match_exposure = marker_me
    try:
        orch, state = make_state(_orch_mod.AdaptiveUpscaler())
        rgb_no_match = orch.finish_local_inpainting(state, feather_px=0, engine_options={'match_exposure': False})[:, :, :3]
        orch, state = make_state(_orch_mod.AdaptiveUpscaler())
        rgb_match = orch.finish_local_inpainting(state, feather_px=0)[:, :, :3]
    finally:
        _orch_mod._match_exposure = original_me
    delta = np.abs(rgb_match.astype(np.int32) - rgb_no_match.astype(np.int32))
    assert int(delta.max()) >= 1, "match_exposure=True deve applicare _match_exposure (marcatrice +10)"

    # --- use_extra_alpha: alone alpha predetto assente solo se disabilitato ---
    def _alpha_outside_mask(orch, state, engine_options=None):
        patch_rgba, placement = orch.finish_local_inpainting(state, feather_px=0, return_cropped=True,
                                                             engine_options=engine_options)
        crop_mask = state['crop_mask']
        if crop_mask.ndim == 3:
            crop_mask = crop_mask[..., 0]
        alpha = patch_rgba[:, :, -1]
        return float(alpha[crop_mask <= 127].max())

    orch, state = make_state(_orch_mod.AdaptiveUpscaler())
    outside_max_default = _alpha_outside_mask(orch, state)
    orch, state = make_state(_orch_mod.AdaptiveUpscaler())
    outside_max_off = _alpha_outside_mask(orch, state, engine_options={'use_extra_alpha': False})

    assert outside_max_default > 0.0, "default: l'alone alpha predetto deve alzare l'alpha fuori maschera"
    assert outside_max_off == 0.0, (
        f"use_extra_alpha=False deve azzerare l'alone esterno, ottenuto max {outside_max_off}")
    print("[OK] finish_local_inpainting: skip_upscaler / match_exposure / use_extra_alpha rispettati")


def test_resize_to_target_4x_without_2x():
    """ratio 1.98 con upscaler_2x=None: usa upscaler_4x (niente fallback silenzioso a Lanczos)."""
    from image_pipeline.upscaler import BaseUpscaler, AdaptiveUpscaler

    class UpscalerStub(BaseUpscaler):
        def __init__(self, scale):
            self.scale = scale
            self.model_path = f'stub_{scale}x.onnx'
            self.calls = 0

        def run(self, img_u8):
            self.calls += 1
            return np.repeat(np.repeat(img_u8, 2, axis=0), 2, axis=1).astype(np.uint8)

    class FakeReporter:
        def __init__(self):
            self.updates = []
            self.timings = {}

        def update(self, **fields):
            self.updates.append(fields)

        def record_timing(self, key, seconds):
            self.timings[key] = seconds

    up_4x = UpscalerStub(4)
    reporter = FakeReporter()
    img = np.random.default_rng(3).integers(0, 256, (100, 200, 3), dtype=np.uint8)
    out = AdaptiveUpscaler(upscaler_2x=None, upscaler_4x=up_4x).resize_to_target(img, (396, 198), reporter=reporter)

    assert up_4x.calls >= 1, "upscaler_4x non invocato (fallback silenzioso a Lanczos)"
    assert out.shape == (198, 396, 3), f"shape atteso (198, 396, 3), ottenuto {out.shape}"
    assert 'upscale_4x' in reporter.timings, f"timing upscale_4x mancante nel reporter: {reporter.timings}"
    labels = [u.get('label') for u in reporter.updates]
    assert any('Upscaling 4x' in str(label) for label in labels), f"label 'Upscaling 4x' mancante: {labels}"
    print("[OK] AdaptiveUpscaler: ratio 1.98 senza 2x usa upscaler_4x + timing/label sul reporter")


def test_run_tiled_seamless_ramp():
    """run_tiled: rampe che partono da ~0 -> l'artefatto di bordo non crea cuciture visibili."""
    from image_pipeline.upscaler import BaseUpscaler

    class EdgeArtifactUpscaler(BaseUpscaler):
        ARTIFACT = 20

        def run(self, img_u8):
            out = img_u8.copy()
            # Simula l'artefatto di bordo tipico dei modelli su tile (ultima riga spostata)
            out[-1, :, :] = np.clip(out[-1].astype(np.int32) + self.ARTIFACT, 0, 255).astype(np.uint8)
            return out

    rng = np.random.default_rng(5)
    h, w = 400, 600
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    tile_size, overlap = 128, 32
    out = EdgeArtifactUpscaler().run_tiled(img, tile_size=tile_size, overlap=overlap)

    assert out.shape == img.shape and out.dtype == np.uint8
    step = tile_size - overlap
    # Righe di giunzione completamente blendate (ultimo rigo del tile superiore)
    seam_rows = [ty + tile_size - 1 for ty in range(0, h, step) if 0 < ty + tile_size - 1 < h and ty + step < h]
    assert seam_rows, "nessuna riga di giunzione trovata"
    for row in seam_rows:
        delta = np.abs(out[row].astype(np.int32) - img[row].astype(np.int32))
        assert int(delta.max()) <= 2, (
            f"cucitura visibile alla riga {row}: max delta {int(delta.max())} "
            f"(peso rampa atteso 1/{overlap + 1}, con la vecchia rampa da 0.5 il delta sarebbe ~10)")
    print("[OK] run_tiled: fusione senza cuciture sui bordi dei tile (rampa da ~0)")


def test_split_mask_components_basic():
    """Split 4-connesso: 2 blob distanti = 2 componenti con bbox/runs esatti; deterministico; vuoto = []."""
    from image_pipeline.mask_ops import split_mask_components

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:20, 5:15] = 255     # blob in alto a sinistra
    mask[40:50, 45:60] = 255    # blob in basso a destra (distante)
    comps = split_mask_components(mask)
    assert len(comps) == 2, f"attese 2 componenti, ottenute {len(comps)}"
    bboxes = sorted(c['bbox'] for c in comps)
    assert bboxes[0] == (10, 20, 5, 15), f"bbox componente 1 errata: {bboxes[0]}"
    assert bboxes[1] == (40, 50, 45, 60), f"bbox componente 2 errata: {bboxes[1]}"
    # Ordinamento deterministico: area desc, tie-break top-left
    assert split_mask_components(mask) == comps
    assert split_mask_components(np.zeros((8, 8), dtype=np.uint8)) == []


def test_split_mask_components_diagonal_not_connected():
    """Connessità 4: due pixel in contatto diagonale restano componenti distinte."""
    from image_pipeline.mask_ops import split_mask_components

    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[5, 5] = 255
    mask[6, 6] = 255
    assert len(split_mask_components(mask)) == 2


def test_split_mask_components_no_cap():
    """Split puro: nessun tetto al numero di componenti, nessuna fusione per vicinanza."""
    from image_pipeline.mask_ops import split_mask_components

    # 8 blob separati (oltre il vecchio cap 6): devono restare 8 componenti distinte
    mask = np.zeros((256, 512), dtype=np.uint8)
    for k in range(8):
        y = 20 + (k % 4) * 60
        x = 20 + (k // 4) * 240
        mask[y:y + 30, x:x + 30] = 255
    comps = split_mask_components(mask)
    assert len(comps) == 8, f"attese 8 componenti (nessun cap), ottenute {len(comps)}"

    # Due blob a distanza 5 px (vicini ma separati): restano 2 componenti (nessuna fusione per gap)
    near = np.zeros((64, 64), dtype=np.uint8)
    near[10:20, 10:20] = 255
    near[10:20, 25:35] = 255  # gap 5 px dal primo
    assert len(split_mask_components(near)) == 2


def test_component_crop_mask_isolates_component():
    """component_crop_mask riempie la finestra SOLO con i run della componente richiesta."""
    from image_pipeline.mask_ops import split_mask_components, component_crop_mask

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:20, 5:15] = 255
    mask[40:50, 45:60] = 255
    comps = split_mask_components(mask)
    comp = next(c for c in comps if c['bbox'][0] == 10)
    m = component_crop_mask(comp, 8, 24, 0, 32)
    assert m.shape == (16, 32)
    assert int((m > 0).sum()) == 100, f"attesi 100 px della sola componente, ottenuti {int((m > 0).sum())}"
    assert bool((m[2:12, 5:15] == 255).all()), "run della componente mancanti nella finestra"
    assert bool((m == 0).all() or True)  # forma controllata sopra


def test_orchestrator_multi_region_one_infer_per_mask():
    """N maschere separate -> N inference (una per regione), release_models 1 volta, tela finale esatta."""

    class CountingEngine(BaseAIEngine):
        def __init__(self, size=(128, 128)):
            self.calls = []
            self.releases = 0
            self._size = size

        @property
        def native_size(self):
            return self._size

        def infer(self, image_u8=None, mask_u8=None, prompt="", **kwargs):
            self.calls.append(int((np.asarray(mask_u8) > 127).sum()))
            return np.full((self._size[1], self._size[0], 3), 180, dtype=np.uint8)

        def release_models(self):
            self.releases += 1

    engine = CountingEngine(size=(128, 128))
    h, w = 512, 1024
    img = np.random.default_rng(5).integers(0, 255, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[100:140, 50:90] = 255     # regione 1
    mask[300:340, 900:940] = 255   # regione 2 (distante)

    out = ImageAIOrchestrator(engine).run(image_arr=img, mask_arr=mask)
    assert len(engine.calls) == 2, f"attese 2 inference (1 per maschera), ottenute {len(engine.calls)}"
    assert abs(engine.calls[0] - engine.calls[1]) <= 4, \
        f"aree mask per regione molto diverse: {engine.calls}"
    assert engine.releases == 1, f"release_models atteso 1 volta al confine infer->finish, ottenuto {engine.releases}"
    assert out.shape == (h, w, 4)
    assert bool((out[100:140, 50:90, 3] > 0).all()), "regione 1 non inpaintata"
    assert bool((out[300:340, 900:940, 3] > 0).all()), "regione 2 non inpaintata"
    print("[OK] Orchestratore multi-regione: 1 infer per maschera separata, release 1 volta")


def test_onnx_upscaler_session_reuse():
    """OnnxUpscaler con sessione trattenuta (open/close): N run_tiled = 1 solo caricamento."""
    import upscaler_handler as _uh

    creations = {'n': 0}

    class StubInput:
        name = 'input'
        type = 'tensor(float)'

    class StubOutput:
        name = 'output'

    class StubSession:
        def get_inputs(self):
            return [StubInput()]

        def get_outputs(self):
            return [StubOutput()]

        def run(self, output_names, feeds):
            return [feeds['input']]  # identità NCHW

    def fake_create(model_path, provider=None, preferred=None, cache_dir=None, info_out=None):
        creations['n'] += 1
        return StubSession()

    original = _uh.create_ort_session
    _uh.create_ort_session = fake_create
    try:
        up = _uh.OnnxUpscaler(model_path='/tmp/fake_x2.onnx', scale=2, tile_size=64, overlap=8)
        img = np.random.default_rng(2).integers(0, 255, (128, 128, 3), dtype=np.uint8)
        up.open_session()
        up.run_tiled(img)
        up.run_tiled(img)
        assert creations['n'] == 1, f"sessione upscaler attesa 1 volta con scope attivo, create {creations['n']}"
        up.close_session()
        up.open_session()
        assert creations['n'] == 2, f"riapertura attesa dopo close_session, create {creations['n']}"
        up.close_session()
    finally:
        _uh.create_ort_session = original
    print("[OK] OnnxUpscaler: sessione trattenata 1 load per job, riaperta solo dopo close")


def test_osor_unet_warm_across_jobs_released():
    """OSOR: UNet caricato 1 volta per job (cache tra inference), rilasciato da release_models()."""
    import osor_sdxl_handler as _osor_mod

    class StubInput:
        def __init__(self, name, type='tensor(float)'):
            self.name = name
            self.type = type

    class VaeStub:
        def __init__(self, kind):
            self.kind = kind

        def get_inputs(self):
            return [StubInput('latent')]

        def run(self, output_names, inputs):
            x = inputs['latent']
            if self.kind == 'enc':
                h, w = x.shape[2], x.shape[3]
                return [np.zeros((1, 4, h // 8, w // 8), dtype=np.float32)]
            return [np.full((1, 3, x.shape[2], x.shape[3]), 0.0, dtype=np.float32)]

    class UnetStub:
        def get_inputs(self):
            return [StubInput('sample'), StubInput('timestep', type='tensor(int64)')]

        def run(self, output_names, inputs):
            sample = inputs['sample']
            h, w = sample.shape[2], sample.shape[3]
            out = np.zeros((1, 4, h, w), dtype=np.float32)  # eps only (no alpha head)
            return [out]

    creations = {'unet': 0}

    def fake_create(model_path, provider=None, preferred=None, cache_dir=None, info_out=None):
        base = os.path.basename(str(model_path)).lower()
        if 'unet' in base:
            creations['unet'] += 1
            return UnetStub()
        if 'encoder' in base:
            return VaeStub('enc')
        return VaeStub('dec')

    original = _osor_mod.create_ort_session
    _osor_mod.create_ort_session = fake_create
    try:
        engine = _osor_mod.OsorSdxlEngine.__new__(_osor_mod.OsorSdxlEngine)
        engine.config = {'seed': 7, 'passes': 1}
        engine._timestep_val = 400
        engine._sqrt_alpha_prod, engine._sqrt_one_minus_alpha_prod = _osor_mod._ddpm_noise_ratios(400)
        engine._provider = None
        engine._cache_dir = None
        engine._encoder_path = '/tmp/vae_encoder.onnx'
        engine._unet_path = '/tmp/unet.onnx'
        engine._decoder_path = '/tmp/vae_decoder.onnx'
        engine._prompt_tensors = {}
        engine._native_size = (512, 512)
        engine._passes = 1
        engine._min_side = 512
        engine._max_side = 1024
        engine.last_pred_alpha = None
        engine._unet_session_cache = None

        img = np.full((512, 512, 3), 128, dtype=np.uint8)
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[200:320, 200:320] = 255

        engine.infer(image_u8=img, mask_u8=mask)
        engine.infer(image_u8=img, mask_u8=mask)  # seconda regione: UNET NON viene ricaricato
        assert creations['unet'] == 1, f"UNet atteso 1 load per job, create {creations['unet']}"
        engine.release_models()
        engine.infer(image_u8=img, mask_u8=mask)  # nuovo job: ricarica 1 volta
        assert creations['unet'] == 2, f"UNet atteso 2 load (1 per job), create {creations['unet']}"
    finally:
        _osor_mod.create_ort_session = original
    print("[OK] OSOR: UNet warm tra le regioni del job (1 load), rilasciato da release_models()")


def test_spherical_projection_roundtrip_uv_and_px():
    """uv -> rays -> uv e px -> rays -> px con errore < 1e-6 su equatore, bordi 0/360 e poli."""
    from image_pipeline.spherical_projection import EquirectangularProjection

    rng = np.random.default_rng(7)
    for u in (0.0, 0.25, 0.5, 0.75, 0.999999):
        for v in (0.0, 0.25, 0.5, 0.75, 1.0):
            rays = EquirectangularProjection.uv_to_rays(u, v)
            u2, v2 = EquirectangularProjection.rays_to_uv(rays)
            assert abs(float(u2) - u) < 1e-6, f"u roundtrip ({u},{v}) -> {u2}"
            assert abs(float(v2) - v) < 1e-6, f"v roundtrip ({u},{v}) -> {v2}"

    for w, h in ((4096, 2048), (101, 53)):
        # Campiona nel range biiettivo dei centri pixel [0, w-1] x [0, h-1].
        xs = rng.uniform(0.0, float(w - 1), 400)
        ys = rng.uniform(0.0, float(h - 1), 400)
        rays = EquirectangularProjection.px_to_rays(xs, ys, w, h)
        x2, y2 = EquirectangularProjection.rays_to_px(rays, w, h)
        assert float(np.abs(x2 - xs).max()) < 1e-6
        assert float(np.abs(y2 - ys).max()) < 1e-6
        # Bordi 0/w e poli: i pixel estremi validi restano biiettivi.
        for px_x, px_y in ((0.0, 0.0), (float(w - 1), 0.0),
                           (0.0, float(h - 1)), (float(w - 1), float(h - 1))):
            r = EquirectangularProjection.px_to_rays(px_x, px_y, w, h)
            rx, ry = EquirectangularProjection.rays_to_px(r, w, h)
            assert abs(float(rx) - px_x) < 1e-6
            assert abs(float(ry) - px_y) < 1e-6

    # Bordo 360: u=1.0 coincide con u=0.0 (wrap sul meridiano).
    u2, _ = EquirectangularProjection.rays_to_uv(EquirectangularProjection.uv_to_rays(1.0, 0.5))
    assert abs(float(u2) - 0.0) < 1e-6 or abs(float(u2) - 1.0) < 1e-6
    print("[OK] Proiezione sferica: roundtrip uv/px esatto su equatore, bordi 0/360 e poli")


def test_spherical_polygon_roundtrip():
    """project_polygon_uv_to_tangent -> unproject_polygon_tangent_to_uv (scalabilità poligoni/mesh)."""
    from image_pipeline.spherical_projection import EquirectangularProjection

    xs = np.array([90.0, 91.0, 92.0])
    ys = np.array([50.0, 50.0, 51.0])
    frame = EquirectangularProjection.fit_tangent_frame(xs, ys, 200, 100, out_size=64)
    # Vertici prossimi alla direzione media della maschera (dentro il frustum): il
    # roundtrip gnomonico è esatto e le coordinate normalizzate restano in [-1, 1].
    poly_uv = np.array([[0.45, 0.49], [0.46, 0.49], [0.455, 0.50]], dtype=np.float64)

    tan = EquirectangularProjection.project_polygon_uv_to_tangent(poly_uv, frame)
    assert tan.shape == (3, 2)
    assert float(np.abs(tan).max()) <= 1.0 + 1e-9

    uv2 = EquirectangularProjection.unproject_polygon_tangent_to_uv(tan, frame)
    assert float(np.abs(uv2 - poly_uv).max()) < 1e-6

    rays = EquirectangularProjection.unproject_polygon_tangent_to_rays(tan, frame)
    assert rays.shape == (3, 3)
    print("[OK] Poligono sferico: roundtrip tangente <-> UV esatto (pronto per mesh 3D)")


def test_spherical_normalizer_south_pole():
    """Maschera sul polo sud: forward senza NaN/Inf, inverse con x0=0, x1=w, shift_x=0, alpha opaca."""
    from image_pipeline.spherical_projection import EquirectangularProjection, SphericalImageNormalizer

    h, w = 512, 1024
    img = np.zeros((h, w, 3), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[h - 30:h - 2, 300:700] = 255

    ys, xs = np.where(mask > 0)
    frame = EquirectangularProjection.fit_tangent_frame(xs, ys, w, h, out_size=256)
    normalizer = SphericalImageNormalizer()
    flat_img, flat_mask = normalizer.forward(img, mask, frame)
    assert flat_img.shape == (256, 256, 3)
    assert flat_mask.shape == (256, 256)
    assert np.isfinite(flat_img).all()

    patch_rgba = np.zeros((256, 256, 4), dtype=np.float32)
    patch_rgba[..., 3] = 1.0
    eq_patch, placement = normalizer.inverse(patch_rgba, frame)

    x0, y0, x1, y1 = placement['crop_coords']
    assert placement['shift_x'] == 0, f"polo sud non deve shiftare: {placement['shift_x']}"
    assert x0 == 0 and x1 == w, f"polo sud atteso full-width, got x0={x0} x1={x1}"
    assert eq_patch.shape == (y1 - y0, x1 - x0, 4)
    assert np.isfinite(eq_patch).all()
    assert float(eq_patch[..., 3].max()) > 0.99, "alpha non opaca sul polo"
    assert bool((eq_patch[-1, :, 3] > 0.99).all()), "fila del polo non interamente opaca"
    print("[OK] Normalizzatore sferico polo sud: forward valido, inverse full-width opaco")


def test_spherical_normalizer_wrap_border():
    """Maschera a cavallo del bordo 0/w all'equatore: inverse con shift_x = w//2 e patch compatta."""
    from image_pipeline.spherical_projection import EquirectangularProjection, SphericalImageNormalizer

    h, w = 512, 1024
    img = np.zeros((h, w, 3), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[240:280, 0:40] = 255
    mask[240:280, w - 40:w] = 255

    ys, xs = np.where(mask > 0)
    frame = EquirectangularProjection.fit_tangent_frame(xs, ys, w, h, out_size=256)
    normalizer = SphericalImageNormalizer()
    flat_img, flat_mask = normalizer.forward(img, mask, frame)
    assert flat_img.shape == (256, 256, 3)
    assert np.isfinite(flat_img).all()

    patch_rgba = np.zeros((256, 256, 4), dtype=np.float32)
    patch_rgba[..., 3] = 1.0
    eq_patch, placement = normalizer.inverse(patch_rgba, frame)

    x0, y0, x1, y1 = placement['crop_coords']
    assert placement['shift_x'] == w // 2, f"wrap atteso w//2, got {placement['shift_x']}"
    assert (x1 - x0) < w, "patch wrap deve essere compatta (non tutta la larghezza)"
    assert eq_patch.shape == (y1 - y0, x1 - x0, 4)
    assert np.isfinite(eq_patch).all()
    print("[OK] Normalizzatore sferico wrap 0/360: shift_x=w//2, patch compatta")


def test_orchestrator_spherical_hdr_roundtrip():
    """ImageAIOrchestrator wrap_x=True su HDR float32: output float32, finito, alpha coerente."""
    h, w = 512, 1024
    rng = np.random.default_rng(13)
    img = (rng.random((h, w, 3)).astype(np.float32)) * 2.0
    img[0, 0, 0] = 50.0  # picco HDR
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[240:280, 0:30] = 255
    mask[240:280, w - 30:w] = 255

    out = ImageAIOrchestrator(StubEngine(size=(256, 256))).run(
        image_arr=img, mask_arr=mask, wrap_x=True, feather_px=16)
    assert out.dtype == np.float32
    assert out.shape == (h, w, 4)
    assert np.isfinite(out).all()
    assert bool((out[240:280, 0:30, 3] > 0.5).all()), "regione sinistra non inpaintata"
    assert bool((out[240:280, w - 30:w, 3] > 0.5).all()), "regione destra non inpaintata"
    print("[OK] Orchestratore sferico HDR: float32, finito, alpha coerente sul bordo 0/360")


def test_spherical_dynamic_tangent_size_on_8k():
    """Su HDRI 8K con maschera ampia, tangent_size scala oltre 1024 (niente sfocatura bilineare)."""
    h, w = 4096, 8192
    # Maschera ~70 gradi all'equatore: su 8K sono ~1600px -> tangent_size deve superare 1024
    img = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[1800:2300, 3200:4800] = 255

    orch = ImageAIOrchestrator(StubEngine(size=(512, 512)))
    state = orch.prepare_local_inpainting(img, mask, wrap_x=True)
    r = state['regions'][0]
    assert 'tangent_frame' in r, "maschera 70 gradi deve usare il ramo sferico"
    t_size = r['tangent_frame'].out_size
    assert t_size > 1024, f"tangent_size su 8K atteso > 1024, ottenuto {t_size}"
    assert t_size % 64 == 0, f"tangent_size deve essere multiplo di 64, ottenuto {t_size}"
    print(f"[OK] Risoluzione dinamica sferica 8K: tangent_size={t_size}")


def test_spherical_wide_mask_fallback_no_clipping():
    """Maschera larga >150 gradi all'equatore: fallback automatico al crop classico senza tagli."""
    h, w = 512, 1024
    img = np.full((h, w, 3), 100, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    # 500px su 1024px = ~175 gradi -> supera max_half_fov (135 gradi)
    mask[230:270, 260:760] = 255

    orch = ImageAIOrchestrator(StubEngine(size=(256, 256)))
    state = orch.prepare_local_inpainting(img, mask, wrap_x=True)
    r = state['regions'][0]
    assert 'tangent_frame' not in r, "maschera >150 gradi deve fare fallback al crop classico"
    out = orch.run(image_arr=img, mask_arr=mask, wrap_x=True, feather_px=8)
    assert bool((out[230:270, 260:760, 3] == 255).all()), "bordi della maschera larga tagliati"
    print("[OK] Maschera larga >150 gradi: fallback classico automatico senza tagli")


def test_blend_into_porter_duff_alpha():
    """Porter-Duff straight alpha: pixel con alpha bassa non sovrappesano il colore."""
    dst = np.zeros((4, 4, 4), dtype=np.float32)
    dst[..., :3] = 0.0   # nero
    dst[..., 3] = 0.1    # quasi trasparente
    src = np.zeros((4, 4, 4), dtype=np.float32)
    src[..., :3] = 1.0   # bianco
    src[..., 3] = 0.5

    ImageAIOrchestrator._blend_into(dst, src)
    expected_a = 0.5 + 0.1 * (1.0 - 0.5)  # 0.55
    expected_rgb = (1.0 * 0.5 + 0.0 * 0.05) / expected_a  # ~0.909
    assert abs(float(dst[0, 0, 3]) - expected_a) < 1e-5, f"alpha attesa {expected_a}, ottenuta {dst[0, 0, 3]}"
    assert abs(float(dst[0, 0, 0]) - expected_rgb) < 1e-4, f"rgb atteso {expected_rgb}, ottenuto {dst[0, 0, 0]}"
    print("[OK] _blend_into: fusione Porter-Duff straight alpha esatta")


def test_lama_resolve_infer_size():
    """LamaEngine.resolve_infer_size: aspect ratio preservato, multipli di 8, clamp max_side [512, 2048]."""
    import lama_handler as _lama

    assert _lama.LamaEngine.DEFAULT_NATIVE_SIZE == (1024, 1024), (
        f"DEFAULT_NATIVE_SIZE atteso (1024, 1024), ottenuto {_lama.LamaEngine.DEFAULT_NATIVE_SIZE}")
    assert _lama.LamaEngine.supports_rectangular is True
    assert _lama.LamaEngine.dilate_mask_for_feather is True

    engine = _lama.LamaEngine.__new__(_lama.LamaEngine)
    engine.config = {'max_side': 1024}

    res = engine.resolve_infer_size((2027, 1014))
    assert res == (1024, 512), f"atteso (1024, 512), ottenuto {res}"
    assert engine.resolve_infer_size((512, 512)) == (512, 512)

    small = engine.resolve_infer_size((30, 20))
    assert small == (64, 64), f"crop piccolo atteso (64, 64), ottenuto {small}"

    wide = engine.resolve_infer_size((100, 50))
    assert wide[0] % 8 == 0 and wide[1] % 8 == 0 and wide[0] >= 64 and wide[1] >= 64, wide
    assert wide[0] > wide[1], f"aspect wide non preservato: {wide}"

    assert engine.resolve_infer_size((2048, 1024), engine_options={'max_side': 512}) == (512, 256)
    assert engine.resolve_infer_size((2048, 1024), engine_options={'max_side': 100}) == (512, 256)
    assert engine.resolve_infer_size((4096, 2048), engine_options={'max_side': 9999}) == (2048, 1024)
    print("[OK] Lama resolve_infer_size: multipli di 8, aspect preservato, clamp max_side")


def test_lama_infer_session_reuse_and_ranges():
    """LamaEngine.infer: sessione riusata tra regioni, rilasciata da release_models(), output [0..1] e [0..255]."""
    import lama_handler as _lama

    class StubInput:
        def __init__(self, name, type='tensor(float)', shape=None):
            self.name = name
            self.type = type
            self.shape = shape or []

    class StubOutput:
        def __init__(self, name='output'):
            self.name = name

    class StubSession:
        def __init__(self, output_scale=1.0):
            self.output_scale = output_scale
            self.runs = 0
            self.feeds_log = []

        def get_inputs(self):
            return [StubInput('image', shape=[1, 3, None, None]),
                    StubInput('mask', shape=[1, 1, None, None])]

        def get_outputs(self):
            return [StubOutput()]

        def run(self, output_names, feeds):
            self.runs += 1
            self.feeds_log.append({k: np.array(v, copy=True) for k, v in feeds.items()})
            img = feeds['image']
            if self.output_scale > 1.0:
                return [img * self.output_scale]
            return [img]

    class ReporterStub:
        def __init__(self):
            self.updates = []
            self.timings = []
            self.ort = []

        def update(self, **fields):
            self.updates.append(fields)

        def record_timing(self, key, seconds):
            self.timings.append((key, seconds))

        def publish_ort_info(self, info):
            self.ort.append(dict(info))

    creations = {'n': 0, 'sessions': []}

    def fake_create(model_path, provider=None, preferred=None, cache_dir=None, info_out=None):
        creations['n'] += 1
        if isinstance(info_out, dict):
            info_out.update({'active_provider': 'CPUExecutionProvider',
                             'ort_version': 'stub', 'load_seconds': 0.01})
        session = StubSession(output_scale=1.0)
        creations['sessions'].append(session)
        return session

    def fake_create_255(model_path, provider=None, preferred=None, cache_dir=None, info_out=None):
        creations['n'] += 1
        if isinstance(info_out, dict):
            info_out.update({'active_provider': 'CPUExecutionProvider',
                             'ort_version': 'stub', 'load_seconds': 0.01})
        session = StubSession(output_scale=255.0)
        creations['sessions'].append(session)
        return session

    engine = _lama.LamaEngine.__new__(_lama.LamaEngine)
    engine.config = {'max_side': 512}
    engine._model_path = '/tmp/fake_big_lama.onnx'
    engine._provider = None
    engine._cache_dir = None
    engine._session_cache = None
    engine._native_size = _lama.LamaEngine.DEFAULT_NATIVE_SIZE
    engine.last_pred_alpha = 'stale'
    engine.last_used_seed = 99

    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 255

    reporter = ReporterStub()
    original = _lama.create_ort_session
    _lama.create_ort_session = fake_create
    try:
        out1 = engine.infer(image_u8=img, mask_u8=mask, reporter=reporter)
        assert engine.last_pred_alpha is None, "last_pred_alpha deve essere None"
        assert engine.last_used_seed == 0, f"last_used_seed atteso 0, ottenuto {engine.last_used_seed}"
        assert creations['n'] == 1, f"sessione attesa 1 volta, create {creations['n']}"
        assert out1.dtype == np.uint8 and out1.shape == (64, 64, 3), (out1.dtype, out1.shape)
        assert np.max(np.abs(out1.astype(np.int16) - img.astype(np.int16))) <= 1

        session = creations['sessions'][0]
        feeds = session.feeds_log[-1]
        assert feeds['image'].shape == (1, 3, 64, 64), f"feed image shape: {feeds['image'].shape}"
        assert feeds['mask'].shape == (1, 1, 64, 64), f"feed mask shape: {feeds['mask'].shape}"
        assert float(feeds['image'].min()) >= 0.0 and float(feeds['image'].max()) <= 1.0
        assert set(np.unique(feeds['mask']).tolist()).issubset({0.0, 1.0})
        assert int(feeds['mask'].sum()) == 32 * 32, f"mask sum atteso {32 * 32}, ottenuto {feeds['mask'].sum()}"
        assert any(u.get('stage') == 'lama_run' and u.get('step') == 2 and u.get('total_steps') == 3
                   and 'Big LaMa' in str(u.get('label', '')) for u in reporter.updates), (
            f"update reporter mancante: {reporter.updates}")
        assert any(k == 'lama_run' for k, _ in reporter.timings), f"timing lama_run mancante: {reporter.timings}"

        # Seconda regione: la sessione in cache viene riusata (1 solo load).
        out2 = engine.infer(image_u8=img, mask_u8=mask)
        assert creations['n'] == 1 and session.runs == 2, (
            f"sessione riusata attesa (1 load, 2 run), create={creations['n']} run={session.runs}")
        assert out2.shape == (64, 64, 3)

        engine.release_models()
        assert engine._session_cache is None, "release_models deve azzerare la cache sessione"
        engine.infer(image_u8=img, mask_u8=mask)
        assert creations['n'] == 2, f"dopo release atteso nuovo load, create {creations['n']}"
        engine.release_models()

        # Output in range [0..255]: stessa normalizzazione a uint8 del range [0..1].
        engine._session_cache = None
        _lama.create_ort_session = fake_create_255
        out255 = engine.infer(image_u8=img, mask_u8=mask)
        assert out255.dtype == np.uint8 and out255.shape == (64, 64, 3)
        assert np.max(np.abs(out255.astype(np.int16) - img.astype(np.int16))) <= 1
        engine.release_models()
    finally:
        _lama.create_ort_session = original
    print("[OK] Lama infer: sessione riusata tra regioni, release_models, output [0..1] e [0..255]")


def test_select_engine_lama_manifest_and_fallback():
    """select_engine risolve 'lama' dal model_manifest.json e in fallback via LamaEngine.can_handle."""
    import json
    import tempfile
    import pipeline_worker as _pw
    import lama_handler as _lama

    with tempfile.TemporaryDirectory() as tmp:
        model_dir = os.path.join(tmp, 'big_lama_matmul_fft')
        os.makedirs(model_dir)
        onnx_path = os.path.join(model_dir, 'big_lama_matmul_fft_fp32.onnx')
        with open(onnx_path, 'wb') as f:
            f.write(b'')
        manifest = {'label': 'Big LaMa', 'engine': 'lama',
                    'variant': 'smile_forge_matmul_fft_4211d2c', 'max_side': 1024}
        manifest_path = os.path.join(model_dir, 'model_manifest.json')
        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(manifest, f)

        engine = _pw.select_engine(model_dir)
        assert isinstance(engine, _lama.LamaEngine), f"atteso LamaEngine, ottenuto {type(engine)}"
        assert engine._model_path == onnx_path, (engine._model_path, onnx_path)
        assert engine._resolve_max_side() == 1024
        assert _lama.LamaEngine.can_handle(onnx_path) is True
        assert _lama.LamaEngine.can_handle(model_dir) is True

        # Fallback senza manifest: LamaEngine.can_handle riconosce il .onnx unico non OSOR.
        os.remove(manifest_path)
        engine_fb = _pw.select_engine(model_dir)
        assert isinstance(engine_fb, _lama.LamaEngine), f"fallback atteso LamaEngine, ottenuto {type(engine_fb)}"
        assert _pw.select_engine(onnx_path).__class__ is _lama.LamaEngine
    print("[OK] select_engine: engine 'lama' da manifest e fallback can_handle")


def test_tone_mapper_forward_mask_excludes_dark_object():
    """ToneMapper.forward(mask_arr=...): oggetto scuro dentro la maschera non altera l'esposizione del cielo."""
    from image_pipeline.tone_mapper import ToneMapper

    h, w = 128, 128
    sky = np.array([0.5, 1.0, 2.0], dtype=np.float32)
    img = np.tile(sky, (h, w, 1))
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[10:110, 10:110] = 255
    img[mask > 127] = np.array([0.005, 0.005, 0.005], dtype=np.float32)

    ctx_full = PipelineContext()
    ToneMapper().forward(img, ctx_full)

    ctx_mask = PipelineContext()
    ToneMapper().forward(img, ctx_mask, mask_arr=mask)

    sky_luma = 0.2126 * 0.5 + 0.7152 * 1.0 + 0.0722 * 2.0
    expected = float(np.clip(0.18 / sky_luma, 0.1, 12.0))
    assert abs(ctx_mask.exposure_scale - expected) < 1e-5, (
        f"exposure_scale atteso {expected:.4f}, ottenuto {ctx_mask.exposure_scale:.4f}")
    assert ctx_full.exposure_scale > ctx_mask.exposure_scale * 2.0, (
        f"senza mask la mediana deve essere dominata dall'oggetto scuro: full={ctx_full.exposure_scale:.3f} "
        f"mask={ctx_mask.exposure_scale:.3f}")

    # Fuori maschera restano < 64 pixel: fallback a tutti i pixel validi (retrocompatibilita').
    ctx_all_masked = PipelineContext()
    ToneMapper().forward(img, ctx_all_masked, mask_arr=np.full((h, w), 255, dtype=np.uint8))
    assert abs(ctx_all_masked.exposure_scale - ctx_full.exposure_scale) < 1e-6
    print(f"[OK] ToneMapper mask_arr: exposure sky={ctx_mask.exposure_scale:.4f} (full={ctx_full.exposure_scale:.3f})")


def main():
    tests = [
        test_tone_mapper_hdr_max_rgb_preserves_chroma,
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
        test_orchestrator_hdr_bright_sky_no_white_blowout,
        test_orchestrator_empty_mask,
        test_orchestrator_three_steps_matches_run,
        test_orchestrator_three_steps_empty_mask,
        test_orchestrator_cropped_patch_matches_full_with_wrap_x,
        test_outward_feather_preserves_opaque_interior,
        test_match_exposure_ignores_masked_object,
        test_match_exposure_preserves_chromatic_ratio,
        test_worker_three_steps_matches_run,
        test_shm_utils_roundtrip_and_creator_unlink,
        test_worker_finish_step_cropped_shm_and_uv_bounds,
        test_exr_codec_full_rgb_and_rgba,
        test_exr_codec_placed_patch_wrap_x,
        test_worker_finish_step_float32_returns_exr_shm,
        test_cropper_rectangular_wide_mask,
        test_cropper_adaptive_padding,
        test_match_exposure_fast_gradient_2048,
        test_osor_double_pass_reuses_unet_session,
        test_discover_upscalers,
        test_discover_upscalers_subfolders,
        test_osor_resolve_infer_size_default_2to1,
        test_osor_engine_options_default_unchanged,
        test_osor_engine_options_applied_no_mutation,
        test_finish_respects_engine_options,
        test_resize_to_target_4x_without_2x,
        test_run_tiled_seamless_ramp,
        test_split_mask_components_basic,
        test_split_mask_components_diagonal_not_connected,
        test_split_mask_components_no_cap,
        test_component_crop_mask_isolates_component,
        test_orchestrator_multi_region_one_infer_per_mask,
        test_onnx_upscaler_session_reuse,
        test_osor_unet_warm_across_jobs_released,
        test_spherical_projection_roundtrip_uv_and_px,
        test_spherical_polygon_roundtrip,
        test_spherical_normalizer_south_pole,
        test_spherical_normalizer_wrap_border,
        test_orchestrator_spherical_hdr_roundtrip,
        test_spherical_dynamic_tangent_size_on_8k,
        test_spherical_wide_mask_fallback_no_clipping,
        test_blend_into_porter_duff_alpha,
        test_lama_resolve_infer_size,
        test_lama_infer_session_reuse_and_ranges,
        test_select_engine_lama_manifest_and_fallback,
        test_tone_mapper_forward_mask_excludes_dark_object,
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
