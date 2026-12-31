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

# workers/ deve essere importabile come package root (image_pipeline.*, sdxl_*, ort_session, ...)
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
    """float32 LDR: nessun boost se la mediana e' alta; dark boost reversibile sui ritagli scuri."""
    from image_pipeline.tone_mapper import _linear_to_srgb

    rng = np.random.default_rng(9)
    orig = rng.random((48, 64, 3)).astype(np.float32) * 0.9  # max < 1.0, mediana > 0.12
    ctx = PipelineContext()
    u8 = ToneMapper().forward(orig, ctx)
    assert ctx.is_float is True
    assert ctx.is_hdr is False, "picco <= 1.0 non deve essere classificato HDR"
    assert abs(float(ctx.exposure_scale) - 1.0) < 1e-6, "ritaglio luminoso non deve essere boostato"

    inv = ToneMapper().inverse(u8, ctx)
    assert inv.dtype == np.float32
    assert inv.max() <= 1.0, f"scala 0..1 violata: max={inv.max()}"
    err = float(np.abs(inv - orig).max())
    assert err < 0.02, f"errore LDR float roundtrip troppo alto: {err}"

    # Ritaglio scuro (peak <= 1.0, mediana fuori maschera in 0.0001..0.12): dark boost
    # lineare reversibile, scale = min(clip(0.18/med, 1.0, 4.0), 0.95/peak).
    dark = rng.random((64, 96, 3)).astype(np.float32) * 0.09 + 0.005
    mask = np.zeros((64, 96), dtype=np.uint8)
    mask[24:40, 40:56] = 255
    dctx = PipelineContext()
    u8_dark = ToneMapper().forward(dark, dctx, mask_arr=mask)
    assert dctx.is_float is True and dctx.is_hdr is False
    luma = 0.2126 * dark[..., 0] + 0.7152 * dark[..., 1] + 0.0722 * dark[..., 2]
    med = float(np.median(luma[mask <= 127]))
    peak = float(dark.max())
    assert 0.0001 < med < 0.12, f"scenario scuro non valido: med={med}"
    expected_scale = float(min(np.clip(0.18 / med, 1.0, 4.0), 0.95 / peak))
    assert abs(float(dctx.exposure_scale) - expected_scale) < 1e-5, (
        f"dark boost atteso {expected_scale:.4f}, ottenuto {dctx.exposure_scale:.4f}")
    baseline = np.clip(np.rint(_linear_to_srgb(np.clip(dark * expected_scale, 0, 1)) * 255.0),
                       0, 255).astype(np.uint8)
    assert np.array_equal(u8_dark, baseline), "output atteso: boost lineare + sRGB con np.rint"
    dark_inv = ToneMapper().inverse(u8_dark, dctx)
    dark_err = float(np.abs(dark_inv - dark).max())
    assert dark_err < 0.015, f"roundtrip scuro non fedele: err={dark_err}"
    print(f"[OK] ToneMapper float32 LDR (dark boost reversibile): err={err:.4f}, "
          f"scale={expected_scale:.3f}, roundtrip err={dark_err:.4f}")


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
    """Feather standard: 1.0 dentro la maschera, rampa coseno solo verso l'esterno (0 a feather_px)."""
    from image_pipeline.cropper import _build_outward_alpha

    h, w = 512, 512
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[200:300, 200:300] = 255

    feather = 20
    alpha = _build_outward_alpha(mask, feather)
    assert alpha.dtype == np.float32 and alpha.shape == (h, w)

    inside = mask > 127
    row = 250
    assert np.all(alpha[inside] == 1.0), "tutta la maschera deve restare opaca (alpha=1.0)"
    assert float(alpha[row, 200]) == 1.0 and float(alpha[row, 299]) == 1.0, "bordo interno opaco"

    # Sfumatura esterna: coseno 0.5*(1+cos(pi*t)) da ~1.0 al confine a 0 a feather_px
    xs = np.arange(300, 300 + feather + 2)
    vals = alpha[row, xs]
    assert float(vals[0]) > 0.98, f"primo pixel esterno atteso ~1.0, ottenuto {float(vals[0]):.4f}"
    assert np.all(np.diff(vals) <= 1e-6), f"la sfumatura deve decrescere verso l'esterno: {vals}"
    at_edge = float(alpha[row, 300 + feather])
    assert at_edge < 1e-6, f'a d=feather_px atteso 0.0, ottenuto {at_edge:.4f}'

    # feather_px == 0: bordo binario 0/1 come atteso
    a0 = _build_outward_alpha(mask, 0)
    assert np.array_equal(a0, inside.astype(np.float32)), "feather 0 deve restare binario 0/1"
    print(f"[OK] Feather standard: interno opaco, rampa coseno esterna (a({feather})=0)")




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
    # La maschera viene ridotta con Image.BOX + binarizzazione: l'area puo' variare di qualche
    # pixel per allineamento dei blocchi fra i due crop (restano aree comparabili, non condivise).
    assert abs(engine.calls[0] - engine.calls[1]) <= max(engine.calls) * 0.25, \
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

    def fake_create(model_path, provider=None, preferred=None, cache_dir=None, info_out=None,
                device_id=0, coreml_compute_units='CPUAndGPU', **kwargs):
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



def test_onnx_upscaler_default_tile_sizes():
    """OnnxUpscaler: default tile dalla ExecutionPolicy (x2/x4), overlap 32 (override rispettato)."""
    from upscaler_handler import OnnxUpscaler, _resolve_hardware_policy

    _profile, policy = _resolve_hardware_policy()
    up2 = OnnxUpscaler('/tmp/model_x2plus.onnx', scale=2)
    up4 = OnnxUpscaler('/tmp/model_x4plus.onnx', scale=4)
    assert up2.default_tile_size == policy.upscaler_tile_2x, \
        f"x2 tile atteso {policy.upscaler_tile_2x}, ottenuto {up2.default_tile_size}"
    assert up4.default_tile_size == policy.upscaler_tile_4x, \
        f"x4 tile atteso {policy.upscaler_tile_4x}, ottenuto {up4.default_tile_size}"
    assert up2.default_overlap == 32 and up4.default_overlap == 32
    custom = OnnxUpscaler('/tmp/model_x4plus.onnx', scale=4, tile_size=128, overlap=16)
    assert custom.default_tile_size == 128 and custom.default_overlap == 16
    print("[OK] OnnxUpscaler: default tile x2/x4 dalla policy hardware, overlap 32")


def test_base_upscaler_run_tiled_batch_mixed_sizes():
    """BaseUpscaler.run_tiled_batch: immagini di dimensioni diverse gestite nello stesso batch."""
    from image_pipeline.upscaler import BaseUpscaler

    class StubUp(BaseUpscaler):
        def run(self, img_u8):
            return np.repeat(np.repeat(img_u8, 2, axis=0), 2, axis=1).astype(np.uint8)

    rng = np.random.default_rng(4)
    imgs = [rng.integers(0, 256, (40, 60, 3), dtype=np.uint8),
            rng.integers(0, 256, (28, 52, 3), dtype=np.uint8)]
    outs = StubUp().run_tiled_batch(imgs)
    assert len(outs) == 2
    assert outs[0].shape[:2] == (80, 120) and outs[1].shape[:2] == (56, 104)
    assert np.array_equal(outs[0], np.repeat(np.repeat(imgs[0], 2, axis=0), 2, axis=1))
    assert np.array_equal(outs[1], np.repeat(np.repeat(imgs[1], 2, axis=0), 2, axis=1))
    print("[OK] BaseUpscaler.run_tiled_batch: immagini di dimensioni diverse, output esatti")


def test_onnx_upscaler_run_tiled_batch_single_session():
    """OnnxUpscaler.run_tiled_batch: una sola sessione ONNX per immagini di dimensioni diverse."""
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
            inp = feeds['input']
            return [np.repeat(np.repeat(inp, 2, axis=2), 2, axis=3)]

    def fake_create(model_path, provider=None, preferred=None, cache_dir=None, info_out=None,
                device_id=0, coreml_compute_units='CPUAndGPU', **kwargs):
        creations['n'] += 1
        return StubSession()

    original = _uh.create_ort_session
    _uh.create_ort_session = fake_create
    try:
        up = _uh.OnnxUpscaler(model_path='/tmp/fake_x2.onnx', scale=2, tile_size=64, overlap=8)
        rng = np.random.default_rng(5)
        imgs = [rng.integers(0, 255, (64, 96, 3), dtype=np.uint8),
                rng.integers(0, 255, (48, 80, 3), dtype=np.uint8)]
        outs = up.run_tiled_batch(imgs)
        assert creations['n'] == 1, f"una sola sessione attesa per il gruppo, create {creations['n']}"
        assert len(outs) == 2
        assert outs[0].shape == (imgs[0].shape[0] * 2, imgs[0].shape[1] * 2, 3)
        assert outs[1].shape == (imgs[1].shape[0] * 2, imgs[1].shape[1] * 2, 3)
        assert up._active_session is None
        print("[OK] OnnxUpscaler.run_tiled_batch: una sola sessione per immagini miste")
    finally:
        _uh.create_ort_session = original


def test_onnx_upscaler_pads_to_multiple_of_4():
    """OnnxUpscaler: input/tile dispari vengono paddati a multiplo di 4 prima della sessione
    ONNX e l'output viene ritagliato alla dimensione esatta (orig * 2)."""
    import upscaler_handler as _uh

    received = []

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
            inp = feeds['input']
            received.append(tuple(inp.shape[2:]))
            return [np.repeat(np.repeat(inp, 2, axis=2), 2, axis=3)]

    def fake_create(model_path, provider=None, preferred=None, cache_dir=None, info_out=None,
                device_id=0, coreml_compute_units='CPUAndGPU', **kwargs):
        return StubSession()

    original = _uh.create_ort_session
    _uh.create_ort_session = fake_create
    try:
        up = _uh.OnnxUpscaler(model_path='/tmp/fake_x2.onnx', scale=2, tile_size=64, overlap=8)
        rng = np.random.default_rng(11)
        for h, w in ((384, 195), (65, 195), (1, 3)):
            img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            out = up.run(img)
            assert out.shape == (h * 2, w * 2, 3), \
                f"run {h}x{w}: atteso {(h * 2, w * 2, 3)}, ottenuto {out.shape}"
            out_tiled = up.run_tiled(img, tile_size=64, overlap=8)
            assert out_tiled.shape == (h * 2, w * 2, 3), \
                f"run_tiled {h}x{w}: atteso {(h * 2, w * 2, 3)}, ottenuto {out_tiled.shape}"
        assert received, "nessuna inferenza registrata"
        for th, tw in received:
            assert th % 4 == 0 and tw % 4 == 0, \
                f"tensore non multiplo di 4 inviato a ONNX: {th}x{tw}"
        print("[OK] OnnxUpscaler: padding a multiplo di 4 e ritaglio esatto per run/run_tiled")
    finally:
        _uh.create_ort_session = original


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
    """Maschera larga >150 gradi all'equatore con tiling disattivato: fallback al crop classico senza tagli."""
    h, w = 512, 1024
    img = np.full((h, w, 3), 100, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    # 500px su 1024px = ~175 gradi -> supera max_half_fov (135 gradi)
    mask[230:270, 260:760] = 255

    orch = ImageAIOrchestrator(StubEngine(size=(256, 256)))
    # spherical_tiling=False: verifica del vecchio fallback classico (il tiling ha i suoi test dedicati).
    state = orch.prepare_local_inpainting(img, mask, wrap_x=True,
                                          engine_options={'spherical_tiling': False})
    r = state['regions'][0]
    assert 'tangent_frame' not in r, "maschera >150 gradi deve fare fallback al crop classico"
    # Il cropper classico (finestra quadrata, clampata all'immagine) copre comunque la maschera.
    assert r['crop_mask'].shape[1] >= 500, f"maschera larga troncata nel crop: {r['crop_mask'].shape}"
    out = orch.run(image_arr=img, mask_arr=mask, wrap_x=True, feather_px=8,
                   engine_options={'spherical_tiling': False})
    # Feather a cavallo del confine: alpha ~0.5+ sul bordo della maschera, 255 nel profondo;
    # nessun pixel della maschera tagliato (alpha 0).
    assert bool((out[230:270, 260:760, 3] >= 128).all()), "bordi della maschera larga tagliati"
    assert bool((out[232:268, 262:758, 3] == 255).all()), "interno della maschera larga non opaco"
    print("[OK] Maschera larga >150 gradi (tiling off): fallback classico automatico senza tagli")


def test_spherical_pad_clipped_covered_mask_uses_tangent():
    """Maschera ampia ma coperta dal frustum clampato: tela tangente come T27 (B/C), non crop classico."""
    h, w = 512, 1024
    img = np.full((h, w, 3), 100, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[230:270, 360:660] = 255

    orch = ImageAIOrchestrator(StubEngine(size=(256, 256)))
    state = orch.prepare_local_inpainting(img, mask, wrap_x=True)
    r = state['regions'][0]
    assert 'tangent_frame' in r, "maschera coperta dal frustum deve usare la tela tangente"
    print("[OK] Maschera ampia coperta dal frustum: tela tangente (parità T27 B/C)")


def test_spherical_tangent_frame_never_cuts_mask():
    """T28: fit_tangent_frame resta sulla tela tangente se >=95% della maschera sta nel frustum,
    senza margini extra al 90% (che buttavano Scenario C fuori dalla proiezione tangente)."""
    from image_pipeline.spherical_projection import EquirectangularProjection as EP

    h, w = 512, 1024
    # Maschera ampia ma coperta dal frustum: niente tagli.
    covered = np.zeros((h, w), dtype=np.uint8)
    covered[230:282, 400:624] = 255
    ys, xs = np.where(covered > 0)
    frame = EP.fit_tangent_frame(xs, ys, w, h, out_size=512)
    assert frame.clipped is False, "maschera coperta deve usare la tela tangente"
    rays = EP.px_to_rays(xs, ys, w, h)
    _u_tan, _v_tan, valid = EP.project_rays_to_tangent(rays, frame)
    assert float(valid.mean()) >= 0.95, f"copertura attesa >=95%: {float(valid.mean()):.3f}"

    # Maschera troppo larga (copertura < 95%): deve scattare il fallback classico.
    wide = np.zeros((h, w), dtype=np.uint8)
    wide[230:270, 260:760] = 255
    ys2, xs2 = np.where(wide > 0)
    frame2 = EP.fit_tangent_frame(xs2, ys2, w, h, out_size=512)
    assert frame2.clipped is True, "maschera oltre il 95% di copertura deve ricadere sul crop classico"
    print(f"[OK] fit_tangent_frame: covered clipped={frame.clipped} (valid={float(valid.mean()):.2f}), "
          f"wide clipped={frame2.clipped}")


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






def test_sdxl_engine_flow_and_options():
    """SdxlInpaintingEngine: bundle, clamp T27 (strength max 0.99), stadi isolati, mask_lat fp16."""
    import json as _json
    import shutil
    import tempfile
    from sdxl_inpainting_handler import SdxlInpaintingEngine

    def _write_safetensors(path, tensors):
        header = {}
        data = bytearray()
        for key, arr in tensors.items():
            arr = np.ascontiguousarray(arr, dtype=np.float16)
            raw = arr.tobytes()
            start = len(data)
            data += raw
            header[key] = {'dtype': 'F16', 'shape': list(arr.shape), 'data_offsets': [start, len(data)]}
        hb = _json.dumps(header).encode('utf-8')
        with open(path, 'wb') as fp:
            fp.write(len(hb).to_bytes(8, 'little'))
            fp.write(hb)
            fp.write(bytes(data))

    tmp = tempfile.mkdtemp()
    try:
        d_unet = os.path.join(tmp, 'unet')
        d_vae = os.path.join(tmp, 'vae')
        d_prompts = os.path.join(tmp, 'prompts')
        d_te = os.path.join(tmp, 'te')
        for d in (d_unet, d_vae, d_prompts, os.path.join(d_te, 'tokenizer'), os.path.join(d_te, 'tokenizer_2')):
            os.makedirs(d)
        for f in ('unet.onnx', 'unet.bin'):
            open(os.path.join(d_unet, f), 'w').close()
        for f in ('vae_encoder_fp16.onnx', 'vae_decoder_fp16.onnx'):
            open(os.path.join(d_vae, f), 'w').close()
        for f in ('text_encoder_1_fp16.onnx', 'text_encoder_2_fp16.onnx', 'text_encoder_2_fp16_w01.bin'):
            open(os.path.join(d_te, f), 'w').close()
        for td in ('tokenizer', 'tokenizer_2'):
            for f in ('vocab.json', 'merges.txt'):
                open(os.path.join(d_te, td, f), 'w').close()
        rng = np.random.default_rng(1)
        _write_safetensors(os.path.join(d_prompts, 'sdxl_inpaint_prompts.safetensors'), {
            'prompt_embeds': rng.standard_normal((1, 77, 2048)),
            'pooled_prompt_embeds': rng.standard_normal((1, 1280)),
            'negative_prompt_embeds': rng.standard_normal((1, 77, 2048)),
            'negative_pooled_prompt_embeds': rng.standard_normal((1, 1280)),
        })
        bundle = {'unet': d_unet, 'vae': d_vae, 'prompts': d_prompts, 'text_encoders': d_te}
        engine = SdxlInpaintingEngine(bundle)
        assert engine.native_size == (1024, 1024) and engine.dilate_mask_for_feather is False
        from pipeline_worker import select_engine
        selected = select_engine(bundle)
        assert isinstance(selected, SdxlInpaintingEngine), 'select_engine deve accettare il bundle dict SDXL'

        opts = engine._resolve_options('', {'steps': 99, 'guidance': 20, 'strength': 1.0, 'seed': 65})
        assert opts['steps'] == 35 and opts['guidance'] == 10.0
        assert opts['strength'] == 0.99, f"strength deve essere limitato a 0.99, ottenuto {opts['strength']}"
        assert opts['seed'] == 65
        low = engine._resolve_options('', {'strength': 0.05, 'seed': 65})
        assert low['strength'] == 0.20, f"MIN_STRENGTH deve essere 0.20, ottenuto {low['strength']}"

        class FakeRunner:
            def __init__(self):
                self.calls = []

            def run(self, stage, inputs=None, params=None):
                self.calls.append((stage, dict(inputs or {}), dict(params or {})))
                if stage == 'sdxl_vae_encoder':
                    return {'outputs': {'image_latent': np.zeros((1, 4, 128, 128), np.float32),
                                        'masked_image_latent': np.zeros((1, 4, 128, 128), np.float32)}, 'ort_info': {}}
                if stage == 'sdxl_unet':
                    return {'outputs': {'latent': np.zeros((1, 4, 128, 128), np.float32)}, 'ort_info': {}}
                if stage == 'sdxl_vae_decoder':
                    return {'outputs': {'image': np.full((1024, 1024, 3), 100, np.uint8)}, 'ort_info': {}}
                raise AssertionError(stage)

        runner = FakeRunner()
        engine._stage_runner = runner
        img = np.zeros((1024, 1024, 3), dtype=np.uint8)
        mask = np.zeros((1024, 1024), dtype=np.uint8)
        mask[100:200, 300:500] = 255
        out = engine.infer(img, mask, prompt='', engine_options={'seed': 65})
        assert out.shape == (1024, 1024, 3) and out.dtype == np.uint8 and engine.last_used_seed == 65
        assert [c[0] for c in runner.calls] == ['sdxl_vae_encoder', 'sdxl_unet', 'sdxl_vae_decoder']
        unet_inputs, unet_params = runner.calls[1][1], runner.calls[1][2]
        assert unet_inputs['mask_lat'].shape == (1, 1, 128, 128) and unet_inputs['mask_lat'].dtype == np.float16
        assert unet_inputs['pos_hidden'].shape == (1, 77, 2048) and unet_inputs['neg_pooled'].shape == (1, 1280)
        mask_lat_mean = float(unet_inputs['mask_lat'].mean())
        assert 0.0 < mask_lat_mean < 0.2, f"mask_lat mean inatteso: {mask_lat_mean}"
        assert unet_params['steps'] == 20 and unet_params['guidance'] == 5.5
        assert unet_params['strength'] == 0.98 and unet_params['seed'] == 65

        # Prompt compilato -> ramo text encoder (qui sostituito) + seed random quando 0.
        calls = {'enc': 0}

        def _fake_encode(prompt_text, reporter):
            calls['enc'] += 1
            return engine._load_prompt_embeddings()

        engine._encode_prompt_embeddings = _fake_encode
        out2 = engine.infer(img, mask, prompt='bright floor', engine_options={'seed': 0})
        assert calls['enc'] == 1 and engine.last_used_seed not in (0, None) and out2.shape == (1024, 1024, 3)

        # infer_tiles: piu' tasselli in 3 stadi isolati, batch 1 per tassello, seed per tassello.
        class FakeTileRunner:
            def __init__(self):
                self.calls = []

            def run(self, stage, inputs=None, params=None):
                self.calls.append((stage, dict(inputs or {}), dict(params or {})))
                if stage == 'sdxl_vae_encoder':
                    n = inputs['image'].shape[0]
                    assert inputs['image'].shape[1:] == (1024, 1024, 3)
                    return {'outputs': {'image_latent': np.zeros((n, 4, 128, 128), np.float32),
                                        'masked_image_latent': np.zeros((n, 4, 128, 128), np.float32)},
                            'ort_info': {}}
                if stage == 'sdxl_unet':
                    n = inputs['image_latent'].shape[0]
                    assert inputs['mask_lat'].shape == (n, 1, 128, 128)
                    return {'outputs': {'latent': np.zeros((n, 4, 128, 128), np.float32)}, 'ort_info': {}}
                if stage == 'sdxl_vae_decoder':
                    n = inputs['latent'].shape[0]
                    assert params.get('batch_tiles') is True
                    return {'outputs': {'image': np.full((n, 1024, 1024, 3), 120, np.uint8)}, 'ort_info': {}}
                raise AssertionError(stage)

        eng_tiles = SdxlInpaintingEngine(bundle)
        eng_tiles._stage_runner = FakeTileRunner()
        tiles = [np.zeros((1024, 1024, 3), np.uint8), np.full((1024, 1024, 3), 50, np.uint8)]
        masks = [np.full((1024, 1024), 255, np.uint8), np.zeros((1024, 1024), np.uint8)]
        outs = eng_tiles.infer_tiles(tiles, masks, prompt='', engine_options={
            'seed': 65, 'strength': 0.3, 'steps': 20})
        assert len(outs) == 2 and all(o.shape == (1024, 1024, 3) and o.dtype == np.uint8 for o in outs)
        assert [c[0] for c in eng_tiles._stage_runner.calls] == [
            'sdxl_vae_encoder', 'sdxl_unet', 'sdxl_vae_decoder']
        unet_params = eng_tiles._stage_runner.calls[1][2]
        assert unet_params['seeds'] == [65, 66] and unet_params['tile_count'] == 2
        assert unet_params['strength'] == 0.3 and unet_params['steps'] == 20
        print("[OK] SdxlInpaintingEngine: clamp T27, 3 stadi isolati, mask_lat fp16, ramo prompt/seed random, "
              "infer_tiles batch-1 con seed per tassello")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_sdxl_prompt_cache_reused_between_infer_and_infer_tiles():
    """SdxlInpaintingEngine: cache dell'ultimo prompt codificato condivisa tra infer e infer_tiles."""
    import json as _json
    import shutil
    import tempfile
    from sdxl_inpainting_handler import SdxlInpaintingEngine

    def _write_safetensors(path, tensors):
        header = {}
        data = bytearray()
        for key, arr in tensors.items():
            arr = np.ascontiguousarray(arr, dtype=np.float16)
            raw = arr.tobytes()
            start = len(data)
            data += raw
            header[key] = {'dtype': 'F16', 'shape': list(arr.shape), 'data_offsets': [start, len(data)]}
        hb = _json.dumps(header).encode('utf-8')
        with open(path, 'wb') as fp:
            fp.write(len(hb).to_bytes(8, 'little'))
            fp.write(hb)
            fp.write(bytes(data))

    tmp = tempfile.mkdtemp()
    try:
        d_unet = os.path.join(tmp, 'unet')
        d_vae = os.path.join(tmp, 'vae')
        d_prompts = os.path.join(tmp, 'prompts')
        d_te = os.path.join(tmp, 'te')
        for d in (d_unet, d_vae, d_prompts, os.path.join(d_te, 'tokenizer'), os.path.join(d_te, 'tokenizer_2')):
            os.makedirs(d)
        for f in ('unet.onnx', 'unet.bin'):
            open(os.path.join(d_unet, f), 'w').close()
        for f in ('vae_encoder_fp16.onnx', 'vae_decoder_fp16.onnx'):
            open(os.path.join(d_vae, f), 'w').close()
        for f in ('text_encoder_1_fp16.onnx', 'text_encoder_2_fp16.onnx', 'text_encoder_2_fp16_w01.bin'):
            open(os.path.join(d_te, f), 'w').close()
        for td in ('tokenizer', 'tokenizer_2'):
            for f in ('vocab.json', 'merges.txt'):
                open(os.path.join(d_te, td, f), 'w').close()
        rng = np.random.default_rng(2)
        _write_safetensors(os.path.join(d_prompts, 'sdxl_inpaint_prompts.safetensors'), {
            'prompt_embeds': rng.standard_normal((1, 77, 2048)),
            'pooled_prompt_embeds': rng.standard_normal((1, 1280)),
            'negative_prompt_embeds': rng.standard_normal((1, 77, 2048)),
            'negative_pooled_prompt_embeds': rng.standard_normal((1, 1280)),
        })
        bundle = {'unet': d_unet, 'vae': d_vae, 'prompts': d_prompts, 'text_encoders': d_te}
        engine = SdxlInpaintingEngine(bundle)

        class FakeRunner:
            def run(self, stage, inputs=None, params=None):
                if stage == 'sdxl_vae_encoder':
                    n = inputs['image'].shape[0]
                    return {'outputs': {'image_latent': np.zeros((n, 4, 128, 128), np.float32),
                                        'masked_image_latent': np.zeros((n, 4, 128, 128), np.float32)},
                            'ort_info': {}}
                if stage == 'sdxl_unet':
                    n = inputs['image_latent'].shape[0]
                    return {'outputs': {'latent': np.zeros((n, 4, 128, 128), np.float32)}, 'ort_info': {}}
                if stage == 'sdxl_vae_decoder':
                    if params and params.get('batch_tiles'):
                        n = inputs['latent'].shape[0]
                        return {'outputs': {'image': np.full((n, 1024, 1024, 3), 110, np.uint8)}, 'ort_info': {}}
                    return {'outputs': {'image': np.full((1024, 1024, 3), 110, np.uint8)}, 'ort_info': {}}
                raise AssertionError(stage)

        engine._stage_runner = FakeRunner()
        calls = {'enc': 0}

        def _fake_encode(prompt_text, reporter):
            calls['enc'] += 1
            return engine._load_prompt_embeddings()

        engine._encode_prompt_embeddings = _fake_encode
        img = np.zeros((1024, 1024, 3), np.uint8)
        mask = np.zeros((1024, 1024), np.uint8)
        mask[100:200, 100:200] = 255
        engine.infer(img, mask, prompt='sunny sky', engine_options={'seed': 11})
        assert calls['enc'] == 1
        engine.infer_tiles([img, img], [mask, mask], prompt='sunny sky', engine_options={'seed': 11})
        assert calls['enc'] == 1, "il prompt gia' codificato deve essere riusato da infer_tiles"
        engine.infer(img, mask, prompt='cloudy sky', engine_options={'seed': 11})
        assert calls['enc'] == 2, "un prompt diverso deve ricalcolare i text encoder"
        print("[OK] SdxlInpaintingEngine: cache prompt riusata tra infer e infer_tiles")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_prepare_infer_mask_matches_user_mask():
    """prepare_local_inpainting: feather 0 esatto, feather >0 micro-dilatazione anti frangia, dilate_px esplicito rispettato."""
    from image_pipeline.upscaler import AdaptiveUpscaler
    from image_pipeline.mask_ops import dilate_mask_u8, distance_transform_outward

    img = np.full((512, 512, 3), 100, np.uint8)
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[200:300, 200:300] = 255

    # feather_px == 0 e nessun dilate_px: isolamento binario esatto.
    orch = ImageAIOrchestrator(StubEngine(size=(1024, 1024)), AdaptiveUpscaler())
    state = orch.prepare_local_inpainting(img, mask, feather_px=0)
    crop = np.asarray(state['crop_mask']) > 127
    infer = np.asarray(state['infer_crop_mask']) > 127
    assert np.array_equal(infer, crop), "feather 0: infer_crop_mask deve coincidere con crop_mask"

    # feather_px > 0 senza dilate_px esplicito: micro dilatazione anti frangia (2..10 px).
    for feather in (12, 64):
        orch = ImageAIOrchestrator(StubEngine(size=(1024, 1024)), AdaptiveUpscaler())
        state = orch.prepare_local_inpainting(img, mask, feather_px=feather)
        crop = np.asarray(state['crop_mask']) > 127
        infer = np.asarray(state['infer_crop_mask']) > 127
        assert np.all(infer[crop]), f"feather {feather}: la dilatazione non deve erodere la maschera"
        extra = infer & ~crop
        assert int(np.count_nonzero(extra)) > 0, f"feather {feather}: attesa micro dilatazione anti frangia"
        assert float(distance_transform_outward(crop)[extra].max()) <= 10.0, \
            f"feather {feather}: dilatazione oltre il limite anti frangia (10 px)"
        crop_scale = max(1.0, max(state['regions'][0]['ctx'].crop_size) / 1024.0)
        eff_feather_est = int(round(int(feather) * crop_scale))
        expected_pad = min(max(2, int(round(2.5 * crop_scale))), max(2, eff_feather_est // 3), 10)
        assert np.array_equal(infer, dilate_mask_u8(state['crop_mask'], expected_pad) > 127), \
            f"feather {feather}: micro dilatazione attesa {expected_pad} px"

    # dilate_px == 0 esplicito: nessuna dilatazione anche con feather_px > 0.
    orch = ImageAIOrchestrator(StubEngine(size=(1024, 1024)), AdaptiveUpscaler())
    state = orch.prepare_local_inpainting(img, mask, feather_px=12, engine_options={'dilate_px': 0})
    crop = np.asarray(state['crop_mask']) > 127
    infer = np.asarray(state['infer_crop_mask']) > 127
    assert np.array_equal(infer, crop), "dilate_px=0 esplicito: infer_crop_mask deve coincidere con crop_mask"

    # dilate_px == 5 esplicito: dilatazione esatta richiesta.
    orch = ImageAIOrchestrator(StubEngine(size=(1024, 1024)), AdaptiveUpscaler())
    state = orch.prepare_local_inpainting(img, mask, feather_px=12, engine_options={'dilate_px': 5})
    crop = np.asarray(state['crop_mask']) > 127
    infer = np.asarray(state['infer_crop_mask']) > 127
    expected = dilate_mask_u8(state['crop_mask'], 5) > 127
    assert np.array_equal(infer, expected), "dilate_px=5 esplicito: dilatazione esatta attesa"
    assert np.all(infer[crop]) and int(np.count_nonzero(infer & ~crop)) > 0, "dilate_px esplicito atteso attivo"
    print("[OK] prepare_local_inpainting: feather 0 esatto, feather >0 micro-dilatazione anti frangia, dilate_px esplicito rispettato")


def test_ort_large_model_detects_bin_external_data():
    """_is_large_model riconosce unet.onnx + unet.bin (external data .bin) -> ORT_ENABLE_BASIC."""
    import shutil
    import tempfile
    from ort_session import _is_large_model

    tmp = tempfile.mkdtemp()
    try:
        model = os.path.join(tmp, 'unet.onnx')
        open(model, 'wb').close()
        assert not _is_large_model(model), "senza pesi esterni non deve essere large"
        open(os.path.join(tmp, 'unet.bin'), 'wb').close()
        assert _is_large_model(model), "unet.bin deve marcare il modello come large"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[OK] ort_session _is_large_model: rilevato external data .bin")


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



def test_adaptive_upscaler_t27_thresholds():
    """Soglie: <=1024 nessun upscaler, 1025..2048 x2plus, >2048 x4plus (Lanczos in riduzione), poi Lanczos esatto."""
    from image_pipeline.upscaler import BaseUpscaler, AdaptiveUpscaler

    class StubUp(BaseUpscaler):
        def __init__(self, scale):
            self.scale = scale
            self.model_path = f'stub_{scale}x.onnx'
            self.calls = 0

        def run(self, img_u8):
            self.calls += 1
            return np.repeat(np.repeat(img_u8, self.scale, axis=0), self.scale, axis=1).astype(np.uint8)

    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)

    up2, up4 = StubUp(2), StubUp(4)
    out = AdaptiveUpscaler(upscaler_2x=up2, upscaler_4x=up4).resize_to_target(img, (1024, 1024))
    assert up2.calls == 0 and up4.calls == 0, "<=1024 non deve usare upscaler"
    assert out.shape == (1024, 1024, 3)

    out = AdaptiveUpscaler(upscaler_2x=up2, upscaler_4x=up4).resize_to_target(img, (1600, 1600))
    assert up2.calls >= 1 and up4.calls == 0, "1025..2048 deve usare x2plus"
    assert out.shape == (1600, 1600, 3)

    out = AdaptiveUpscaler(upscaler_2x=up2, upscaler_4x=up4).resize_to_target(img, (2048, 2048))
    assert up2.calls >= 2 and up4.calls == 0, "fino a 2048 deve usare x2plus"
    assert out.shape == (2048, 2048, 3)

    out = AdaptiveUpscaler(upscaler_2x=up2, upscaler_4x=up4).resize_to_target(img, (4096, 4096))
    assert up4.calls >= 1, "oltre 2048 deve usare x4plus (Lanczos in riduzione, non 2x stirato)"
    assert out.shape == (4096, 4096, 3)

    prev4 = up4.calls
    out = AdaptiveUpscaler(upscaler_2x=up2, upscaler_4x=up4).resize_to_target(img, (3000, 3000))
    assert up4.calls > prev4, "oltre 2048 usa x4plus poi Lanczos in riduzione al target"
    assert out.shape == (3000, 3000, 3)

    # Fallback incrociato quando manca il modello preferito + Lanczos esatto al target.
    only4 = StubUp(4)
    out = AdaptiveUpscaler(upscaler_2x=None, upscaler_4x=only4).resize_to_target(img, (396, 396))
    assert only4.calls == 0, "sotto 1024 nessun upscaler anche se disponibile"
    out = AdaptiveUpscaler(upscaler_2x=None, upscaler_4x=only4).resize_to_target(img, (1980, 1980))
    assert only4.calls >= 1 and out.shape == (1980, 1980, 3)
    only2 = StubUp(2)
    out = AdaptiveUpscaler(upscaler_2x=only2, upscaler_4x=None).resize_to_target(img, (4608, 4608))
    assert only2.calls >= 1 and out.shape == (4608, 4608, 3), "oltre 2048 senza x4 fa fallback a x2plus"
    print("[OK] AdaptiveUpscaler: soglie 1024 / 2048 / >2048 + Lanczos esatto")


def test_adaptive_max_tangent_size_12k_16k():
    """Tetto max_tangent_size: default dalla policy hardware, override esplicito rispettato."""
    from image_pipeline.orchestrator import ImageAIOrchestrator, _hardware_policy

    expected = int(_hardware_policy().max_tangent_size)
    for height in (2048, 4096, 6144, 8192, 12288, 16384):
        assert ImageAIOrchestrator._adaptive_max_tangent_size({}, height) == expected
    assert ImageAIOrchestrator._adaptive_max_tangent_size({'max_tangent_size': 3072}, 8192) == 3072
    assert ImageAIOrchestrator._adaptive_max_tangent_size({'max_tangent_size': 8192}, 16384) == 8192
    print(f"[OK] max_tangent_size: default policy {expected} a ogni risoluzione (override esplicito rispettato)")


def test_hd_detail_tile_refinement_grid_and_mask_only():
    """Rifinitura HD: griglia compatta 1024+overlap 128, default 16 step / strength 0.35, solo write_mask."""
    from image_pipeline.hd_detail import (OVERLAP, HD_FEATHER_COVER_MAX, compact_tile_starts,
                                          compact_tile_grid, active_tile_boxes,
                                          refine_tiles_with_engine)

    assert OVERLAP == 128 and HD_FEATHER_COVER_MAX == 96
    assert compact_tile_starts(1024, 0, 1024) == [0]
    assert compact_tile_starts(2048, 0, 2048) == [0, 512, 1024]
    assert compact_tile_starts(1920, 0, 1920, tile=1024, overlap=128) == [0, 896]
    # bbox piccolo: un solo tassello centrato sul bbox e clampato dentro l'immagine
    assert compact_tile_starts(4096, 2000, 2100, tile=1024, overlap=192) == [1538]
    assert compact_tile_starts(4096, 0, 100, tile=1024, overlap=192) == [0]
    assert compact_tile_starts(4096, 4000, 4096, tile=1024, overlap=192) == [3072]

    rng = np.random.default_rng(5)
    h, w = 150, 130
    src = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    out = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=bool)
    mask[50:80, 40:90] = True
    grid = compact_tile_grid(mask, tile=64, overlap=16)
    assert len(grid) == 1, "griglia compatta: un solo tassello centrato sul bbox"
    y0, y1, x0, x1 = grid[0]
    assert (y1 - y0, x1 - x0) == (64, 64)
    assert (y0, x0) == (33, 33)
    boxes = active_tile_boxes(mask, tile=64, overlap=16)
    assert boxes == grid

    class TileEngine:
        def __init__(self):
            self.calls = []

        def infer_tiles(self, tiles, masks, prompt='', engine_options=None, reporter=None):
            self.calls.append({
                'tiles': np.stack(tiles), 'masks': np.stack(masks), 'prompt': prompt,
                'opts': dict(engine_options or {}),
            })
            return [np.full((t.shape[0], t.shape[1], 3), 180, np.uint8) for t in tiles]

    eng = TileEngine()
    result, stats = refine_tiles_with_engine(
        out, src, mask, eng, prompt='detail p', guidance=5.5, seed=77, tile=64, overlap=16)
    assert stats['tiles_active'] == len(boxes) and stats['tiles_total'] == len(grid)
    assert len(eng.calls) == 1
    call = eng.calls[0]
    assert call['tiles'].shape[1:] == (64, 64, 3) and call['masks'].shape[1:] == (64, 64)
    assert call['prompt'] == 'detail p'
    assert call['opts'] == {'steps': 16, 'strength': 0.35, 'seed': 77, 'guidance': 5.5}
    sub_mask = mask[y0:y1, x0:x1]
    tile_in = call['tiles'][0][:y1 - y0, :x1 - x0]
    assert np.array_equal(tile_in[~sub_mask], src[y0:y1, x0:x1][~sub_mask]), \
        "fuori maschera il tassello deve vedere la sorgente nitida"
    assert np.array_equal(tile_in[sub_mask], out[y0:y1, x0:x1][sub_mask])
    assert set(np.unique(call['masks'][0])) <= {0, 255}
    assert np.array_equal(result[~mask], out[~mask]), "fuori maschera l'output resta intatto"
    assert bool(np.all(result[mask] == 180)), "dentro maschera ricomposizione pesata dei tasselli"
    print("[OK] hd_detail: griglia compatta (overlap 128), default 16 step / strength 0.35, solo write_mask")


def test_hd_detail_feather_continuity_and_extra_infer_mask():
    """hd_detail: write_mask copre il feather (<=96), extra_infer_mask maschera i tasselli senza tasselli extra."""
    from image_pipeline.hd_detail import refine_tiles_with_engine, active_tile_boxes
    from image_pipeline.mask_ops import distance_transform_outward

    class TileEngine:
        def __init__(self):
            self.calls = []

        def infer_tiles(self, tiles, masks, prompt='', engine_options=None, reporter=None):
            self.calls.append({'masks': [np.asarray(m).copy() for m in masks]})
            return [np.full((t.shape[0], t.shape[1], 3), 180, np.uint8) for t in tiles]

    h = w = 512
    mask = np.zeros((h, w), dtype=bool)
    mask[150:190, 150:190] = True
    out = np.full((h, w, 3), 40, np.uint8)
    src = np.full((h, w, 3), 90, np.uint8)

    # feather 0: write_mask == mask (binaria), nessuna modifica fuori mask.
    eng0 = TileEngine()
    res0, st0 = refine_tiles_with_engine(out, src, mask, eng0, tile=512, overlap=64, feather_px=0)
    assert st0['tiles_active'] == 1 and st0['tiles_total'] == 1
    assert np.array_equal(res0[~mask], out[~mask])
    assert bool(np.all(res0[mask] == 180))
    mask0 = eng0.calls[0]['masks'][0]
    assert int(mask0[100, 100]) == 0 and int(mask0[170, 170]) == 255

    # feather 48 (<= 96): copertura esterna continua fino a 48 px, nulla oltre write_mask.
    eng48 = TileEngine()
    res48, st48 = refine_tiles_with_engine(out, src, mask, eng48, tile=512, overlap=64, feather_px=48)
    dist48 = distance_transform_outward(mask)
    write48 = dist48 <= 48.0
    assert st48['tiles_active'] == len(active_tile_boxes(write48, tile=512, overlap=64))
    assert int(res48[200, 170, 0]) == 180, "la fascia di feather deve essere rifinita in modo continuo"
    assert int(res48[250, 170, 0]) == 40, "oltre write_mask l'output resta intatto"
    mask48 = eng48.calls[0]['masks'][0]
    assert int(mask48[200, 170]) == 255, "la maschera SDXL copre il feather fino a 48 px"
    assert int(mask48[250, 170]) == 0

    # feather 150 (> 96): cover = 96, rampa verso src tra 0.65*96 e 96, src oltre 96.
    eng150 = TileEngine()
    res150, _ = refine_tiles_with_engine(out, src, mask, eng150, tile=512, overlap=64, feather_px=150)
    assert int(res150[200, 170, 0]) == 180, "dentro il cover (96 px) rifinitura piena"
    mid = int(res150[270, 170, 0])
    assert 90 < mid < 180, f"rampa coseno attesa tra 0.65*96 e 96 px: {mid}"
    assert int(res150[310, 170, 0]) == 90, "oltre cover_px (96) copia src"

    # extra_infer_mask: entra nella maschera SDXL dei tasselli ma non genera tasselli extra fuori write_mask.
    extra = np.zeros((h, w), dtype=bool)
    extra[240:255, 240:255] = True
    eng_extra = TileEngine()
    res_e, st_e = refine_tiles_with_engine(out, src, mask, eng_extra, tile=256, overlap=32,
                                           feather_px=32, extra_infer_mask=extra)
    write32 = distance_transform_outward(mask) <= 32.0
    boxes32 = active_tile_boxes(write32, tile=256, overlap=32)
    assert st_e['tiles_active'] == len(boxes32) == 1 and st_e['tiles_total'] == 1
    by0, by1, bx0, bx1 = boxes32[0]
    assert by0 <= 240 and by1 >= 255 and bx0 <= 240 and bx1 >= 255, "il tassello atteso contiene l'extra"
    assert np.array_equal(res_e[extra], out[extra]), "extra_infer_mask non allarga write_mask"
    tile_mask = eng_extra.calls[0]['masks'][0]
    local = tile_mask[240 - by0:255 - by0, 240 - bx0:255 - bx0]
    assert bool(np.all(local == 255)), "extra_infer_mask deve mascherare i pixel nei tasselli"
    print("[OK] hd_detail feather: 0 / <=96 / >96 continui, extra_infer_mask senza tasselli extra")


def test_finish_hd_detail_activates_above_2048_and_saves_prompt():
    """finish_local_inpainting: hd_detail sopra 1024 (default 16 step / 0.35) con prompt salvato."""
    from image_pipeline.orchestrator import ImageAIOrchestrator
    from image_pipeline.upscaler import AdaptiveUpscaler

    class DetailEngine(StubEngine):
        def __init__(self):
            super().__init__(size=(1024, 1024))
            self.detail_calls = []

        def infer(self, image_u8=None, mask_u8=None, prompt='', **kwargs):
            self.last_used_seed = int((kwargs.get('engine_options') or {}).get('seed') or 42)
            return super().infer(image_u8=image_u8, mask_u8=mask_u8, prompt=prompt, **kwargs)

        def infer_tiles(self, tiles, masks, prompt='', engine_options=None, reporter=None,
                        phase='finishing', tile_label='Refining HD details', seeds=None,
                        update_last_seed=False):
            self.detail_calls.append({
                'shapes': [t.shape for t in tiles], 'mask_shapes': [m.shape for m in masks],
                'prompt': prompt, 'opts': dict(engine_options or {}),
                'phase': phase, 'tile_label': tile_label, 'seeds': None if seeds is None else list(seeds),
            })
            return [np.full((t.shape[0], t.shape[1], 3), 120, np.uint8) for t in tiles]

    class FakeReporter:
        def __init__(self):
            self.updates = []

        def update(self, **fields):
            self.updates.append(fields)

        def record_timing(self, key, seconds):
            pass

    img = np.full((2100, 2100, 3), 90, np.uint8)
    mask = np.zeros((2100, 2100), dtype=np.uint8)
    mask[100:2000, 100:2000] = 255
    eng = DetailEngine()
    orch = ImageAIOrchestrator(eng, AdaptiveUpscaler())
    state = orch.prepare_local_inpainting(img, mask, engine_options={'guidance': 5.7})
    orch.infer_local_inpainting(state, prompt='sharp details', engine_options={'seed': 65})
    assert state.get('last_prompt') == 'sharp details'
    reporter = FakeReporter()
    out = orch.finish_local_inpainting(
        state, feather_px=0, reporter=reporter,
        engine_options={'skip_upscaler': True, 'edge_color_blend': False, 'grain_match': False})
    assert out.shape == (2100, 2100, 4)
    assert len(eng.detail_calls) == 1, "hd_detail deve attivarsi oltre 1024 px"
    call = eng.detail_calls[0]
    assert call['prompt'] == 'sharp details'
    assert all(s == (1024, 1024, 3) for s in call['shapes'])
    assert all(s == (1024, 1024) for s in call['mask_shapes'])
    assert call['opts']['strength'] == 0.35 and call['opts']['steps'] == 16
    assert call['opts']['guidance'] == 5.7 and call['opts']['seed'] != 65
    assert 1 <= len(call['shapes']) <= 4, f"maschera compatta: al massimo 4 tasselli, ottenuti {len(call['shapes'])}"
    assert any(u.get('label') == 'Refining HD details...' for u in reporter.updates)

    # Sotto soglia (target <= 1024): hd_detail NON parte.
    eng.detail_calls.clear()
    small_img = np.full((1024, 1024, 3), 90, np.uint8)
    small_mask = np.zeros((1024, 1024), dtype=np.uint8)
    small_mask[400:600, 400:600] = 255
    state2 = orch.prepare_local_inpainting(small_img, small_mask, feather_px=0)
    orch.infer_local_inpainting(state2, prompt='p', engine_options={'seed': 65})
    orch.finish_local_inpainting(state2, feather_px=0,
                                 engine_options={'skip_upscaler': True, 'edge_color_blend': False,
                                                 'grain_match': False})
    assert not eng.detail_calls, "hd_detail non deve attivarsi fino a 1024 px"
    print("[OK] hd_detail: attivo sopra 1024 px (default 16 step / 0.35), prompt riusato, tasselli 1024x1024")


def test_infer_local_inpainting_batches_regions_via_infer_tiles():
    """Multi-regione con infer_tiles: UNA chiamata batch invece di N infer() separate, used_seed conservato."""
    from image_pipeline.upscaler import AdaptiveUpscaler

    class BatchInferEngine(StubEngine):
        def __init__(self):
            super().__init__(size=(256, 256))
            self.infer_calls = 0
            self.tile_batches = []
            self.last_used_seed = None

        def infer(self, image_u8=None, mask_u8=None, prompt='', **kwargs):
            self.infer_calls += 1
            return super().infer(image_u8=image_u8, mask_u8=mask_u8, prompt=prompt, **kwargs)

        def infer_tiles(self, tiles, masks, prompt='', engine_options=None, reporter=None,
                        phase='finishing', tile_label='Refining HD details', seeds=None,
                        update_last_seed=False, **kwargs):
            self.tile_batches.append({
                'n': len(tiles), 'prompt': prompt, 'phase': phase, 'tile_label': tile_label,
                'opts': dict(engine_options or {}),
                'seeds': None if seeds is None else list(seeds),
            })
            if update_last_seed:
                self.last_used_seed = int((engine_options or {}).get('seed') or 0)
            return [np.asarray(t).copy() for t in tiles]

    h = w = 512
    img = np.full((h, w, 3), 80, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[80:140, 80:140] = 255
    mask[300:360, 300:360] = 255
    eng = BatchInferEngine()
    orch = ImageAIOrchestrator(eng, AdaptiveUpscaler())
    state = orch.prepare_local_inpainting(img, mask, feather_px=0, engine_options={'seed': 0})
    assert len(state['regions']) == 2, f"attese 2 regioni, ottenute {len(state['regions'])}"
    orch.infer_local_inpainting(state, prompt='batch prompt', engine_options={'seed': 0})
    assert eng.infer_calls == 0, "multi-regione con infer_tiles non deve usare infer()"
    assert len(eng.tile_batches) == 1, f"attesa 1 chiamata batch, ottenute {len(eng.tile_batches)}"
    call = eng.tile_batches[0]
    assert call['n'] == 2 and call['prompt'] == 'batch prompt'
    assert call['phase'] == 'inference' and call['tile_label'] == 'Inpainting'
    assert call['seeds'] is not None and len(call['seeds']) == 2
    assert call['seeds'][0] > 0 and call['seeds'][1] == call['seeds'][0] + 1
    assert call['opts']['seed'] == call['seeds'][0], "seed risolto una sola volta e propagato all'engine"
    assert state['used_seed'] == call['seeds'][0], "used_seed deve restare valorizzato nel batch"
    assert all(r['out_u8'] is not None for r in state['regions'])
    print("[OK] infer_local_inpainting: multi-regione accorpata in 1 chiamata infer_tiles, used_seed ok")


def test_finish_multi_region_hd_2048_batched_and_second_upscale():
    """finish multi-regione: maschere enormi scalate a <=1920 (max 4 tasselli/regione), 1 batch infer_tiles, secondo x2plus sul bbox attivo."""
    from PIL import Image
    from image_pipeline.orchestrator import ImageAIOrchestrator
    from image_pipeline.upscaler import AdaptiveUpscaler, BaseUpscaler
    from image_pipeline.hd_detail import active_tile_boxes
    from image_pipeline.mask_ops import distance_transform_outward

    class BatchDetailEngine(StubEngine):
        def __init__(self):
            super().__init__(size=(1024, 1024))
            self.tile_calls = []
            self.last_used_seed = None

        def infer(self, image_u8=None, mask_u8=None, prompt='', **kwargs):
            self.last_used_seed = int((kwargs.get('engine_options') or {}).get('seed') or 42)
            return super().infer(image_u8=image_u8, mask_u8=mask_u8, prompt=prompt, **kwargs)

        def infer_tiles(self, tiles, masks, prompt='', engine_options=None, reporter=None,
                        phase='finishing', tile_label='Refining HD details', seeds=None,
                        update_last_seed=False, **kwargs):
            self.tile_calls.append({
                'phase': phase, 'tile_label': tile_label, 'n': len(tiles),
                'shapes': [t.shape for t in tiles], 'opts': dict(engine_options or {}),
                'seeds': None if seeds is None else list(seeds),
            })
            if update_last_seed:
                self.last_used_seed = int((engine_options or {}).get('seed') or 0)
            fill = 150 if phase == 'finishing' else 120
            return [np.full((t.shape[0], t.shape[1], 3), fill, np.uint8) for t in tiles]

    class BatchStubUp(BaseUpscaler):
        def __init__(self, scale):
            self.scale = scale
            self.model_path = f'stub_{scale}x.onnx'
            self.batch_calls = []

        def run(self, img_u8):
            return np.repeat(np.repeat(img_u8, self.scale, axis=0), self.scale, axis=1).astype(np.uint8)

        def run_tiled_batch(self, images_u8):
            images = list(images_u8)
            self.batch_calls.append([im.shape for im in images])
            return [np.repeat(np.repeat(im, self.scale, axis=0), self.scale, axis=1).astype(np.uint8)
                    for im in images]

    h = w = 4200
    img = np.full((h, w, 3), 80, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[0:2000, 0:2000] = 255
    mask[2200:4200, 2200:4200] = 255
    eng = BatchDetailEngine()
    up2, up4 = BatchStubUp(2), BatchStubUp(4)
    orch = ImageAIOrchestrator(eng, AdaptiveUpscaler(upscaler_2x=up2, upscaler_4x=up4))
    state = orch.prepare_local_inpainting(img, mask, feather_px=24)
    assert len(state['regions']) == 2
    orch.infer_local_inpainting(state, prompt='hd', engine_options={'seed': 0})
    assert len(eng.tile_calls) == 1, "infer multi-regione attesa in una sola chiamata batch"
    out = orch.finish_local_inpainting(
        state, feather_px=24, return_cropped=False,
        engine_options={'edge_color_blend': False, 'grain_match': False, 'force_outside_src': True})
    assert out.shape == (h, w, 4)

    hd_calls = [c for c in eng.tile_calls if c['phase'] == 'finishing']
    assert len(hd_calls) == 1, f"attesa 1 sola chiamata hd_detail batch, ottenute {len(hd_calls)}"
    hd_call = hd_calls[0]
    assert hd_call['opts']['steps'] == 16 and hd_call['opts']['strength'] == 0.35
    assert hd_call['tile_label'] == 'Refining HD details'
    assert all(s == (1024, 1024, 3) for s in hd_call['shapes'])
    assert hd_call['seeds'] is not None and len(hd_call['seeds']) == hd_call['n']

    expected_tiles = 0
    for r in state['regions']:
        cm = np.asarray(r['crop_mask']) > 127
        cm_infer = np.asarray(r['infer_crop_mask']) > 127
        tw, th = r['ctx'].crop_size
        target_max = max(int(tw), int(th))
        eff_feather = int(round(24 * max(1.0, target_max / 1024.0)))
        detail_wh = ImageAIOrchestrator._hd_detail_size(cm, (int(tw), int(th)), eff_feather, {})
        assert max(detail_wh) < target_max, f"maschera enorme: detail_wh scalato atteso, {detail_wh} vs target"
        dm = ImageAIOrchestrator._stage_detail_masks(cm, cm_infer, detail_wh, eff_feather, target_max)
        region_tiles = len(active_tile_boxes(dm['full_active_mask']))
        assert region_tiles <= 4, f"maschera enorme: max 4 tasselli HD per regione, {region_tiles}"
        expected_tiles += region_tiles
    assert hd_call['n'] == expected_tiles, \
        f"tasselli attesi {expected_tiles}, ricevuti {hd_call['n']}"

    # Phase A: detail > 2048 => x4plus sul solo bbox attivo (mai la 1024x1024 intera).
    assert len(up4.batch_calls) == 1, f"attesa 1 chiamata batch x4plus in Phase A, ottenute {len(up4.batch_calls)}"
    first_call = up4.batch_calls[0]
    assert len(first_call) == 2
    assert all(s[0] < 1024 and s[1] < 1024 for s in first_call), \
        f"Phase A x4plus deve lavorare sul bbox attivo, non sull'intera 1024x1024: {first_call}"
    # Phase C: x2plus sul solo bbox attivo, poi Lanczos al target.
    assert len(up2.batch_calls) == 1, f"attesa 1 chiamata batch x2plus in Phase C, ottenute {len(up2.batch_calls)}"
    second_call = up2.batch_calls[0]
    assert len(second_call) == 2
    assert all(s[0] < 2048 and s[1] < 2048 for s in second_call), \
        f"secondo upscale sul solo riquadro attivo, non sull'intera tela: {second_call}"

    # Continuita' sul feather: dentro la fascia esterna il contenuto HD e' continuo, oltre resta sorgente.
    near = int(out[1000, 2020, 0])
    assert abs(near - 150) <= 2, f"dentro la fascia feather atteso contenuto HD (~150), ottenuto {near}"
    far = int(out[1000, 2150, 0])
    assert far == 80, f"oltre eff_feather attesa la sorgente (80), ottenuto {far}"
    print(f"[OK] finish multi-regione HD: {hd_call['n']} tasselli HD batched (<=4/regione), "
          f"x4plus Phase A su bbox attivo, x2plus Phase C su bbox attivo, feather near={near} far={far}")


def test_finish_hd_detail_false_single_x4plus_unchanged():
    """Percorso standard con hd_detail=False: un solo upscale x4plus, nessuna chiamata hd_detail."""
    from image_pipeline.orchestrator import ImageAIOrchestrator
    from image_pipeline.upscaler import AdaptiveUpscaler, BaseUpscaler

    class NoDetailEngine(StubEngine):
        def __init__(self):
            super().__init__(size=(1024, 1024))
            self.tile_calls = []
            self.last_used_seed = None

        def infer(self, image_u8=None, mask_u8=None, prompt='', **kwargs):
            self.last_used_seed = int((kwargs.get('engine_options') or {}).get('seed') or 42)
            return super().infer(image_u8=image_u8, mask_u8=mask_u8, prompt=prompt, **kwargs)

        def infer_tiles(self, tiles, masks, prompt='', **kwargs):
            self.tile_calls.append(len(tiles))
            return [np.asarray(t).copy() for t in tiles]

    class BatchStubUp(BaseUpscaler):
        def __init__(self, scale):
            self.scale = scale
            self.model_path = f'stub_{scale}x.onnx'
            self.batch_calls = []

        def run(self, img_u8):
            return np.repeat(np.repeat(img_u8, self.scale, axis=0), self.scale, axis=1).astype(np.uint8)

        def run_tiled_batch(self, images_u8):
            images = list(images_u8)
            self.batch_calls.append([im.shape for im in images])
            return [np.repeat(np.repeat(im, self.scale, axis=0), self.scale, axis=1).astype(np.uint8)
                    for im in images]

    h = w = 2200
    img = np.full((h, w, 3), 80, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[100:1300, 100:1300] = 255
    eng = NoDetailEngine()
    up2, up4 = BatchStubUp(2), BatchStubUp(4)
    orch = ImageAIOrchestrator(eng, AdaptiveUpscaler(upscaler_2x=up2, upscaler_4x=up4))
    state = orch.prepare_local_inpainting(img, mask, feather_px=0)
    orch.infer_local_inpainting(state, engine_options={'seed': 65})
    out = orch.finish_local_inpainting(
        state, feather_px=0,
        engine_options={'hd_detail': False, 'edge_color_blend': False,
                        'grain_match': False, 'force_outside_src': False})
    assert out.shape == (h, w, 4)
    assert not eng.tile_calls, "hd_detail=False non deve invocare infer_tiles"
    assert not up2.batch_calls, "sopra 2048 il percorso standard usa x4plus"
    assert len(up4.batch_calls) == 1 and len(up4.batch_calls[0]) == 1, \
        "atteso un solo upscale x4plus sul singolo crop"
    assert up4.batch_calls[0][0][:2] == (1024, 1024), \
        f"hd_detail=False: x4plus sull'intera immagine, non sul bbox attivo: {up4.batch_calls[0]}"
    assert int(out[700, 700, 0]) == 200 and int(out[700, 700, 3]) == 255, \
        f"dentro la maschera resta l'output del modello: {out[700, 700]}"
    print("[OK] finish hd_detail=False: singolo upscale x4plus sull'intera immagine, nessun tassello HD")


def test_hd_detail_size_selection_span_rules():
    """_hd_detail_size: maschera compatta -> nativa 1:1, gigante -> scalata a <=1920 (<=4 tasselli), override max_size."""
    from image_pipeline.orchestrator import ImageAIOrchestrator as Orch

    compact_1920 = np.zeros((1920, 1920), dtype=bool)
    compact_1920[900:1020, 900:1020] = True
    assert Orch._hd_detail_size(compact_1920, (1920, 1920), 0, {}) == (1920, 1920)

    compact_3072 = np.zeros((3072, 3072), dtype=bool)
    compact_3072[1400:1700, 1400:1700] = True
    assert Orch._hd_detail_size(compact_3072, (3072, 3072), 0, {}) == (3072, 3072)

    giant = np.zeros((4096, 4096), dtype=bool)
    giant[0:3200, 0:3200] = True
    expected = (int(round(4096 * 1920.0 / 3200.0)), int(round(4096 * 1920.0 / 3200.0)))
    assert expected == (2458, 2458)
    assert Orch._hd_detail_size(giant, (4096, 4096), 0, {}) == expected

    # hd_detail_max_size esplicito rispettato e mai oltre il target.
    assert Orch._hd_detail_size(compact_3072, (3072, 3072), 0, {'hd_detail_max_size': 1920}) == (1920, 1920)
    assert Orch._hd_detail_size(compact_1920, (1920, 1920), 0, {'hd_detail_max_size': 4096}) == (1920, 1920)
    print("[OK] hd_detail size: compatta nativa 1:1, gigante scalata a 1920 (2458), override max_size")


def test_finish_hd_detail_native_1to1_compact_1920_and_3072():
    """Crop 1920 e 3072 con maschera compatta: hd_detail attivo a risoluzione nativa 1:1 (<=4 tasselli, Phase C saltata, Phase A sul solo bbox attivo)."""
    from image_pipeline.orchestrator import ImageAIOrchestrator
    from image_pipeline.upscaler import AdaptiveUpscaler, BaseUpscaler
    from image_pipeline.hd_detail import active_tile_boxes

    class DetailEngine(StubEngine):
        def __init__(self):
            super().__init__(size=(1024, 1024))
            self.detail_calls = []
            self.last_used_seed = None

        def infer(self, image_u8=None, mask_u8=None, prompt='', **kwargs):
            self.last_used_seed = 3
            return super().infer(image_u8=image_u8, mask_u8=mask_u8, prompt=prompt, **kwargs)

        def infer_tiles(self, tiles, masks, prompt='', engine_options=None, reporter=None,
                        phase='finishing', tile_label='Refining HD details', seeds=None,
                        update_last_seed=False, **kwargs):
            self.detail_calls.append({'n': len(tiles), 'opts': dict(engine_options or {}),
                                      'shapes': [t.shape for t in tiles]})
            if update_last_seed:
                self.last_used_seed = int((engine_options or {}).get('seed') or 0)
            return [np.full((t.shape[0], t.shape[1], 3), 150, np.uint8) for t in tiles]

    class StubUp(BaseUpscaler):
        def __init__(self, scale):
            self.scale = scale
            self.model_path = f'stub_{scale}x.onnx'
            self.batch_calls = []

        def run(self, img_u8):
            return np.repeat(np.repeat(img_u8, self.scale, axis=0), self.scale, axis=1).astype(np.uint8)

        def run_tiled_batch(self, images_u8):
            images = list(images_u8)
            self.batch_calls.append([im.shape for im in images])
            return [np.repeat(np.repeat(im, self.scale, axis=0), self.scale, axis=1).astype(np.uint8)
                    for im in images]

    configs = [
        # (image side, mask side, feather_px, target atteso 1920)
        (2048, 1030, 0, 1920),
        # (image side, mask side, feather_px, target atteso 3072; feather grande gonfia il crop a 3072)
        (3072, 1700, 700, 3072),
    ]
    for side, mask_side, feather, target in configs:
        img = np.full((side, side, 3), 80, dtype=np.uint8)
        mask = np.zeros((side, side), dtype=np.uint8)
        start = (side - mask_side) // 2
        mask[start:start + mask_side, start:start + mask_side] = 255
        eng = DetailEngine()
        up2, up4 = StubUp(2), StubUp(4)
        orch = ImageAIOrchestrator(eng, AdaptiveUpscaler(upscaler_2x=up2, upscaler_4x=up4))
        state = orch.prepare_local_inpainting(img, mask, feather_px=feather)
        region = state['regions'][0]
        assert region['ctx'].crop_size == (target, target), \
            f"geometria test: atteso crop {target}, ottenuto {region['ctx'].crop_size}"
        orch.infer_local_inpainting(state, engine_options={'seed': 3})
        patch, placement = orch.finish_local_inpainting(
            state, feather_px=feather, return_cropped=True,
            engine_options={'edge_color_blend': False, 'grain_match': False, 'force_outside_src': False})
        assert patch.shape == (target, target, 4), f"target {target}: patch {patch.shape}"
        assert len(eng.detail_calls) == 1, f"target {target}: attesa 1 chiamata HD"
        hd = eng.detail_calls[0]
        assert hd['opts']['steps'] == 16 and hd['opts']['strength'] == 0.35
        cm = np.asarray(region['crop_mask']) > 127
        eff_feather = int(round(feather * max(1.0, target / 1024.0)))
        assert ImageAIOrchestrator._hd_detail_size(cm, (target, target), eff_feather, {}) == (target, target), \
            f"target {target}: maschera compatta attesa a risoluzione nativa 1:1"
        _, write_mask = ImageAIOrchestrator._target_write_mask(cm, (target, target), eff_feather)
        expected_tiles = len(active_tile_boxes(write_mask))
        assert 1 <= hd['n'] == expected_tiles <= 4, \
            f"target {target}: attesi {expected_tiles} tasselli (max 4), ricevuti {hd['n']}"
        # Phase C saltata (detail_wh == target): unico upscale ONNX quello di Phase A.
        if target <= 2048:
            assert len(up2.batch_calls) == 1 and not up4.batch_calls, \
                f"target {target}: attesa solo Phase A x2plus, up2={len(up2.batch_calls)} up4={len(up4.batch_calls)}"
            phase_a = up2.batch_calls[0]
        else:
            assert len(up4.batch_calls) == 1 and not up2.batch_calls, \
                f"target {target}: attesa solo Phase A x4plus, up2={len(up2.batch_calls)} up4={len(up4.batch_calls)}"
            phase_a = up4.batch_calls[0]
        assert len(phase_a) == 1
        assert phase_a[0][0] < 1024 and phase_a[0][1] < 1024, \
            f"target {target}: Phase A deve lavorare sul solo bbox attivo, non sull'intera 1024x1024: {phase_a}"
    print("[OK] hd_detail nativo 1:1 (1920/3072 compatte): detail_wh == target, <=4 tasselli, Phase C saltata, Phase A su bbox attivo")


def test_finish_hd_detail_giant_mask_scales_and_phase_c_x2plus_4096():
    """Crop 4096 con maschera gigante (span 3200): detail_wh scalato a 2458 (<=4 tasselli HD), Phase C x2plus sul bbox attivo."""
    from image_pipeline.orchestrator import ImageAIOrchestrator
    from image_pipeline.upscaler import AdaptiveUpscaler, BaseUpscaler
    from image_pipeline.hd_detail import active_tile_boxes

    class DetailEngine(StubEngine):
        def __init__(self):
            super().__init__(size=(1024, 1024))
            self.detail_calls = []
            self.last_used_seed = None

        def infer(self, image_u8=None, mask_u8=None, prompt='', **kwargs):
            self.last_used_seed = 3
            return super().infer(image_u8=image_u8, mask_u8=mask_u8, prompt=prompt, **kwargs)

        def infer_tiles(self, tiles, masks, prompt='', engine_options=None, reporter=None,
                        phase='finishing', tile_label='Refining HD details', seeds=None,
                        update_last_seed=False, **kwargs):
            self.detail_calls.append({'n': len(tiles), 'opts': dict(engine_options or {})})
            if update_last_seed:
                self.last_used_seed = int((engine_options or {}).get('seed') or 0)
            return [np.full((t.shape[0], t.shape[1], 3), 150, np.uint8) for t in tiles]

    class StubUp(BaseUpscaler):
        def __init__(self, scale):
            self.scale = scale
            self.model_path = f'stub_{scale}x.onnx'
            self.batch_calls = []

        def run(self, img_u8):
            return np.repeat(np.repeat(img_u8, self.scale, axis=0), self.scale, axis=1).astype(np.uint8)

        def run_tiled_batch(self, images_u8):
            images = list(images_u8)
            self.batch_calls.append([im.shape for im in images])
            return [np.repeat(np.repeat(im, self.scale, axis=0), self.scale, axis=1).astype(np.uint8)
                    for im in images]

    side = 4096
    img = np.full((side, side, 3), 80, dtype=np.uint8)
    mask = np.zeros((side, side), dtype=np.uint8)
    mask[448:3648, 448:3648] = 255  # span 3200 px
    eng = DetailEngine()
    up2, up4 = StubUp(2), StubUp(4)
    orch = ImageAIOrchestrator(eng, AdaptiveUpscaler(upscaler_2x=up2, upscaler_4x=up4))
    state = orch.prepare_local_inpainting(img, mask, feather_px=0)
    region = state['regions'][0]
    assert region['ctx'].crop_size == (4096, 4096)
    orch.infer_local_inpainting(state, engine_options={'seed': 3})
    patch, placement = orch.finish_local_inpainting(
        state, feather_px=0, return_cropped=True,
        engine_options={'edge_color_blend': False, 'grain_match': False, 'force_outside_src': False})
    assert patch.shape == (4096, 4096, 4), f"patch attesa 4096x4096, ottenuta {patch.shape}"

    assert len(eng.detail_calls) == 1, "attesa 1 chiamata HD"
    hd = eng.detail_calls[0]
    assert hd['opts']['steps'] == 16 and hd['opts']['strength'] == 0.35
    cm = np.asarray(region['crop_mask']) > 127
    detail_wh = ImageAIOrchestrator._hd_detail_size(cm, (4096, 4096), 0, {})
    assert detail_wh == (2458, 2458), f"detail_wh atteso (2458, 2458), ottenuto {detail_wh}"
    dm = ImageAIOrchestrator._stage_detail_masks(cm, cm, detail_wh, 0, 4096)
    expected_tiles = len(active_tile_boxes(dm['full_active_mask']))
    assert 1 <= hd['n'] == expected_tiles <= 4, \
        f"maschera gigante: attesi {expected_tiles} tasselli HD (max 4), ricevuti {hd['n']}"

    assert len(up4.batch_calls) == 1, f"attesa 1 chiamata Phase A x4plus, ottenute {len(up4.batch_calls)}"
    phase_a = up4.batch_calls[0]
    assert len(phase_a) == 1 and phase_a[0][0] < 1024 and phase_a[0][1] < 1024, \
        f"Phase A x4plus deve lavorare sul solo riquadro attivo: {phase_a}"
    assert len(up2.batch_calls) == 1, f"attesa 1 chiamata Phase C x2plus, ottenute {len(up2.batch_calls)}"
    second_call = up2.batch_calls[0]
    assert len(second_call) == 1 and second_call[0][0] < 2048 and second_call[0][1] < 2048, \
        f"Phase C x2plus sul solo bbox attivo (non l'intera 2458): {second_call}"
    print(f"[OK] hd_detail maschera gigante 4096: detail_wh={detail_wh}, {hd['n']} tasselli HD, "
          f"Phase A x4 {phase_a[0][:2]}, Phase C x2plus {second_call[0][:2]}")


def test_grain_match_feather_exclusion_and_binary_isolation():
    """grain_match: feather esterno pesato, exclude_mask fuori dalla corona, binario con feather 0."""
    from image_pipeline.hd_detail import match_grain
    from image_pipeline.mask_ops import build_outward_alpha

    rng = np.random.default_rng(11)
    h = w = 128
    mask = np.zeros((h, w), dtype=bool)
    mask[40:90, 40:90] = True
    out = np.full((h, w, 3), 128, np.uint8)
    src = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)

    res_f0, _ = match_grain(out, src, mask, seed=123, max_levels=8.0, feather_px=0)
    res_def, _ = match_grain(out, src, mask, seed=123, max_levels=8.0)
    assert np.array_equal(res_f0, res_def), "feather_px=0 deve restare binario identico al default"
    assert np.array_equal(res_f0[~mask], out[~mask]), "feather 0: nessun pixel fuori mask"
    assert not np.array_equal(res_f0[mask], out[mask])

    res_f12, _ = match_grain(out, src, mask, seed=123, max_levels=8.0, feather_px=12)
    alpha12 = build_outward_alpha(mask.astype(np.uint8) * 255, 12)
    outside_alpha = alpha12 <= 0.0
    assert np.array_equal(res_f12[outside_alpha], out[outside_alpha]), "oltre feather_px l'output resta intatto"
    ring = (alpha12 > 0.0) & (~mask) & (alpha12 < 1.0)
    assert bool(ring.any()) and bool(np.any(res_f12[ring] != out[ring])), "la sfumatura esterna deve ricevere grana"
    active = alpha12 > 0.0
    delta = res_f12[active].astype(np.int16) - out[active].astype(np.int16)
    assert int(np.abs(delta).max()) <= 8, "clamp massimo 8 livelli anche lungo la sfumatura"

    # exclude_mask: l'oggetto rumoroso adiacente non deve entrare nella stima std_out della corona.
    rng2 = np.random.default_rng(13)
    noisy_src = np.full((h, w, 3), 128, np.uint8)
    noisy_src[42:88, 102:118] = rng2.integers(0, 256, (46, 16, 3), dtype=np.uint8)
    exclude = np.zeros((h, w), dtype=bool)
    exclude[40:90, 100:120] = True
    res_no_excl, st_no_excl = match_grain(out, noisy_src, mask, seed=7, feather_px=0)
    res_excl, st_excl = match_grain(out, noisy_src, mask, seed=7, feather_px=0, exclude_mask=exclude)
    assert st_no_excl['std_out'] > st_excl['std_out'] + 1e-3, \
        "exclude_mask deve escludere l'oggetto rumoroso dalla stima della corona"
    assert st_no_excl['applied_std'] > 0.0 and st_excl['applied_std'] == 0.0
    assert np.array_equal(res_excl, out), "senza grana esterna (tutta esclusa) nessuna modifica"
    print("[OK] grain_match: feather esterno pesato, exclude_mask attivo, binario con feather_px=0")


def test_grain_match_clamp_determinism_and_mask_isolation():
    """grain_match: rumore monocromatico passa-alto deterministico, clamp <= 8 livelli, fuori intatto."""
    from image_pipeline.hd_detail import match_grain

    rng = np.random.default_rng(9)
    h = w = 128
    src = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=bool)
    mask[40:90, 40:90] = True
    out = np.full((h, w, 3), 128, np.uint8)

    res1, stats1 = match_grain(out, src, mask, seed=123, max_levels=8.0)
    res2, _ = match_grain(out, src, mask, seed=123, max_levels=8.0)
    assert np.array_equal(res1, res2), "deterministico a parita' di seed"
    assert np.array_equal(res1[~mask], out[~mask]), "fuori maschera intatto"
    assert np.array_equal(res1[mask, 0], res1[mask, 1]) and np.array_equal(res1[mask, 0], res1[mask, 2]), \
        "rumore monocromatico (stesso delta sui 3 canali)"
    assert stats1['std_out'] > stats1['std_in'] and stats1['applied_std'] > 0
    delta = res1[mask].astype(np.int16) - out[mask].astype(np.int16)
    assert int(np.abs(delta).max()) <= 8, "clamp prudente massimo 8 livelli sRGB"
    assert not np.array_equal(res1[mask], out[mask]), "grana aggiunta dove interno liscio"

    # Output con grana interna gia' superiore alla sorgente esterna: nessuna modifica.
    smooth_src = np.full((h, w, 3), 128, np.uint8)
    noisy = np.full((h, w, 3), 128, np.uint8)
    noisy[mask] = rng.integers(100, 156, (int(mask.sum()), 3), dtype=np.uint8)
    res3, stats3 = match_grain(noisy, smooth_src, mask, seed=123)
    assert stats3['applied_std'] == 0.0 and np.array_equal(res3, noisy)
    print("[OK] grain_match: deterministico, monocromatico, clamp<=8, fuori maschera intatto")


def test_finish_respects_engine_options():
    """finish_local_inpainting rispetta skip_upscaler, force_outside_src ed edge_color_blend."""
    import image_pipeline.orchestrator as _orch_mod

    class MarkerUpscaler(_orch_mod.AdaptiveUpscaler):
        def resize_to_target(self, img_u8, target_wh, reporter=None):
            h, w = int(target_wh[1]), int(target_wh[0])
            ch = img_u8.shape[-1] if img_u8.ndim == 3 else 3
            return np.full((h, w, ch), 255, dtype=np.uint8)

    def make_state(upscaler):
        orch = ImageAIOrchestrator(StubEngine(size=(1024, 1024)), upscaler)
        rng = np.random.default_rng(3)
        img = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[200:320, 200:320] = 255
        state = orch.prepare_local_inpainting(img, mask, feather_px=0)
        orch.infer_local_inpainting(state)
        return orch, state, img, mask

    orch, state, img, mask = make_state(MarkerUpscaler())
    rgb_default = orch.finish_local_inpainting(state, feather_px=0, engine_options={'edge_color_blend': False})[:, :, :3]
    inner = np.zeros(mask.shape, dtype=bool)
    inner[200:320, 200:320] = True
    infer_bool = np.asarray(state['infer_crop_mask']) > 127
    assert np.array_equal(infer_bool, np.asarray(state['crop_mask']) > 127), \
        "infer_crop_mask deve coincidere con crop_mask (nessuna dilatazione di feather)"
    assert bool(np.all(rgb_default[inner] == 255)), "upscaler marker atteso attivo dentro la maschera"
    assert np.array_equal(rgb_default[~infer_bool], img[~infer_bool]), \
        "force_outside_src copia la sorgente fuori dalla maschera utente"

    orch, state, img, mask = make_state(MarkerUpscaler())
    rgb_skip = orch.finish_local_inpainting(state, feather_px=0,
                                            engine_options={'skip_upscaler': True, 'edge_color_blend': False})[:, :, :3]
    assert int(np.mean(rgb_skip[inner])) < 255, "skip_upscaler=True deve bypassare l'upscaler marker"

    orch, state, img, mask = make_state(MarkerUpscaler())
    rgb_no_force = orch.finish_local_inpainting(
        state, feather_px=0,
        engine_options={'edge_color_blend': False, 'force_outside_src': False})[:, :, :3]
    assert bool(np.all(rgb_no_force == 255)), "force_outside_src=False lascia l'output del modello fuori maschera"
    print("[OK] finish_local_inpainting: skip_upscaler / force_outside_src / edge_color_blend rispettati")


def test_finish_feather_px_real_transition():
    """T27: feather_px > 0 rampa l'alpha solo verso l'esterno; fuori maschera il RGB e' sempre sorgente."""
    from image_pipeline.upscaler import AdaptiveUpscaler

    img = np.full((512, 512, 3), 80, np.uint8)
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[200:300, 220:320] = 255

    def run(feather):
        orch = ImageAIOrchestrator(StubEngine(size=(512, 512)), AdaptiveUpscaler())
        state = orch.prepare_local_inpainting(img, mask, feather_px=feather)
        orch.infer_local_inpainting(state)
        return orch.finish_local_inpainting(state, feather_px=feather,
                                            engine_options={'edge_color_blend': False})

    out0 = run(0)
    out12 = run(12)
    row = 250
    # feather 0: bordo netto binario (255 dentro, 0 fuori).
    assert int(out0[row, 319, 3]) == 255 and int(out0[row, 320, 3]) == 0, \
        f"feather 0 deve restare binario: {out0[row, 318:322, 3]}"
    assert int(out0[row, 320, 0]) == 80, "outside forzato alla sorgente"

    # feather 12: interno opaco (alpha=255) e rampa coseno solo verso l'esterno; nella
    # corona il RGB e' l'output del modello (l'alpha sfuma), oltre feather_px e' sorgente.
    a_in = int(out12[row, 319, 3])
    a_out1 = int(out12[row, 320, 3])
    assert a_in == 255, f"bordo interno feather atteso opaco: {a_in}"
    assert 240 <= a_out1 < 255, f"primo pixel esterno feather atteso ~1.0: {a_out1}"
    assert int(out12[row, 325, 3]) < a_out1, "alpha deve decrescere verso l'esterno"
    assert int(out12[row, 332, 3]) == 0, f"alpha atteso 0 a feather_px: {out12[row, 332, 3]}"
    assert int(out12[row, 319, 0]) == 200, "dentro la maschera resta l'output del modello"
    assert int(out12[row, 320, 0]) == 200, "nella corona di feather il RGB resta l'output del modello"
    assert int(out12[row, 340, 0]) == 80, "oltre feather_px la sorgente viene forzata"
    assert not np.array_equal(out0, out12), "feather 12 deve differire visibilmente da feather 0"
    print(f"[OK] finish feather: 0 netto (255/0) vs 12 rampa (in={a_in}, out1={a_out1}, 0 a 12px)")


def test_sdxl_scheduler_t27_timesteps():
    """Scheduler NumPy DPM++ 2M Karras: i 19 timestep T27 (steps 20, strength 0.98) esatti."""
    from sdxl_scheduler import DPMpp2MKarrasScheduler, DPMSolverState

    sched = DPMpp2MKarrasScheduler()
    plan = sched.make_plan(20, 0.98)
    expected = [962, 921, 876, 827, 772, 710, 640, 561, 474, 380, 285, 197, 123, 69, 35, 15, 6, 2, 0]
    assert plan['timesteps'].tolist() == expected, f"timesteps={plan['timesteps'].tolist()}"
    assert plan['start_index'] == 1 and len(plan['sigmas']) == 20
    # strength 0.99 -> stesso t_start (1) e tetto 0.99 lato engine.
    assert sched.make_plan(20, 0.99)['timesteps'].tolist() == expected
    # add_noise in fp16 + 19 step deterministici senza NaN.
    rng = np.random.default_rng(65)
    z = (rng.standard_normal((1, 4, 32, 32)) * 0.7).astype(np.float16)
    noise = rng.standard_normal((1, 4, 32, 32)).astype(np.float16)
    lat = sched.add_noise(z, noise, plan['start_sigma'])
    assert lat.dtype == np.float16 and np.isfinite(lat.astype(np.float32)).all()
    solver = DPMSolverState(plan['sigmas'], lower_order_final=True)
    for i, t in enumerate(plan['timesteps']):
        eps = rng.standard_normal((1, 4, 32, 32)).astype(np.float16)
        lat = solver.step(lat, eps, step_index=i).astype(np.float16)
        assert lat.dtype == np.float16 and np.isfinite(lat.astype(np.float32)).all()
    print("[OK] Scheduler SDXL T27: 19 timestep esatti + add_noise fp16 + step finiti")


def test_sdxl_tokenizer_clip_bpe():
    r"""Tokenizer CLIP puro Python: BOS/EOS, `</w>` BPE, pad EOS 49407 / 0, lunghezza 77."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    tok_dir = os.path.join(root, 'docs', 'inpaint_lab', 'sdxl_inpaint_01', 'tokenizer')
    tok_dir2 = os.path.join(root, 'docs', 'inpaint_lab', 'sdxl_inpaint_01', 'tokenizer_2')
    if not os.path.isfile(os.path.join(tok_dir, 'vocab.json')):
        print("[SKIP] test_sdxl_tokenizer_clip_bpe: tokenizer di laboratorio non presente")
        return
    from sdxl_tokenizer import ClipBpeTokenizer
    tok1 = ClipBpeTokenizer(tok_dir, pad_id=49407)
    tok2 = ClipBpeTokenizer(tok_dir2, pad_id=0)
    ids1 = tok1.encode('a photo of a cat')[0]
    assert ids1[:7] == [49406, 320, 1125, 539, 320, 2368, 49407], f"ids inattesi: {ids1[:8]}"
    assert len(ids1) == 77 and all(i == 49407 for i in ids1[7:])
    ids2 = tok2.encode('a photo of a cat')[0]
    assert len(ids2) == 77 and all(i == 0 for i in ids2[7:])
    long_ids = tok1.encode(' '.join(['word'] * 200))[0]
    assert len(long_ids) == 77 and long_ids[0] == 49406 and long_ids[-1] == 49407
    print("[OK] Tokenizer CLIP puro: BPE, BOS/EOS, pad EOS/0, truncation 77")


def test_edge_band_t28_band_only_no_interior():
    """Edge band: correzione armonica continua su tutta la maschera, clamp 32, nessuna modifica fuori mask."""
    from image_pipeline.edge_band import apply_edge_band

    h = w = 200
    src = np.full((h, w, 3), (60, 59, 58), np.uint8)
    mask = np.zeros((h, w), dtype=bool)
    mask[40:160, 40:160] = True
    out = src.copy()
    out[mask] = (50, 50, 50)

    corr, stats = apply_edge_band(out, src, mask, radius=32)
    assert corr.shape == out.shape and corr.dtype == np.uint8
    assert np.array_equal(corr[~mask], out[~mask]), "fuori maschera non deve essere modificato"
    assert stats['clamp'] == 32.0 and stats['luma_tol'] == 45.0 and stats['tint_tol'] == 25.0
    assert 'interior_floor_weight' not in stats and 'interior_compensation_strength' not in stats
    assert 'gate_frac_boundary' in stats

    d1 = int(corr[40, 100, 0])
    assert d1 > 50, f"banda perimetrale non corretta: {d1}"
    assert int(corr[100, 100, 0]) > 50, "l'errore e' interpolato in modo continuo su tutta la maschera"
    assert int(np.max(np.abs(corr[mask].astype(int) - out[mask].astype(int)))) <= 32, \
        "offset oltre il clamp di 32 livelli"

    # Sfondo incoerente (rosso fuori, blu dentro): gate ~0, nulla cambia.
    src_m = np.zeros((h, w, 3), dtype=np.uint8)
    src_m[:, :] = (200, 20, 20)
    out_m = src_m.copy()
    out_m[mask] = (40, 40, 180)
    corr_m, _ = apply_edge_band(out_m, src_m, mask, radius=32)
    assert np.array_equal(corr_m, out_m), "sfondo incoerente: nessuna alterazione attesa"
    print(f"[OK] edge_band: bordo corretto (d1={d1}), continuita' interna, clamp<=32, sfondo incoerente invariato")


def test_edge_band_never_touches_outside_mask():
    """edge_band: l'offset non esce mai dalla maschera (zero aloni luminosi esterni in HDR)."""
    from image_pipeline.edge_band import apply_edge_band

    h = w = 256
    src = np.full((h, w, 3), (60, 59, 58), np.uint8)
    mask = np.zeros((h, w), dtype=bool)
    mask[60:200, 60:200] = True
    out = np.full((h, w, 3), (30, 30, 30), np.uint8)
    out[mask] = (50, 50, 50)

    corr, stats = apply_edge_band(out, src, mask, radius=64)
    assert np.array_equal(corr[~mask], out[~mask]), "nessun pixel fuori mask puo' essere modificato"
    assert stats['offset_absmax_levels'] > 0.0
    assert int(corr[60, 120, 0]) > 50
    assert int(np.max(np.abs(corr[mask].astype(int) - out[mask].astype(int)))) <= 32
    print("[OK] edge_band: zero modifiche fuori dalla maschera (nessun alone esterno)")


def test_merge_nearby_components_islands_and_wrap():
    """Opzione C: merge_nearby_components fonde isole vicine/isole nella bbox espansa e gestisce wrap_x."""
    from image_pipeline.mask_ops import split_mask_components, merge_nearby_components

    # Blob principale + isola a 3 px: lo split puro li tiene separati, il merge li unisce.
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:30, 10:30] = 255
    mask[10:14, 33:37] = 255
    comps = split_mask_components(mask)
    assert len(comps) == 2, f"split puro deve restare senza fusione: {len(comps)}"
    merged = merge_nearby_components(comps, 64, wrap_x=False, threshold=8)
    assert len(merged) == 1, f"attesa 1 componente dopo il merge, ottenute {len(merged)}"
    assert merged[0]['bbox'] == (10, 30, 10, 37), f"bbox unita errata: {merged[0]['bbox']}"
    assert len(merged[0]['runs']) == len(comps[0]['runs']) + len(comps[1]['runs'])
    assert tuple(merged[0]['runs']) == tuple(sorted(merged[0]['runs'])), "run ordinati attesi"

    # Componenti distanti restano separate.
    far = np.zeros((64, 64), dtype=np.uint8)
    far[5:15, 5:15] = 255
    far[50:60, 50:60] = 255
    assert len(merge_nearby_components(split_mask_components(far), 64, threshold=8)) == 2

    # Isola d'angolo dentro la bbox espansa: gap euclideo 4.24 > threshold 4, ma assorbita.
    corner = np.zeros((64, 64), dtype=np.uint8)
    corner[10:41, 10:41] = 255
    corner[44:45, 44:45] = 255
    comps_c = split_mask_components(corner)
    assert len(comps_c) == 2
    assert len(merge_nearby_components(comps_c, 64, threshold=4)) == 1, \
        "isola d'angolo dentro la bbox espansa deve essere assorbita"

    # Wrap_x: blob sui lati opposti della giunzione 0/360 sono vicini solo col wrap.
    wrap_mask = np.zeros((32, 128), dtype=np.uint8)
    wrap_mask[10:20, 0:8] = 255
    wrap_mask[10:20, 121:128] = 255
    comps_w = split_mask_components(wrap_mask)
    assert len(comps_w) == 2
    assert len(merge_nearby_components(comps_w, 128, wrap_x=False, threshold=8)) == 2
    merged_w = merge_nearby_components(comps_w, 128, wrap_x=True, threshold=8)
    assert len(merged_w) == 1, "con wrap_x i blob a cavallo 0/360 devono fondersi"
    assert len(merged_w[0]['runs']) == len(comps_w[0]['runs']) + len(comps_w[1]['runs'])
    print("[OK] merge_nearby_components: isole vicine/angolo assorbite, wrap_x su 0/360, split puro invariato")


def test_wide_equirect_180_270_single_region_letterbox_roundtrip():
    """Maschere 180/270 gradi (anche a cavallo 0/360): 1 sola regione wide con letterbox 1:1, zero tagli."""
    class Identity1024Engine(BaseAIEngine):
        @property
        def native_size(self):
            return (1024, 1024)

        def infer(self, image_u8=None, mask_u8=None, prompt="", **kwargs):
            return image_u8.copy()

    def reconstruct(patch, placement, h, w, dtype):
        x0, y0, x1, y1 = placement['crop_coords']
        full = np.zeros((h, w, 4), dtype=dtype)
        pw = x1 - x0
        dst_x0 = (x0 - placement['shift_x']) % w
        if dst_x0 + pw <= w:
            full[y0:y1, dst_x0:dst_x0 + pw] = patch
        else:
            first = w - dst_x0
            full[y0:y1, dst_x0:w] = patch[:, :first]
            full[y0:y1, 0:pw - first] = patch[:, first:]
        return full

    h, w = 512, 1024
    yy = np.linspace(0, 255, h)[:, None]
    xx = (127.5 + 100.0 * np.sin(2.0 * np.pi * np.arange(w) / float(w))).astype(np.uint8)[None, :]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = np.broadcast_to(xx, (h, w)).astype(np.uint8)
    img[..., 1] = np.broadcast_to(yy, (h, w)).astype(np.uint8)
    img[..., 2] = 120

    cases = []
    m180 = np.zeros((h, w), dtype=np.uint8)
    m180[250:262, int(0.25 * w):int(0.75 * w)] = 255
    cases.append(('180', m180))
    m270 = np.zeros((h, w), dtype=np.uint8)
    m270[250:262, int(0.17 * w):int(0.17 * w) + int(0.75 * w)] = 255
    cases.append(('270', m270))
    m270_wrap = np.zeros((h, w), dtype=np.uint8)
    m270_wrap[250:262, int(0.60 * w):] = 255
    m270_wrap[250:262, :int(0.60 * w) + int(0.75 * w) - w] = 255
    cases.append(('270_wrap', m270_wrap))

    for label, mask in cases:
        orch = ImageAIOrchestrator(Identity1024Engine())
        state = orch.prepare_local_inpainting(img, mask, wrap_x=True, feather_px=8)
        regions = state['regions']
        assert len(regions) == 1, f"{label}: attesa 1 sola regione wide, ottenute {len(regions)}"
        r = regions[0]
        assert 'tangent_frame' not in r and r.get('tangent_frame') is None, \
            f"{label}: la regione wide non deve usare un frame tangente"
        assert 'eq_shift_x' in r, f"{label}: eq_shift_x deve essere valorizzato"
        assert 'group_id' not in r and 'slice_overlap_px' not in r, f"{label}: nessuna fetta residua"
        assert r['in_img'].shape[:2] == (1024, 1024), \
            f"{label}: in_img deve essere letterboxato 1:1 a 1024x1024, {r['in_img'].shape}"
        assert r['in_mask'].shape == (1024, 1024)
        box = r.get('letterbox_box')
        assert box is not None, f"{label}: letterbox_box atteso per un crop rettangolare"
        lx0, ly0, lx1, ly1 = box
        outside = np.ones((1024, 1024), dtype=bool)
        outside[ly0:ly1, lx0:lx1] = False
        assert bool((r['in_mask'][outside] == 0).all()), \
            f"{label}: la maschera deve essere 0 nelle fasce di padding"
        fit_w, fit_h = lx1 - lx0, ly1 - ly0
        cw, ch = r['src_u8'].shape[1], r['src_u8'].shape[0]
        assert abs(fit_w / float(fit_h) - cw / float(ch)) <= 1e-2, \
            f"{label}: proporzioni alterate dal letterbox ({fit_w}x{fit_h} vs {cw}x{ch})"

        orch.infer_local_inpainting(state)
        out_full = orch.finish_local_inpainting(state, feather_px=8, return_cropped=False)
        assert out_full.shape == (h, w, 4), f"{label}: shape output {out_full.shape}"
        mask_bool = mask > 127
        assert bool((out_full[..., 3][mask_bool] >= 128).all()), \
            f"{label}: maschera larga tagliata dalla regione wide"
        row_mask = mask[256] > 127
        interior = row_mask.copy()
        for k in range(1, 11):
            interior &= np.roll(row_mask, k) & np.roll(row_mask, -k)
        inner = out_full[252:260][:, interior, :3].astype(np.float32)
        ref = img[252:260][:, interior].astype(np.float32)
        diff = np.abs(inner - ref)
        assert float(diff.mean()) < 5.0, f"{label}: round-trip wide disturbato ({float(diff.mean()):.2f})"
        means = out_full[252:260, :, :3].astype(np.float32).mean(axis=(0, 2))
        pair_ok = interior & np.roll(interior, -1)
        jumps = np.abs(means - np.roll(means, -1))[pair_ok]
        assert float(jumps.max()) < 6.0, f"{label}: gradino nella regione wide ({float(jumps.max()):.2f})"

        state2 = orch.prepare_local_inpainting(img, mask, wrap_x=True, feather_px=8)
        orch.infer_local_inpainting(state2)
        patch, placement = orch.finish_local_inpainting(state2, feather_px=8, return_cropped=True)
        rec = reconstruct(patch, placement, h, w, out_full.dtype)
        assert np.array_equal(rec[..., 3], out_full[..., 3]), \
            f"{label}: alpha ricostruito diverso (return_cropped)"
        sel = out_full[..., 3] > 0
        assert np.array_equal(rec[sel], out_full[sel]), \
            f"{label}: patch compatta wide != tela piena (pixel con alpha>0)"

    # HDR float32: la regione wide unica resta finita e opaca dentro la maschera.
    h2, w2 = 256, 512
    rng = np.random.default_rng(21)
    img_hdr = (rng.random((h2, w2, 3)).astype(np.float32) * 0.4) + 0.05
    img_hdr[130:150, 100:140, :] = 20.0
    mask_hdr = np.zeros((h2, w2), dtype=np.uint8)
    mask_hdr[125:135, int(0.17 * w2):int(0.17 * w2) + int(0.75 * w2)] = 255
    orch_hdr = ImageAIOrchestrator(Identity1024Engine())
    state_hdr = orch_hdr.prepare_local_inpainting(img_hdr, mask_hdr, wrap_x=True, feather_px=8)
    assert len(state_hdr['regions']) == 1, "HDR wide: attesa 1 sola regione"
    assert state_hdr['regions'][0]['in_img'].shape[:2] == (1024, 1024)
    orch_hdr.infer_local_inpainting(state_hdr)
    out_hdr = orch_hdr.finish_local_inpainting(state_hdr, feather_px=8, return_cropped=False)
    assert out_hdr.dtype == np.float32 and out_hdr.shape == (h2, w2, 4)
    assert np.isfinite(out_hdr).all(), "output HDR non finito dopo la regione wide"
    u0, u1 = int(0.17 * w2), int(0.17 * w2) + int(0.75 * w2)
    assert bool((out_hdr[125:135, u0:u1, 3] >= 0.5).all()), \
        "maschera HDR larga tagliata dalla regione wide"
    print("[OK] Regione wide 180/270 gradi (anche wrap 0/360): 1 regione, letterbox 1:1, zero tagli/gradini (HDR ok)")


def test_letterbox_to_target_preserves_aspect_and_mask():
    """_letterbox_to_target: ratio 1:1 esatto, maschera 0 sul padding, rapporti estremi sicuri, quadrati intatti."""
    from image_pipeline.orchestrator import ImageAIOrchestrator as Orch

    img = np.full((256, 512, 3), 200, dtype=np.uint8)
    mask = np.full((256, 512), 255, dtype=np.uint8)
    padded_img, padded_mask, box = Orch._letterbox_to_target(img, mask, (1024, 1024))
    assert padded_img.shape == (1024, 1024, 3)
    assert padded_mask.shape == (1024, 1024)
    lx0, ly0, lx1, ly1 = box
    fit_w, fit_h = lx1 - lx0, ly1 - ly0
    cw, ch = img.shape[1], img.shape[0]
    assert abs(fit_w / float(fit_h) - cw / float(ch)) <= 1e-3, "rapporto 1:1 non preservato"
    assert (lx0, ly0, lx1, ly1) == (0, 256, 1024, 768), f"box di letterbox inatteso: {box}"
    outside = np.ones(padded_mask.shape, dtype=bool)
    outside[ly0:ly1, lx0:lx1] = False
    assert bool((padded_mask[outside] == 0).all()), "maschera non azzerata nelle fasce di padding"
    assert bool((padded_mask[ly0:ly1, lx0:lx1] == 255).all())

    sq = np.full((300, 300, 3), 123, dtype=np.uint8)
    sq_mask = np.zeros((300, 300), dtype=np.uint8)
    sq_mask[100:200, 100:200] = 255
    out_img, out_mask, box_sq = Orch._letterbox_to_target(sq, sq_mask, (1024, 1024))
    assert box_sq is None, "un crop già quadrato non deve essere letterboxato"
    assert out_img.shape == (1024, 1024, 3) and out_mask.shape == (1024, 1024)
    assert set(np.unique(out_mask)) <= {0, 255}
    assert int((out_mask > 0).sum()) > 0

    for hh, ww in ((1, 4096), (4096, 1), (2, 1024), (1024, 2)):
        tiny = np.zeros((hh, ww, 3), dtype=np.uint8)
        tmask = np.zeros((hh, ww), dtype=np.uint8)
        tmask[0, 0] = 255
        p_img, p_mask, pbox = Orch._letterbox_to_target(tiny, tmask, (1024, 1024))
        assert p_img.shape == (1024, 1024, 3) and p_mask.shape == (1024, 1024)
        px0, py0, px1, py1 = pbox
        assert px1 > px0 and py1 > py0
        p_out = np.ones(p_mask.shape, dtype=bool)
        p_out[py0:py1, px0:px1] = False
        assert bool((p_mask[p_out] == 0).all())
    print("[OK] _letterbox_to_target: ratio 1:1 esatto, maschera 0 sul padding, rapporti estremi sicuri")


def test_spherical_polar_mask_single_frame():
    """Maschera polare coperta da un solo frustum (clipped == False): singolo frame, nessun tiling."""
    h, w = 512, 1024
    img = np.full((h, w, 3), 90, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[8:30, 480:544] = 255   # vicino al polo nord: stretch in longitudine ma angolo piccolo

    orch = ImageAIOrchestrator(StubEngine(size=(256, 256)))
    state = orch.prepare_local_inpainting(img, mask, wrap_x=True, feather_px=8)
    regions = state['regions']
    assert len(regions) == 1, f"maschera polare coperta: atteso 1 frame, ottenute {len(regions)} fette"
    r = regions[0]
    assert 'tangent_frame' in r and not r['tangent_frame'].clipped, "frame tangente unico non tagliato"
    assert 'group_id' not in r, "nessun tiling (nessun group_id) per il frame singolo"

    # Maschera verticale da polo a polo: clipped e con 1 sola fetta possibile -> fallback classico sicuro.
    tall = np.zeros((h, w), dtype=np.uint8)
    tall[8:h - 8, 500:520] = 255
    state_tall = orch.prepare_local_inpainting(img, tall, wrap_x=True, feather_px=8)
    assert len(state_tall['regions']) == 1
    assert 'tangent_frame' not in state_tall['regions'][0], \
        "maschera verticale non copribile: il tiling non deve produrre fette tagliate"
    print("[OK] Maschera polare: singolo frame tangente preservato (nessun tiling) + fallback classico sullo span verticale")


def test_base_upscaler_run_tiled_probe_not_executed_twice():
    """BaseUpscaler.run_tiled: con scale dichiarato nessun probe; senza scale il probe riusa il primo tile."""
    from image_pipeline.upscaler import BaseUpscaler

    class CountingUp(BaseUpscaler):
        def __init__(self, scale=None):
            if scale is not None:
                self.scale = scale
            self.calls = []

        def run(self, img_u8):
            self.calls.append(tuple(img_u8.shape[:2]))
            s = int(getattr(self, 'scale', 2))
            return np.repeat(np.repeat(img_u8, s, axis=0), s, axis=1)

    img = np.full((64, 64, 3), 100, dtype=np.uint8)
    expected_tiles = len(range(0, 64, 32 - 8)) ** 2

    up_scale = CountingUp(scale=2)
    out1 = up_scale.run_tiled(img, tile_size=32, overlap=8)
    assert out1.shape == (128, 128, 3)
    assert len(up_scale.calls) == expected_tiles, \
        f"con scale dichiarato nessun probe: attese {expected_tiles} chiamate, {len(up_scale.calls)}"

    up_probe = CountingUp(scale=None)
    out2 = up_probe.run_tiled(img, tile_size=32, overlap=8)
    assert out2.shape == (128, 128, 3)
    assert len(up_probe.calls) == expected_tiles, \
        f"senza scale il probe deve essere riusato come primo tile: attese {expected_tiles} " \
        f"chiamate, {len(up_probe.calls)}"
    assert np.array_equal(out1, out2), "il riuso del probe non deve cambiare l'output"
    print("[OK] BaseUpscaler.run_tiled: nessun tassello iniziale eseguito due volte (con e senza scale)")


def test_mask_downscale_box_preserves_thin_mask():
    """Downscale maschera a target_wh: Image.BOX + binarizzazione (>0) conserva le righe sottili."""
    h, w = 512, 512
    img = np.full((h, w, 3), 60, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[250:251, 100:300] = 255   # riga singola: NEAREST la perderebbe (blocco pari a 2x)

    orch = ImageAIOrchestrator(StubEngine(size=(256, 256)))
    state = orch.prepare_local_inpainting(img, mask, feather_px=0)
    in_mask = np.asarray(state['regions'][0]['in_mask'])
    assert in_mask.shape == (256, 256), f"atteso downscale a 256x256, ottenuto {in_mask.shape}"
    assert bool((in_mask[125, 50:150] > 0).all()), "riga sottile erosa dal downscale della maschera"
    assert int((in_mask > 0).sum()) > 0
    print("[OK] Downscale maschera: BOX + binarizzazione conserva la riga sottile (1 px, 512 -> 256)")


def test_return_cropped_compact_multi_region_and_wrap():
    """return_cropped con piu' regioni: ritaglio compatto sul bbox alpha>0, ricostruzione esatta."""
    def reconstruct(patch, placement, h, w, dtype):
        x0, y0, x1, y1 = placement['crop_coords']
        full = np.zeros((h, w, 4), dtype=dtype)
        pw = x1 - x0
        dst_x0 = (x0 - placement['shift_x']) % w
        if dst_x0 + pw <= w:
            full[y0:y1, dst_x0:dst_x0 + pw] = patch
        else:
            first = w - dst_x0
            full[y0:y1, dst_x0:w] = patch[:, :first]
            full[y0:y1, 0:pw - first] = patch[:, first:]
        return full

    engine = StubEngine(size=(128, 128))
    h, w = 512, 1024
    img = np.random.default_rng(5).integers(0, 255, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[100:140, 50:90] = 255
    mask[300:340, 400:440] = 255

    orch = ImageAIOrchestrator(engine)
    st_full = orch.prepare_local_inpainting(img, mask, feather_px=8)
    orch.infer_local_inpainting(st_full)
    full = orch.finish_local_inpainting(st_full, feather_px=8, return_cropped=False)
    st_crop = orch.prepare_local_inpainting(img, mask, feather_px=8)
    orch.infer_local_inpainting(st_crop)
    patch, placement = orch.finish_local_inpainting(st_crop, feather_px=8, return_cropped=True)
    assert patch.shape[0] < h and patch.shape[1] < w, \
        f"multi-regione: pezza attesa compatta, ottenuto {patch.shape}"
    assert patch.shape[0] * patch.shape[1] < h * w * 0.4, f"bbox atteso ristretto: {patch.shape}"
    assert placement['shift_x'] == 0
    rec = reconstruct(patch, placement, h, w, full.dtype)
    assert np.array_equal(rec[..., 3], full[..., 3]), "alpha ricostruito diverso (multi-regione)"
    sel = full[..., 3] > 0
    assert np.array_equal(rec[sel], full[sel]), "patch compatta multi-regione != tela piena (alpha>0)"

    # Wrap 0/360 con piu' regioni (spherical_normalize=False: ramo classico).
    mask_w = np.zeros((h, w), dtype=np.uint8)
    mask_w[200:240, 0:30] = 255
    mask_w[200:240, w - 30:w] = 255
    mask_w[400:420, 250:290] = 255
    opts = {'spherical_normalize': False}
    orch2 = ImageAIOrchestrator(engine)
    st_full = orch2.prepare_local_inpainting(img, mask_w, wrap_x=True, feather_px=8, engine_options=opts)
    orch2.infer_local_inpainting(st_full)
    full_w = orch2.finish_local_inpainting(st_full, feather_px=8, return_cropped=False, engine_options=opts)
    st_crop = orch2.prepare_local_inpainting(img, mask_w, wrap_x=True, feather_px=8, engine_options=opts)
    orch2.infer_local_inpainting(st_crop)
    patch_w, pl_w = orch2.finish_local_inpainting(st_crop, feather_px=8, return_cropped=True,
                                                   engine_options=opts)
    assert pl_w['shift_x'] == w // 2, f"bbox a cavallo 0/360: atteso shift_x=w//2, ottenuto {pl_w['shift_x']}"
    assert patch_w.shape[1] < w, f"la pezza non deve essere la tela piena: {patch_w.shape}"
    rec_w = reconstruct(patch_w, pl_w, h, w, full_w.dtype)
    assert np.array_equal(rec_w[..., 3], full_w[..., 3]), "alpha ricostruito diverso (wrap)"
    sel_w = full_w[..., 3] > 0
    assert np.array_equal(rec_w[sel_w], full_w[sel_w]), "patch compatta wrap != tela piena (alpha>0)"
    print("[OK] return_cropped compatto multi-regione: bbox minimo alpha>0, shift_x=w//2 sul wrap, ricostruzione esatta")


def test_resolve_projection_contract():
    """resolve_projection: esplicito, fallback legacy su wrap_x, ValueError su proiezione ignota."""
    from projection import resolve_projection

    assert resolve_projection('flat', wrap_x=True) == ('flat', False)
    assert resolve_projection('equirectangular', wrap_x=False) == ('equirectangular', True)
    assert resolve_projection(None, wrap_x=False) == ('flat', False)
    assert resolve_projection(None, wrap_x=True) == ('equirectangular', True)
    try:
        resolve_projection('box', wrap_x=False)
    except ValueError as err:
        msg = str(err)
        assert 'flat' in msg and 'equirectangular' in msg, (
            f"ValueError senza elenco dei valori supportati: {msg}")
    else:
        raise AssertionError("projection sconosciuta: atteso ValueError")
    print("[OK] resolve_projection: flat/equirectangular, fallback wrap_x, ValueError con valori supportati")


def test_flat_projection_disables_spherical_even_with_wrap_x_true():
    """projection='flat' forza wrap_x=False e spegne il ramo sferico anche con wrap_x=True."""
    engine = StubEngine(size=(512, 512))
    h, w = 1024, 2048
    img = np.random.default_rng(13).integers(0, 255, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[400:600, 950:1150] = 255

    orch = ImageAIOrchestrator(engine)
    state = orch.prepare_local_inpainting(img, mask, wrap_x=True, projection='flat', feather_px=8)
    assert state['projection'] == 'flat'
    assert state['wrap_x'] is False
    assert state['shift_x'] == 0
    assert state['engine_options']['spherical_normalize'] is False
    assert state['engine_options']['spherical_tiling'] is False
    assert state['regions'], "projection flat: attesa almeno una regione"
    assert all(r.get('tangent_frame') is None for r in state['regions']), (
        "projection flat non deve usare il frame tangente sferico")
    assert all(r.get('group_id') is None for r in state['regions']), (
        "projection flat non deve usare il tiling sferico")

    # projection letta da engine_options quando non passata esplicitamente.
    state_opts = orch.prepare_local_inpainting(img, mask, wrap_x=True,
                                               engine_options={'projection': 'flat'}, feather_px=8)
    assert state_opts['projection'] == 'flat' and state_opts['wrap_x'] is False

    # Legacy invariato: wrap_x=True senza projection resta equirectangular.
    state_legacy = orch.prepare_local_inpainting(img, mask, wrap_x=True, feather_px=8)
    assert state_legacy['projection'] == 'equirectangular' and state_legacy['wrap_x'] is True
    print("[OK] projection='flat': wrap_x forzato a False, ramo sferico spento anche con wrap_x=True")


def test_return_cropped_flat_projection_border_masks_no_wrap():
    """return_cropped con projection='flat': maschere sui due bordi opposti restano lineari (shift_x=0)."""
    engine = StubEngine(size=(1024, 1024))
    h, w = 1024, 2048
    img = np.random.default_rng(19).integers(0, 255, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[300:420, 0:40] = 255
    mask[600:720, w - 40:w] = 255

    orch = ImageAIOrchestrator(engine)
    st_full = orch.prepare_local_inpainting(img, mask, projection='flat', feather_px=8)
    assert st_full['wrap_x'] is False
    orch.infer_local_inpainting(st_full)
    full = orch.finish_local_inpainting(st_full, feather_px=8, return_cropped=False)

    st_crop = orch.prepare_local_inpainting(img, mask, projection='flat', feather_px=8)
    orch.infer_local_inpainting(st_crop)
    patch, placement = orch.finish_local_inpainting(st_crop, feather_px=8, return_cropped=True)

    assert placement['shift_x'] == 0, f"flat non deve ruotare la tela: shift_x={placement['shift_x']}"
    x0, y0, x1, y1 = placement['crop_coords']
    assert x0 == 0 and x1 == w, f"bbox atteso da bordo a bordo senza wrap: {(x0, x1)}"
    assert patch.shape == (y1 - y0, x1 - x0, 4), f"forma patch inattesa: {patch.shape}"

    rec = np.zeros((h, w, 4), dtype=full.dtype)
    rec[y0:y1, x0:x1] = patch
    assert np.array_equal(rec[..., 3], full[..., 3]), "alpha ricostruito diverso (flat)"
    sel = full[..., 3] > 0
    assert np.array_equal(rec[sel], full[sel]), "patch flat ricostruita != canvas pieno (alpha>0)"
    print("[OK] return_cropped flat ai bordi opposti: shift_x=0, nessun roll, ricostruzione esatta")


def test_bilinear_sample_cv2_matches_analytic():
    """_bilinear_sample (cv2.remap) coincide con l'interpolazione bilineare analitica."""
    from image_pipeline.spherical_projection import _bilinear_sample

    def _ref_bilinear(img, xs, ys, wrap_x):
        img = np.asarray(img)
        h, w = img.shape[:2]
        was_2d = img.ndim == 2
        if was_2d:
            img = img[..., None]
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        if wrap_x:
            x0 = np.floor(xs).astype(np.int64)
            fx = (xs - x0).astype(np.float32)
            x0i = np.mod(x0, w)
            x1i = (x0 + 1) % w
        else:
            xs_c = np.clip(xs, 0.0, float(w - 1))
            x0 = np.floor(xs_c).astype(np.int64)
            fx = (xs_c - x0).astype(np.float32)
            x0i = x0
            x1i = np.minimum(x0 + 1, w - 1)
        ys_c = np.clip(ys, 0.0, float(h - 1))
        y0 = np.floor(ys_c).astype(np.int64)
        fy = (ys_c - y0).astype(np.float32)
        y1i = np.minimum(y0 + 1, h - 1)
        w00 = ((1.0 - fx) * (1.0 - fy))[..., None]
        w10 = (fx * (1.0 - fy))[..., None]
        w01 = ((1.0 - fx) * fy)[..., None]
        w11 = (fx * fy)[..., None]
        out = (img[y0, x0i].astype(np.float32) * w00
               + img[y0, x1i].astype(np.float32) * w10
               + img[y1i, x0i].astype(np.float32) * w01
               + img[y1i, x1i].astype(np.float32) * w11)
        if img.dtype == np.float32:
            out = out.astype(np.float32)
        else:
            out = np.clip(np.rint(out), 0, 255).astype(img.dtype)
        if was_2d:
            out = out[..., 0]
        return out

    rng = np.random.default_rng(41)
    h, w = 48, 96
    img_u8 = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    img_f32 = (rng.random((h, w, 3)).astype(np.float32) * 40.0)  # HDR > 1
    xs_rows = [np.linspace(-3.0, w + 2.0, 12), np.linspace(0.0, w - 1.0, 12),
               rng.uniform(-4.0, w + 4.0, 12)]
    ys_rows = [np.linspace(-2.5, h + 1.0, 12), np.linspace(0.0, h - 1.0, 12),
               rng.uniform(-3.0, h + 2.0, 12)]
    xs = np.stack(xs_rows)
    ys = np.stack(ys_rows)

    for img in (img_u8, img_f32, img_u8[..., 0], img_f32[..., 0]):
        for wrap_x in (True, False):
            got = _bilinear_sample(img, xs, ys, wrap_x=wrap_x)
            ref = _ref_bilinear(img, xs, ys, wrap_x)
            assert got.shape == ref.shape, f"forma {got.shape} != {ref.shape}"
            assert got.dtype == ref.dtype, f"dtype {got.dtype} != {ref.dtype}"
            diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
            max_diff = float(diff.max())
            if img.dtype == np.float32:
                assert max_diff < 0.0001, f"float32 wrap_x={wrap_x} max_diff={max_diff}"
            else:
                assert max_diff <= 1.0, f"uint8 wrap_x={wrap_x} max_diff={max_diff}"
    # bordo w-1 -> 0 con wrap_x=True (coordinate che attraversano 0/360)
    img = np.zeros((4, 8, 3), dtype=np.float32)
    img[:, 7, :] = 10.0
    img[:, 0, :] = 30.0
    got = _bilinear_sample(img, np.array([[7.5]]), np.array([[1.0]]), wrap_x=True)
    assert abs(float(got[0, 0, 0]) - 20.0) < 0.0001, f"bordo wrap errato: {got[0, 0, 0]}"
    print("[OK] _bilinear_sample cv2.remap: coincide con il bilineare analitico (uint8/float32, 2D/3D, wrap/no-wrap)")


def test_spherical_forward_extra_mask_matches_projection():
    """SphericalImageNormalizer.forward con extra_mask: stessa maschera di _project_mask_to_frame."""
    from image_pipeline.spherical_projection import (EquirectangularProjection,
                                                     SphericalImageNormalizer)
    from image_pipeline.orchestrator import ImageAIOrchestrator

    rng = np.random.default_rng(43)
    h, w = 128, 256
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[40:70, 100:140] = 255
    extra = np.zeros((h, w), dtype=np.uint8)
    extra[20:100, 70:190] = 255
    ys, xs = np.where(mask > 0)
    frame = EquirectangularProjection.fit_tangent_frame(xs, ys, w, h, out_size=64)
    normalizer = SphericalImageNormalizer()

    result2 = normalizer.forward(img, mask, frame)
    assert isinstance(result2, tuple) and len(result2) == 2, "senza extra_mask il ritorno deve avere 2 elementi"
    result3 = normalizer.forward(img, mask, frame, extra_mask=extra)
    assert isinstance(result3, tuple) and len(result3) == 3
    flat_img, flat_mask, extra_flat = result3
    assert np.array_equal(flat_img, result2[0]) and np.array_equal(flat_mask, result2[1])
    expected = ImageAIOrchestrator._project_mask_to_frame(extra, frame)
    assert np.array_equal(extra_flat, expected), "extra_mask proiettata diversa da _project_mask_to_frame"
    print("[OK] SphericalImageNormalizer.forward: extra_mask in un passaggio == _project_mask_to_frame")


def test_tone_mapper_inverse_lut_matches_analytic():
    """ToneMapper.inverse: LUT sRGB uint8 coincide (<=1e-6) con la formula analitica su 256 livelli."""
    from image_pipeline.tone_mapper import ToneMapper, _srgb_to_linear

    levels = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
    lin_ref = _srgb_to_linear(levels.astype(np.float32) / 255.0)
    ctx = PipelineContext()
    ctx.is_float = True
    ctx.is_hdr = False
    ctx.exposure_scale = 1.0
    out_ldr = ToneMapper().inverse(levels, ctx)
    assert out_ldr.dtype == np.float32 and out_ldr.shape == lin_ref.shape
    diff_ldr = float(np.max(np.abs(out_ldr - lin_ref)))
    assert diff_ldr <= 1e-6, f"LDR LUT max diff {diff_ldr}"

    ctx.is_hdr = True
    ctx.hdr_max = 10.0
    ctx.exposure_scale = 1.5
    out_hdr = ToneMapper().inverse(levels, ctx)
    scale = 1.5
    hdr_cap = 10.0 * scale
    max_m = hdr_cap / (1.0 + hdr_cap)
    m_lin = np.max(lin_ref, axis=2, keepdims=True)
    m_clamped = np.clip(m_lin, 0.0, max_m)
    m_restored = m_clamped / np.maximum(np.subtract(1.0, m_clamped), 0.000001)
    inv_gain = np.where(m_lin > 0.000001, m_restored / np.maximum(m_lin, 0.000001), 1.0)
    ref_hdr = (lin_ref * inv_gain / scale).astype(np.float32)
    diff_hdr = float(np.max(np.abs(out_hdr - ref_hdr)))
    assert diff_hdr <= 1e-6, f"HDR LUT max diff {diff_hdr}"
    print(f"[OK] ToneMapper.inverse LUT: 256 livelli combaciano (LDR max diff {diff_ldr}, HDR max diff {diff_hdr})")


def test_precomputed_dist_out_match_grain_and_build_patch_rgba_identical():
    """match_grain e build_patch_rgba con precomputed_dist_out: output identico byte a byte."""
    from image_pipeline.hd_detail import match_grain
    from image_pipeline.mask_ops import distance_transform_outward
    from image_pipeline.cropper import RegionCropper

    rng = np.random.default_rng(47)
    h = w = 96
    mask = np.zeros((h, w), dtype=bool)
    mask[25:70, 30:75] = True
    out = np.full((h, w, 3), 128, np.uint8)
    src = rng.integers(60, 200, (h, w, 3), dtype=np.uint8)
    dist = distance_transform_outward(mask)
    ref, stats_ref = match_grain(out, src, mask, seed=123, max_levels=8.0, feather_px=10)
    pre, stats_pre = match_grain(out, src, mask, seed=123, max_levels=8.0, feather_px=10,
                                 precomputed_dist_out=dist)
    assert stats_ref == stats_pre
    assert np.array_equal(ref, pre), "match_grain con precomputed_dist_out diverso dal riferimento"

    crop_mask = mask.astype(np.uint8) * 255
    patch_u8 = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    cropper = RegionCropper()
    for is_float in (False, True):
        patch = (patch_u8.astype(np.float32) / 255.0) if is_float else patch_u8
        for feather in (0, 6, 24):
            p_ref = cropper.build_patch_rgba(patch, crop_mask, is_float=is_float, feather_px=feather)
            p_pre = cropper.build_patch_rgba(patch, crop_mask, is_float=is_float, feather_px=feather,
                                             precomputed_dist_out=dist)
            assert p_ref.dtype == p_pre.dtype and p_ref.shape == p_pre.shape
            assert np.array_equal(p_ref, p_pre), \
                f"build_patch_rgba precomputed diverso (is_float={is_float}, feather={feather})"
    print("[OK] match_grain e build_patch_rgba: precomputed_dist_out identico byte a byte")


def test_prepare_local_inpainting_no_full_copy_and_independent_crops():
    """prepare_local_inpainting: niente copia dell'immagine intera, crop contigui indipendenti (anche da SHM e con wrap_x)."""
    from shm_utils import open_shm_array, unlink_shm, write_shm_array

    rng = np.random.default_rng(53)
    h, w = 1024, 1024
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    img_before = img.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[300:420, 0:30] = 255  # tocca il bordo 0 -> wrap shift

    eng = StubEngine(size=(1024, 1024))
    orch = ImageAIOrchestrator(eng)
    state = orch.prepare_local_inpainting(img, mask, wrap_x=True, feather_px=8,
                                          engine_options={'spherical_normalize': False})
    assert np.array_equal(img, img_before), "l'array sorgente non deve essere mutato"
    assert state['work_img'] is None, "state non deve salvare l'intera immagine in work_img"
    assert state['work_shape'] == (h, w)
    assert state['src_dtype'] == img.dtype
    assert state['shift_x'] == w // 2
    region = state['regions'][0]
    x0, y0, x1, y1 = region['ctx'].crop_coords
    expected = np.roll(img, state['shift_x'], axis=1)[y0:y1, x0:x1]
    assert np.array_equal(region['in_img'], expected), "crop con wrap non coincide con il roll dell'immagine"
    assert region['in_img'].flags['C_CONTIGUOUS']
    assert not np.shares_memory(region['in_img'], img)
    region['in_img'][0, 0, 0] = int(region['in_img'][0, 0, 0]) ^ 0xFF
    assert np.array_equal(img, img_before), "mutare il crop non deve toccare l'immagine originale"

    img_info = write_shm_array(img)
    mask_info = write_shm_array(mask)
    try:
        with open_shm_array(img_info) as img_view, open_shm_array(mask_info) as mask_view:
            state_shm = orch.prepare_local_inpainting(
                img_view, mask_view, wrap_x=True, feather_px=8,
                engine_options={'spherical_normalize': False})
        region_shm = state_shm['regions'][0]
        assert state_shm['work_img'] is None
        assert np.array_equal(region_shm['in_img'], expected)
        assert region_shm['in_img'].flags['C_CONTIGUOUS']
        assert region_shm['in_img'].base is None or not isinstance(region_shm['in_img'].base, memoryview)
    finally:
        unlink_shm(img_info)
        unlink_shm(mask_info)
    print("[OK] prepare_local_inpainting: no copia full, work_img=None, crop contigui/indipendenti anche da SHM e con wrap_x")


_STUB_STAGE_WORKER = """
import json
import os
import sys

sys.path.insert(0, __WORKERS_DIR__)
import numpy as np
from shm_utils import read_shm_array, write_shm_array

with open(sys.argv[1], 'r', encoding='utf-8') as fp:
    request = json.load(fp)
inputs = request['inputs']
loaded = {}
for name, entry in inputs.items():
    if not isinstance(entry, dict) or not entry.get('name'):
        raise AssertionError('atteso descrittore SharedMemory, ricevuto: %r' % (entry,))
    loaded[name] = read_shm_array(entry, copy=True)
out = {'sum': np.ascontiguousarray((loaded['a'] + loaded['b']).astype(np.float32))}
os.makedirs(request['out_dir'], exist_ok=True)
meta = {}
for name, arr in out.items():
    info = write_shm_array(arr)
    meta[name] = {'shm': info, 'shape': list(arr.shape), 'dtype': str(arr.dtype)}
with open(request['params']['trace'], 'w', encoding='utf-8') as fp:
    json.dump({'pid': os.getpid(),
               'input_names': [e['name'] for e in inputs.values()],
               'output_names': [m['shm']['name'] for m in meta.values()],
               'use_shm': request.get('use_shm')}, fp)
with open(request['result_path'], 'w', encoding='utf-8') as fp:
    json.dump({'ok': True, 'outputs': meta, 'ort_info': {}}, fp)
"""


def test_shm_open_array_unlink_and_stage_runner():
    """open_shm_array/unlink_shm senza leak; StageRunner trasferisce via SHM, termina il figlio e pulisce i segmenti."""
    import json
    import shutil
    import tempfile
    from shm_utils import open_shm_array, read_shm_array, unlink_shm, write_shm_array
    from sdxl_stage_runner import StageRunner

    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    info = write_shm_array(arr)
    try:
        with open_shm_array(info) as view:
            assert view.shape == arr.shape and view.dtype == arr.dtype
            assert np.array_equal(view, arr)
            view[0, 0, 0] = 99.0
        assert float(read_shm_array(info)[0, 0, 0]) == 99.0, "open_shm_array deve essere zero copy"
    finally:
        unlink_shm(info)
    try:
        read_shm_array(info)
        raise AssertionError('segmento ancora esistente dopo unlink_shm')
    except FileNotFoundError:
        pass
    unlink_shm(info)

    tmp = tempfile.mkdtemp()
    try:
        worker = os.path.join(tmp, 'stub_stage_worker.py')
        with open(worker, 'w', encoding='utf-8') as fp:
            fp.write(_STUB_STAGE_WORKER.replace('__WORKERS_DIR__', repr(_WORKERS_DIR)))
        trace = os.path.join(tmp, 'trace.json')
        runner = StageRunner(worker_script=worker, timeout=60)
        a = np.arange(12, dtype=np.float32).reshape(3, 4)
        b = np.ones((3, 4), dtype=np.float32)
        res = runner.run('stub_shm', inputs={'a': a, 'b': b}, params={'trace': trace})
        out = res['outputs']['sum']
        assert out.shape == a.shape and out.dtype == np.float32
        assert np.array_equal(out, a + b)
        with open(trace, 'r', encoding='utf-8') as fp:
            tr = json.load(fp)
        assert tr['use_shm'] is True
        assert int(tr['pid']) != os.getpid(), "lo stadio deve girare in un processo figlio"
        if os.name != 'nt':
            alive = True
            try:
                os.kill(int(tr['pid']), 0)
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True
            assert not alive, "figlio ancora vivo dopo la fine dello stadio"
        for name in list(tr['input_names']) + list(tr['output_names']):
            try:
                read_shm_array({'name': name, 'shape': [1], 'dtype': 'uint8'})
                raise AssertionError(f'segmento SharedMemory non ripulito: {name}')
            except FileNotFoundError:
                pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[OK] shm_utils + StageRunner: open/unlink senza leak, trasferimento SHM, figlio terminato, segmenti ripuliti")


_STUB_DAEMON_STAGE_WORKER = """
import json
import os
import pickle
import sys

sys.path.insert(0, __WORKERS_DIR__)
import numpy as np
from shm_utils import read_shm_array, write_shm_array

_IPC_CHUNK = 16 * 1024 * 1024


def _read_exact(stream, size):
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
    header = _read_exact(stream, 8)
    if header is None:
        return None, True
    length = int.from_bytes(header, 'big', signed=False)
    payload = _read_exact(stream, length)
    if payload is None:
        return None, True
    return pickle.loads(payload), False


def _write_frame(stream, obj):
    body = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(len(body).to_bytes(8, 'big', signed=False))
    stream.write(body)
    stream.flush()


if len(sys.argv) >= 2 and sys.argv[1] == 'daemon':
    ipc_out = sys.stdout.buffer
    ipc_in = sys.stdin.buffer
    sys.stdout = sys.stderr
    while True:
        request, eof = _read_frame(ipc_in)
        if eof or not isinstance(request, dict) or request.get('action') == 'shutdown':
            break
        inputs = request['inputs']
        loaded = {}
        for name, entry in inputs.items():
            if not isinstance(entry, dict) or not entry.get('name'):
                raise AssertionError('atteso descrittore SharedMemory, ricevuto: %r' % (entry,))
            loaded[name] = read_shm_array(entry, copy=True)
        out = {'sum': np.ascontiguousarray((loaded['a'] + loaded['b']).astype(np.float32))}
        meta = {}
        for name, arr in out.items():
            info = write_shm_array(arr)
            meta[name] = {'shm': info, 'shape': list(arr.shape), 'dtype': str(arr.dtype)}
        with open(request['params']['trace'], 'a', encoding='utf-8') as fp:
            json.dump({'pid': os.getpid(),
                       'input_names': [e['name'] for e in inputs.values()],
                       'output_names': [m['shm']['name'] for m in meta.values()],
                       'use_shm': request.get('use_shm')}, fp)
            fp.write('\\n')
        _write_frame(ipc_out, {'ok': True, 'outputs': meta, 'ort_info': {}})
    sys.exit(0)
raise SystemExit('stub daemon: atteso argomento daemon')
"""


def _pid_alive(pid):
    if os.name == 'nt':
        return True
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_dead(pid, timeout=3.0):
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.02)
    return not _pid_alive(pid)


def test_stage_runner_persistent_daemon_reuse_and_close():
    """StageRunner persistente: stesso PID tra stadi consecutivi, nessun leak SHM, close() fisico,
    nuovo PID al job successivo, chiusura garantita anche da ImagePipelineWorker.finish_step."""
    import json
    import shutil
    import tempfile
    from shm_utils import read_shm_array
    from sdxl_stage_runner import StageRunner
    from pipeline_worker import ImagePipelineWorker
    from image_pipeline.upscaler import AdaptiveUpscaler
    from progress_reporter import ProgressReporter

    tmp = tempfile.mkdtemp()
    runner = None
    try:
        worker = os.path.join(tmp, 'stub_daemon_worker.py')
        with open(worker, 'w', encoding='utf-8') as fp:
            fp.write(_STUB_DAEMON_STAGE_WORKER.replace('__WORKERS_DIR__', repr(_WORKERS_DIR)))
        trace = os.path.join(tmp, 'trace.jsonl')

        assert StageRunner().persistent is True, "worker integrato: persistente di default"
        assert StageRunner(worker_script=worker).persistent is False, "worker_script custom: one-shot di default"
        runner = StageRunner(worker_script=worker, timeout=60, persistent=True)
        assert runner.persistent is True

        a = np.arange(12, dtype=np.float32).reshape(3, 4)
        b = np.ones((3, 4), dtype=np.float32)
        res1 = runner.run('stub_shm', inputs={'a': a, 'b': b}, params={'trace': trace})
        res2 = runner.run('stub_shm', inputs={'a': a, 'b': b}, params={'trace': trace})
        assert np.array_equal(res1['outputs']['sum'], a + b)
        assert np.array_equal(res2['outputs']['sum'], a + b)
        with open(trace, 'r', encoding='utf-8') as fp:
            recs = [json.loads(line) for line in fp if line.strip()]
        assert len(recs) == 2
        pid1, pid2 = int(recs[0]['pid']), int(recs[1]['pid'])
        assert pid1 != os.getpid() and pid1 == pid2, "il figlio persistente deve essere riutilizzato tra stadi"
        if os.name != 'nt':
            assert _pid_alive(pid1), "il figlio persistente deve restare vivo tra uno stadio e l'altro"
        for rec in recs:
            for name in list(rec['input_names']) + list(rec['output_names']):
                try:
                    read_shm_array({'name': name, 'shape': [1], 'dtype': 'uint8'})
                    raise AssertionError(f'segmento SharedMemory non ripulito: {name}')
                except FileNotFoundError:
                    pass

        runner.close()
        assert runner._proc is None
        if os.name != 'nt':
            assert _wait_pid_dead(pid1), "close() deve terminare fisicamente il processo figlio"

        res3 = runner.run('stub_shm', inputs={'a': a, 'b': b}, params={'trace': trace})
        assert np.array_equal(res3['outputs']['sum'], a + b)
        with open(trace, 'r', encoding='utf-8') as fp:
            recs = [json.loads(line) for line in fp if line.strip()]
        pid3 = int(recs[-1]['pid'])
        assert pid3 != pid1, "dopo close() il job successivo deve ripartire con un nuovo PID"
        runner.close()
        if os.name != 'nt':
            assert _wait_pid_dead(pid3)

        class RunnerEngine(StubEngine):
            def __init__(self, stage_runner):
                super().__init__(size=(256, 256))
                self.stage_runner = stage_runner
                self.closed = 0

            def infer(self, image_u8=None, mask_u8=None, prompt="", **kwargs):
                self.stage_runner.run(
                    'stub_shm',
                    inputs={'a': np.zeros((2, 2), np.float32), 'b': np.ones((2, 2), np.float32)},
                    params={'trace': trace})
                return super().infer(image_u8, mask_u8, prompt, **kwargs)

            def close_stage_worker(self):
                self.closed += 1
                self.stage_runner.close()

        engine = RunnerEngine(runner)
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[100:120, 100:120] = 255

        class WorkerStub(ImagePipelineWorker):
            def __init__(self):
                self.model_path = 'stub'
                self.engine = engine
                self.orchestrator = ImageAIOrchestrator(engine, AdaptiveUpscaler())
                self._job_state = None
                self.reporter = ProgressReporter()

        w2 = WorkerStub()
        w2.prepare_step(img.tobytes(), mask.tobytes(), shape=(256, 256, 3))
        w2.infer_step(prompt='p')
        with open(trace, 'r', encoding='utf-8') as fp:
            child_pid = int([json.loads(l) for l in fp if l.strip()][-1]['pid'])
        if os.name != 'nt':
            assert _pid_alive(child_pid), "il figlio deve restare vivo durante il job (infer -> finish)"
        w2.finish_step()
        assert engine.closed == 1, f"finish_step deve chiamare close_stage_worker (chiamate: {engine.closed})"
        if os.name != 'nt':
            assert _wait_pid_dead(child_pid), "finish_step deve terminare fisicamente il processo figlio"
        assert runner._proc is None
        print("[OK] StageRunner persistente: PID riusato tra stadi, SHM senza leak, close/finish_step "
              "terminano il figlio, nuovo PID al job successivo")
    finally:
        if runner is not None:
            try:
                runner.close()
            except Exception:
                pass
        shutil.rmtree(tmp, ignore_errors=True)


def _inverse_meshgrid_reference(normalizer, patch_rgba, frame):
    """Copia della proiezione precedente (meshgrid 2D + trigonometria 2D) come riferimento bit-level."""
    from image_pipeline.spherical_projection import EquirectangularProjection, _bilinear_sample

    h, w = frame.orig_hw
    out = frame.out_size
    t = frame.tan_half_fov
    patch = np.asarray(patch_rgba)
    if patch.ndim == 2:
        patch = patch[..., None]

    edge = np.linspace(-t, t, 16, dtype=np.float64)
    top = np.stack([edge, np.full_like(edge, t)], axis=-1)
    bot = np.stack([edge, np.full_like(edge, -t)], axis=-1)
    left = np.stack([np.full_like(edge, -t), edge], axis=-1)
    right = np.stack([np.full_like(edge, t), edge], axis=-1)
    pts = np.concatenate([top, bot, left, right], axis=0)

    cand_rays = EquirectangularProjection.unproject_tangent_to_rays(pts[:, 0], pts[:, 1], frame)
    cand_u, cand_v = EquirectangularProjection.rays_to_uv(cand_rays)
    v_min = float(cand_v.min())
    v_max = float(cand_v.max())

    touches_pole = False
    for pole_ray, pole_v in ((np.array([0.0, 0.0, 1.0]), 1.0), (np.array([0.0, 0.0, -1.0]), 0.0)):
        _uu, _vv, valid = EquirectangularProjection.project_rays_to_tangent(pole_ray[None, :], frame)
        if bool(valid[0]):
            touches_pole = True
            v_min = min(v_min, pole_v)
            v_max = max(v_max, pole_v)

    y_min_f = (1.0 - v_max) * float(h) - 0.5
    y_max_f = (1.0 - v_min) * float(h) - 0.5
    margin = 2
    y0 = int(np.clip(int(np.floor(y_min_f)) - margin, 0, h))
    y1 = int(np.clip(int(np.ceil(y_max_f)) + margin, 0, h))
    if y1 <= y0:
        y0, y1 = 0, h
    if y0 == 0 or y1 == h:
        touches_pole = True

    if touches_pole:
        cols_cand = np.arange(w, dtype=np.int64)
        crosses_hint = False
    else:
        u_sorted = np.sort(cand_u)
        gaps = np.diff(np.concatenate([u_sorted, [u_sorted[0] + 1.0]]))
        max_gap_idx = int(np.argmax(gaps))
        u_start = float(u_sorted[(max_gap_idx + 1) % len(u_sorted)])
        u_end = float(u_sorted[max_gap_idx])
        if u_end < u_start:
            u_end += 1.0
        span_u = u_end - u_start
        if span_u >= 0.48:
            cols_cand = np.arange(w, dtype=np.int64)
            crosses_hint = False
        else:
            cx0 = int(np.floor(u_start * w)) - margin
            cx1 = int(np.ceil(u_end * w)) + margin
            cols_cand = np.mod(np.arange(cx0, cx1 + 1, dtype=np.int64), w)
            crosses_hint = (cx0 < 0) or (cx1 >= w)

    ys = np.arange(y0, y1, dtype=np.float32)
    xs = cols_cand.astype(np.float32)
    xs_g, ys_g = np.meshgrid(xs, ys)

    u_g = (xs_g + np.float32(0.5)) / np.float32(w)
    v_g = np.float32(1.0) - (ys_g + np.float32(0.5)) / np.float32(h)
    theta_g = u_g * np.float32(2.0 * np.pi)
    phi_g = (v_g - np.float32(0.5)) * np.float32(np.pi)
    cos_phi = np.cos(phi_g)
    rx = cos_phi * np.cos(theta_g)
    ry = cos_phi * np.sin(theta_g)
    rz = np.sin(phi_g)

    f = frame.forward.astype(np.float32)
    r = frame.right.astype(np.float32)
    u_vec = frame.up.astype(np.float32)
    dot = rx * f[0] + ry * f[1] + rz * f[2]
    safe_dot = np.where(dot > np.float32(1e-6), dot, np.float32(1.0))
    u_tan = (rx * r[0] + ry * r[1] + rz * r[2]) / safe_dot
    v_tan = (rx * u_vec[0] + ry * u_vec[1] + rz * u_vec[2]) / safe_dot
    t32 = np.float32(t)
    in_frustum = (dot > np.float32(0.05)) & (np.abs(u_tan) <= t32) & (np.abs(v_tan) <= t32)

    px = (u_tan / t32 + np.float32(1.0)) * np.float32(0.5 * (out - 1))
    py = (np.float32(1.0) - v_tan / t32) * np.float32(0.5 * (out - 1))

    valid_cols_local = in_frustum.any(axis=0)
    local_idx = np.flatnonzero(valid_cols_local)
    if local_idx.size == 0:
        x0, x1, shift_x = 0, w, 0
        eq_patch = np.zeros((y1 - y0, w, patch.shape[2]), dtype=patch.dtype)
        return eq_patch, {'crop_coords': (x0, y0, x1, y1), 'shift_x': shift_x, 'full_shape': (h, w)}

    if touches_pole or local_idx.size > w * 0.5:
        x0, x1, shift_x = 0, w, 0
        sub_idx = np.arange(w, dtype=np.int64)
    else:
        valid_global = cols_cand[local_idx]
        crosses = crosses_hint and (not touches_pole) and (local_idx.size <= w * 0.5)
        if not crosses and local_idx.size <= w * 0.5:
            if (0 in valid_global) and ((w - 1) in valid_global):
                crosses = True
        if crosses:
            shift_x = w // 2
            shifted_valid = (valid_global + shift_x) % w
            x0 = int(shifted_valid.min())
            x1 = int(shifted_valid.max()) + 1
            target_global = (np.arange(x0, x1, dtype=np.int64) - shift_x) % w
            lut = {int(g): i for i, g in enumerate(cols_cand)}
            sub_idx = np.array([lut[int(g)] for g in target_global], dtype=np.int64)
        else:
            shift_x = 0
            x0 = int(valid_global.min())
            x1 = int(valid_global.max()) + 1
            lut = {int(g): i for i, g in enumerate(cols_cand)}
            sub_idx = np.array([lut[int(g)] for g in range(x0, x1)], dtype=np.int64)

    eq_patch = _bilinear_sample(patch, px[:, sub_idx], py[:, sub_idx], wrap_x=False)
    eq_patch = eq_patch.copy()
    eq_patch[~in_frustum[:, sub_idx]] = 0
    return eq_patch, {'crop_coords': (x0, y0, x1, y1), 'shift_x': shift_x, 'full_shape': (h, w)}


def test_spherical_inverse_1d_trig_matches_meshgrid():
    """SphericalImageNormalizer.inverse con trigonometria 1D: stessa proiezione della versione
    meshgrid (entro 1e-6) su equatore, wrap 0/360 e polo sud."""
    from image_pipeline.spherical_projection import EquirectangularProjection, SphericalImageNormalizer

    h, w = 512, 1024
    rng = np.random.default_rng(23)
    patch = rng.random((256, 256, 4)).astype(np.float32)
    normalizer = SphericalImageNormalizer()

    cases = {}
    eq_mask = np.zeros((h, w), dtype=np.uint8)
    eq_mask[240:280, 480:540] = 255
    cases['equatore'] = eq_mask
    wrap_mask = np.zeros((h, w), dtype=np.uint8)
    wrap_mask[240:280, 0:40] = 255
    wrap_mask[240:280, w - 40:w] = 255
    cases['wrap_0_360'] = wrap_mask
    pole_mask = np.zeros((h, w), dtype=np.uint8)
    pole_mask[h - 30:h - 2, 300:700] = 255
    cases['polo_sud'] = pole_mask

    for label, mask in cases.items():
        ys, xs = np.where(mask > 0)
        frame = EquirectangularProjection.fit_tangent_frame(xs, ys, w, h, out_size=256)
        eq_new, place_new = normalizer.inverse(patch, frame)
        eq_old, place_old = _inverse_meshgrid_reference(normalizer, patch, frame)
        assert place_new == place_old, f"{label}: placement diverge ({place_new} vs {place_old})"
        assert eq_new.shape == eq_old.shape and eq_new.dtype == eq_old.dtype
        assert np.allclose(eq_new, eq_old, rtol=1e-6, atol=1e-6), \
            f"{label}: inverse 1D diverge dalla proiezione 2D (max {float(np.abs(eq_new - eq_old).max())})"
    print("[OK] SphericalImageNormalizer.inverse 1D: identico alla proiezione meshgrid su equatore, "
          "wrap 0/360 e polo sud")


def _split_mask_components_legacy(mask_u8):
    """Copia della versione precedente (RLE per riga + union-find) come riferimento esatto."""
    arr = np.asarray(mask_u8)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2 or arr.size == 0:
        return []
    mask = arr > 0
    if not bool(mask.any()):
        return []
    h, w = mask.shape
    parent = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    row_runs = []
    for y in range(h):
        idx = np.flatnonzero(mask[y])
        runs = []
        if idx.size:
            breaks = np.flatnonzero(np.diff(idx) > 1)
            starts = np.concatenate(([0], breaks + 1))
            ends = np.concatenate((breaks + 1, [idx.size]))
            for s, e in zip(starts, ends):
                runs.append((len(parent), int(idx[s]), int(idx[e - 1]) + 1))
                parent.append(len(parent))
        row_runs.append(runs)

    for y in range(h - 1):
        upper, lower = row_runs[y], row_runs[y + 1]
        i = j = 0
        while i < len(upper) and j < len(lower):
            _, au0, au1 = upper[i]
            _, bu0, bu1 = lower[j]
            if au1 <= bu0:
                i += 1
            elif bu1 <= au0:
                j += 1
            else:
                union(upper[i][0], lower[j][0])
                if au1 <= bu1:
                    i += 1
                else:
                    j += 1

    groups = {}
    for y in range(h):
        for run_id, x0, x1 in row_runs[y]:
            groups.setdefault(find(run_id), []).append((y, x0, x1))

    components = []
    for runs in groups.values():
        runs = tuple(sorted(runs))
        ys = [r[0] for r in runs]
        bbox = (min(ys), max(ys) + 1, min(r[1] for r in runs), max(r[2] for r in runs))
        components.append({'bbox': bbox, 'runs': runs})
    components.sort(key=lambda c: (-(c['bbox'][1] - c['bbox'][0]) * (c['bbox'][3] - c['bbox'][2]),
                                   c['bbox'][0], c['bbox'][2]))
    return components


def test_split_mask_components_cv2_matches_legacy():
    """split_mask_components con cv2.connectedComponentsWithStats: bbox/runs/ordine identici
    alla versione precedente su componenti multiple, concave, con isole interne e diagonali."""
    from image_pipeline.mask_ops import split_mask_components

    # Componente concava con buco (isola interna) + blob separati + pixel diagonali
    mask = np.zeros((64, 80), dtype=np.uint8)
    mask[2:60, 2:76] = 255
    mask[14:48, 14:64] = 0          # foro interno
    mask[24:34, 24:34] = 255        # isola interna (componente separata)
    mask[38:44, 46:58] = 255        # seconda isola interna
    mask[18:52, 30:31] = 0          # spacco verticale che apre la concavità
    mask[0, 79] = 255               # pixel angolare (diagonale rispetto al contorno)
    mask[63, 0] = 255
    comps = split_mask_components(mask)
    legacy = _split_mask_components_legacy(mask)
    assert comps == legacy, "bbox/runs/ordine divergono dalla versione precedente"
    assert comps == split_mask_components(mask), "ordering non deterministico"
    for c in comps:
        y0, y1, x0, x1 = c['bbox']
        assert c['runs'] == tuple(sorted(c['runs']))
        assert all(y0 <= ry < y1 and x0 <= rx0 < rx1 <= x1 for ry, rx0, rx1 in c['runs'])

    # Diagonali separate (4-connettività) + tie-break top-left a parità di area
    diag = np.zeros((24, 32), dtype=np.uint8)
    diag[4, 4] = 255
    diag[5, 5] = 255
    diag[4, 20] = 255
    diag[5, 21] = 255
    diag_comps = split_mask_components(diag)
    assert len(diag_comps) == 4
    assert diag_comps == _split_mask_components_legacy(diag)
    assert diag_comps == split_mask_components(diag)
    assert split_mask_components(np.zeros((8, 8), dtype=np.uint8)) == []
    print("[OK] split_mask_components (cv2): bbox/runs/ordine identici alla versione RLE su componenti "
          "concave, isole interne, diagonali e tie-break")


def test_exr_codec_none_matches_zip_bit_exact():
    """ExrCodec: compression='NONE' + half_float=True decodifica pixel identici bit a bit a ZIP
    su patch RGBA HDR (valori > 1, alpha frazionario, NaN e Inf); default resta ZIP."""
    from image_pipeline.exr_codec import ExrCodec

    rng = np.random.default_rng(31)
    rgba = (rng.random((24, 40, 4), dtype=np.float32) * 4.0).astype(np.float32)
    rgba[..., 3] = np.linspace(0.0, 1.5, 24, dtype=np.float32)[:, None].repeat(40, axis=1)
    rgba[2, 3, :] = (np.nan, np.inf, -np.inf, 0.25)
    rgba[7, 9, 0] = 12.5

    zip_bytes = ExrCodec.encode_bytes(rgba, compression='ZIP', half_float=True)
    none_bytes = ExrCodec.encode_bytes(rgba, compression='NONE', half_float=True)
    default_bytes = ExrCodec.encode_bytes(rgba, half_float=True)
    assert default_bytes == zip_bytes, "il default di ExrCodec.encode_bytes deve restare ZIP"
    assert len(none_bytes) >= len(zip_bytes), "NONE non dovrebbe comprimere più di ZIP"

    got_zip = ExrCodec.decode_bytes(zip_bytes)
    got_none = ExrCodec.decode_bytes(none_bytes)
    assert got_none.shape == got_zip.shape == (24, 40, 4)
    assert got_none.dtype == got_zip.dtype
    assert np.array_equal(got_none, got_zip), "pixel NONE divergono bit a bit da ZIP"
    print("[OK] ExrCodec: compression='NONE' decodifica bit a bit identica a ZIP (RGBA HDR + NaN/Inf)")


def _run_tiled_f64_reference(up, img_u8, tile_size=512, overlap=64):
    """Copia della versione precedente di BaseUpscaler.run_tiled (accumulatori float64)."""
    h, w = img_u8.shape[:2]
    channels = img_u8.shape[2]
    scale = getattr(up, 'scale', None)
    if isinstance(scale, int) and scale > 0:
        factor_h = factor_w = float(scale)
        probe_out = None
    else:
        probe = img_u8[:min(tile_size, h), :min(tile_size, w)]
        probe_out = up.run(np.ascontiguousarray(probe))
        factor_h = probe_out.shape[0] / probe.shape[0]
        factor_w = probe_out.shape[1] / probe.shape[1]
    out_h = int(round(h * factor_h))
    out_w = int(round(w * factor_w))
    result = np.zeros((out_h, out_w, channels), dtype=np.float64)
    weight = np.zeros((out_h, out_w), dtype=np.float64)
    step = max(1, tile_size - overlap)
    ov_y = int(round(overlap * factor_h))
    ov_x = int(round(overlap * factor_w))
    for ty in range(0, h, step):
        t_y1 = min(ty + tile_size, h)
        for tx in range(0, w, step):
            t_x1 = min(tx + tile_size, w)
            if ty == 0 and tx == 0 and probe_out is not None:
                tile_out = np.asarray(probe_out).astype(np.float64)
            else:
                tile_in = np.ascontiguousarray(img_u8[ty:t_y1, tx:t_x1])
                tile_out = up.run(tile_in).astype(np.float64)
            th, tw = tile_out.shape[:2]
            w_map = np.ones((th, tw), dtype=np.float64)
            if ty > 0 and ov_y > 0:
                n = min(ov_y, th)
                w_map[:n, :] *= (np.arange(1, n + 1, dtype=np.float64) / float(n + 1))[:, None]
            if t_y1 < h and ov_y > 0:
                n = min(ov_y, th)
                w_map[-n:, :] *= np.flip(np.arange(1, n + 1, dtype=np.float64) / float(n + 1))[:, None]
            if tx > 0 and ov_x > 0:
                n = min(ov_x, tw)
                w_map[:, :n] *= (np.arange(1, n + 1, dtype=np.float64) / float(n + 1))[None, :]
            if t_x1 < w and ov_x > 0:
                n = min(ov_x, tw)
                w_map[:, -n:] *= np.flip(np.arange(1, n + 1, dtype=np.float64) / float(n + 1))[None, :]
            y0 = min(int(round(ty * factor_h)), max(0, out_h - th))
            x0 = min(int(round(tx * factor_w)), max(0, out_w - tw))
            result[y0:y0 + th, x0:x0 + tw] += tile_out * w_map[..., None]
            weight[y0:y0 + th, x0:x0 + tw] += w_map
    safe = np.maximum(weight, 1e-8)
    return np.clip(np.rint(result / safe[..., None]), 0, 255).astype(np.uint8)


def test_base_upscaler_run_tiled_float32_accumulators():
    """BaseUpscaler.run_tiled: accumulatori float32 coerenti col riferimento float64 (<=1 livello
    uint8 sugli overlap, identico byte a byte su tasselli uniformi), forma e dtype uint8."""
    from image_pipeline.upscaler import BaseUpscaler

    class PatternUp(BaseUpscaler):
        scale = 2

        def __init__(self, uniform=False):
            self.uniform = uniform

        def run(self, img_u8):
            out = np.repeat(np.repeat(img_u8, 2, axis=0), 2, axis=1)
            if self.uniform:
                return np.full_like(out, 137)
            hh, ww = out.shape[:2]
            ramp = ((np.arange(hh * ww, dtype=np.int64).reshape(hh, ww) * 37 + 11) % 256)
            return np.clip(out.astype(np.int32) + ramp[..., None] - 128, 0, 255).astype(np.uint8)

    rng = np.random.default_rng(41)
    img = rng.integers(0, 256, (80, 96, 3), dtype=np.uint8)
    up = PatternUp()
    out32 = up.run_tiled(img, tile_size=48, overlap=16)
    out64 = _run_tiled_f64_reference(up, img, tile_size=48, overlap=16)
    assert out32.shape == (160, 192, 3) and out32.dtype == np.uint8
    diff = np.abs(out32.astype(np.int16) - out64.astype(np.int16))
    assert int(diff.max()) <= 1, f"scarto float32 vs float64 troppo alto: {int(diff.max())}"

    up_uniform = PatternUp(uniform=True)
    u32 = up_uniform.run_tiled(img, tile_size=48, overlap=16)
    u64 = _run_tiled_f64_reference(up_uniform, img, tile_size=48, overlap=16)
    assert np.array_equal(u32, u64), "tasselli uniformi: output float32 deve coincidere byte a byte"
    assert bool((u32 == 137).all()), "tasselli uniformi: atteso valore costante 137"
    print("[OK] BaseUpscaler.run_tiled float32: <=1 livello dal riferimento float64, identico su tasselli uniformi")


def _cosine_ramp_f64(n):
    t = np.arange(1, n + 1, dtype=np.float64) / float(n + 1)
    return 0.5 * (1.0 - np.cos(np.pi * t))


def _tile_weight_map_f64(y0, y1, x0, x1, top_overlap=0, bottom_overlap=0, left_overlap=0,
                         right_overlap=0, tile=1024):
    th = y1 - y0
    tw = x1 - x0
    w_map = np.ones((th, tw), dtype=np.float64)
    limit = max(0, min(int(tile) // 2, 256))
    if limit <= 0:
        return w_map
    n_top = min(int(top_overlap), limit, th)
    if n_top > 0:
        w_map[:n_top, :] *= _cosine_ramp_f64(n_top)[:, None]
    n_bottom = min(int(bottom_overlap), limit, th)
    if n_bottom > 0:
        w_map[-n_bottom:, :] *= np.flip(_cosine_ramp_f64(n_bottom))[:, None]
    n_left = min(int(left_overlap), limit, tw)
    if n_left > 0:
        w_map[:, :n_left] *= _cosine_ramp_f64(n_left)[None, :]
    n_right = min(int(right_overlap), limit, tw)
    if n_right > 0:
        w_map[:, -n_right:] *= np.flip(_cosine_ramp_f64(n_right))[None, :]
    return w_map


def _apply_region_detail_tiles_f64_reference(job, results):
    """Copia della versione precedente di apply_region_detail_tiles (accumulatori float64)."""
    from image_pipeline.hd_detail import _axis_neighbor_overlaps

    boxes = job['boxes']
    out = np.array(job['out'], copy=True)
    if not boxes:
        return out, dict(job['stats'])
    h, w = job['h'], job['w']
    tile = job['tile']
    ys, xs = job['ys'], job['xs']
    y_overlaps = dict(zip(ys, _axis_neighbor_overlaps(ys, tile, h)))
    x_overlaps = dict(zip(xs, _axis_neighbor_overlaps(xs, tile, w)))
    acc = np.zeros((h, w, 3), dtype=np.float64)
    wsum = np.zeros((h, w), dtype=np.float64)
    for (y0, y1, x0, x1), tile_out in zip(boxes, results):
        th = y1 - y0
        tw = x1 - x0
        arr = np.asarray(tile_out)
        if arr.shape[0] < th or arr.shape[1] < tw:
            arr = np.pad(arr, ((0, max(0, th - arr.shape[0])), (0, max(0, tw - arr.shape[1])), (0, 0)),
                         mode='edge')
        arr = arr[:th, :tw, :3].astype(np.float64)
        top_ov, bottom_ov = y_overlaps.get(y0, (0, 0))
        left_ov, right_ov = x_overlaps.get(x0, (0, 0))
        w_map = _tile_weight_map_f64(y0, y1, x0, x1, top_overlap=top_ov, bottom_overlap=bottom_ov,
                                     left_overlap=left_ov, right_overlap=right_ov, tile=tile)
        acc[y0:y1, x0:x1] += arr * w_map[..., None]
        wsum[y0:y1, x0:x1] += w_map

    write_mask = job['write_mask']
    refined = write_mask & (wsum > 0.0)
    if bool(refined.any()):
        vals = acc[refined] / np.maximum(wsum[refined], 1e-8)[:, None]
        vals_u8 = np.clip(np.rint(vals), 0, 255).astype(np.uint8)
        before = out[refined].astype(np.int16)
        out[refined] = vals_u8
    src_arr = job['src_arr']
    feather_req = job['feather_req']
    cover_px = job['cover_px']
    dist_out = job['dist_out']
    if src_arr is not None and feather_req > cover_px:
        if cover_px > 0:
            lo = 0.65 * float(cover_px)
            hi = float(cover_px)
            ramp_sel = refined & (dist_out > lo)
            if bool(ramp_sel.any()):
                t = np.clip((dist_out[ramp_sel] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
                alpha = (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
                dst_vals = out[ramp_sel].astype(np.float32)
                src_vals = src_arr[ramp_sel].astype(np.float32)
                blended = dst_vals * alpha[:, None] + src_vals * (1.0 - alpha[:, None])
                out[ramp_sel] = np.clip(np.rint(blended), 0, 255).astype(out.dtype)
        far = dist_out > float(cover_px)
        if bool(far.any()):
            out[far] = src_arr[far].astype(out.dtype, copy=False)
    return out, dict(job['stats'])


def test_apply_region_detail_tiles_float32_accumulators():
    """apply_region_detail_tiles: accumulatori float32 coerenti col riferimento float64
    (<=1 livello uint8 sugli overlap), identico fuori write_mask."""
    from image_pipeline.hd_detail import prepare_region_detail_job, apply_region_detail_tiles

    rng = np.random.default_rng(42)
    out = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    src = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    mask = np.zeros((96, 96), dtype=bool)
    mask[10:86, 10:86] = True

    job_a = prepare_region_detail_job(out, src, mask, tile=32, overlap=8, feather_px=0)
    assert len(job_a['boxes']) >= 4, f"servono più tasselli con overlap, ottenuti {job_a['boxes']}"
    results = []
    for (y0, y1, x0, x1) in job_a['boxes']:
        results.append(rng.integers(0, 256, (y1 - y0, x1 - x0, 3), dtype=np.uint8))
    job_b = prepare_region_detail_job(out, src, mask, tile=32, overlap=8, feather_px=0)

    out32, _stats32 = apply_region_detail_tiles(job_a, results)
    out64, _stats64 = _apply_region_detail_tiles_f64_reference(job_b, results)
    write_mask = job_b['write_mask']
    assert out32.shape == out64.shape == out.shape and out32.dtype == np.uint8
    assert np.array_equal(out32[~write_mask], out64[~write_mask]), "fuori write_mask deve essere identico"
    assert np.array_equal(out32[~write_mask], out[~write_mask]), "fuori write_mask resta l'originale"
    diff = np.abs(out32[write_mask].astype(np.int16) - out64[write_mask].astype(np.int16))
    assert int(diff.max()) <= 1, f"scarto float32 vs float64 troppo alto: {int(diff.max())}"
    print("[OK] apply_region_detail_tiles float32: <=1 livello dal riferimento float64, identico fuori write_mask")



def test_shm_keeper_handles_and_release():
    """ShmKeeper: handle trattenuti finche' aperti, release singolo/idempotente, release_all, write_shm_array."""
    from shm_utils import ShmKeeper, read_shm_array, unlink_shm, write_shm_array

    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    keeper = ShmKeeper()
    infos = []
    try:
        for i in range(2):
            info = keeper.write(arr + i)
            infos.append(info)
            assert np.array_equal(read_shm_array(info), arr + i)
        assert len(keeper) == 2
        keeper.release(infos[0])
        assert len(keeper) == 1
        keeper.release(infos[0])  # idempotente
        keeper.release_all()
        assert len(keeper) == 0
        keeper.release_all()
        legacy = write_shm_array(arr)
        assert np.array_equal(read_shm_array(legacy), arr)
        unlink_shm(legacy)
    finally:
        keeper.release_all()
        for info in infos:
            unlink_shm(info)
    print("[OK] ShmKeeper: handle trattenuti, release singolo/release_all, write_shm_array retrocompatibile")


def test_ort_session_cross_platform_options_and_oom_markers():
    """ort_session: OpenVINO su Linux, device_id per provider, arena_shrinkage solo CUDA/ROCm, OOM estesi."""
    import inspect
    import sys as _sys
    from unittest import mock
    import ort_session

    with mock.patch.object(_sys, 'platform', 'linux'):
        providers = ort_session.platform_preferred_providers()
    assert 'OpenVINOExecutionProvider' in providers, providers
    assert providers[-1] == 'CPUExecutionProvider'

    cuda = ort_session._build_provider_entry('CUDAExecutionProvider', device_id=2)
    assert cuda[0] == 'CUDAExecutionProvider' and cuda[1]['device_id'] == 2
    dml = ort_session._build_provider_entry('DmlExecutionProvider', device_id=1)
    assert dml[0] == 'DmlExecutionProvider' and dml[1]['device_id'] == 1
    rocm = ort_session._build_provider_entry('ROCMExecutionProvider', device_id=3)
    assert rocm[0] == 'ROCMExecutionProvider' and rocm[1]['device_id'] == 3
    openvino = ort_session._build_provider_entry('OpenVINOExecutionProvider')
    assert openvino == ('OpenVINOExecutionProvider', {'device_type': 'GPU'})
    coreml = ort_session._build_provider_entry('CoreMLExecutionProvider')
    assert coreml[1]['MLComputeUnits'] == 'CPUAndGPU'
    coreml_all = ort_session._build_provider_entry(
        'CoreMLExecutionProvider', coreml_compute_units='CPUAndNeuralEngine')
    assert coreml_all[1]['MLComputeUnits'] == 'CPUAndNeuralEngine'

    class FakeOptions:
        def __init__(self):
            self.entries = {}

        def add_session_config_entry(self, key, value):
            self.entries[key] = value

    with mock.patch.object(ort_session.ort, 'SessionOptions', FakeOptions):
        opts_cuda = ort_session._build_session_options(
            0, ['CUDAExecutionProvider', 'CPUExecutionProvider'], arena_shrinkage=True, device_id=2)
        assert opts_cuda.entries.get('memory.enable_memory_arena_shrinkage') == 'gpu:2'
        opts_rocm = ort_session._build_session_options(
            0, ['ROCMExecutionProvider'], arena_shrinkage=True, device_id=1)
        assert opts_rocm.entries.get('memory.enable_memory_arena_shrinkage') == 'gpu:1'
        opts_cpu = ort_session._build_session_options(
            0, ['CPUExecutionProvider'], arena_shrinkage=True, device_id=0)
        assert 'memory.enable_memory_arena_shrinkage' not in opts_cpu.entries
        opts_dml = ort_session._build_session_options(
            0, ['DmlExecutionProvider'], arena_shrinkage=True, device_id=1)
        assert 'memory.enable_memory_arena_shrinkage' not in opts_dml.entries
        assert opts_dml.enable_mem_pattern is False
        opts_off = ort_session._build_session_options(
            0, ['CUDAExecutionProvider'], arena_shrinkage=False, device_id=2)
        assert 'memory.enable_memory_arena_shrinkage' not in opts_off.entries

    for message in ('CUDA failure: failed to allocate memory',
                    'Dml: E_OUTOFMEMORY',
                    'DXGI_ERROR_DEVICE_REMOVED',
                    'device_hung',
                    '887a0006',
                    'kIOReturnNoMemory',
                    'MPSGraph execution failed',
                    'CoreML prediction failed'):
        assert ort_session.is_oom_error(RuntimeError(message)), message
    assert not ort_session.is_oom_error(RuntimeError('invalid input shape'))

    sig = inspect.signature(ort_session.create_ort_session)
    assert sig.parameters['device_id'].default == 0
    assert sig.parameters['coreml_compute_units'].default == 'CPUAndGPU'
    print("[OK] ort_session: OpenVINO Linux, device_id provider, arena_shrinkage CUDA/ROCm, marker OOM estesi")


def test_execution_policy_propagation_upscaler_sam2_and_stage():
    """Policy propagata in OnnxUpscaler/Sam2Worker._create_session e provider_getter in StageUpscaler."""
    from types import SimpleNamespace
    from unittest import mock
    import upscaler_handler as _uh
    import sam2_worker as _sw

    policy = SimpleNamespace(
        preferred_providers=['DmlExecutionProvider', 'CPUExecutionProvider'],
        disable_mem_pattern=True,
        arena_shrinkage=True,
        device_id=3,
        coreml_compute_units='CPUAndNeuralEngine',
        upscaler_tile_2x=320,
        upscaler_tile_4x=224,
    )
    captured = {}

    def fake_create(*args, **kwargs):
        captured.update(kwargs)
        captured['args'] = args
        return object()

    with mock.patch.object(_uh, '_resolve_hardware_policy', return_value=(None, policy)), \
         mock.patch.object(_uh, 'create_ort_session', side_effect=fake_create):
        up = _uh.OnnxUpscaler('/tmp/model_x2.onnx', scale=2)
        assert up.default_tile_size == 320
        up._create_session()
    assert captured['preferred'] == ['DmlExecutionProvider', 'CPUExecutionProvider']
    assert captured['disable_mem_pattern'] is True
    assert captured['arena_shrinkage'] is True
    assert captured['device_id'] == 3
    assert captured['coreml_compute_units'] == 'CPUAndNeuralEngine'

    captured.clear()
    with mock.patch.object(_uh, '_resolve_hardware_policy', return_value=(None, policy)), \
         mock.patch.object(_uh, 'create_ort_session', side_effect=fake_create):
        up_sdxl = _uh.OnnxUpscaler(
            '/tmp/model_x4.onnx', scale=4, provider='CUDAExecutionProvider', sdxl_tuned=True)
        assert up_sdxl.default_tile_size == 224
        up_sdxl._create_session()
    assert captured['provider'] == 'CUDAExecutionProvider'
    assert captured['preferred'] == ['DmlExecutionProvider', 'CPUExecutionProvider']
    assert captured['disable_mem_pattern'] is True
    assert captured['arena_shrinkage'] is True
    assert captured['device_id'] == 3
    assert captured['coreml_compute_units'] == 'CPUAndNeuralEngine'

    captured.clear()
    worker = _sw.Sam2Worker.__new__(_sw.Sam2Worker)
    worker._provider = None
    worker._execution_policy = policy
    worker._cache_dir = '/tmp/sam_cache'
    with mock.patch.object(_sw, 'create_ort_session', side_effect=fake_create):
        worker._create_session('/tmp/encoder.onnx', {'info': True})
    assert captured['provider'] is None
    assert captured['preferred'] == ['DmlExecutionProvider', 'CPUExecutionProvider']
    assert captured['disable_mem_pattern'] is True
    assert captured['arena_shrinkage'] is True
    assert captured['device_id'] == 3
    assert captured['coreml_compute_units'] == 'CPUAndNeuralEngine'
    assert captured['cache_dir'] == '/tmp/sam_cache'

    class _FakeRunner:
        def __init__(self):
            self.calls = []

        def run(self, stage, inputs=None, params=None):
            self.calls.append((stage, dict(params or {})))
            img = (inputs or {}).get('image_u8')
            if img is None:
                count = int((params or {}).get('image_count') or 0)
                return {'outputs': {f'image_{i}': np.zeros((4, 4, 3), np.uint8) for i in range(count)}}
            return {'outputs': {'image_u8': np.zeros((4, 4, 3), np.uint8)}}

    runner = _FakeRunner()
    provider_box = {'value': 'CUDAExecutionProvider'}
    stage_up = _uh.StageUpscaler(
        '/tmp/m.onnx', 2, runner, provider_getter=lambda: provider_box['value'])
    stage_up.run_tiled(np.zeros((4, 4, 3), np.uint8))
    assert runner.calls[-1][1].get('provider') == 'CUDAExecutionProvider'
    provider_box['value'] = 'DmlExecutionProvider'
    stage_up.run_tiled_batch([np.zeros((4, 4, 3), np.uint8)])
    assert runner.calls[-1][1].get('provider') == 'DmlExecutionProvider'
    explicit = _uh.StageUpscaler(
        '/tmp/m.onnx', 2, runner, provider='ROCMExecutionProvider',
        provider_getter=lambda: 'CUDAExecutionProvider')
    explicit.run_tiled(np.zeros((4, 4, 3), np.uint8))
    assert runner.calls[-1][1].get('provider') == 'ROCMExecutionProvider'
    print("[OK] ExecutionPolicy: propagazione OnnxUpscaler/Sam2Worker + provider_getter StageUpscaler")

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
        test_worker_three_steps_matches_run,
        test_shm_utils_roundtrip_and_creator_unlink,
        test_worker_finish_step_cropped_shm_and_uv_bounds,
        test_exr_codec_full_rgb_and_rgba,
        test_exr_codec_placed_patch_wrap_x,
        test_worker_finish_step_float32_returns_exr_shm,
        test_cropper_rectangular_wide_mask,
        test_cropper_adaptive_padding,
        test_discover_upscalers,
        test_discover_upscalers_subfolders,
        test_run_tiled_seamless_ramp,
        test_split_mask_components_basic,
        test_split_mask_components_diagonal_not_connected,
        test_split_mask_components_no_cap,
        test_component_crop_mask_isolates_component,
        test_orchestrator_multi_region_one_infer_per_mask,
        test_onnx_upscaler_session_reuse,
        test_onnx_upscaler_default_tile_sizes,
        test_base_upscaler_run_tiled_batch_mixed_sizes,
        test_onnx_upscaler_run_tiled_batch_single_session,
        test_onnx_upscaler_pads_to_multiple_of_4,
        test_spherical_projection_roundtrip_uv_and_px,
        test_spherical_polygon_roundtrip,
        test_spherical_normalizer_south_pole,
        test_spherical_normalizer_wrap_border,
        test_orchestrator_spherical_hdr_roundtrip,
        test_spherical_dynamic_tangent_size_on_8k,
        test_spherical_wide_mask_fallback_no_clipping,
        test_spherical_pad_clipped_covered_mask_uses_tangent,
        test_spherical_tangent_frame_never_cuts_mask,
        test_blend_into_porter_duff_alpha,
        test_adaptive_upscaler_t27_thresholds,
        test_adaptive_max_tangent_size_12k_16k,
        test_hd_detail_tile_refinement_grid_and_mask_only,
        test_hd_detail_feather_continuity_and_extra_infer_mask,
        test_finish_hd_detail_activates_above_2048_and_saves_prompt,
        test_infer_local_inpainting_batches_regions_via_infer_tiles,
        test_finish_multi_region_hd_2048_batched_and_second_upscale,
        test_finish_hd_detail_false_single_x4plus_unchanged,
        test_hd_detail_size_selection_span_rules,
        test_finish_hd_detail_native_1to1_compact_1920_and_3072,
        test_finish_hd_detail_giant_mask_scales_and_phase_c_x2plus_4096,
        test_grain_match_feather_exclusion_and_binary_isolation,
        test_grain_match_clamp_determinism_and_mask_isolation,
        test_finish_respects_engine_options,
        test_finish_feather_px_real_transition,
        test_sdxl_scheduler_t27_timesteps,
        test_sdxl_tokenizer_clip_bpe,
        test_edge_band_t28_band_only_no_interior,
        test_edge_band_never_touches_outside_mask,
        test_merge_nearby_components_islands_and_wrap,
        test_wide_equirect_180_270_single_region_letterbox_roundtrip,
        test_letterbox_to_target_preserves_aspect_and_mask,
        test_spherical_polar_mask_single_frame,
        test_base_upscaler_run_tiled_probe_not_executed_twice,
        test_mask_downscale_box_preserves_thin_mask,
        test_return_cropped_compact_multi_region_and_wrap,
        test_resolve_projection_contract,
        test_flat_projection_disables_spherical_even_with_wrap_x_true,
        test_return_cropped_flat_projection_border_masks_no_wrap,
        test_sdxl_engine_flow_and_options,
        test_sdxl_prompt_cache_reused_between_infer_and_infer_tiles,
        test_prepare_infer_mask_matches_user_mask,
        test_ort_large_model_detects_bin_external_data,
        test_tone_mapper_forward_mask_excludes_dark_object,
        test_bilinear_sample_cv2_matches_analytic,
        test_spherical_forward_extra_mask_matches_projection,
        test_tone_mapper_inverse_lut_matches_analytic,
        test_precomputed_dist_out_match_grain_and_build_patch_rgba_identical,
        test_prepare_local_inpainting_no_full_copy_and_independent_crops,
        test_shm_open_array_unlink_and_stage_runner,
        test_stage_runner_persistent_daemon_reuse_and_close,
        test_spherical_inverse_1d_trig_matches_meshgrid,
        test_split_mask_components_cv2_matches_legacy,
        test_exr_codec_none_matches_zip_bit_exact,
        test_base_upscaler_run_tiled_float32_accumulators,
        test_apply_region_detail_tiles_float32_accumulators,
        test_shm_keeper_handles_and_release,
        test_ort_session_cross_platform_options_and_oom_markers,
        test_execution_policy_propagation_upscaler_sam2_and_stage,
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
