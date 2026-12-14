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
#   Copyright 2019-2025(C) Andrea Donati

_TREE_DESC = "LamaInpainter (BaseAIEngine): wrapper ONNX Runtime del modello LaMa per l'inpainting delle zone mascherate."

import gc
import os
import time

import numpy as np
from PIL import Image, ImageFilter

from image_pipeline.base_engine import BaseAIEngine
from ort_session import create_ort_session


class LamaInpainter(BaseAIEngine):
    """Lama (LaMa) image inpainter backed by an ONNX Runtime session.

    Wraps a pre-trained LaMa ONNX model to fill masked regions of an image.
    The model is loaded once at construction time and kept resident in RAM
    (or VRAM when a CUDA provider is used), so repeated ``inpaint`` calls
    avoid the cost of reloading the weights.

    Attributes:
        session (onnxruntime.InferenceSession): The ONNX inference session
            holding the model weights.
        input_name_image (str): Name of the image input tensor expected by
            the model.
        input_name_mask (str): Name of the mask input tensor expected by the
            model.
        output_name (str): Name of the inpainted image output tensor.
    """

    # Priorità dei provider: GPU dedicata -> CPU come fallback finale
    PREFERRED_PROVIDERS = [
        'CUDAExecutionProvider',
        'DmlExecutionProvider',
        'ROCMExecutionProvider',
        'CoreMLExecutionProvider',
        'CPUExecutionProvider'
    ]

    @staticmethod
    def _resolve_onnx_path(model_path):
        """Risolvi il file .onnx LaMa a partire da un file sciolto o da una cartella estratta.

        Supporta i modelli distribuiti come archivio .zip estratto in una sottocartella
        (lama.onnx + LICENSE + eventuale model_manifest.json).

        Args:
            model_path (str): percorso del file .onnx oppure della cartella che lo contiene.

        Returns:
            str | None: percorso del singolo file .onnx; None se non risolvibile in modo univoco.
        """
        if os.path.isfile(model_path):
            return model_path if model_path.lower().endswith('.onnx') else None
        if not os.path.isdir(model_path):
            return None
        candidates = []
        for entry in sorted(os.listdir(model_path)):
            full = os.path.join(model_path, entry)
            if not os.path.isfile(full):
                continue
            if not entry.lower().endswith('.onnx'):
                continue
            # Escludi i pesi SDXL di un modello OSOR (non e' LaMa)
            if entry.lower() in ('unet.onnx', 'vae_encoder.onnx'):
                continue
            candidates.append(full)
        return candidates[0] if len(candidates) == 1 else None

    @classmethod
    def can_handle(cls, model_path):
        """Restituisce True se il modello e' un file .onnx singolo (sciolto o in cartella)."""
        return cls._resolve_onnx_path(model_path) is not None

    def __init__(self, model_path, provider=None, config=None):
        """Initialize the inpainter and load the ONNX model.

        Args:
            model_path (str): Path to the LaMa ONNX model file, or to a folder extracted
                from a .zip archive containing exactly one .onnx (e.g. lama.onnx + LICENSE).
            provider (str or None): ONNX Runtime execution provider forced
                for inference (e.g. ``"CUDAExecutionProvider"``). When None,
                la factory ``create_ort_session`` (ort_session.py) sceglie il
                miglior provider disponibile con fallback CPU.
            config (dict | None): configurazione opzionale (es. da model_manifest.json); conservata per uniformita' col registry.
        """
        self.config = config or {}
        # Lato lungo massimo (px) per i modelli a dimensioni dinamiche: sopra questo limite
        # pre_elaborazione ridimensiona in sicurezza invece di passare al tiling. <= 0 disabilita.
        self.max_dynamic_side = int(self.config.get('max_dynamic_side', 512))
        # Risolvi il .onnx univoco: file sciolto o cartella estratta da .zip (lama.onnx + LICENSE)
        onnx_path = self._resolve_onnx_path(model_path)
        if onnx_path is None:
            raise ValueError(f"Modello LaMa non risolvibile in un unico file .onnx: {model_path}")

        # Il caricamento del modello avviene qui e i pesi restano ancorati in memoria RAM o VRAM.
        # La sessione è lazy-ricaricabile: release_models() la azzera (picco di memoria) e la
        # successiva infer() la riapre da sola.
        self._onnx_path = onnx_path
        self._provider = provider
        self._ort_info = {}
        self.session = None
        self._ensure_session()

    def _ensure_session(self):
        """Apre (o riapre dopo release_models) la sessione ONNX e cachea nomi e dimensioni."""
        if self.session is not None:
            return self.session
        cache_dir = os.path.join(os.path.dirname(self._onnx_path), '.ort_cache')
        self.session = create_ort_session(self._onnx_path, provider=self._provider,
                                          cache_dir=cache_dir, info_out=self._ort_info)

        # Estrazione dinamica dei nomi di ingresso e uscita del modello
        self.input_name_image = self.session.get_inputs()[0].name
        self.input_name_mask = self.session.get_inputs()[1].name
        self.output_name = self.session.get_outputs()[0].name

        # La risoluzione del modello, se fissa, e' letta dalla firma ONNX (es. ['batch', 3, 512, 512]);
        # i modelli a dimensioni dinamiche riportano stringhe (es. '8*hk') o None: in quel caso
        # model_height/model_width restano None e l'inferenza usa la dimensione dell'immagine in ingresso
        img_shape = self.session.get_inputs()[0].shape
        self.model_height = self._parse_dim(img_shape[-2])
        self.model_width = self._parse_dim(img_shape[-1])
        return self.session

    def release_models(self):
        """Rilascia la sessione ONNX (pesi fuori da RAM/VRAM): la prossima infer() la riapre."""
        if self.session is not None:
            self.session = None
            gc.collect()

    @staticmethod
    def _parse_dim(dim):
        """Converte una dimensione della firma ONNX in int, oppure None se dinamica."""
        try:
            return int(dim)
        except (TypeError, ValueError):
            return None

    @property
    def native_size(self):
        """Risoluzione nativa del modello (width, height); None se il modello è a dimensioni dinamiche."""
        if self.model_width is None or self.model_height is None:
            return None
        return (self.model_width, self.model_height)

    def infer(self, image_u8=None, mask_u8=None, prompt="", **kwargs):
        """Inferenza su buffer uint8 conformemente al contratto BaseAIEngine.

        Args:
            image_u8 (np.ndarray): immagine sorgente uint8 HxWxC.
            mask_u8 (np.ndarray | None): maschera uint8 HxW, 255 = area da inpaintare.
            prompt (str): accettato per compatibilità d'interfaccia; ignorato da LaMa.
            **kwargs: parametri aggiuntivi ignorati.

        Returns:
            np.ndarray: immagine inpaintata uint8 HxWxC alla risoluzione in ingresso.
        """
        self._ensure_session()  # riapre la sessione se release_models() l'ha rilasciata
        reporter = kwargs.get('reporter')
        if reporter is not None and self._ort_info:
            try:
                reporter.publish_ort_info(self._ort_info)
            except Exception:
                pass

        img_array = np.ascontiguousarray(image_u8)
        if mask_u8 is None:
            mask_array = np.zeros(img_array.shape[:2], dtype=np.uint8)
        else:
            mask_array = np.asarray(mask_u8)
            if mask_array.ndim == 3:
                mask_array = mask_array[..., 0]
            mask_array = np.ascontiguousarray(mask_array)

        # Modelli dinamici su immagini grandi: tiling per evitare picchi di memoria;
        # con max_dynamic_side attivo la pre_elaborazione ridimensiona in sicurezza,
        # quindi il crop non viene mai spezzato tra tile indipendenti
        if self.model_height is None and max(img_array.shape[:2]) > self.TILE_SIZE and self.max_dynamic_side <= 0:
            final_image = self._inpaint_tiled(img_array, mask_array, reporter=reporter)
        else:
            final_image = self._inpaint_direct(img_array, mask_array, reporter=reporter)

        return np.ascontiguousarray(final_image)

    def pre_elaborazione(self, image_array, mask_array):
        """Convert raw pixel arrays into the tensor layout expected by the model.

        Args:
            image_array (numpy.ndarray): Image as an HxWxC uint8 array.
            mask_array (numpy.ndarray): Mask as an HxW or HxWx1 uint8 array.

        Returns:
            tuple: ``(img, mask)`` where both are float32 tensors scaled to
            the [0, 1] range and reshaped with a leading batch dimension;
            the image is transposed to CHW layout as required by ONNX.
        """
        # Modelli a risoluzione fissa: ricalchiamo immagine e maschera sulle dimensioni del modello;
        # modelli dinamici: partiamo dalla dimensione in ingresso allineata al multiplo di 8 (stride LaMa);
        # con max_dynamic_side attivo (>0) il lato lungo non lo supera mai, così infer() resta diretto
        if self.model_height is not None and self.model_width is not None:
            target_w, target_h = self.model_width, self.model_height
        else:
            orig_w, orig_h = image_array.shape[1], image_array.shape[0]
            target_w, target_h = orig_w, orig_h
            if self.max_dynamic_side > 0 and max(orig_w, orig_h) > self.max_dynamic_side:
                scale = self.max_dynamic_side / float(max(orig_w, orig_h))
                target_w = int(round(orig_w * scale))
                target_h = int(round(orig_h * scale))
            target_w = max(8, int(round(target_w / 8.0)) * 8)
            target_h = max(8, int(round(target_h / 8.0)) * 8)

        img = np.array(Image.fromarray(image_array).resize((target_w, target_h), Image.BILINEAR))

        # Downscale in atto: dilata la maschera di 2 pixel PRIMA del resize per non
        # perdere bordi sottili (il NEAREST può campionare solo pixel fuori-maschera)
        mask_in = np.asarray(mask_array)
        if target_w < image_array.shape[1] or target_h < image_array.shape[0]:
            m8 = (mask_in > 127).astype(np.uint8) * 255
            for _ in range(2):
                m8 = np.array(Image.fromarray(m8).filter(ImageFilter.MaxFilter(3)))
            mask_in = m8
        # NEAREST per preservare la natura binaria della maschera
        mask = np.array(Image.fromarray(mask_in).resize((target_w, target_h), Image.NEAREST))

        # I modelli IA ragionano con tensori di numeri decimali tra 0 e 1;
        # la maschera resta esplicitamente binaria (0/1) dopo il resize
        img = img.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)

        # ONNX richiede il formato CHW (Canali, Altezza, Larghezza) e l'aggiunta del batch
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)

        # La maschera del modello ha firma (batch, 1, h, w)
        mask = np.expand_dims(mask, axis=0)
        mask = np.expand_dims(mask, axis=1)

        return img, mask

    def post_elaborazione(self, output_tensor, target_size):
        """Convert the model output tensor back into a standard pixel array.

        Args:
            output_tensor (numpy.ndarray): Model output as a float32 tensor
                in batched CHW layout with values already in the [0, 255] range.
            target_size (tuple): Original image dimensions as ``(height, width)``;
                the model output is rescaled back to this size.

        Returns:
            numpy.ndarray: Inpainted image as an HxWxC uint8 array at the
                original input resolution.
        """
        # Riconversione del tensore matematico in matrice di pixel standard
        # Alcuni modelli restituiscono l'output nello spazio [0, 1]: lo normalizziamo su [0, 255].
        # Rilevamento robusto: gli overshoot da ringing dei modelli (max oltre 1.5, min lievemente < 0)
        # non devono far scambiare il range decimale con quello [0, 255]
        out = output_tensor[0]
        out = np.transpose(out, (1, 2, 0))
        if out.min() >= -1.0 and out.max() <= 4.0:
            out = out * 255.0
        out = np.clip(out, 0, 255).astype(np.uint8)

        # Ricalcolo alla risoluzione originale dell'immagine in ingresso
        if out.shape[0] != target_size[0] or out.shape[1] != target_size[1]:
            out = np.array(Image.fromarray(out).resize((target_size[1], target_size[0]), Image.BILINEAR))

        return out

    # Parametri per il tiling su immagini grandi (modelli dinamici)
    TILE_SIZE = 1024
    OVERLAP = 128

    def inpaint(self, image_bytes, mask_bytes, shape, **kwargs):
        """Run inpainting on a raw image and mask received from Blender.

        Args:
            image_bytes (bytes): Raw uint8 pixel data of the source image.
            mask_bytes (bytes): Raw uint8 pixel data of the mask (255 =
                region to inpaint).
            shape (tuple): Image dimensions as ``(height, width, channels)``;
                the mask is derived from its first two entries.
            **kwargs: Extra arguments accepted for interface compatibility
                with other inpainting backends.

        Returns:
            bytes: Raw uint8 pixel data of the inpainted image.
        """
        # Ricostruzione delle immagini dai byte crudi ricevuti da Blender
        img_array = np.frombuffer(image_bytes, dtype=np.uint8).reshape(shape)
        mask_array = np.frombuffer(mask_bytes, dtype=np.uint8).reshape((shape[0], shape[1]))

        # Modelli dinamici su immagini grandi: usa il tiling per evitare picchi di memoria;
        # con max_dynamic_side attivo la pre_elaborazione ridimensiona in sicurezza
        if self.model_height is None and max(img_array.shape[:2]) > self.TILE_SIZE and self.max_dynamic_side <= 0:
            final_image = self._inpaint_tiled(img_array, mask_array)
        else:
            final_image = self._inpaint_direct(img_array, mask_array)

        return final_image.tobytes()

    def _inpaint_direct(self, img_array, mask_array, reporter=None):
        """Inferenza diretta su un'immagine singola (piccole o modelli a risoluzione fissa)."""
        tensor_img, tensor_mask = self.pre_elaborazione(img_array, mask_array)
        inputs = {
            self.input_name_image: tensor_img,
            self.input_name_mask: tensor_mask
        }
        if reporter is not None:
            try:
                reporter.update(phase='inference', stage='lama_run', label='Running LaMa inference...', step=2, total_steps=3)
            except Exception:
                pass
        t0 = time.monotonic()
        result_tensor = self.session.run([self.output_name], inputs)[0]
        if reporter is not None:
            try:
                reporter.record_timing('lama_run', time.monotonic() - t0)
            except Exception:
                pass
        return self.post_elaborazione(result_tensor, (img_array.shape[0], img_array.shape[1]))

    def _tile_grid(self, img_array, mask_array):
        """Calcola la griglia di tile e il numero di tile attivi (mask non nulla).

        Restituisce (bbox, cols, rows, active_total); bbox = (y0, y1, x0, x1) o None se maschera vuota.
        """
        h, w = img_array.shape[:2]
        ys, xs = np.where(mask_array > 0)
        if len(ys) == 0:
            return None, [], [], 0

        margin = self.OVERLAP
        y0 = max(0, int(ys.min()) - margin)
        y1 = min(h, int(ys.max()) + margin + 1)
        x0 = max(0, int(xs.min()) - margin)
        x1 = min(w, int(xs.max()) + margin + 1)

        step = self.TILE_SIZE - self.OVERLAP
        cols = list(range(x0, x1, step))
        rows = list(range(y0, y1, step))
        active_total = sum(
            1 for c in cols for r in rows
            if mask_array[r:min(r + self.TILE_SIZE, h), c:min(c + self.TILE_SIZE, w)].max() > 0
        )
        return (y0, y1, x0, x1), cols, rows, active_total

    def _inpaint_tiled(self, img_array, mask_array, reporter=None):
        """Inpainting a tile sovrapposti per immagini grandi.

        Divide la regione di interesse (bounding box della maschera + margine)
        in tile di TILE_SIZE con OVERLAP di blending lineare ai bordi.
        """
        h, w = img_array.shape[:2]

        bbox, cols, rows, active_total = self._tile_grid(img_array, mask_array)
        if bbox is None:
            return img_array.copy()
        y0, y1, x0, x1 = bbox

        # Accumulazione ponderata dei risultati
        result = np.zeros((h, w, 3), dtype=np.float64)
        weight = np.zeros((h, w), dtype=np.float64)

        active_count = 0
        t_total = time.monotonic()
        for ty in rows:
            for tx in cols:
                # Bordi del tile (clampati all'immagine)
                t_y0, t_y1 = ty, min(ty + self.TILE_SIZE, h)
                t_x0, t_x1 = tx, min(tx + self.TILE_SIZE, w)

                tile_img = img_array[t_y0:t_y1, t_x0:t_x1]
                tile_mask = mask_array[t_y0:t_y1, t_x0:t_x1]

                # Processa solo i tile che contengono area da inpaintare
                if tile_mask.max() > 0:
                    active_count += 1
                    if reporter is not None:
                        try:
                            # Percent esplicita: avanza fluidamente tra il confine step 2/3 e 3/3.
                            tile_percent = round(100.0 * (2 + active_count / max(1, active_total)) / 3)
                            reporter.update(
                                phase='inference', stage='lama_run',
                                label=f'Running LaMa tile {active_count}/{active_total}...',
                                step=2, total_steps=3, percent=min(99, tile_percent))
                        except Exception:
                            pass

                    tile_out = self._inpaint_direct(tile_img, tile_mask)

                    # Mappa di blending: rampa lineare nelle zone di overlap
                    th, tw = t_y1 - t_y0, t_x1 - t_x0
                    w_map = np.ones((th, tw), dtype=np.float64)

                    if ty > 0 and th > self.OVERLAP:
                        ramp = np.linspace(0.5, 1.0, self.OVERLAP, dtype=np.float64)
                        w_map[:self.OVERLAP, :] *= ramp[:, None]
                    if t_y1 < h and th > self.OVERLAP:
                        ramp = np.linspace(1.0, 0.5, self.OVERLAP, dtype=np.float64)
                        w_map[-self.OVERLAP:, :] *= ramp[:, None]
                    if tx > 0 and tw > self.OVERLAP:
                        ramp = np.linspace(0.5, 1.0, self.OVERLAP, dtype=np.float64)
                        w_map[:, :self.OVERLAP] *= ramp[None, :]
                    if t_x1 < w and tw > self.OVERLAP:
                        ramp = np.linspace(1.0, 0.5, self.OVERLAP, dtype=np.float64)
                        w_map[:, -self.OVERLAP:] *= ramp[None, :]

                    result[t_y0:t_y1, t_x0:t_x1] += tile_out.astype(np.float64) * w_map[..., None]
                    weight[t_y0:t_y1, t_x0:t_x1] += w_map
        if reporter is not None:
            try:
                reporter.record_timing('lama_run', time.monotonic() - t_total)
            except Exception:
                pass

        # Normalizzazione ponderata e composizione finale
        weight_safe = np.maximum(weight, 1e-8)[..., None]
        inpainted = (result / weight_safe).clip(0, 255).astype(np.uint8)

        # Dove non c'era maschera, mantieni l'originale
        final = img_array.copy()
        mask_bool = mask_array > 0
        final[mask_bool] = inpainted[mask_bool]

        return final
