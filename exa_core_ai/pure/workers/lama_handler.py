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

import os

import onnxruntime as ort
import numpy as np
from PIL import Image

from image_pipeline.base_engine import BaseAIEngine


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

    @classmethod
    def can_handle(cls, model_path):
        """Restituisce True se il modello e' un file .onnx singolo."""
        return os.path.isfile(model_path) and model_path.lower().endswith('.onnx')

    def __init__(self, model_path, provider=None, config=None):
        """Initialize the inpainter and load the ONNX model.

        Args:
            model_path (str): Path to the LaMa ONNX model file.
            provider (str or None): ONNX Runtime execution provider forced
                for inference (e.g. ``"CUDAExecutionProvider"``). When None,
                the best available provider is auto-detected from
                ``ort.get_available_providers()`` following
                ``PREFERRED_PROVIDERS`` priority.
            config (dict | None): configurazione opzionale (es. da model_manifest.json); conservata per uniformita' col registry.
        """
        self.config = config or {}
        # Il caricamento del modello avviene qui e i pesi restano ancorati in memoria RAM o VRAM
        if provider is None:
            available = ort.get_available_providers()
            selected = [p for p in self.PREFERRED_PROVIDERS if p in available] or ['CPUExecutionProvider']
            providers = selected
        else:
            providers = [provider]
        self.session = ort.InferenceSession(model_path, providers=providers)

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
        img_array = np.ascontiguousarray(image_u8)
        if mask_u8 is None:
            mask_array = np.zeros(img_array.shape[:2], dtype=np.uint8)
        else:
            mask_array = np.asarray(mask_u8)
            if mask_array.ndim == 3:
                mask_array = mask_array[..., 0]
            mask_array = np.ascontiguousarray(mask_array)

        # Modelli dinamici su immagini grandi: tiling per evitare picchi di memoria
        if self.model_height is None and max(img_array.shape[:2]) > self.TILE_SIZE:
            final_image = self._inpaint_tiled(img_array, mask_array)
        else:
            final_image = self._inpaint_direct(img_array, mask_array)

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
        # modelli dinamici: usiamo la dimensione in ingresso allineata al multiplo di 8 (stride LaMa)
        if self.model_height is not None and self.model_width is not None:
            target_w, target_h = self.model_width, self.model_height
        else:
            target_w = max(8, int(round(image_array.shape[1] / 8.0)) * 8)
            target_h = max(8, int(round(image_array.shape[0] / 8.0)) * 8)

        img = np.array(Image.fromarray(image_array).resize((target_w, target_h), Image.BILINEAR))
        # NEAREST per preservare la natura binaria della maschera
        mask = np.array(Image.fromarray(mask_array).resize((target_w, target_h), Image.NEAREST))

        # I modelli IA ragionano con tensori di numeri decimali tra 0 e 1
        img = img.astype(np.float32) / 255.0
        mask = mask.astype(np.float32) / 255.0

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
    TILE_SIZE = 2048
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

        # Modelli dinamici su immagini grandi: usa il tiling per evitare picchi di memoria
        if self.model_height is None and max(img_array.shape[:2]) > self.TILE_SIZE:
            final_image = self._inpaint_tiled(img_array, mask_array)
        else:
            final_image = self._inpaint_direct(img_array, mask_array)

        return final_image.tobytes()

    def _inpaint_direct(self, img_array, mask_array):
        """Inferenza diretta su un'immagine singola (piccole o modelli a risoluzione fissa)."""
        tensor_img, tensor_mask = self.pre_elaborazione(img_array, mask_array)
        inputs = {
            self.input_name_image: tensor_img,
            self.input_name_mask: tensor_mask
        }
        result_tensor = self.session.run([self.output_name], inputs)[0]
        return self.post_elaborazione(result_tensor, (img_array.shape[0], img_array.shape[1]))

    def _inpaint_tiled(self, img_array, mask_array):
        """Inpainting a tile sovrapposti per immagini grandi.

        Divide la regione di interesse (bounding box della maschera + margine)
        in tile di TILE_SIZE con OVERLAP di blending lineare ai bordi.
        """
        h, w = img_array.shape[:2]

        # Bounding box della maschera con margine per il contesto
        ys, xs = np.where(mask_array > 0)
        if len(ys) == 0:
            return img_array.copy()

        margin = self.OVERLAP
        y0 = max(0, int(ys.min()) - margin)
        y1 = min(h, int(ys.max()) + margin + 1)
        x0 = max(0, int(xs.min()) - margin)
        x1 = min(w, int(xs.max()) + margin + 1)

        # Accumulazione ponderata dei risultati
        result = np.zeros((h, w, 3), dtype=np.float64)
        weight = np.zeros((h, w), dtype=np.float64)

        step = self.TILE_SIZE - self.OVERLAP

        ty = y0
        while ty < y1:
            tx = x0
            while tx < x1:
                # Bordi del tile (clampati all'immagine)
                t_y0, t_y1 = ty, min(ty + self.TILE_SIZE, h)
                t_x0, t_x1 = tx, min(tx + self.TILE_SIZE, w)

                tile_img = img_array[t_y0:t_y1, t_x0:t_x1]
                tile_mask = mask_array[t_y0:t_y1, t_x0:t_x1]

                # Processa solo i tile che contengono area da inpaintare
                if tile_mask.max() > 0:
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

                tx += step
            ty += step

        # Normalizzazione ponderata e composizione finale
        weight_safe = np.maximum(weight, 1e-8)[..., None]
        inpainted = (result / weight_safe).clip(0, 255).astype(np.uint8)

        # Dove non c'era maschera, mantieni l'originale
        final = img_array.copy()
        mask_bool = mask_array > 0
        final[mask_bool] = inpainted[mask_bool]

        return final
