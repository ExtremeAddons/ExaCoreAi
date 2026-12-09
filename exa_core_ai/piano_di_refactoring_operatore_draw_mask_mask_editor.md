# Piano di Refactoring Architetturale: `mask_editor` (da `draw_mask_ops.py` a Tool Condiviso)

> **DESTINATARIO:** Agente AI locale (27B parametri) + Sviluppatore (guida architetturale).

---

## Panoramica Architetturale (Perché facciamo questo refactoring)

Attualmente `draw_mask_ops.py` è un file monolitico (~620 righe) che mescola **sei responsabilità diverse** nello stesso modulo:
1. Logica specifica di HDRi Maker (`_resolve_env_image_from_object` che conosce `DOME_MATERIAL` e `COMPLETE`, `_create_mask_image` che crea `INPAINT_MASK`).
2. Stato globale sparso in 14 attributi di classe su `OT_draw_mask_v2`.
3. Gestione del viewport e delle regioni Blender (`_get_event_region`, `_is_mouse_over_n_panel`, `_detect_border`, `_update_resize`).
4. Disegno GPU (`draw_lasso_callback`).
5. Rasterizzazione accoppiata direttamente a `exa_core_ai` (`bridge.instantiate('mask_rasterizer', ...)`).
6. Operatori e pannello UI (`OT_draw_mask_v2`, `OT_apply_draw_mask_v2`, `OT_cancel_draw_mask_v2`, `PT_draw_mask_v2`).

### La nuova architettura (coerente con `common` e `hooks_common`)

Seguiamo esattamente lo stesso pattern già usato nel progetto per `color_lab` (`options: StringProperty` + registro hook) e `asset_browser` (classe Strategy `AssetBrowserHandler`):

* **In `0_addons_commons` (`common/blender/tools/mask_editor/`):** vive l'editor di maschere **100% agnostico rispetto al prodotto** e **indipendente da `exa_core_ai`**. Espone un solo operatore `OT_draw_mask` con `options: StringProperty()`, che seleziona la strategia registrata (`MaskHandler`) per quella modalità.
* **In `hdri_maker_next` (`world/inpaint_tools/mask_handler.py`):** vive solo `InpaintDomeMaskHandler(MaskHandler)`, che sa come trovare l'immagine del Dome, come rasterizzare via `exa_core_ai` (`MaskRasterizer`) e come creare `INPAINT_MASK`.
* **In `hdri_maker_next` (`hooks_common/mask_editor.py`):** collega `InpaintDomeMaskHandler` al registro di `common` con chiave `'INPAINT_DOME'` durante `register_hooks_common()` e lo rimuove in `unregister_hooks_common()`.

### Mappa dei File Target

```text
common/blender/tools/mask_editor/       # [Repo: 0_addons_commons] — Editor generico (zero dipendenze da HM o ExaCoreAi)
├── __init__.py                         # Export lazy PEP 562 + mask_editor_classes
├── handler.py                          # MaskResult, MaskHandler, MASK_HANDLERS, register/unregister
├── session.py                          # MaskSession: stato centralizzato, AreaSwitch, ScreenFullArea, ScreenLegend, cleanup
├── viewport.py                         # Hit-test regioni/N-panel, View2D, AreaBorderResizer
├── gpu_draw.py                         # draw_lasso_callback (disegno GPU poligoni, hover, rubber band)
├── ops.py                              # OT_draw_mask, OT_apply_draw_mask, OT_cancel_draw_mask
└── panel.py                            # PT_draw_mask (pannello N-panel in IMAGE_EDITOR)

world/inpaint_tools/                    # [Repo: hdri_maker_next] — Dominio Inpaint di HDRi Maker
├── __init__.py                         # Aggiornato (rimuove draw_mask_ops)
├── inpaint_ops.py                      # Invariato
└── mask_handler.py                     # InpaintDomeMaskHandler(MaskHandler) (dome image + bridge rasterizer + INPAINT_MASK)

hooks_common/                           # [Repo: hdri_maker_next] — Cablaggio verso common
├── __init__.py                         # Chiama mask_editor.register() / unregister()
└── mask_editor.py                      # Registra 'INPAINT_DOME' -> InpaintDomeMaskHandler()
```

---

## Regole di Stile e Convenzioni Linguistiche (OBBLIGATORIE)

L'agente AI **DEVE** rispettare rigorosamente queste regole in ogni file creato o modificato:

1. **Docstring in Inglese:** tutte le docstring di modulo, classe e funzione (`"""..."""`) devono essere scritte in inglese tecnico chiaro e conciso.
2. **Commenti inline in Italiano:** tutti i commenti `# ...` dentro il corpo delle funzioni devono essere scritti in italiano per facilitare la lettura e la manutenzione del codice.
3. **Inglese Tecnico Informatico per il resto:** nomi di file, classi, metodi, variabili, chiavi di registro (`'INPAINT_DOME'`), `bl_label`, `description`, messaggi di report (`self.report(...)`), messaggi UI (`draw_info(...)`, label del pannello `PT_draw_mask`) devono essere in inglese tecnico informatico.
4. **`_TREE_DESC`:** ogni file `.py` deve avere `_TREE_DESC = '...'` in testa (in italiano, come nel resto del progetto).
5. **Divieto di dipendenze inverse:** nessun file dentro `common/blender/tools/mask_editor/` può importare da `hdri_maker_next` (`world.*`, `editor.*`, `core.*`) né da `exa_core_ai`.
6. **Prerequisito:** questo piano presuppone che `common/pure/geometry_2d.py` (`ear_clip_polygon`, `is_point_in_polygon`) esista già (Sezione 1 del piano `refactoring_plan_exa_core_ai.md`).

---

## Sezione 1: Core del Package `common/blender/tools/mask_editor/` (Contratto, Sessione, Viewport)

Obiettivo: creare le fondamenta modulari dell'editor di maschere dentro `0_addons_commons`, eliminando le funzioni sparse e lo stato globale disordinato.

- [x] **Step 1.1: Creare `common/blender/tools/mask_editor/handler.py`**
  * **File da creare:** `common/blender/tools/mask_editor/handler.py`
  * **Azioni:**
    1. Aggiungi header GPL + `_TREE_DESC = 'MaskResult, MaskHandler, MASK_HANDLERS: contratto Strategy e registro modalità per Mask Editor.'`.
    2. Definisci il dataclass `MaskResult`:
       * `mask_bytes: bytes | None`
       * `width: int`
       * `height: int`
       * `polygons_uv: list`
       * `pixel_polygons: list`
       * `wrap_around: bool`
       * `source_image: Any`
    3. Definisci la classe base `MaskHandler`:
       * Attributi di classe di default: `apply_label = 'Apply'`, `cancel_label = 'Cancel'`, `default_wrap_around = False`, `default_blur = 0`.
       * `def resolve_target_image(self, op, context):` — di default cerca `bpy.data.images.get(op.image_name)` se `op.image_name` è valorizzato, altrimenti `None`.
       * `def get_initial_polygons(self, op, context, target_image) -> list:` — di default restituisce `[]`.
       * `def rasterize(self, op, context, pixel_polygons, width, height, wrap_around, blur) -> bytes | None:` — hook opzionale per la rasterizzazione (es. tramite `exa_core_ai` nell'handler di prodotto); di default restituisce `None`.
       * `def on_apply(self, op, context, result: MaskResult) -> bool:` — metodo astratto (`raise NotImplementedError`).
       * `def on_cancel(self, op, context) -> None:` — hook opzionale no-op.
    4. Definisci il registro globale di modulo:
       * `MASK_HANDLERS: dict[str, MaskHandler] = {}`
       * `def register_mask_handler(mode_key: str, handler: MaskHandler) -> None:`
       * `def unregister_mask_handler(mode_key: str) -> None:`
       * `def get_mask_handler(mode_key: str) -> MaskHandler | None:`
    5. Docstring in inglese, commenti inline in italiano.

- [x] **Step 1.2: Creare `common/blender/tools/mask_editor/viewport.py`**
  * **File da creare:** `common/blender/tools/mask_editor/viewport.py`
  * **Azioni:**
    1. Aggiungi `_TREE_DESC = 'AreaBorderResizer, get_event_region, is_mouse_over_n_panel: hit-test regioni, View2D e resize bordi.'`.
    2. Sposta e pulisci le funzioni pure di viewport da `draw_mask_ops.py`:
       * `is_mouse_over_n_panel(context, event) -> bool`
       * `get_event_region(context, event, fallback_area=None)` (rimuovi il riferimento diretto a `OT_draw_mask_v2._area` usando il parametro `fallback_area`)
       * `event_region_coords(region, event) -> tuple[int, int]`
       * `get_view2d(region)`
       * `find_hovered_polygon_index(mouse_uv, closed_polygons) -> int` (usa `is_point_in_polygon` da `....pure.geometry_2d`)
       * `is_near_first_vertex(context, event, current_polygon, fallback_area=None, threshold=20) -> bool`
    3. Incapsula la logica di ridimensionamento dei bordi (`_BORDER_THRESHOLD`, `_MIN_AREA_SIZE`, `_find_adjacent_area`, `_detect_border`, `_update_resize`) in una classe coesa `AreaBorderResizer`:
       * `BORDER_THRESHOLD = 8`, `MIN_AREA_SIZE = 32`
       * `self._info = None`
       * `@property def is_active(self) -> bool`
       * `def try_start(self, area, event) -> bool`
       * `def update(self, area, event) -> None`
       * `def stop(self) -> None`
    4. Docstring in inglese, commenti inline in italiano.

- [x] **Step 1.3: Creare `common/blender/tools/mask_editor/session.py`**
  * **File da creare:** `common/blender/tools/mask_editor/session.py`
  * **Azioni:**
    1. Aggiungi `_TREE_DESC = 'MaskSession: stato centralizzato della sessione modale, AreaSwitch, ScreenFullArea, legenda e cleanup.'`.
    2. Definisci la classe `MaskSession` (istanza singleton di modulo `active_session = MaskSession()`) che sostituisce tutti i 14 attributi di classe sparsi su `OT_draw_mask_v2`:
       * Attributi: `handler_id`, `modal_operator`, `area`, `space`, `target_image`, `mask_handler`, `mode_key`, `closed_polygons`, `current_polygon`, `mouse_uv`, `close_mode`, `resizer` (`AreaBorderResizer()`), `screen_full_area`, `area_switch`, `shortcut_box`, `blur`.
       * `@property def is_running(self) -> bool`: ritorna `self.handler_id is not None`.
       * `def start(self, operator, context, area, image, mask_handler, mode_key, wrap_around, blur, initial_polygons, draw_callback) -> bool`:
         * Converte `area` con `AreaSwitch(area, 'IMAGE_EDITOR')`.
         * Imposta `space.image = image` e `space.show_repeat = bool(wrap_around)`.
         * Massimizza con `ScreenFullArea().maximize(area, context)`.
         * Popola `closed_polygons` con eventuali `initial_polygons`.
         * Registra `bpy.types.SpaceImageEditor.draw_handler_add(draw_callback, (self,), 'WINDOW', 'POST_PIXEL')`.
         * Mostra la legenda shortcut con `ScreenLegend` (`collapse_key = 'L'`, `panel_name = 'Legend'`, `box.show(space=self.space)`).
         * Chiama `redraw_all_areas()`.
         * **FIX 2026-12-09 (lasso invisibile):** dopo `ScreenFullArea.maximize()` l'area convertita resta nascosta dietro la temp screen creata da `screen_full_area`: il draw callback NON deve risolvere la regione da `session.area` (obsoleta), ma dalla regione visibile al momento del redraw → `MaskSession.get_draw_region()`; se lo Space della temp screen è diverso, `start()` lo adotta e riapplica `image`/`show_repeat` via `_adopt_visible_space()`.
       * `def update_close_hint(self, context, event) -> None`: aggiorna `self.close_mode` (`False | 'shift' | 'hover'`) usando `is_near_first_vertex`.
       * `def cleanup(self, remove_modal: bool = True) -> None`:
         * Pulizia idempotente nell'ordine rigoroso: rimozione draw handler GPU -> `shortcut_box.hide()` -> `modal_handler_remove` (se `remove_modal=True`) -> `screen_full_area.restore()` -> `area_switch.restore()` -> reset di tutti gli attributi e `resizer.stop()` -> `redraw_all_areas()`.
         * **NOTA:** NON importare `refresh_interface` da `hdri_maker_next`! `redraw_all_areas()` è già sufficiente a livello `common`.
    3. Docstring in inglese, commenti inline in italiano.

---

## Sezione 2: Disegno GPU, Operatori e Pannello UI in `common/blender/tools/mask_editor/`

Obiettivo: completare il package `mask_editor` in `common` e registrarlo nei file di aggregazione di `common`.

- [x] **Step 2.1: Creare `common/blender/tools/mask_editor/gpu_draw.py`**
  * **File da creare:** `common/blender/tools/mask_editor/gpu_draw.py`
  * **Azioni:**
    1. Aggiungi `_TREE_DESC = 'draw_lasso_callback: draw handler GPU POST_PIXEL per poligoni chiusi, hover e rubber band.'`.
    2. Sposta `draw_lasso_callback(session)` da `draw_mask_ops.py`:
       * Nota la firma pulita: riceve direttamente `session` (`MaskSession`), non `(self, context, event)`.
       * Usa `ear_clip_polygon` da `....pure.geometry_2d`, `draw_circle_outline` da `...structures.gpu` e `get_view2d`, `find_hovered_polygon_index` da `.viewport`.
       * Mantieni invariata la resa grafica (fill rosso semitrasparente `0.35`, hover `0.6` con bordo bianco `2px`, rubber band rossa, doppio anello verde sul primo vertice quando `session.close_mode` è attivo).
    3. Docstring in inglese, commenti inline in italiano.

- [x] **Step 2.2: Creare `common/blender/tools/mask_editor/ops.py`**
  * **File da creare:** `common/blender/tools/mask_editor/ops.py`
  * **Azioni:**
    1. Aggiungi `_TREE_DESC = 'OT_draw_mask, OT_apply_draw_mask, OT_cancel_draw_mask: operatori modali generici del Mask Editor.'`.
    2. Definisci `OT_draw_mask(Operator)`:
       * `bl_idname = BlProduct.op_id('draw_mask')`
       * `bl_label = 'Draw Mask 2D'`
       * `bl_options = {'REGISTER', 'UNDO'}`
       * Proprietà RNA (tutte con nomi e descrizioni in inglese):
         * `options: StringProperty(name='Mode', default='', description='Registered mask handler key')`
         * `image_name: StringProperty(name='Image', default='', description='Target image name in bpy.data.images')`
         * `target_object_name: StringProperty(name='Target Object', default='', description='Optional scene object name resolved by the active mask handler')`
         * `wrap_around: BoolProperty(name='Wrap-Around', default=False, description='Allow equirectangular wrap-around across image borders')`
         * `blur: IntProperty(name='Blur', default=0, min=0, description='Optional mask edge blur radius in pixels')`
       * `@classmethod def is_running(cls) -> bool`: delega a `active_session.is_running`.
       * `invoke(self, context, event)`:
         * Recupera `handler = get_mask_handler(self.options)`. Se `None`, segnala errore in inglese (`f"Mask handler '{self.options}' is not registered."`) con `self.report({'ERROR'}, ...)` + `draw_info(...)` e ritorna `{'CANCELLED'}`.
         * Verifica `context.area.type == 'VIEW_3D'`.
         * Chiama `image = handler.resolve_target_image(self, context)`. Se `None`, segnala errore e ritorna `{'CANCELLED'}`.
         * Applica i default dell'handler se non sovrascritti (`wrap_around = self.wrap_around or handler.default_wrap_around`, `blur = self.blur or handler.default_blur`).
         * Recupera `initial_polygons = handler.get_initial_polygons(self, context, image)`.
         * Avvia `active_session.start(...)` passando `draw_lasso_callback`.
         * Aggiunge `context.window_manager.modal_handler_add(self)` e ritorna `{'RUNNING_MODAL'}`.
       * `modal(self, context, event)`:
         * Mantiene la stessa logica interattiva di `draw_mask_ops.py` (resize bordi tramite `active_session.resizer`, `PASS_THROUGH` su N-panel e navigazione middle-mouse/wheel, forward tasto `'L'` su `shortcut_box.on_key`, `MOUSEMOVE`, `SHIFT`, `ESC`, `LEFTMOUSE`, `RIGHTMOUSE`/`BACK_SPACE`), operando su `active_session`.
         * Su `ESC`: chiama `handler.on_cancel(self, context)` se presente, poi `active_session.cleanup(remove_modal=False)` e ritorna `{'CANCELLED'}`.
    3. Definisci `OT_apply_draw_mask(Operator)`:
       * `bl_idname = BlProduct.op_id('apply_draw_mask')`
       * `bl_label = 'Apply Mask'`
       * `bl_options = {'REGISTER', 'UNDO'}`
       * Verifica `active_session.is_running`, presenza di almeno un poligono chiuso, validità di `target_image` (`width > 0 and height > 0`).
       * Converte `closed_polygons` UV in `pixel_polygons` (con flip Y raw senza modulo, esattamente come prima).
       * Legge `wrap_around = bool(active_session.space.show_repeat)` se disponibile.
       * Chiama `mask_bytes = handler.rasterize(self, context, pixel_polygons, width, height, wrap_around, active_session.blur)`.
       * Costruisce `MaskResult(...)` e chiama `success = handler.on_apply(self, context, result)`.
       * Se `success` è falsy, ritorna `{'CANCELLED'}` senza distruggere la sessione (o gestendo l'errore già riportato dall'handler); se `True`, chiama `active_session.cleanup(remove_modal=True)` e ritorna `{'FINISHED'}`.
    4. Definisci `OT_cancel_draw_mask(Operator)`:
       * `bl_idname = BlProduct.op_id('cancel_draw_mask')`
       * `bl_label = 'Cancel Mask'`
       * `bl_options = {'REGISTER', 'UNDO'}`
       * Chiama `handler.on_cancel(self, context)` se presente, poi `active_session.cleanup(remove_modal=True)` e ritorna `{'FINISHED'}`.
    5. Docstring in inglese, commenti inline in italiano.

- [x] **Step 2.3: Creare `common/blender/tools/mask_editor/panel.py`**
  * **File da creare:** `common/blender/tools/mask_editor/panel.py`
  * **Azioni:**
    1. Aggiungi `_TREE_DESC = 'PT_draw_mask: pannello laterale N-panel del Mask Editor in IMAGE_EDITOR.'`.
    2. Definisci `PT_draw_mask(Panel)`:
       * `bl_label = 'Draw Mask 2D'`
       * `bl_space_type = 'IMAGE_EDITOR'`
       * `bl_region_type = 'UI'`
       * `bl_category = BlProduct.category()`
       * `poll(cls, context)`: `return active_session.is_running and context.area.type == 'IMAGE_EDITOR'`
       * `draw(self, context)`:
         * Testi di aiuto in inglese conciso (click per vertici, Shift+Click chiude, Right-Click su area chiusa la elimina, drag bordo per resize).
         * `col.prop(context.space_data, 'show_repeat', text='Wrap-around (seam)')`
         * Legge `apply_text = active_session.mask_handler.apply_label` (fallback `'Apply'`) e `cancel_text = active_session.mask_handler.cancel_label` (fallback `'Cancel'`).
         * Disegna i due pulsanti `OT_apply_draw_mask.bl_idname` e `OT_cancel_draw_mask.bl_idname`.
    3. Docstring in inglese, commenti inline in italiano.

- [x] **Step 2.4: Creare `common/blender/tools/mask_editor/__init__.py` e collegare a `common`**
  * **File da creare:** `common/blender/tools/mask_editor/__init__.py`
  * **File da modificare:** `common/blender/tools/__init__.py`, `common/__init__.py`
  * **Azioni:**
    1. In `common/blender/tools/mask_editor/__init__.py`:
       * Aggiungi `_TREE_DESC = 'mask_editor_classes, MaskHandler, register_mask_handler: editor maschere 2D condiviso.'`.
       * Esponi `MaskResult`, `MaskHandler`, `MASK_HANDLERS`, `register_mask_handler`, `unregister_mask_handler`, `get_mask_handler`, `OT_draw_mask`, `OT_apply_draw_mask`, `OT_cancel_draw_mask`, `PT_draw_mask` e `mask_editor_classes = [OT_draw_mask, OT_apply_draw_mask, OT_cancel_draw_mask, PT_draw_mask]`.
    2. In `common/blender/tools/__init__.py`:
       * Importa `mask_editor_classes` da `.mask_editor`.
    3. In `common/__init__.py`:
       * Aggiungi `mask_editor_classes` in `TYPE_CHECKING`, in `__getattr__` e nella lista aggregata `_common_classes` (così tutti gli addon che registrano `common_classes` ottengono automaticamente `OT_draw_mask`, `OT_apply_draw_mask`, `OT_cancel_draw_mask`, `PT_draw_mask`).

---

## Sezione 3: Handler di Dominio e Integrazione in `hdri_maker_next`

Obiettivo: spostare la logica specifica di HDRi Maker (Dome + ExaCoreAi rasterizer + `INPAINT_MASK`) in un `MaskHandler` dedicato, registrarlo via `hooks_common`, aggiornare i chiamanti ed eliminare il vecchio `draw_mask_ops.py`.

- [x] **Step 3.1: Creare `world/inpaint_tools/mask_handler.py`**
  * **File da creare:** `world/inpaint_tools/mask_handler.py`
  * **Azioni:**
    1. Aggiungi `_TREE_DESC = 'InpaintDomeMaskHandler: strategia Mask Editor per immagini ambiente Dome, rasterizer ExaCoreAi e INPAINT_MASK.'`.
    2. Implementa `InpaintDomeMaskHandler(MaskHandler)`:
       * `apply_label = 'Apply Inpaint Mask'`
       * `default_wrap_around = True`
       * `default_blur = 0`
       * `resolve_target_image(self, op, context)`:
         * Prima controlla `super().resolve_target_image(op, context)` (se `op.image_name` è passato).
         * Altrimenti risolve `obj = bpy.data.objects.get(op.target_object_name)` e usa la logica di `_resolve_env_image_from_object(obj)` (cercando `DOME_MATERIAL`/`DOME_MATERIAL_OBJ` -> `COMPLETE` -> `ENVIRONMENT_IMAGE`).
       * `rasterize(self, op, context, pixel_polygons, width, height, wrap_around, blur)`:
         * Invoca `bridge.instantiate(module='mask_rasterizer', class_name='MaskRasterizer')`, `bridge.call_method(instance_id, 'rasterize', args=(pixel_polygons, width, height, wrap_around, blur))` e `bridge.free_instance(instance_id)` nel `finally`.
         * Gestisce `RuntimeError` ed `Exception` riportando l'errore in inglese via `op.report({'ERROR'}, ...)` + `draw_info(...)` e restituendo `None`.
       * `on_apply(self, op, context, result)`:
         * Se `result.mask_bytes is None`, ritorna `False`.
         * Crea/sostituisce l'immagine con `image_id_name = 'INPAINT_MASK'` (logica di `_create_mask_image`).
         * Salva anche i poligoni UV serializzati in JSON dentro `imgProp.mask_lasso_data` (usando `to_json_string` da `...common.pure.json`) per supportare future riaperture.
         * Riporta `op.report({'INFO'}, f'Mask applied: {len(result.polygons_uv)} regions')` e ritorna `True`.
       * `on_cancel(self, op, context)`:
         * Chiama `from ...editor.main_ui import refresh_interface; refresh_interface()`.
    3. Docstring in inglese, commenti inline in italiano.

- [x] **Step 3.2: Creare `hooks_common/mask_editor.py` e collegarlo in `hooks_common/__init__.py`**
  * **File da creare:** `hooks_common/mask_editor.py`
  * **File da modificare:** `hooks_common/__init__.py`
  * **Azioni:**
    1. In `hooks_common/mask_editor.py`:
       * Aggiungi `_TREE_DESC = "register/unregister: registra InpaintDomeMaskHandler su common mask_editor ('INPAINT_DOME')."`.
       * Implementa `register()` che chiama `register_mask_handler('INPAINT_DOME', InpaintDomeMaskHandler())`.
       * Implementa `unregister()` che chiama `unregister_mask_handler('INPAINT_DOME')`.
    2. In `hooks_common/__init__.py`:
       * In `register_hooks_common()`, aggiungi `from .mask_editor import register; register()`.
       * In `unregister_hooks_common()`, aggiungi `from .mask_editor import unregister; unregister()` (in ordine inverso).

- [x] **Step 3.3: Aggiornare il chiamante in `world/dome_tools/dome_draw.py`**
  * **File da modificare:** `world/dome_tools/dome_draw.py`
  * **Azioni:**
    1. Trova il blocco in `draw_ground_menu`:
       ```python
       dm2 = row.operator(BlProduct.op_id('draw_mask_v2'), text='Draw Mask 2D')
       dm2.mask_from_object_name = obj.name
       ```
    2. Sostituiscilo con:
       ```python
       dm = row.operator(BlProduct.op_id('draw_mask'), text='Draw Mask 2D')
       dm.options = 'INPAINT_DOME'
       dm.target_object_name = obj.name
       ```

- [x] **Step 3.4: Rimuovere il vecchio `draw_mask_ops.py` e pulire `world/inpaint_tools/__init__.py`**
  * **File da modificare:** `world/inpaint_tools/__init__.py`
  * **File da rimuovere:** `world/inpaint_tools/draw_mask_ops.py`
  * **Azioni:**
    1. Rimuovi `draw_mask_ops.py`.
    2. In `world/inpaint_tools/__init__.py`, mantieni solo `OT_inpainting` dentro `ai_image_classes = [OT_inpainting]` (gli operatori di `mask_editor` sono ora registrati automaticamente via `common_classes`).
    3. Aggiorna `_TREE_DESC` di `world/inpaint_tools/__init__.py`.

---

## Sezione 4: Verifiche Finali

- [x] **Step 4.1: Verifica statica e assenza di riferimenti legacy**
  * **Comandi da eseguire dalla root di `hdri_maker_next`:**
    ```bash
    # 1. Compilazione Python su tutti i moduli toccati
    python3 -m compileall -q common/blender/tools/mask_editor world/inpaint_tools hooks_common world/dome_tools

    # 2. Verifica che non restino riferimenti a draw_mask_v2 o mask_from_object_name
    grep -rn "draw_mask_v2\|mask_from_object_name" --include="*.py" . || echo "OK: nessun riferimento legacy"

    # 3. Verifica che common/blender/tools/mask_editor non importi mai da exa_core_ai o da hdri_maker_next
    grep -rn "exa_core_ai\|world\.\|editor\." --include="*.py" common/blender/tools/mask_editor/ || echo "OK: mask_editor disaccoppiato"
    ```
  * **Criterio di successo:** compilazione pulita, zero riferimenti legacy, zero import inversi dentro `common/blender/tools/mask_editor/`.

- [ ] **Step 4.2: Smoke Test manuale in Blender 4.2+**
  * **Azioni:**
    1. Avvia Blender con `hdri_maker_next` attivo e crea un World + Dome + Environment Object.
    2. Nel pannello Environment, clicca `Draw Mask 2D`: verifica che la 3D View si converta in `IMAGE_EDITOR`, si massimizzi, mostri l'immagine del Dome con `show_repeat` attivo e la legenda shortcut collassabile con `'L'`.
    3. Traccia 2 poligoni chiusi, testa l'hover e la cancellazione con click destro, testa il resize del bordo area.
    4. Clicca `Apply Inpaint Mask`: verifica che `INPAINT_MASK` venga creata in `bpy.data.images`, che `mask_lasso_data` contenga i poligoni JSON, e che l'area torni correttamente a `VIEW_3D`.
    5. Ripeti cliccando `Cancel` (e poi con `ESC`): verifica il ripristino pulito dell'area senza errori in console.