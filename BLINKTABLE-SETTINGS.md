# REPORT — how BlinkTable holds a settings edit until Apply

Read-only survey of this checkout (`.../clones/rve-settings-blur/BlinkTable`,
base `main`). Every line number below is from this tree. Nothing was executed
(no app, no test run, no network) — the claims are code citations; the one
claim that additionally rests on Qt runtime semantics is marked as such.

**Headline: BlinkTable has no draft object.** There is exactly one mutable
settings authority (the Store) and the not-yet-applied edit exists only as the
dialog's own widget state, harvested once at Apply. Every question below is a
consequence of that single decision.

## The six answers

| # | Question | Answer | file:line |
|---|---|---|---|
| 1 | Who owns the pending edit, and where is the draft installed? | Nobody installs one. `SettingsDialog.__init__` builds `self.context = SettingsDialogContext(...)` — a build-time **snapshot**, not a write target — and builds every page with `section.build(self, self.context)`. Pages stash their controls directly on the dialog object (`dialog.combo_theme`, `dialog.spin_max_length`, `dialog._keyboard_overrides`, …); the controls hold their own widget state. The single harvest point is `get_settings()`, which constructs a fresh `SettingsDialogData` from those widgets. | `src/plugins/settings/dialog.py:93` (context ctor), `:117` (`store=` passed for read-back only), `:159` (`section.build(self, self.context)`), `:376`,`:432` (`get_settings` → `SettingsDialogData`); `src/plugins/settings/dialog_context.py:10` (snapshot dataclass); `src/plugins/settings/pages/general.py:86-98`, `src/plugins/settings/pages/keyboard.py:180` (state lives on the dialog/widgets) |
| 2 | What does the app read while an edit is pending — draft, store memory, or file? | **Store memory**, never the file and never the dialog. The render-invalidation signature reads `store.viewport.render_config`, the apply path compares against `store.settings.theme`, and the file is read exactly once at startup. A pending edit writes no Store slice and emits no change, so no consumer can see it (the dialog contains no `dispatch(` and no `emit_state_change` at all). | `src/tabs/image_compare/presenters/image_canvas/signatures.py:96-99`,`:155`; `src/plugins/settings/application_service.py:80`; `src/plugins/settings/dialog.py:540-541`; `src/core/bootstrap.py:294-295`; `src/plugins/settings/manager.py:431` |
| 3 | How does Apply learn there is something to apply? | A Qt signal: `SettingsDialog.settings_confirmed` is emitted by `confirm_settings()`, which is the primary button's slot. Two subscribers: the dialog manager (calls `service.apply(dialog.get_settings())`) and the Image-Gallery AI page (post-apply re-analysis offer). There is **no** dirty flag, poll, compare or enable/disable — the button is always enabled, and `apply()` diffs each field against the Store, so applying an unchanged form dispatches nothing. | `src/plugins/settings/dialog.py:44`,`:523-526`; `src/plugins/settings/dialog_shell.py:66-79`; `src/ui/managers/dialog_manager.py:157-158`,`:165-175`; `src/tabs/image_gallery/ui/settings_ai.py:1432`; `src/plugins/settings/application_service.py:80`,`:85`,`:60` |
| 4 | What stops a foreign re-read of the settings file from rolling a pending edit back? | Structure: the file is loaded at exactly one call site (bootstrap) and written by exactly one full-snapshot funnel, enforced by a contract test; a runtime re-read does not exist. The only Store→widget writer is `sync_from_store()`, and it is invoked at three boundaries only: dialog construction, every `show_settings_dialog`, and before a Find-Action member apply. **Residual hole:** a second `show_settings_dialog` while the dialog is *already visible* (File → Settings is unconditional) re-syncs five controls and discards their pending values. | `src/core/bootstrap.py:294-295`; `src/plugins/settings/manager.py:431`,`:572-595`,`:597`; `tests/contracts/test_settings_persistence_contract.py:163-204`; `src/plugins/settings/dialog.py:528-580`; `src/ui/managers/dialog_manager.py:108`,`:201-203`,`:236-238`; `src/ui/main_window/menu_controller.py:477` → `src/ui/main_window/use_cases/settings_navigation.py:19` |
| 5 | Which settings are declared to apply immediately, and how is the exclusion expressed? | The pending set is exactly the `SettingsDialogData` field list plus whatever a tab registers as a payload reader. Everything else is live by construction and persists itself: the font/label flyout (event → mutation service), canvas-feature properties (mutation service), the AI page inside the very same dialog (save-on-edit into its own QSettings group), and Find-Action member apply. There is no per-row flag and no exclusion list — **exclusion is by omission** from the dataclass/reader. | `src/plugins/settings/models.py:8-31`; `src/plugins/settings/dialog.py:488`; `src/plugins/settings/mutations.py:60`,`:145`,`:192`; `src/tabs/image_compare/presenters/toolbar/connections.py:676-692`; `src/plugins/settings/controller.py:130-137`; `src/tabs/image_gallery/ui/settings_ai.py:815-820`; `src/tabs/image_gallery/services/ai_settings_store.py:386`,`:451` |
| 6 | Where is the unsaved-changes prompt raised? | **Nowhere — there is no prompt.** The secondary button (labelled “OK”) is `reject()` → `QDialog.reject` → hide, and the instance is reused; Esc is deliberately swallowed so it cannot close the dialog; the window X destroys the instance (`WA_DeleteOnClose`) and the next open re-seeds from the Store; app shutdown persists the Store, not the dialog. The default answer to “leave with pending edits” is silent discard. | `src/plugins/settings/dialog.py:584-586`,`:588-599`; `src/plugins/settings/dialog_shell.py:66-79`; `src/ui/managers/dialog_manager.py:155-156`; `src/ui/main_window/lifecycle.py:196-205` |

## Evidence behind each row

### 1 — the pending edit is the widget tree, not an object

- The dialog's constructor takes about two dozen scalar `current_*` arguments (a
  snapshot of the Store, built by the caller at `dialog_manager.py:108-152`) and packs them
  into `SettingsDialogContext` (`dialog.py:93-124`). The dataclass is
  `slots=True` and read-only in practice: pages read `p.current_theme`,
  `p.current_ui_mode`, … and mutate only `dialog` (`dialog_context.py:10-40`).
- Pages therefore have no state of their own to publish: they write onto the
  dialog (`pages/general.py:86-98` for the theme/language/notifications rows;
  `pages/keyboard.py:180` for the `_keyboard_overrides` dict that
  `get_settings` reads back at `dialog.py:483-487`).
- `get_settings()` (`dialog.py:376-489`) is the only reader of that state; it
  returns a new `SettingsDialogData` (`models.py:8`) with `tab_extras` filled by
  the registry (`dialog.py:488` → `registry.py:131`, per-section readers such as
  `src/tabs/image_compare/ui/settings_performance.py:146`, whose docstring says
  “dialog → data”).
- Tab sections seed the other direction from the Store through a *command*, not
  by handing out a Store reference: `settings_performance.py:162-181` docstring
  “store → dialog”, resolved via the capability alias.

### 2 — the read path is the Store, and the pending edit is invisible to it

- The render signature takes a snapshot of `store.viewport` and lists
  `render.max_name_length` among the invalidation fields
  (`signatures.py:96-99`, `:155`). Nothing invalidates a render on a widget
  edit, because no Store write happens until Apply (`dialog.py` has no
  `dispatch(` / `emit_state_change`; the only emitter is the apply service at
  `application_service.py:62-64`).
- Apply reads the Store as its “before” values (`data.theme !=
  self.store.settings.theme`, `application_service.py:80`; same shape at `:85`,
  `:89`, `:108-110`, …), which is only meaningful because the Store did **not** move while
  the form was open.
- The read-back seed (`sync_from_store`) also reads the Store
  (`dialog.py:540-541`) — i.e. the Store is the single source in both
  directions, and the file is a derived serialization
  (`docs/dev/SETTINGS_PERSISTENCE.md:21-26`).

### 3 — a signal, and idempotence instead of a dirty flag

- Declared at `dialog.py:44`, emitted in `confirm_settings` (`:523-526`), wired
  to the primary button at `dialog_shell.py:77`. The primary is labelled “Save”
  and keeps the window open; the secondary is labelled “OK” and only closes
  (`dialog_shell.py:60-79`).
- Subscriber 1: `dialog_manager.py:157-158` → `_on_settings_confirmed`
  (`:165-175`) → `service.apply(dialog.get_settings())`. Subscriber 2:
  `settings_ai.py:1432` (offers to re-run stale AI analyses after an applied
  identity change).
- No enable gate exists: `grep setEnabled|setDisabled src/plugins/settings/`
  returns nothing, and `_reset_button_states` (`dialog.py:600-606`) only
  restores the clicked `state` property after the ripple.
- The correctness that a dirty flag would carry lives in `apply()` instead:
  every `_apply_*` branch compares the incoming field against the Store and
  returns/dispatches only on a difference (`application_service.py:80`, `:85`,
  `:173`, `:200`, `:263`, `:301`, `:306`, `:314`, `:356`), and `apply()` ends in
  one debounced full-snapshot persist (`:60` → `manager.py:572-595`).
- The one unconditional step is `_sync_notification_service_enabled()`
  (`application_service.py:447-455`): it pushes the live flag into the
  notification service and writes no Store value, so an unchanged form still
  dispatches nothing.
- A second entry point applies without the button at all:
  `apply_settings_member` (`dialog_manager.py:213-252`) for Find-Action member
  activation.

### 4 — one load site, one writer, one store→widget direction

- `load_all_settings` (`manager.py:431`) has exactly one non-test caller:
  `bootstrap.py:295`. The corrupt-file self-heal runs from the manager
  constructor (`manager.py:243` → `:298`), i.e. also once, at startup.
- The apply path may not write keys: `apply()` dispatches and calls
  `_schedule_persist()` (`application_service.py:44-64`); the snapshot writer is
  `save_all_settings` (`manager.py:597`). Two contract tests pin this — no
  `_save_setting` inside an apply method and `apply()` must end with
  `_schedule_persist` (`tests/contracts/test_settings_persistence_contract.py:163`,
  `:189`), matching Dogma 4 in `docs/dev/CONTRACTS.md:429-443`.
- The one guard against a *second* QSettings store is the factory
  `canonical_settings()` and its comment about hand-rolled `QSettings()` call
  sites creating a second store (`src/core/plugin_system/settings.py:15-26`).
- The only other accessor of the same INI file is dialog geometry: a bare
  `QSettings()` read/write under the disjoint group `dialog_geometry/…`
  (`src/shared_toolkit/ui/layout_sizing.py:26-33`, `:41`, `:52`) — it cannot
  touch a settings value. A startup-only out-of-band writer of a
  dialog-owned key is the RHI fallback (`rhi_backend.py:554-566`, same
  canonical pair, key `rhi_backend`); the next snapshot overwrites it from the
  Store.
- The real rollback surface is the Store→widget direction, and it is applied at
  exactly three boundaries: construction (`dialog_manager.py:108`), every show
  (`:201-203`), and before a member apply (`:236-238`). `sync_from_store`
  covers notifications, debug, `ui_mode`, scale and `rhi_backend` only
  (`dialog.py:544-579`) — its own docstring demands “every control
  `get_settings` reads back” (`:528-539`), so the coverage is known to be
  partial.
- Because `File → Settings` is unconditional (`menu_controller.py:477`), a
  second invocation while the dialog is visible re-runs that sync and silently
  reverts pending values in those five controls. The converse is also unguarded:
  an external Store write while the form is open (e.g. a session restore
  dispatching `SetMaxNameLengthAction`, `src/tabs/image_compare/session_persistence.py:386`)
  is overwritten by the pending widget on the next Apply — the documented
  “stale widget” reset family (`dialog.py:531-538`).
- The two foreign events the question names are harmless by construction: a
  theme switch reaches the dialog as `on_dialog_theme_changed` →
  `_apply_styles()` only (`dialog.py:370-374`), i.e. a repolish, never a
  store→widget re-seed; a language change reaches `update_language`
  (`dialog.py:491-521`), which rewrites label texts and
  `context.current_language` and leaves every control's value alone.

### 5 — live settings are the ones that never enter the harvest

- Pending by construction: the 20 scalar fields of `SettingsDialogData` plus
  `keyboard_overrides` (`models.py:8-30`) as read in `get_settings`
  (`dialog.py:432-489`), plus
  per-tab `tab_extras` payload readers registered in the settings registry
  (`registry.py:131-145`; e.g. `src/tabs/image_compare/use_cases/registration.py:70-74`).
- Live path A — the font/label flyout: `connections.py:676-692` emits
  `SettingsApplyFontSettingsEvent`, `controller.py:130-137` forwards it, and
  `SettingsMutationService.apply_font_settings` (`mutations.py:192-269`)
  dispatches and persists per key, immediately.
- Live path B — canvas-feature properties: `set_canvas_feature_setting`
  (`mutations.py:145-190`) writes the property and the persisted string in the
  same call.
- Live path C — the AI page inside the same dialog: `# Live persistence: save on
  edit` (`settings_ai.py:815-820`) → `AiSettingsStore.save_field`
  (`ai_settings_store.py:386`) → its own QSettings group + `sync()`
  (`:451`). The same window therefore mixes a pending page and a live page.
  Note: the AI page also registers a payload reader
  (`settings_ai.py:1477`) but no consumer reads
  `get_section("image_gallery.ai")` — the only `tab_extras` consumer is
  `image_compare.analysis` (`src/tabs/image_compare/ui/settings_application.py:114`).
  Do not read that registration as a pending path.
- Live path D — Find-Action member activation applies the whole dialog without
  showing it (`dialog_manager.py:213-252`).
- The reason live writes stay honest is a separate dogma: every mutation-service
  call must pass an explicit `setting_key` (`docs/dev/CONTRACTS.md:445-450`,
  enforced at `tests/contracts/test_settings_persistence_contract.py:217`).

### 6 — no prompt, and therefore no discard action either

- The dialog's two buttons are “Save” (apply, stay open) and “OK” (close);
  `cancel_button` is wired to `dialog.reject` (`dialog_shell.py:66-79`,
  `dialog.py:584-586`). `reject()` is `QDialog.reject()` — hide, not destroy.
- Esc cannot close: `keyPressEvent` consumes it and only clears the search
  (`dialog.py:588-599`).
- Destruction only on real close, via `WA_DeleteOnClose`
  (`dialog_manager.py:155-156`); the next open then constructs a fresh dialog
  from the Store (`:108-152`).
- App shutdown persists the Store (`lifecycle.py:196-205`,
  `save_all_settings(window.store)`), never the dialog, so pending edits die
  with the process.
- Navigation *inside* the dialog loses nothing: every page stays built in the
  `pages_stack` (built once at `dialog.py:159`, switched at `:256-269`), so
  switching sidebar rows is not a “leave”.
- Consequence (inferred from `QDialog.reject` semantics plus this checkout's own
  note that the dialog “hides without deleting it”,
  `tests/plugins/test_settings_dialog_sync.py:4-6`): after closing via the “OK”
  button, controls *not* covered by `sync_from_store` (theme combo,
  `pages/general.py:95-97`; language radios; max-length spin) keep their
  unapplied values and can be applied on a later Save. Not executed here.

## What RVE gets wrong by comparison

*(Structure only — `src/ui/settings_draft.py` and `src/ui/SettingsTab.py` are not
in this clone, so nothing below cites a line of ours; anything about their
internals is marked UNCONFIRMED.)*

The symptom — “the Apply button never enables while edits take effect at once” —
is the signature of **two settings authorities that never meet**. A draft exists
(`src/ui/settings_draft.py`) to give Apply something to compare and commit, but
the controls were handed (or resolve) the live settings object, so their writes
land on the applied side. Apply's enable condition then compares a draft that
never changes with an applied state that just changed, and computes “nothing to
do”, while the app around it has already changed. UNCONFIRMED at line level;
implied by the reported behaviour.

The one structural decision BlinkTable made that we did not: **it never
introduced a second settings holder, and therefore has no read path to
unify.** The pending edit is view state with one harvest point
(`dialog.py:376`), the live read path is the Store only (`signatures.py:155`),
and Apply is idempotent per field (`application_service.py:80`) rather than a
diff against a draft. Three properties follow that a draft-based design has to
earn back one at a time:

1. An edit cannot “take effect at once”, because there is no accessor that could
   return an unapplied value.
2. The enable state cannot desync, because there is no enable state. BlinkTable
   accepts the trade: Save is always clickable, click is a no-op when nothing
   changed.
3. There is nothing to discard, so there is no discard prompt (Q6). RVE's prompt
   exists because its draft is a real object with a lifetime; that prompt is a
   symptom, not a feature.

Concretely, for RVE: pick one model, not both. Either delete the draft and let
the page build hold the pending values, harvested once by the tab at Apply
(BlinkTable's shape), or keep the draft but make it *write-only until commit* —
the live read path stays the applied settings, and the Apply button is not
gated on a comparison at all, because `apply` is written to be idempotent. What
must not survive is the current middle state, where the draft is neither the
write target nor the read target. The invariant to encode is the analogue of
BlinkTable's Dogma 4 pair (`docs/dev/CONTRACTS.md:429-443`): one writer, one
harvest point, and a test that fails if a control ever resolves the applied
settings object.

## UNCONFIRMED

- Every statement about `src/ui/settings_draft.py` and `src/ui/SettingsTab.py`.
  Those files are not in this checkout, and this cell is read-only with no
  access outside the clone.
- “A pending edit survives an OK-close for controls outside `sync_from_store`”
  (§6, last bullet): derived from Qt's `QDialog.reject()` semantics and the
  checkout's own test docstring; not executed. It is also the only claim in this
  report whose falsification needs a running app.
- The exact set of keys written by the bare `QSettings()` in
  `layout_sizing.py` beyond `dialog_geometry/<key>/size` — only that helper was
  read, not the full remember-key catalogue.
