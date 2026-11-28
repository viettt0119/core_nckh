# ADR-0012: Vietnamese communication boards with offline actions

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Selecting a cell only displayed its number. The target users communicate by gaze, so a selection must *do*
something: say a phrase, build a message, navigate. Constraints chosen with the project owner: Vietnamese,
offline actions only (no calls/SMS, no network permission), and the 3 × 2 grid (six large cells) for accuracy.

## Decision

* Boards are data: `assets/boards/vi.json` (schema version 1), each board exactly `rows × cols` cells, cell =
  label + optional icon + action. Actions: `speak`, `append` (with `then`/`return_to`), `tone`, `backspace`,
  `speak_message` (optionally clearing), `clear`, `navigate`, `back`, `home`.
* `BoardValidator` rejects sets that are unsafe for gaze-only use: wrong cell counts, unknown targets,
  duplicate ids, unreachable boards and **dead ends** (every non-start board needs a back/home cell). The
  shipped file is validated by the domain unit tests.
* `AacSession` (pure Kotlin) owns navigation and the message and returns effects (`Speak`, `Confirm`,
  `Rejected`); the Android layer only executes them (TTS, vibration, tone). Rejected selections (empty cell,
  nothing to delete) get distinct feedback.
* Vietnamese typing: base letters including ă â đ ê ô ơ ư are typed in two selections (group, letter); tones
  are applied to the last word with `VietnameseText.applyTone` (NFD, rules for qu/gi, modified vowels, open vs
  closed syllables, NFC output).
* Default boards: yes/no, needs, feelings → pain location, call for help, keyboard with tones, backspace and
  speak-and-clear. Urgent phrases are one selection away.
* Speech uses the on-device TTS engine with an **installed** Vietnamese voice only; if none is installed the
  app says so instead of falling back to network synthesis.
* The top 16 % of the screen is a non-selectable header (title, message); `CellGrid(top = 0.16)` and the
  layout use the same split, so drawn and gaze cells coincide.

## Consequences

The app becomes usable as an AAC tool; board content can change without code changes and is checked by
tests. Typing is slow by design (2 selections per letter, 3 for the second keyboard page) — phrases remain
the primary path. Devices without an offline Vietnamese voice still work visually but cannot speak.
