# Merge Instructions
Place `ppb-addons-2/` at the repo root. Copy or move:
- e2e_demo/run_realtime_enhanced.py → pattern-projector-blackbox/host/run_realtime_enhanced.py
- e2e_demo/keymap.json → pattern-projector-blackbox/host/keymap.json
- mask_studio/gui_mask_studio_signed.py → pattern-projector-blackbox/tools/gui_mask_studio_signed.py
- blender/roundtrip.py → pattern-projector-blackbox/blender/roundtrip.py

Dependencies:
- MIDI: `pip install mido python-rtmidi`
- HID stand-in: `pip install pynput`
- GUI: `pip install pyqt5` (or `pyside6`)
- Blender: run the script from Blender's Scripting panel (paths editable at top).
