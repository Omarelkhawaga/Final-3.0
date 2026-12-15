# Girder Bridge experiment

This is a separate three-class bridge-component experiment. It does not modify or retrain the CFST `chord/web/cross-brace` model.

Classes:

- `girder`
- `deck`
- `pier`

Training uses the real `c-bridge1` through `c-bridge4` folders. Final validation uses real `c-bridge5` and `s-bridge1`. Augmented `c-f-*` and `s-f-*` folders are intentionally excluded.
