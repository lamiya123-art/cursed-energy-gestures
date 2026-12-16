# Cursed Energy Gestures

Real-time hand-gesture visual effects in the browser, inspired by anime-style
energy techniques. Hand tracking via MediaPipe, effects drawn on a canvas.

## Run
Camera access needs localhost or HTTPS, so don't open index.html by double-click:

    python3 -m http.server 8000
    # open http://localhost:8000

## Gestures
- Open palm: charge an energy orb (grows while held)
- Fist after charging: release a burst and shockwave

## Next steps
- Two-hand merge effect, full-screen "domain" effect, WebGL shaders
- Train a small classifier on landmark data for more gestures
- Measure latency/FPS and document it here
