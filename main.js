import {
  HandLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const video = document.getElementById("video");
const canvas = document.getElementById("fx");
const ctx = canvas.getContext("2d");
const startBtn = document.getElementById("start");
const fpsEl = document.getElementById("fps");
const gestureEl = document.getElementById("gesture");
const stage = document.getElementById("stage");

let landmarker;
const hands = [{}, {}]; // per-hand state: smoothed pos, charge, gesture debounce
const particles = [];
const rings = [];

// ---------- gesture recognition ----------
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

// [tip, pip] index pairs for index, middle, ring, pinky
const FINGERS = [[8, 6], [12, 10], [16, 14], [20, 18]];

function classify(lm) {
  const wrist = lm[0];
  let extended = 0;
  for (const [tip, pip] of FINGERS) {
    if (dist(lm[tip], wrist) > dist(lm[pip], wrist) * 1.1) extended++;
  }
  // thumb: tip further from pinky base than the IP joint
  if (dist(lm[4], lm[17]) > dist(lm[3], lm[17]) * 1.05) extended++;
  if (extended >= 5) return "open";
  if (extended <= 1) return "fist";
  return "other";
}

// ---------- effects ----------
function spawnCharge(h) {
  const n = Math.floor(h.charge * 5) + 1;
  for (let i = 0; i < n; i++) {
    const a = Math.random() * Math.PI * 2;
    const d = h.r * (1.6 + Math.random() * 1.2);
    const speed = 60 + Math.random() * 80;
    particles.push({
      x: h.x + Math.cos(a) * d,
      y: h.y + Math.sin(a) * d,
      // spiral inward: radial + tangential
      vx: -Math.cos(a) * speed + -Math.sin(a) * speed * 0.8,
      vy: -Math.sin(a) * speed + Math.cos(a) * speed * 0.8,
      life: 0, max: 0.6 + Math.random() * 0.5,
      size: 1.5 + Math.random() * 2.5, hue: 220 + Math.random() * 70,
    });
  }
}

function release(h) {
  for (let i = 0; i < 140; i++) {
    const a = Math.random() * Math.PI * 2;
    const speed = 200 + Math.random() * 600;
    particles.push({
      x: h.x, y: h.y,
      vx: Math.cos(a) * speed, vy: Math.sin(a) * speed,
      life: 0, max: 0.5 + Math.random() * 0.8,
      size: 2 + Math.random() * 3, hue: 190 + Math.random() * 100,
    });
  }
  rings.push({ x: h.x, y: h.y, r: h.r, life: 0, max: 0.7 });
}

function drawOrb(h) {
  if (h.charge < 0.02) return;
  const r = Math.min(h.r, canvas.width * 0.07) * (0.35 + 0.65 * h.charge); // capped so a close hand doesn't flood the screen
  const g = ctx.createRadialGradient(h.x, h.y, 0, h.x, h.y, r * 1.7);
  g.addColorStop(0, "rgba(255,255,255,0.95)");
  g.addColorStop(0.25, "rgba(150,120,255,0.85)");
  g.addColorStop(0.6, "rgba(80,60,255,0.35)");
  g.addColorStop(1, "rgba(40,20,160,0)");
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(h.x, h.y, r * 1.7, 0, Math.PI * 2);
  ctx.fill();
}

function updateAndDraw(dt) {
  ctx.globalCompositeOperation = "lighter"; // additive glow
  for (const h of hands) if (h.active || h.charge > 0) drawOrb(h);

  for (let i = particles.length - 1; i >= 0; i--) {
    const p = particles[i];
    p.life += dt;
    if (p.life >= p.max) { particles.splice(i, 1); continue; }
    p.x += p.vx * dt; p.y += p.vy * dt;
    p.vx *= 0.985; p.vy *= 0.985;
    const t = 1 - p.life / p.max;
    ctx.fillStyle = `hsla(${p.hue},100%,65%,${t})`;
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.size * t + 0.5, 0, Math.PI * 2);
    ctx.fill();
  }

  for (let i = rings.length - 1; i >= 0; i--) {
    const w = rings[i];
    w.life += dt;
    if (w.life >= w.max) { rings.splice(i, 1); continue; }
    const t = w.life / w.max;
    ctx.strokeStyle = `rgba(160,140,255,${1 - t})`;
    ctx.lineWidth = 6 * (1 - t) + 1;
    ctx.beginPath();
    ctx.arc(w.x, w.y, w.r + t * canvas.width * 0.45, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.globalCompositeOperation = "source-over";
}

// ---------- per-frame hand update ----------
function onResults(result, dt) {
  const W = canvas.width, H = canvas.height;
  hands.forEach((h) => (h.active = false));
  let label = "none";

  result.landmarks.slice(0, 2).forEach((lm, i) => {
    const h = hands[i];
    // palm center = average of wrist and finger bases
    const idx = [0, 5, 9, 13, 17];
    const px = (idx.reduce((s, k) => s + lm[k].x, 0) / idx.length) * W;
    const py = (idx.reduce((s, k) => s + lm[k].y, 0) / idx.length) * H;
    const size = dist(lm[0], lm[9]) * W; // wrist -> middle base ~ hand scale

    // exponential smoothing kills jitter
    const k = h.x === undefined ? 1 : 0.35;
    h.x = (h.x ?? px) + (px - (h.x ?? px)) * k;
    h.y = (h.y ?? py) + (py - (h.y ?? py)) * k;
    h.r = (h.r ?? size) + (size - (h.r ?? size)) * k;
    h.active = true;

    // debounce: a gesture must hold for 3 frames before it counts
    const raw = classify(lm);
    h.pending = raw === h.pendingGesture ? (h.pending ?? 0) + 1 : 1;
    h.pendingGesture = raw;
    if (h.pending >= 3 && h.gesture !== raw) {
      if (raw === "fist" && h.gesture === "open" && h.charge > 0.5) release(h);
      if (raw === "fist") h.charge = 0;
      h.gesture = raw;
    }

    if (h.gesture === "open") {
      h.charge = Math.min(1, (h.charge ?? 0) + dt * 1.5);
      spawnCharge(h);
    } else {
      h.charge = Math.max(0, (h.charge ?? 0) - dt * 3);
    }
    label = h.gesture ?? "none";
  });

  // hands that left the frame lose charge
  hands.forEach((h) => { if (!h.active) { h.charge = Math.max(0, (h.charge ?? 0) - dt * 3); h.gesture = undefined; } });
  gestureEl.textContent = `gesture: ${label}`;
}

// ---------- main loop ----------
let last = performance.now(), lastVideoTime = -1, frames = 0, fpsT = last;

function loop(now) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const result = landmarker.detectForVideo(video, now);
    onResults(result, dt);
  }
  updateAndDraw(dt);

  frames++;
  if (now - fpsT >= 1000) {
    fpsEl.textContent = `${frames} FPS`;
    frames = 0; fpsT = now;
  }
  requestAnimationFrame(loop);
}

async function start() {
  startBtn.disabled = true;
  startBtn.textContent = "Loading model...";
  try {
    const fileset = await FilesetResolver.forVisionTasks(WASM);
    landmarker = await HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODEL, delegate: "GPU" },
      runningMode: "VIDEO",
      numHands: 2,
    });
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, frameRate: 30, facingMode: "user" },
    });
    video.srcObject = stream;
    await video.play();
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    stage.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
    startBtn.remove();
    requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    startBtn.disabled = false;
    startBtn.textContent = "Error: see console, retry";
  }
}

startBtn.addEventListener("click", start);
