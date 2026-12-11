"""Self-contained HTML/JS live camera + MediaPipe Pose overlay component for Streamlit."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

import streamlit.components.v1 as components


def render_live_camera_component(
    asana_config: Dict[str, Any],
    is_playing: bool,
    show_target: bool = True,
    show_arcs: bool = True,
    show_arrows: bool = True,
    mirror: bool = True,
    key: str = "yogaalign_live_cam",
) -> Optional[Dict[str, Any]]:
    """Render a full-width live webcam + MediaPipe Pose canvas overlay."""
    if not is_playing:
        components.html(
            """
            <div style="
                width:100%;height:520px;border-radius:16px;
                background:#ECE8DF;border:2px dashed #A8B8AE;
                display:flex;flex-direction:column;align-items:center;justify-content:center;
                font-family:system-ui,-apple-system,sans-serif;color:#263D35;
            ">
                <div style="font-size:1.25rem;font-weight:700;margin-bottom:8px;">Camera Ready</div>
                <div style="font-size:0.95rem;color:#556B62;">Click <b>Start Camera</b> above to begin live alignment analysis.</div>
            </div>
            """,
            height=540,
        )
        return None

    config_json = json.dumps(
        {
            "asanaName": asana_config.get("sanskrit_name", "Yoga Pose"),
            "jointTargets": asana_config.get("joint_targets", {}),
            "showTarget": show_target,
            "showArcs": show_arcs,
            "showArrows": show_arrows,
            "mirror": mirror,
        }
    )

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: transparent; overflow: hidden; font-family: system-ui, -apple-system, sans-serif; }}
  #wrap {{
    position: relative; width: 100%; height: 750px;
    border-radius: 16px; overflow: hidden; background: #1a2420;
  }}
  video {{ display: none; }}
  canvas {{ width: 100%; height: 100%; object-fit: cover; border-radius: 16px; display: block; }}
  #status {{
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    color: #fff; background: rgba(20, 30, 26, 0.8); padding: 12px 20px;
    border-radius: 10px; font-size: 15px; font-weight: 600;
  }}
</style>
<script src="https://cdn.jsdelivr.net/npm/@mediapipe/pose/pose.js" crossorigin="anonymous"></script>
</head>
<body>
<div id="wrap">
  <video id="vid" playsinline autoplay muted></video>
  <canvas id="out"></canvas>
  <div id="status">Starting camera &amp; pose tracking...</div>
  <div id="breath" style="position:absolute;top:14px;left:50%;transform:translateX(-50%);background:rgba(38,61,53,0.82);color:#E6F4EA;padding:5px 14px;border-radius:999px;font-size:12px;font-weight:700;">Breathe: Inhale 4s</div>
</div>
<div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;gap:10px;">
  <div style="display:flex;gap:12px;align-items:center;font-size:13px;color:#263D35;font-weight:600;">
    <label style="cursor:pointer;"><input type="checkbox" id="voice-cue" /> Voice Cues</label>
    <span id="sym-badge" style="background:#E6F4EA;color:#166534;padding:3px 10px;border-radius:999px;">Symmetry: --%</span>
    <span id="stab-badge" style="background:#EEF2FF;color:#3730A3;padding:3px 10px;border-radius:999px;">Stability: --%</span>
    <span id="grade-badge" style="background:#FEF3C7;color:#92400E;padding:3px 10px;border-radius:999px;">Grade: --</span>
    <span id="torso-badge" style="background:#F3F4F6;color:#1F2937;padding:3px 10px;border-radius:999px;">Torso: --°</span>
    <span id="holds-badge" style="background:#ECFDF5;color:#065F46;padding:3px 10px;border-radius:999px;">Holds: 0</span>
  </div>
  <div style="display:flex;gap:8px;">
    <button id="reset-hold-btn" style="background:#E5E0D5;color:#263D35;border:none;padding:6px 12px;border-radius:8px;font-size:12px;font-weight:600;cursor:pointer;">Reset Hold</button>
    <button id="snap-btn" style="background:#263D35;color:#fff;border:none;padding:6px 14px;border-radius:8px;font-size:12px;font-weight:600;cursor:pointer;">Download Snapshot</button>
  </div>
</div>
<div id="metrics" style="display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-top:12px;">
  <div style="background:#fff;border-radius:12px;padding:10px 12px;border:1px solid #E5E0D5;">
    <div style="font-size:11px;color:#6B7280;font-weight:600;">Overall Alignment</div>
    <div id="m-score" style="font-size:20px;font-weight:700;color:#263D35;">--/100</div>
  </div>
  <div style="background:#fff;border-radius:12px;padding:10px 12px;border:1px solid #E5E0D5;">
    <div style="font-size:11px;color:#6B7280;font-weight:600;">Pose Confidence</div>
    <div id="m-conf" style="font-size:20px;font-weight:700;color:#263D35;">0%</div>
  </div>
  <div style="background:#fff;border-radius:12px;padding:10px 12px;border:1px solid #E5E0D5;">
    <div style="font-size:11px;color:#6B7280;font-weight:600;">Landmark Visibility</div>
    <div id="m-vis" style="font-size:20px;font-weight:700;color:#263D35;">0%</div>
  </div>
  <div style="background:#fff;border-radius:12px;padding:10px 12px;border:1px solid #E5E0D5;">
    <div style="font-size:11px;color:#6B7280;font-weight:600;">FPS</div>
    <div id="m-fps" style="font-size:20px;font-weight:700;color:#263D35;">0.0</div>
  </div>
  <div style="background:#fff;border-radius:12px;padding:10px 12px;border:1px solid #E5E0D5;">
    <div style="font-size:11px;color:#6B7280;font-weight:600;">Latency</div>
    <div id="m-lat" style="font-size:20px;font-weight:700;color:#263D35;">0 ms</div>
  </div>
  <div style="background:#fff;border-radius:12px;padding:10px 12px;border:1px solid #E5E0D5;">
    <div style="font-size:11px;color:#6B7280;font-weight:600;">Hold Timer</div>
    <div id="m-hold" style="font-size:20px;font-weight:700;color:#263D35;">0.0s / 4s</div>
  </div>
</div>
<script>
const CFG = {config_json};
const video = document.getElementById("vid");
const canvas = document.getElementById("out");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
let lastTime = performance.now(), fps = 0;

function calcAngle(a, b, c) {{
  const abx = a.x - b.x, aby = a.y - b.y;
  const cbx = c.x - b.x, cby = c.y - b.y;
  const mag = Math.hypot(abx, aby) * Math.hypot(cbx, cby);
  if (mag < 1e-6) return null;
  return Math.round((Math.acos(Math.max(-1, Math.min(1, (abx*cbx + aby*cby) / mag))) * 180) / Math.PI);
}}

function drawPill(text, x, y, bg = "rgba(28,38,34,0.84)", fg = "#FFFFFF", font = "bold 14px system-ui") {{
  ctx.font = font;
  const m = ctx.measureText(text);
  ctx.fillStyle = bg;
  ctx.beginPath();
  ctx.roundRect(x, y - 17, m.width + 16, 22, 6);
  ctx.fill();
  ctx.fillStyle = fg;
  ctx.fillText(text, x + 8, y);
}}

function onResults(results) {{
  statusEl.style.display = "none";
  const W = canvas.width = video.videoWidth || 1280;
  const H = canvas.height = video.videoHeight || 720;
  const now = performance.now(), dt = now - lastTime;
  if (dt > 0) fps = Math.round(0.85 * fps + 0.15 * (1000 / dt));
  lastTime = now;

  ctx.save();
  if (CFG.mirror) {{ ctx.translate(W, 0); ctx.scale(-1, 1); }}
  ctx.drawImage(results.image, 0, 0, W, H);
  ctx.restore();

  const lmRaw = results.poseLandmarks;
  if (!lmRaw || lmRaw.length < 33) {{
    drawPill("No person detected — step back into frame", 20, 40, "rgba(180,40,40,0.85)");
    drawPill(`LIVE | ${{fps}} FPS`, W - 125, 34, "rgba(28,38,34,0.85)");
    return;
  }}

  const lm = lmRaw.map(p => ({{ x: (CFG.mirror ? (1 - p.x) : p.x) * W, y: p.y * H, v: p.visibility ?? 1.0 }}));
  const hipCx = (lm[23].x + lm[24].x) / 2, hipCy = (lm[23].y + lm[24].y) / 2;
  const shCx = (lm[11].x + lm[12].x) / 2, shCy = (lm[11].y + lm[12].y) / 2;

  if (CFG.showTarget) {{
    const torsoLen = Math.max(80, Math.hypot(shCx - hipCx, shCy - hipCy));
    const shHalf = Math.max(35, Math.abs(lm[12].x - lm[11].x) * 0.5);
    const hipHalf = Math.max(28, Math.abs(lm[24].x - lm[23].x) * 0.5);
    const refPts = {{
      lSh: {{ x: hipCx - shHalf, y: hipCy - torsoLen }}, rSh: {{ x: hipCx + shHalf, y: hipCy - torsoLen }},
      lElb: {{ x: hipCx - shHalf * 1.45, y: hipCy - torsoLen * 1.35 }}, rElb: {{ x: hipCx + shHalf * 1.45, y: hipCy - torsoLen * 1.35 }},
      lWri: {{ x: hipCx - shHalf * 1.1, y: hipCy - torsoLen * 1.75 }}, rWri: {{ x: hipCx + shHalf * 1.1, y: hipCy - torsoLen * 1.75 }},
      lHip: {{ x: hipCx - hipHalf, y: hipCy }}, rHip: {{ x: hipCx + hipHalf, y: hipCy }},
      lKnee: {{ x: hipCx - hipHalf, y: hipCy + torsoLen * 0.85 }}, rKnee: {{ x: hipCx + hipHalf, y: hipCy + torsoLen * 0.85 }},
      lAnk: {{ x: hipCx - hipHalf, y: hipCy + torsoLen * 1.65 }}, rAnk: {{ x: hipCx + hipHalf, y: hipCy + torsoLen * 1.65 }},
    }};
    const refConns = [["lSh","rSh"],["lSh","lElb"],["lElb","lWri"],["rSh","rElb"],["rElb","rWri"],["lSh","lHip"],["rSh","rHip"],["lHip","rHip"],["lHip","lKnee"],["lKnee","lAnk"],["rHip","rKnee"],["rKnee","rAnk"]];
    ctx.save(); ctx.setLineDash([8, 5]); ctx.strokeStyle = "rgba(239,68,68,0.88)"; ctx.lineWidth = 3;
    for (const [a, b] of refConns) {{ ctx.beginPath(); ctx.moveTo(refPts[a].x, refPts[a].y); ctx.lineTo(refPts[b].x, refPts[b].y); ctx.stroke(); }}
    ctx.restore();
  }}

  const conns = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28]];
  ctx.lineWidth = 3.5; ctx.strokeStyle = "#FFFFFF";
  for (const [a, b] of conns) {{
    if (lm[a].v > 0.45 && lm[b].v > 0.45) {{ ctx.beginPath(); ctx.moveTo(lm[a].x, lm[a].y); ctx.lineTo(lm[b].x, lm[b].y); ctx.stroke(); }}
  }}
  for (const idx of [11,12,13,14,15,16,23,24,25,26,27,28]) {{
    if (lm[idx].v > 0.45) {{
      ctx.fillStyle = "#4ADE80"; ctx.beginPath(); ctx.arc(lm[idx].x, lm[idx].y, 6, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 2; ctx.stroke();
    }}
  }}

  const joints = [
    {{ key: "left_elbow", label: "L Elb", a: 11, b: 13, c: 15, tgt: 165 }},
    {{ key: "right_elbow", label: "R Elb", a: 12, b: 14, c: 16, tgt: 165 }},
    {{ key: "left_shoulder", label: "L Sh", a: 23, b: 11, c: 13, tgt: 160 }},
    {{ key: "right_shoulder", label: "R Sh", a: 24, b: 12, c: 14, tgt: 160 }},
    {{ key: "left_knee", label: "L Knee", a: 23, b: 25, c: 27, tgt: 175 }},
    {{ key: "right_knee", label: "R Knee", a: 24, b: 26, c: 28, tgt: 175 }},
  ];

  let alignedCount = 0, totalCount = 0, worstJoint = null, worstDev = -1, devSum = 0;
  for (const j of joints) {{
    if (lm[j.a].v < 0.5 || lm[j.b].v < 0.5 || lm[j.c].v < 0.5) continue;
    const ang = calcAngle(lm[j.a], lm[j.b], lm[j.c]);
    if (ang === null) continue;
    const tgtSpec = CFG.jointTargets[j.key];
    const tgt = tgtSpec ? Math.round(tgtSpec.target) : j.tgt;
    const tol = tgtSpec ? (tgtSpec.tolerance || 15) : 15;
    const dev = Math.abs(ang - tgt);
    totalCount++;
    devSum += dev;
    if (dev <= tol) alignedCount++;
    if (dev > worstDev) {{ worstDev = dev; worstJoint = {{ label: tgtSpec ? tgtSpec.label : j.label, dev, ang, tgt }}; }}

    const col = "#4ADE80";
    ctx.strokeStyle = col; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.moveTo(lm[j.a].x, lm[j.a].y); ctx.lineTo(lm[j.b].x, lm[j.b].y); ctx.lineTo(lm[j.c].x, lm[j.c].y); ctx.stroke();
    if (CFG.showArcs) {{ ctx.strokeStyle = col; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(lm[j.b].x, lm[j.b].y, 24, 0, Math.PI * 1.2); ctx.stroke(); }}
    const diff = tgt - ang;
    const changeStr = Math.abs(diff) <= tol ? "OK" : `change ${{diff > 0 ? "+" : ""}}${{diff}}°`;
    drawPill(`${{j.label}}: ${{ang}}° (${{changeStr}})`, lm[j.b].x + 10, lm[j.b].y - 8, "rgba(28,38,34,0.85)", col);
  }}

  drawPill(`${{CFG.asanaName}} | ${{alignedCount}}/${{totalCount}} Targets Aligned`, 16, 36, "rgba(38,61,53,0.9)", "#FFFFFF", "bold 16px system-ui");
  drawPill(`LIVE | ${{fps}} FPS`, W - 125, 36, "rgba(38,61,53,0.9)", "#4ADE80", "bold 14px system-ui");
  if (worstJoint && worstDev > 10) {{
    const dir = worstJoint.ang < worstJoint.tgt ? "open/extend" : "bend/rotate";
    drawPill(`${{worstJoint.label}}: ${{worstJoint.dev}}° off target (${{dir}} ${{worstJoint.dev}}°)`, 16, H - 18, "rgba(220,38,38,0.9)", "#FFFFFF", "bold 15px system-ui");
  }}

  const avgDev = totalCount > 0 ? devSum / totalCount : 30;
  const rawScore = totalCount > 0 ? Math.max(25, Math.min(99, 100 - avgDev * 0.85)) : 0;
  const visArr = [11,12,13,14,15,16,23,24,25,26,27,28].map(i => lm[i].v);
  const rawVis = (visArr.reduce((a, b) => a + b, 0) / visArr.length) * 100;

  window._emaScore = window._emaScore == null ? rawScore : (0.9 * window._emaScore + 0.1 * rawScore);
  window._emaVis = window._emaVis == null ? rawVis : (0.9 * window._emaVis + 0.1 * rawVis);
  window._emaLat = window._emaLat == null ? dt : (0.9 * window._emaLat + 0.1 * dt);

  const scorePct = Math.round(window._emaScore);
  const avgVis = Math.round(window._emaVis);
  if (scorePct >= 60) window._holdSec = (window._holdSec || 0) + dt / 1000;

  if (!window._lastUi || now - window._lastUi > 250) {{
    window._lastUi = now;
    document.getElementById("m-score").textContent = `${{scorePct}}/100`;
    document.getElementById("m-conf").textContent = `${{avgVis}}%`;
    document.getElementById("m-vis").textContent = `${{avgVis}}%`;
    document.getElementById("m-fps").textContent = `${{fps.toFixed(1)}}`;
    document.getElementById("m-lat").textContent = `${{Math.round(window._emaLat)}} ms`;
    document.getElementById("m-hold").textContent = `${{(window._holdSec || 0).toFixed(1)}}s / 4s`;

    // Symmetry & Stability badges
    const lElb = lm[13].v > 0.5 && lm[14].v > 0.5 ? Math.abs(lm[13].y - lm[14].y) / H : 0;
    const symPct = Math.max(50, Math.min(100, Math.round(100 - lElb * 220)));
    const stabPct = Math.max(60, Math.min(100, Math.round(100 - Math.abs(rawScore - scorePct) * 1.5)));
    document.getElementById("sym-badge").textContent = `Symmetry: ${{symPct}}%`;
    document.getElementById("stab-badge").textContent = `Stability: ${{stabPct}}%`;
    const g = scorePct >= 90 ? "A+" : scorePct >= 80 ? "A" : scorePct >= 68 ? "B" : "C";
    document.getElementById("grade-badge").textContent = `Grade: ${{g}}`;
    const torsoDeg = Math.round(Math.abs(Math.atan2(shCx - hipCx, hipCy - shCy) * 180 / Math.PI));
    document.getElementById("torso-badge").textContent = `Torso: ${{torsoDeg}}°`;
    const holdsDone = Math.floor((window._holdSec || 0) / 4);
    document.getElementById("holds-badge").textContent = `Holds: ${{holdsDone}}`;

    // Breathing pacer (4s inhale / 4s exhale)
    const phase = Math.floor((now / 4000) % 2) === 0 ? "Inhale 4s" : "Exhale 4s";
    document.getElementById("breath").textContent = `Breathe: ${{phase}}`;

    // Voice Cue every 6s: speak specific red-line alignment guidance
    if (document.getElementById("voice-cue").checked && (!window._lastVoice || now - window._lastVoice > 6000)) {{
      window._lastVoice = now;
      const msg = (worstJoint && worstDev > 10)
        ? `Align with the red guide: ${{worstJoint.ang < worstJoint.tgt ? "extend" : "bend"}} ${{worstJoint.label}} by ${{worstJoint.dev}} degrees`
        : "Great alignment with the red guide, hold steady";
      try {{
        window.speechSynthesis.cancel();
        window.speechSynthesis.speak(new SpeechSynthesisUtterance(msg));
      }} catch (e) {{}}
    }}
  }}
}}

async function start() {{
  try {{
    const stream = await navigator.mediaDevices.getUserMedia({{ video: {{ width: {{ ideal: 1280 }}, height: {{ ideal: 720 }} }}, audio: false }});
    video.srcObject = stream;
    await video.play();
    const pose = new Pose({{ locateFile: f => `https://cdn.jsdelivr.net/npm/@mediapipe/pose/${{f}}` }});
    pose.setOptions({{ modelComplexity: 1, smoothLandmarks: true, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 }});
    pose.onResults(onResults);
    async function loop() {{
      if (video.readyState >= 2) await pose.send({{ image: video }});
      requestAnimationFrame(loop);
    }}
    loop();
  }} catch (err) {{
    statusEl.textContent = "Camera error: " + err.message;
  }}
}}
document.getElementById("reset-hold-btn").addEventListener("click", () => {{
  window._holdSec = 0;
  document.getElementById("m-hold").textContent = "0.0s / 4s";
  document.getElementById("holds-badge").textContent = "Holds: 0";
}});
document.getElementById("snap-btn").addEventListener("click", () => {{
  const a = document.createElement("a");
  a.href = canvas.toDataURL("image/png");
  a.download = `${{CFG.asanaName.replace(/\\s+/g, "_")}}_snapshot.png`;
  a.click();
}});
start();
</script>
</body>
</html>"""
    components.html(html, height=890)
    return None
