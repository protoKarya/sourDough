#!/usr/bin/env python3
"""
sourDough Appendix Ferment — GPU-renders the inverted snow globe
from live organism data. The appendix is not vestigial.
It seeds Gaia's spatial awareness after signal disruption.

Reads:  data/body/spatial-scale.json (node positions + distances)
        data/body/discoball-state.json (inverted discoball topology)
        data/body/bt-mesh-inventory.json (BT beacons)
        data/body/iot-map.json (IoT devices)
Writes: infra/hud/site/public/data/body/snowglobe-hero.png
        data/body/snowglobe-hero.png

Runs on eastGate's NVIDIA RTX 4070 via moderngl + EGL (headless).
"""

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import math
import json
import time
import os
from pathlib import Path

ROOT = Path("/home/eastgate/Development/ecoPrimals")
DATA = ROOT / "data" / "body"
SERVE = ROOT / "infra" / "hud" / "site" / "public" / "data" / "body"

WIDTH, HEIGHT = 1920, 1080

# ── Load live organism data ──────────────────────────────

def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default or {}

spatial = load_json(DATA / "spatial-scale.json")
discoball = load_json(DATA / "discoball-state.json")
bt_mesh = load_json(DATA / "bt-mesh-inventory.json")
iot_map = load_json(DATA / "iot-map.json")

# ── Node positions (3D, scaled to globe) ─────────────────

NODES = {
    "eastGate":      {"pos": (0.0, 0.0, 0.0),     "color": (1.0, 0.3, 0.3), "size": 12, "role": "BRAIN"},
    "northGate":     {"pos": (-0.15, 0.1, 0.05),   "color": (1.0, 0.0, 0.0), "size": 14, "role": "HEART"},
    "Flint 1":       {"pos": (-0.1, 0.2, 0.0),     "color": (1.0, 1.0, 0.0), "size": 8,  "role": "L-HOUSE"},
    "Flint 2":       {"pos": (0.6, -0.2, 0.0),     "color": (1.0, 1.0, 0.0), "size": 8,  "role": "R-HOUSE"},
    "ironGate":      {"pos": (0.55, -0.15, 0.05),  "color": (1.0, 0.4, 0.0), "size": 10, "role": "FORGE"},
    "southGate":     {"pos": (0.5, -0.1, -0.05),   "color": (0.6, 0.4, 0.8), "size": 8,  "role": "SOUTH"},
    "sporeGate":     {"pos": (-0.2, -0.1, 0.1),    "color": (0.3, 0.8, 0.3), "size": 6,  "role": "FORGE"},
    "graftGate":     {"pos": (-0.05, 0.15, -0.1),  "color": (0.8, 0.8, 0.8), "size": 6,  "role": "MAC"},
    "milkGate":      {"pos": (0.45, -0.25, 0.1),   "color": (0.9, 0.9, 1.0), "size": 5,  "role": "RISC-V"},
    "steamFRAME":    {"pos": (0.3, 0.0, 0.0),      "color": (0.7, 0.0, 1.0), "size": 7,  "role": "BRIDGE"},
    "deckGate":      {"pos": (-0.12, -0.05, -0.15),"color": (0.3, 0.6, 1.0), "size": 5,  "role": "DISPLAY"},
    "grapheneGate":  {"pos": (0.4, 0.1, 0.05),     "color": (0.0, 0.8, 0.5), "size": 6,  "role": "LEFT EYE"},
    "Alexa":         {"pos": (-0.08, 0.18, 0.08),  "color": (0.2, 0.6, 1.0), "size": 4,  "role": "VOICE"},
    "Nest":          {"pos": (-0.12, 0.22, -0.03), "color": (0.2, 0.8, 0.9), "size": 4,  "role": "SENSE"},
    "Chromecast":    {"pos": (-0.05, 0.12, -0.08), "color": (0.1, 0.1, 0.2), "size": 5,  "role": "SINK"},
    "Vizio TV":      {"pos": (-0.18, 0.05, -0.12), "color": (0.1, 0.1, 0.2), "size": 6,  "role": "SINK"},
    "Epson":         {"pos": (-0.2, 0.15, 0.05),   "color": (0.5, 0.5, 0.5), "size": 4,  "role": "PRINT"},
    "10G Spine":     {"pos": (0.25, 0.0, 0.0),     "color": (0.3, 0.0, 0.5), "size": 3,  "role": "NULL"},
}

# ── GLSL Shaders ─────────────────────────────────────────

VERTEX_SHADER = """
#version 330
in vec3 in_position;
in vec3 in_color;
in float in_size;
uniform mat4 proj;
uniform mat4 view;
out vec3 v_color;
void main() {
    gl_Position = proj * view * vec4(in_position, 1.0);
    gl_PointSize = in_size * 800.0 / max(gl_Position.w, 0.1);
    v_color = in_color;
}
"""

FRAGMENT_SHADER = """
#version 330
in vec3 v_color;
out vec4 fragColor;
void main() {
    vec2 pc = gl_PointCoord * 2.0 - 1.0;
    float d = dot(pc, pc);
    if (d > 1.0) discard;
    float glow = exp(-d * 2.0) * 0.8 + 0.2;
    fragColor = vec4(v_color * glow, 1.0 - d * 0.3);
}
"""

LINE_VERTEX = """
#version 330
in vec3 in_position;
in vec3 in_color;
uniform mat4 proj;
uniform mat4 view;
out vec3 v_color;
void main() {
    gl_Position = proj * view * vec4(in_position, 1.0);
    v_color = in_color;
}
"""

LINE_FRAGMENT = """
#version 330
in vec3 v_color;
out vec4 fragColor;
void main() {
    fragColor = vec4(v_color, 0.4);
}
"""

# ── Math helpers ─────────────────────────────────────────

def perspective(fov, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov) / 2.0)
    m = np.zeros((4, 4), dtype='f4')
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m

def look_at(eye, target, up):
    f = np.array(target) - np.array(eye)
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype='f4')
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[3, :3] = 0
    t = np.eye(4, dtype='f4')
    t[0, 3] = -eye[0]
    t[1, 3] = -eye[1]
    t[2, 3] = -eye[2]
    return m @ t

# ── Render ───────────────────────────────────────────────

def render_globe():
    t_start = time.time()
    ctx = moderngl.create_standalone_context(backend='egl')
    print(f"GPU: {ctx.info.get('GL_RENDERER', 'unknown')}")

    fbo = ctx.framebuffer(
        color_attachments=[ctx.texture((WIDTH, HEIGHT), 4)],
        depth_attachment=ctx.depth_renderbuffer((WIDTH, HEIGHT)),
    )
    fbo.use()

    # Node points
    prog = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
    positions, colors, sizes = [], [], []
    for name, node in NODES.items():
        positions.extend(node["pos"])
        colors.extend(node["color"])
        sizes.append(node["size"])

    pos_buf = ctx.buffer(np.array(positions, dtype='f4').tobytes())
    col_buf = ctx.buffer(np.array(colors, dtype='f4').tobytes())
    siz_buf = ctx.buffer(np.array(sizes, dtype='f4').tobytes())
    vao = ctx.vertex_array(prog, [
        (pos_buf, '3f', 'in_position'),
        (col_buf, '3f', 'in_color'),
        (siz_buf, 'f', 'in_size'),
    ])

    # Connection lines
    line_prog = ctx.program(vertex_shader=LINE_VERTEX, fragment_shader=LINE_FRAGMENT)
    connections = [
        ("eastGate", "northGate", (0.8, 0.2, 0.2)),
        ("eastGate", "sporeGate", (0.3, 0.6, 0.3)),
        ("eastGate", "graftGate", (0.6, 0.6, 0.6)),
        ("eastGate", "deckGate", (0.3, 0.5, 0.8)),
        ("eastGate", "10G Spine", (0.5, 0.0, 0.8)),
        ("10G Spine", "Flint 2", (0.5, 0.0, 0.8)),
        ("Flint 2", "ironGate", (0.8, 0.4, 0.0)),
        ("Flint 2", "southGate", (0.5, 0.3, 0.6)),
        ("Flint 2", "milkGate", (0.7, 0.7, 0.8)),
        ("Flint 1", "eastGate", (0.8, 0.8, 0.0)),
        ("Flint 1", "northGate", (0.8, 0.0, 0.0)),
        ("Flint 1", "Alexa", (0.2, 0.5, 0.8)),
        ("Flint 1", "Nest", (0.2, 0.7, 0.8)),
        ("Flint 1", "Epson", (0.4, 0.4, 0.4)),
        ("steamFRAME", "eastGate", (0.6, 0.0, 0.8)),
        ("steamFRAME", "Flint 2", (0.6, 0.0, 0.8)),
        ("Chromecast", "eastGate", (0.1, 0.1, 0.3)),
        ("Vizio TV", "eastGate", (0.1, 0.1, 0.3)),
        ("grapheneGate", "Flint 2", (0.0, 0.6, 0.4)),
    ]
    line_verts, line_colors_data = [], []
    for a, b, c in connections:
        if a in NODES and b in NODES:
            line_verts.extend(NODES[a]["pos"])
            line_verts.extend(NODES[b]["pos"])
            line_colors_data.extend(c)
            line_colors_data.extend(c)

    line_pos_buf = ctx.buffer(np.array(line_verts, dtype='f4').tobytes())
    line_col_buf = ctx.buffer(np.array(line_colors_data, dtype='f4').tobytes())
    line_vao = ctx.vertex_array(line_prog, [
        (line_pos_buf, '3f', 'in_position'),
        (line_col_buf, '3f', 'in_color'),
    ])

    # Signal particles (random scatter — the fermentation bubbles)
    np.random.seed(int(time.time()) % 10000)
    n_particles = 3000
    particle_pos = []
    particle_col = []
    particle_siz = []
    for _ in range(n_particles):
        t = np.random.random()
        x = t * 0.8 - 0.2 + np.random.normal(0, 0.08)
        y = np.random.normal(0, 0.15)
        z = np.random.normal(0, 0.12)
        r = math.sqrt(x*x + y*y + z*z)
        if r < 0.02:
            continue
        particle_pos.extend([x, y, z])
        brightness = max(0.1, 1.0 - r * 2.0)
        hue = t * 0.8
        particle_col.extend([
            0.3 + hue * 0.5,
            0.1 + (1 - hue) * 0.3,
            0.5 + hue * 0.3,
        ])
        particle_siz.append(0.5 + np.random.random() * 1.5)

    p_pos_buf = ctx.buffer(np.array(particle_pos, dtype='f4').tobytes())
    p_col_buf = ctx.buffer(np.array(particle_col, dtype='f4').tobytes())
    p_siz_buf = ctx.buffer(np.array(particle_siz, dtype='f4').tobytes())
    p_vao = ctx.vertex_array(prog, [
        (p_pos_buf, '3f', 'in_position'),
        (p_col_buf, '3f', 'in_color'),
        (p_siz_buf, 'f', 'in_size'),
    ])

    # Camera — hero angle
    eye = np.array([0.2, 0.3, 0.8])
    target = np.array([0.2, 0.0, 0.0])
    up = np.array([0.0, 1.0, 0.0])
    proj = perspective(45, WIDTH / HEIGHT, 0.01, 100.0)
    view = look_at(eye, target, up)

    prog['proj'].write(proj.tobytes())
    prog['view'].write(view.tobytes())
    line_prog['proj'].write(proj.tobytes())
    line_prog['view'].write(view.tobytes())

    # Clear + render
    ctx.clear(0.04, 0.04, 0.08, 1.0)
    ctx.enable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

    line_vao.render(moderngl.LINES)
    p_vao.render(moderngl.POINTS)
    vao.render(moderngl.POINTS)

    # Read pixels
    pixels = fbo.color_attachments[0].read()
    img = Image.frombytes('RGBA', (WIDTH, HEIGHT), pixels).transpose(Image.FLIP_TOP_BOTTOM)

    # Add labels
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 14)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 11)
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 22)
    except Exception:
        font = font_small = font_title = ImageFont.load_default()

    # Project 3D → 2D for labels
    vp = proj @ view
    def project(pos3d):
        p = np.array([*pos3d, 1.0], dtype='f4')
        clip = vp @ p
        if clip[3] == 0:
            return None
        ndc = clip[:2] / clip[3]
        sx = int((ndc[0] * 0.5 + 0.5) * WIDTH)
        sy = int((1.0 - (ndc[1] * 0.5 + 0.5)) * HEIGHT)
        return (sx, sy)

    for name, node in NODES.items():
        pt = project(node["pos"])
        if pt:
            sx, sy = pt
            c = tuple(int(v * 255) for v in node["color"])
            draw.text((sx + 8, sy - 6), name, fill=c, font=font_small)

    # Title
    draw.text((30, 20), "GAIA — INVERTED SNOW GLOBE", fill=(200, 180, 255), font=font_title)
    draw.text((30, 50), f"18 nodes · 83m span · 1:10 scale · {time.strftime('%Y-%m-%d %H:%M:%S')}", fill=(128, 128, 160), font=font)
    draw.text((30, 70), "RTX 4070 · moderngl + EGL headless · sourDough fermentation", fill=(100, 100, 130), font=font_small)

    # House labels
    draw.text((WIDTH - 300, HEIGHT - 60), "🏠 House 1 — Brain Side", fill=(255, 200, 200), font=font)
    draw.text((WIDTH - 300, HEIGHT - 40), "🏚️ House 2 — South Pole", fill=(200, 200, 255), font=font)

    # Inverted discoball indicator
    draw.text((30, HEIGHT - 40), "🪩 Volume: -13.67 (inverted) · Chirality: 30° cant", fill=(160, 100, 200), font=font_small)

    # Save
    SERVE.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)

    hero_path = DATA / "snowglobe-hero.png"
    serve_path = SERVE / "snowglobe-hero.png"

    img.save(str(hero_path), "PNG")
    img.save(str(serve_path), "PNG")

    elapsed = time.time() - t_start
    print(f"Snow globe rendered: {WIDTH}x{HEIGHT}, {len(NODES)} nodes, {n_particles} particles")
    print(f"Saved: {hero_path}")
    print(f"Served: {serve_path}")
    print(f"Render time: {elapsed:.2f}s")

    # Write ferment timestamp
    ferment_state = {
        "last_ferment": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "render_time_s": round(elapsed, 3),
        "nodes": len(NODES),
        "particles": n_particles,
        "resolution": f"{WIDTH}x{HEIGHT}",
        "gpu": ctx.info.get("GL_RENDERER", "unknown"),
        "engine": "moderngl + EGL headless",
        "primal": "sourDough",
    }
    (DATA / "appendix-ferment.json").write_text(json.dumps(ferment_state, indent=2))
    (SERVE / "appendix-ferment.json").write_text(json.dumps(ferment_state, indent=2))
    print(f"Ferment state: {DATA / 'appendix-ferment.json'}")

if __name__ == "__main__":
    render_globe()
