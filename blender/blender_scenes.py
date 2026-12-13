#!/usr/bin/env python3
"""
Photorealistic CCTV-style test scenes for this task, rendered with Blender (Cycles, CPU).

Nothing here is used by the detector. These renders only exist to test it on something
closer to a real camera than the flat synthetic scenes: real 3D shapes, real shading,
soft shadows, glossy highlights, occlusion from an oblique camera, and factory props.

What one scene contains
  * a conveyor belt (dark rubber, aluminium rails), a side table, a shelf, a concrete floor
  * static props that never move (they are also in the "empty" frame):
      amber plastic tote (close to orange), cardboard box, red fire extinguisher (close to
      apple), blue crate, yellow-black hazard tape
  * 4-5 apples and 4-5 oranges with procedural shapes and skins (streaky red-yellow apples
    with lenticels and wax gloss, pitted orange peel with subsurface scattering)
  * optional "dynamic" distractors placed among the fruit, NOT in the empty frame:
      an orange work glove (close to orange) and a red tape roll (close to apple, and round)
  * three lighting setups: cool overhead tubes, warm side light, one dim spotlight
  * a fixed, slightly rolled, off-angle CCTV camera: near (A) or far and wide (B)

For every rendered scene it also writes an instance mask (pixel value = object id) and a
JSON file with every object's label, 3D position and projected size: the ground truth.

Usage (needs Blender's Python module: pip install bpy)
  python blender_scenes.py --out renders --plan full
  python blender_scenes.py --out renders --plan test        # two scenes, for a quick look
"""
import argparse
import json
import math
import os
import random
import time

import bpy  # noqa: I001  (bpy must come first: it makes bmesh and mathutils importable)
import bmesh
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector

W, H = 960, 540
FRUIT_ZONE = (-0.62, 0.62, -0.26, 0.26)           # x0, x1, y0, y1 on the belt (metres)
BELT_Z = 0.0                                      # belt surface height
FLOOR_Z = -0.85

IDS = dict(glove=31, taperoll=32, tote=41, cardboard=42, extinguisher=43, crate=44, tape=45)


# ======================================================================================
# node helpers (Blender 4/5 socket names)
# ======================================================================================
ALIASES = {"Subsurface Weight": ["Subsurface Weight", "Subsurface"],
           "Coat Weight": ["Coat Weight", "Clearcoat"],
           "Coat Roughness": ["Coat Roughness", "Clearcoat Roughness"],
           "Specular IOR Level": ["Specular IOR Level", "Specular"],
           "Emission Color": ["Emission Color", "Emission"],
           "Sheen Weight": ["Sheen Weight", "Sheen"]}


def sock(node, name):
    for n in ALIASES.get(name, [name]):
        if n in node.inputs:
            return node.inputs[n]
    raise KeyError(f"{node.bl_idname} has no input {name}")


def setv(node, name, value):
    sock(node, name).default_value = value


def new_material(name):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m, nt, bsdf


def link(nt, a, b):
    nt.links.new(a, b)


def math_node(nt, op, a, b=None, c=None):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    for i, v in enumerate((a, b, c)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            link(nt, v, n.inputs[i])
    return n.outputs[0]


def obj_coords(nt, scale=(1, 1, 1), offset=50.0):
    """Object-space coordinates, shifted by a per-object random number so every fruit gets
    its own pattern from the same material."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    r = math_node(nt, "MULTIPLY", oi.outputs["Random"], offset)
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    for k in ("X", "Y", "Z"):
        link(nt, r, comb.inputs[k])
    add = nt.nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    link(nt, tc.outputs["Object"], add.inputs[0])
    link(nt, comb.outputs[0], add.inputs[1])
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale
    link(nt, add.outputs[0], mp.inputs["Vector"])
    return mp.outputs["Vector"]


def mapping(nt, vec, scale):
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale
    link(nt, vec, mp.inputs["Vector"])
    return mp.outputs["Vector"]


def noise(nt, vec, scale, detail=2.0, rough=0.5):
    n = nt.nodes.new("ShaderNodeTexNoise")
    link(nt, vec, n.inputs["Vector"])
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    return n.outputs["Fac"]


def voronoi(nt, vec, scale):
    v = nt.nodes.new("ShaderNodeTexVoronoi")
    link(nt, vec, v.inputs["Vector"])
    v.inputs["Scale"].default_value = scale
    return v.outputs["Distance"]


def ramp(nt, fac, stops, constant=False):
    cr = nt.nodes.new("ShaderNodeValToRGB")
    link(nt, fac, cr.inputs["Fac"])
    els = cr.color_ramp.elements
    if constant:
        cr.color_ramp.interpolation = "CONSTANT"
    while len(els) < len(stops):
        els.new(0.5)
    for el, (pos, col) in zip(els, stops):
        el.position = pos
        el.color = (*col, 1.0)
    return cr.outputs["Color"]


def obj_attr(nt, name):
    a = nt.nodes.new("ShaderNodeAttribute")
    a.attribute_type = "OBJECT"
    a.attribute_name = name
    return a.outputs["Fac"]


def bump(nt, height, strength, distance=0.01, normal=None):
    b = nt.nodes.new("ShaderNodeBump")
    link(nt, height, b.inputs["Height"])
    b.inputs["Strength"].default_value = strength
    b.inputs["Distance"].default_value = distance
    if normal is not None:
        link(nt, normal, b.inputs["Normal"])
    return b.outputs["Normal"]


# ======================================================================================
# materials
# ======================================================================================
def mat_apple():
    m, nt, b = new_material("apple")
    vec = obj_coords(nt)
    blush = noise(nt, vec, 1.4, 2.0)                                  # large soft patches
    streak = noise(nt, mapping(nt, vec, (7.0, 7.0, 0.6)), 1.0, 5.0, 0.6)   # vertical streaks
    dots = ramp(nt, voronoi(nt, vec, 55.0), [(0.0, (1, 1, 1)), (0.09, (0, 0, 0))])  # lenticels
    yel = obj_attr(nt, "yellowness")                                  # 0 = deep red, 1 = mostly yellow
    f = math_node(nt, "MULTIPLY_ADD", blush, 0.45, math_node(nt, "MULTIPLY", streak, 0.75))
    f = math_node(nt, "MULTIPLY_ADD", yel, 0.42, f)
    f = math_node(nt, "ADD", f, -0.38)
    f = math_node(nt, "MULTIPLY_ADD", dots, 0.08, f)
    col = ramp(nt, f, [(0.18, (0.20, 0.004, 0.010)), (0.36, (0.40, 0.018, 0.020)),
                       (0.50, (0.52, 0.075, 0.020)), (0.60, (0.60, 0.30, 0.050)),
                       (0.74, (0.52, 0.48, 0.090))])
    link(nt, col, sock(b, "Base Color"))
    link(nt, math_node(nt, "MULTIPLY_ADD", blush, 0.25, 0.18), sock(b, "Roughness"))
    setv(b, "Coat Weight", 0.35)
    setv(b, "Coat Roughness", 0.12)
    setv(b, "Specular IOR Level", 0.5)
    link(nt, bump(nt, noise(nt, vec, 28.0, 2.0), 0.05), sock(b, "Normal"))
    return m


def mat_orange():
    m, nt, b = new_material("orange")
    vec = obj_coords(nt)
    n1 = noise(nt, vec, 2.2, 3.0)
    tone = obj_attr(nt, "tone")                                       # 0 = deep orange, 1 = yellowish
    f = math_node(nt, "MULTIPLY_ADD", tone, 0.45, math_node(nt, "MULTIPLY", n1, 0.5))
    col = ramp(nt, f, [(0.20, (0.46, 0.085, 0.003)), (0.48, (0.68, 0.19, 0.008)),
                       (0.80, (0.78, 0.34, 0.020))])
    link(nt, col, sock(b, "Base Color"))
    pores = voronoi(nt, vec, 75.0)
    nrm = bump(nt, pores, 0.28, 0.02)
    nrm = bump(nt, noise(nt, vec, 14.0, 2.0), 0.08, 0.02, nrm)
    link(nt, nrm, sock(b, "Normal"))
    setv(b, "Roughness", 0.46)
    setv(b, "Coat Weight", 0.12)
    setv(b, "Coat Roughness", 0.3)
    setv(b, "Subsurface Weight", 0.10)
    setv(b, "Subsurface Radius", (1.0, 0.35, 0.1))
    setv(b, "Subsurface Scale", 0.004)
    return m


def mat_plain(name, color, rough=0.5, metal=0.0, coat=0.0, bump_scale=0.0, bump_str=0.0,
              var_scale=0.0, var_amt=0.0, sheen=0.0):
    m, nt, b = new_material(name)
    if var_amt > 0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = noise(nt, tc.outputs["Object"], var_scale, 3.0)
        lo = tuple(c * (1 - var_amt) for c in color)
        hi = tuple(min(1.0, c * (1 + var_amt)) for c in color)
        link(nt, ramp(nt, n, [(0.3, lo), (0.7, hi)]), sock(b, "Base Color"))
    else:
        setv(b, "Base Color", (*color, 1.0))
    setv(b, "Roughness", rough)
    setv(b, "Metallic", metal)
    if coat:
        setv(b, "Coat Weight", coat)
    if sheen:
        setv(b, "Sheen Weight", sheen)
    if bump_str > 0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        link(nt, bump(nt, noise(nt, tc.outputs["Object"], bump_scale, 2.0), bump_str, 0.002),
             sock(b, "Normal"))
    return m


def mat_hazard():
    m, nt, b = new_material("hazard")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    w = nt.nodes.new("ShaderNodeTexWave")
    w.wave_type = "BANDS"
    w.bands_direction = "DIAGONAL"
    link(nt, tc.outputs["Object"], w.inputs["Vector"])
    w.inputs["Scale"].default_value = 6.0
    w.inputs["Distortion"].default_value = 0.0
    link(nt, ramp(nt, w.outputs["Fac"], [(0.0, (0.02, 0.02, 0.02)), (0.5, (0.80, 0.55, 0.0))],
                  constant=True), sock(b, "Base Color"))
    setv(b, "Roughness", 0.6)
    return m


def mat_emit(name, value):
    """Flat emission: used only for the instance-mask pass (pixel value = object id)."""
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (value / 255.0, 0.0, 0.0, 1.0)
    em.inputs["Strength"].default_value = 1.0
    link(nt, em.outputs["Emission"], out.inputs["Surface"])
    return m


# ======================================================================================
# meshes
# ======================================================================================
def mesh_object(name, bm, material=None, smooth=True, parent=None):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if material:
        me.materials.append(material)
    if parent:
        ob.parent = parent
    return ob


def box(name, size, loc, material, bevel=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
    ob = mesh_object(name, bm, material, smooth=False)
    ob.location = loc
    if bevel:
        mod = ob.modifiers.new("bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 3
    return ob


def cylinder(name, r, h, loc, material, segs=40, parent=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r, radius2=r, depth=h)
    ob = mesh_object(name, bm, material, smooth=True, parent=parent)
    ob.location = loc
    return ob


def apple_mesh(name, rng, material, stem_mat):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=32, radius=1.0)
    squash = rng.uniform(0.80, 0.93)
    dtop, dbot = rng.uniform(0.20, 0.32), rng.uniform(0.08, 0.16)
    lobes = rng.uniform(0.0, 0.05)
    for v in bm.verts:
        x, y, z = v.co
        rho = math.hypot(x, y)
        phi = math.atan2(y, x)
        s = 1.0 + 0.07 * z                                         # wider shoulders, narrower base
        if z < -0.2:
            s *= 1.0 + lobes * math.cos(5 * phi) * (-z)              # five lobes at the base
        x, y = x * s, y * s
        z *= squash
        if z > 0:
            z -= dtop * math.exp(-(rho / 0.32) ** 2)                 # stem cavity
        else:
            z += dbot * math.exp(-(rho / 0.28) ** 2)                 # calyx dimple
        v.co = Vector((x, y, z))
    ob = mesh_object(name, bm, material)
    top = squash - dtop
    stem = cylinder(name + "_stem", 0.035, 0.40, (0.0, 0.0, top + 0.17), stem_mat, 10, parent=ob)
    stem.rotation_euler = Euler((rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), 0))
    return ob


def orange_mesh(name, rng, material, button_mat):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=32, radius=1.0)
    squash = rng.uniform(0.90, 0.97)
    for v in bm.verts:
        v.co = Vector((v.co.x, v.co.y, v.co.z * squash))
    ob = mesh_object(name, bm, material)
    cylinder(name + "_button", 0.10, 0.04, (0, 0, squash), button_mat, 16, parent=ob)
    return ob


def torus(name, R, r, material, segs=48, rsegs=16):
    bm = bmesh.new()
    verts = []
    for i in range(segs):
        a = 2 * math.pi * i / segs
        row = []
        for j in range(rsegs):
            b = 2 * math.pi * j / rsegs
            row.append(bm.verts.new(((R + r * math.cos(b)) * math.cos(a),
                                     (R + r * math.cos(b)) * math.sin(a), r * math.sin(b))))
        verts.append(row)
    for i in range(segs):
        for j in range(rsegs):
            bm.faces.new((verts[i][j], verts[(i + 1) % segs][j],
                          verts[(i + 1) % segs][(j + 1) % rsegs], verts[i][(j + 1) % rsegs]))
    return mesh_object(name, bm, material)


def glove(name, material):
    """A work glove lying flat: a rounded slab with four finger bumps and a thumb."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * 0.10, v.co.y * 0.085, v.co.z * 0.026))
    palm = mesh_object(name, bm, material, smooth=True)
    mod = palm.modifiers.new("sub", "SUBSURF")
    mod.levels = mod.render_levels = 2
    for k in range(4):                                             # fingers overlap the palm edge
        f = cylinder(f"{name}_f{k}", 0.0105, 0.072, (0.068, -0.027 + k * 0.018, 0.0), material, 16, parent=palm)
        f.rotation_euler = Euler((0, math.pi / 2, 0))
    t = cylinder(f"{name}_thumb", 0.011, 0.058, (0.005, 0.045, 0.0), material, 16, parent=palm)
    t.rotation_euler = Euler((0, math.pi / 2, 0.9))
    return palm


# ======================================================================================
# the static world
# ======================================================================================
class World:
    def __init__(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = self.sc = bpy.context.scene
        sc.render.engine = "CYCLES"
        sc.cycles.device = "CPU"
        sc.render.resolution_x, sc.render.resolution_y = W, H
        sc.render.resolution_percentage = 100
        sc.render.threads_mode = "FIXED"
        sc.render.threads = 2
        sc.render.use_persistent_data = True
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGB"
        sc.cycles.max_bounces = 4
        sc.cycles.diffuse_bounces = 2
        sc.cycles.glossy_bounces = 2
        sc.cycles.transmission_bounces = 0
        sc.cycles.volume_bounces = 0
        sc.cycles.transparent_max_bounces = 2
        sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False
        sc.cycles.blur_glossy = 1.0
        self.world = bpy.data.worlds.new("world")
        sc.world = self.world
        try:
            self.world.use_nodes = True
        except Exception:
            pass
        self.bg = next(n for n in self.world.node_tree.nodes if n.bl_idname == "ShaderNodeBackground")
        self.objects = {}           # name -> (object, mask id, label)
        self._build_static()
        self._build_fruit_pool()
        self._build_lights()
        self._build_cameras()
        self.mask_mats = {}

    # -------------------------------------------------------------------------- set
    def _reg(self, ob, oid=0, label="background"):
        self.objects[ob.name] = (ob, oid, label)
        for ch in ob.children:
            self.objects[ch.name] = (ch, oid, label)
        return ob

    def _build_static(self):
        belt = mat_plain("belt", (0.018, 0.021, 0.020), rough=0.72, bump_scale=420, bump_str=0.25,
                         var_scale=3.0, var_amt=0.30)
        alu = mat_plain("alu", (0.72, 0.72, 0.74), rough=0.32, metal=1.0)
        steel = mat_plain("steel", (0.11, 0.13, 0.15), rough=0.55, metal=0.3)
        floor = mat_plain("floor", (0.24, 0.23, 0.21), rough=0.9, var_scale=1.2, var_amt=0.25,
                          bump_scale=60, bump_str=0.15)
        table = mat_plain("table", (0.30, 0.30, 0.32), rough=0.45, metal=0.7)
        self._reg(box("belt", (2.6, 0.70, 0.04), (0, 0, BELT_Z - 0.02), belt))
        for s in (-1, 1):
            self._reg(box(f"rail{s}", (2.6, 0.03, 0.06), (0, s * 0.365, BELT_Z + 0.01), alu, 0.004))
            self._reg(box(f"frame{s}", (2.6, 0.02, 0.18), (0, s * 0.37, BELT_Z - 0.11), steel))
        for x in (-1.1, 0.0, 1.1):
            for s in (-1, 1):
                self._reg(box(f"leg{x}{s}", (0.05, 0.05, 0.85), (x, s * 0.33, (BELT_Z + FLOOR_Z) / 2 - 0.1), steel))
        self._reg(box("floor", (12, 12, 0.02), (0, 0, FLOOR_Z - 0.01), floor))
        self._reg(box("wall", (12, 0.05, 4), (0, 3.2, FLOOR_Z + 2), mat_plain("wall", (0.45, 0.46, 0.44), 0.9)))
        # side table near the camera, shelf behind the belt
        self._reg(box("sidetable", (0.6, 0.45, 0.03), (-0.95, -0.72, BELT_Z - 0.015), table))
        self._reg(box("shelf", (2.2, 0.40, 0.03), (0.0, 0.78, BELT_Z + 0.05), table))
        # hazard tape along the near side of the belt frame
        tape = box("tape", (2.6, 0.004, 0.05), (0, -0.382, BELT_Z - 0.05), mat_hazard())
        self._reg(tape, IDS["tape"], "tape")
        # static distractors
        tote_m = mat_plain("tote", (0.80, 0.30, 0.012), rough=0.35, coat=0.2)
        tote = box("tote", (0.34, 0.26, 0.17), (1.02, 0.02, BELT_Z + 0.085), tote_m, 0.01)
        self._reg(tote, IDS["tote"], "tote")
        card_m = mat_plain("cardboard", (0.36, 0.20, 0.075), rough=0.92, var_scale=3.0, var_amt=0.12)
        card = box("cardboard", (0.34, 0.26, 0.22), (-0.80, 0.80, BELT_Z + 0.175), card_m, 0.004)
        self._reg(card, IDS["cardboard"], "cardboard")
        red_m = mat_plain("extinguisher", (0.50, 0.012, 0.012), rough=0.18, coat=0.5)
        black = mat_plain("black", (0.02, 0.02, 0.02), rough=0.5)
        ext = cylinder("extinguisher", 0.075, 0.46, (-0.45, 0.80, BELT_Z + 0.295), red_m)
        cylinder("ext_top", 0.03, 0.08, (0, 0, 0.27), black, parent=ext)
        self._reg(ext, IDS["extinguisher"], "extinguisher")
        crate_m = mat_plain("crate", (0.02, 0.09, 0.38), rough=0.4)
        crate = box("crate", (0.40, 0.30, 0.20), (0.50, 0.80, BELT_Z + 0.165), crate_m, 0.01)
        self._reg(crate, IDS["crate"], "crate")
        # dynamic distractors (hidden unless a scene asks for them)
        glove_m = mat_plain("glove", (0.85, 0.28, 0.02), rough=0.95, sheen=0.4,
                            bump_scale=300, bump_str=0.3)
        self.glove = self._reg(glove("glove", glove_m), IDS["glove"], "glove")
        roll_m = mat_plain("taperoll", (0.55, 0.015, 0.02), rough=0.25, coat=0.3)
        self.taperoll = self._reg(torus("taperoll", 0.034, 0.012, roll_m), IDS["taperoll"], "taperoll")

    def _build_fruit_pool(self, n=6):
        rng = random.Random(7)
        am, om = mat_apple(), mat_orange()
        stem = mat_plain("stem", (0.12, 0.07, 0.03), rough=0.8)
        button = mat_plain("button", (0.10, 0.12, 0.03), rough=0.7)
        self.apples, self.oranges = [], []
        for i in range(n):
            a = apple_mesh(f"apple{i}", rng, am, stem)
            a["R"] = rng.uniform(0.036, 0.042)
            self.apples.append(self._reg(a, 1 + i, "apple"))
            o = orange_mesh(f"orange{i}", rng, om, button)
            o["R"] = rng.uniform(0.037, 0.043)
            self.oranges.append(self._reg(o, 11 + i, "orange"))

    def _build_lights(self):
        def area(name, size, size_y, loc, rot, color, energy):
            ld = bpy.data.lights.new(name, "AREA")
            ld.shape = "RECTANGLE"
            ld.size, ld.size_y = size, size_y
            ld.color, ld.energy = color, energy
            lo = bpy.data.objects.new(name, ld)
            lo.location, lo.rotation_euler = loc, rot
            lo.visible_camera = False
            self.sc.collection.objects.link(lo)
            return lo
        cool = (0.90, 0.95, 1.0)
        self.tubes = [area(f"tube{i}", 1.2, 0.08, (x, y, 1.55), (0, 0, 0), cool, 120)
                      for i, (x, y) in enumerate([(-0.65, -0.05), (0.65, -0.05), (0.0, 0.9)])]
        self.side = area("side", 1.6, 1.0, (1.8, -1.9, 1.0), Euler((math.radians(65), 0, math.radians(40))),
                         (1.0, 0.70, 0.42), 900)
        sd = bpy.data.lights.new("spot", "SPOT")
        sd.spot_size, sd.spot_blend = math.radians(75), 0.6
        sd.color, sd.energy = (1.0, 0.88, 0.75), 160
        sd.shadow_soft_size = 0.08
        self.spot = bpy.data.objects.new("spot", sd)
        self.spot.location = (0.35, -0.25, 1.75)
        self.spot.rotation_euler = Euler((math.radians(10), math.radians(8), 0))
        self.spot.visible_camera = False
        self.sc.collection.objects.link(self.spot)

    def set_light(self, preset):
        """L1 cool overhead tubes, L2 warm side light (long shadows), L3 one dim spotlight."""
        on = dict(L1=(1.0, 0.0, 0.0), L2=(0.35, 1.0, 0.0), L3=(0.0, 0.0, 1.0))[preset]
        for t in self.tubes:
            t.data.energy = 120 * on[0]
            t.hide_render = on[0] == 0
        self.side.data.energy = 900 * on[1]
        self.side.hide_render = on[1] == 0
        self.spot.data.energy = 160 * on[2]
        self.spot.hide_render = on[2] == 0
        amb = dict(L1=((0.80, 0.84, 0.90), 0.10), L2=((0.95, 0.85, 0.72), 0.06), L3=((0.8, 0.8, 0.8), 0.02))[preset]
        self.bg.inputs["Color"].default_value = (*amb[0], 1.0)
        self.bg.inputs["Strength"].default_value = amb[1]
        self.exposure = dict(L1=0.0, L2=0.0, L3=0.4)[preset]

    def _build_cameras(self):
        self.cams = {}
        for key, loc, target, lens, roll in (
                ("A", (0.30, -1.08, 1.15), (0.02, 0.06, 0.0), 30.0, 2.0),
                ("B", (0.55, -1.75, 1.70), (0.05, 0.20, 0.0), 28.0, -1.5)):
            cd = bpy.data.cameras.new(key)
            cd.lens, cd.sensor_width, cd.clip_start = lens, 36.0, 0.05
            co = bpy.data.objects.new("cam" + key, cd)
            self.sc.collection.objects.link(co)
            co.location = loc
            d = Vector(target) - Vector(loc)
            q = d.to_track_quat("-Z", "Y")
            co.rotation_euler = (q @ Euler((0, 0, math.radians(roll))).to_quaternion()).to_euler()
            self.cams[key] = co

    # -------------------------------------------------------------------------- scene
    def hide_dynamic(self):
        for ob in self.apples + self.oranges + [self.glove, self.taperoll]:
            ob.hide_render = True
            for ch in ob.children:
                ch.hide_render = True

    def show(self, ob):
        ob.hide_render = False
        for ch in ob.children:
            ch.hide_render = False

    def place(self, ob, x, y, rot, z=None):
        """Put an object at (x, y) with rotation rot, resting on the belt unless z is given."""
        R = ob.get("R", 1.0)
        ob.scale = (R, R, R)
        ob.rotation_euler = rot
        ob.location = (x, y, 0.0)
        bpy.context.view_layer.update()
        if z is None:
            mw = ob.matrix_world
            zmin = min((mw @ v.co).z for v in ob.data.vertices)
            ob.location.z = BELT_Z - zmin
        else:
            ob.location.z = z
        bpy.context.view_layer.update()

    def footprint(self, ob):
        """Horizontal radius and height of an object as it is placed now."""
        mw = ob.matrix_world
        pts = [mw @ v.co for v in ob.data.vertices]
        c = mw.translation
        r = max(math.hypot(p.x - c.x, p.y - c.y) for p in pts)
        return r, max(p.z for p in pts) - min(p.z for p in pts)

    # -------------------------------------------------------------------------- render
    def render(self, path, cam, samples=40):
        sc = self.sc
        sc.camera = self.cams[cam]
        sc.cycles.samples = samples
        sc.cycles.use_adaptive_sampling = True
        sc.cycles.adaptive_threshold = 0.04
        sc.cycles.use_denoising = True
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
        sc.cycles.filter_width = 1.5
        sc.cycles.max_bounces = 4
        sc.view_settings.view_transform = "Standard"
        try:
            sc.view_settings.look = "None"
        except Exception:
            pass
        sc.view_settings.exposure = self.exposure
        sc.render.dither_intensity = 1.0
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)

    def render_mask(self, path, cam):
        """Every object drawn flat in its id value, no lighting, no anti-aliasing."""
        sc = self.sc
        saved = {}
        black = self.mask_mats.setdefault(0, mat_emit("mask0", 0))
        for name, (ob, oid, label) in self.objects.items():
            if ob.type != "MESH":
                continue
            m = self.mask_mats.get(oid) or self.mask_mats.setdefault(oid, mat_emit(f"mask{oid}", oid))
            saved[name] = [s.material for s in ob.material_slots]
            for s in ob.material_slots:
                s.material = m if oid else black
        strength = self.bg.inputs["Strength"].default_value
        self.bg.inputs["Strength"].default_value = 0.0
        sc.camera = self.cams[cam]
        sc.cycles.samples = 1
        sc.cycles.use_adaptive_sampling = False
        sc.cycles.use_denoising = False
        sc.cycles.filter_width = 0.01
        sc.cycles.max_bounces = 0
        sc.view_settings.view_transform = "Raw"
        sc.view_settings.exposure = 0.0
        sc.render.dither_intensity = 0.0
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        self.bg.inputs["Strength"].default_value = strength
        for name, mats in saved.items():
            ob = self.objects[name][0]
            for s, m in zip(ob.material_slots, mats):
                s.material = m

    def project(self, cam, p, r=0.0):
        """Pixel position of world point p, and the pixel radius of a sphere of radius r there."""
        co = self.cams[cam]
        v = world_to_camera_view(self.sc, co, Vector(p))
        px, py = v.x * W, (1 - v.y) * H
        if r <= 0:
            return px, py, 0.0
        right = co.matrix_world.to_3x3() @ Vector((1, 0, 0))
        v2 = world_to_camera_view(self.sc, co, Vector(p) + right * r)
        return px, py, math.hypot(v2.x * W - px, (1 - v2.y) * H - py)


# ======================================================================================
# layouts
# ======================================================================================
def random_rot(kind, rng):
    if kind == "apple":
        if rng.random() < 0.7:                                           # mostly stem up
            return Euler((rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(0, 6.28)))
        return Euler((rng.uniform(1.2, 1.9), 0, rng.uniform(0, 6.28)))     # on its side
    return Euler((rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(0, 6.28)))


def layout(world, items, mode, rng):
    """items: list of (object, kind). Places them on the belt. Returns the stacked ones."""
    x0, x1, y0, y1 = FRUIT_ZONE
    placed = []                                       # (x, y, r, object)
    stacked = []
    order = list(items)
    rng.shuffle(order)
    pile = order[:rng.randint(6, 8)] if mode == "pile" else []
    p_touch = dict(spread=0.0, touch=0.55, pile=0.0)[mode]
    for ob, kind in order:
        rot = random_rot(kind, rng)
        world.place(ob, 0, 0, rot)
        r, _ = world.footprint(ob)
        in_pile = ob in [p[0] for p in pile]
        ok = False
        for _ in range(800):
            if in_pile and any(q[3] in [p[0] for p in pile] for q in placed):
                base = [q for q in placed if q[3] in [p[0] for p in pile]]
                bx, by, br, _ = base[rng.randrange(len(base))]
                a = rng.uniform(0, 2 * math.pi)
                d = (br + r) * rng.uniform(0.98, 1.02)
                x, y = bx + d * math.cos(a), by + d * math.sin(a)
            elif in_pile:
                x, y = rng.uniform(x0 + 0.15, x1 - 0.15), rng.uniform(y0 + 0.08, y1 - 0.08)
            elif placed and rng.random() < p_touch:
                bx, by, br, _ = placed[rng.randrange(len(placed))]
                a = rng.uniform(0, 2 * math.pi)
                d = (br + r) * rng.uniform(0.98, 1.03)
                x, y = bx + d * math.cos(a), by + d * math.sin(a)
            else:
                x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            if not (x0 < x < x1 and y0 < y < y1):
                continue
            gap = 0.97 if (mode != "spread" or in_pile) else 1.25
            if all(math.hypot(x - px, y - py) >= gap * (pr + r) for px, py, pr, _ in placed):
                ok = True
                break
        if not ok:
            continue
        world.place(ob, x, y, rot)
        placed.append((x, y, r, ob))
    # stack 1-2 fruit on top of the pile: rest in the hollow between three touching ones
    if mode == "pile":
        base = [q for q in placed if q[3] in [p[0] for p in pile]]
        spares = [(ob, k) for ob, k in order if all(ob is not q[3] for q in placed)]
        movable = [q for q in placed if q[3] not in [p[0] for p in pile]]
        tops = spares + [(q[3], "") for q in movable[:2 - len(spares)]] if len(spares) < 2 else spares[:2]
        for ob, _ in tops[:2]:
            best = None
            for i in range(len(base)):
                for j in range(i + 1, len(base)):
                    for k in range(j + 1, len(base)):
                        tri = (base[i], base[j], base[k])
                        cx = sum(t[0] for t in tri) / 3
                        cy = sum(t[1] for t in tri) / 3
                        spread_ = max(math.hypot(t[0] - cx, t[1] - cy) for t in tri)
                        if spread_ < 0.07 and (best is None or spread_ < best[0]):
                            best = (spread_, cx, cy, tri)
            if best is None:
                break
            _, cx, cy, tri = best
            r_t = ob.get("R", 0.04)
            z = max(BELT_Z + t[3].get("R", 0.04) * 0.9 +
                    math.sqrt(max(0.0, (t[3].get("R", 0.04) + r_t) ** 2 - math.hypot(t[0] - cx, t[1] - cy) ** 2))
                    for t in tri)
            world.place(ob, cx, cy, random_rot("orange", rng), z=z)
            placed = [q for q in placed if q[3] is not ob]
            stacked.append(ob)
            base = [b for b in base if b not in tri[:1]]
    return [q[3] for q in placed] + stacked, stacked


def place_distractors(world, placed_objs, rng):
    x0, x1, y0, y1 = FRUIT_ZONE
    taken = []
    for ob in placed_objs:
        r, _ = world.footprint(ob)
        taken.append((ob.location.x, ob.location.y, r))
    out = []
    for ob, r in ((world.glove, 0.11), (world.taperoll, 0.05)):
        for _ in range(800):
            x, y = rng.uniform(x0 + 0.05, x1 - 0.05), rng.uniform(y0 + 0.02, y1 - 0.02)
            if all(math.hypot(x - px, y - py) > 1.05 * (r + pr) for px, py, pr in taken):
                world.show(ob)
                world.place(ob, x, y, Euler((0, 0, rng.uniform(0, 6.28))))
                taken.append((x, y, r))
                out.append(ob)
                break
    return out


# ======================================================================================
# one scene
# ======================================================================================
def build_scene(world, spec):
    rng = random.Random(spec["seed"])
    world.hide_dynamic()
    world.set_light(spec["light"])
    if spec["kind"] == "empty":
        return []
    if spec["kind"] == "reference":
        a, o = world.apples[5], world.oranges[5]
        for ob in (a, o):
            world.show(ob)
            ob["yellowness"] = 0.30
            ob["tone"] = 0.40
        world.place(a, -0.12, 0.0, Euler((0.15, 0.1, 0.7)))
        world.place(o, 0.14, 0.02, Euler((0.4, 1.1, 0.2)))
        return [a, o]
    na, no = rng.choice((4, 5)), rng.choice((4, 5))
    items = [(ob, "apple") for ob in world.apples[:na]] + [(ob, "orange") for ob in world.oranges[:no]]
    for ob, kind in items:
        world.show(ob)
        ob["yellowness"] = min(1.0, max(0.0, rng.gauss(0.30, 0.18)))
        ob["tone"] = rng.uniform(0.10, 0.60)
    placed, stacked = layout(world, items, spec["layout"], rng)
    for ob, kind in items:                          # anything that did not fit is hidden
        if ob not in placed:
            ob.hide_render = True
            for ch in ob.children:
                ch.hide_render = True
    extra = place_distractors(world, placed, rng) if spec["distractors"] else []
    for ob in stacked:
        ob["stacked"] = 1
    return placed + extra


def ground_truth(world, spec, shown):
    objs = []
    for ob in shown:
        _, oid, label = world.objects[ob.name]
        c = ob.matrix_world.translation
        r = ob.get("R", 0.04) if label in ("apple", "orange") else world.footprint(ob)[0]
        px, py, pr = world.project(spec["cam"], c, r)
        objs.append(dict(id=oid, label=label, world=[round(c.x, 4), round(c.y, 4), round(c.z, 4)],
                         radius_m=round(r, 4), px=round(px, 1), py=round(py, 1), pr=round(pr, 1),
                         stacked=bool(ob.get("stacked", 0))))
    return objs


def plan(kind):
    jobs = []
    if kind == "test":
        return [dict(name="A_ref", kind="reference", cam="A", light="L1", seed=0),
                dict(name="A_touch_L1_s0", kind="scene", cam="A", light="L1", layout="touch", seed=11, distractors=True)]
    for cam, seeds in (("A", 4), ("B", 2)):
        jobs.append(dict(name=f"{cam}_ref", kind="reference", cam=cam, light="L1", seed=0))
        lights = ("L1", "L2", "L3") if cam == "A" else ("L1", "L2")
        for light in lights:
            jobs.append(dict(name=f"{cam}_empty_{light}", kind="empty", cam=cam, light=light, seed=0))
        for lay in ("spread", "touch", "pile"):
            for light in lights:
                for s in range(seeds):
                    jobs.append(dict(name=f"{cam}_{lay}_{light}_s{s}", kind="scene", cam=cam, light=light,
                                     layout=lay, seed=1000 * (cam == "B") + 100 * s + 10 * lights.index(light)
                                     + ("spread", "touch", "pile").index(lay),
                                     distractors=(s % 2 == 1)))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="renders")
    ap.add_argument("--plan", default="test", choices=("test", "full"))
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--only", default=None, help="comma-separated job names")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    world = World()
    jobs = plan(args.plan)
    if args.only:
        keep = set(args.only.split(","))
        jobs = [j for j in jobs if j["name"] in keep]
    for i, spec in enumerate(jobs):
        t = time.time()
        if os.path.exists(os.path.join(args.out, spec["name"] + ".json")):
            continue
        shown = build_scene(world, spec)
        img = os.path.abspath(os.path.join(args.out, spec["name"] + ".png"))
        world.render(img, spec["cam"], args.samples)
        info = dict(spec=spec, objects=ground_truth(world, spec, shown) if shown else [])
        if shown:
            world.render_mask(os.path.abspath(os.path.join(args.out, spec["name"] + "_mask.png")), spec["cam"])
        with open(os.path.join(args.out, spec["name"] + ".json"), "w") as f:
            json.dump(info, f, indent=1)
        print(f"[{i + 1}/{len(jobs)}] {spec['name']}  {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
