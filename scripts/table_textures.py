"""Table textures for the tidy layouts' `visual` block.

A layout may name a texture in ``visual.materials.table_texture``; the environment and the
capture script then lay a textured quad over the table top. The quad is visual only: no
collision, no physics material, and the table keeps its own material underneath. The
textures are CC0 scans from Poly Haven; see ``assets/textures/SOURCES.json``.
"""
from pathlib import Path

from pxr import Gf, Sdf, UsdGeom, UsdShade

ROOT = Path(__file__).resolve().parents[1]
TEXTURE_DIR = ROOT / "assets" / "textures"
PATH = "/World/TableTextureV2"
LIFT = 0.0015          # the quad floats this far above the table top


def available():
    """Names a layout may put in ``table_texture``."""
    return sorted(p.name[:-len("_diff_1k.jpg")] for p in TEXTURE_DIR.glob("*_diff_1k.jpg"))


def apply_table_texture(stage, name, tile=0.8):
    """Lay a textured quad over the table top; ``tile`` is the texture's size in metres."""
    diffuse = TEXTURE_DIR / f"{name}_diff_1k.jpg"
    if not diffuse.is_file():
        raise FileNotFoundError(f"unknown table texture {name!r}; have {available()}")
    rough = TEXTURE_DIR / f"{name}_rough_1k.jpg"
    table = stage.GetPrimAtPath("/World/TableTop")
    if not table:
        raise RuntimeError("the scene has no /World/TableTop")
    box = UsdGeom.BBoxCache(0, ["default", "render", "proxy", "guide"]).ComputeWorldBound(table)
    lo, hi = box.ComputeAlignedRange().GetMin(), box.ComputeAlignedRange().GetMax()
    x0, x1, y0, y1, z = float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), float(hi[2]) + LIFT
    mesh = UsdGeom.Mesh.Define(stage, PATH)
    mesh.CreatePointsAttr([Gf.Vec3f(x0, y0, z), Gf.Vec3f(x1, y0, z), Gf.Vec3f(x1, y1, z), Gf.Vec3f(x0, y1, z)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                 UsdGeom.Tokens.faceVarying)
    uv.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f((x1 - x0) / tile, 0.0),
            Gf.Vec2f((x1 - x0) / tile, (y1 - y0) / tile), Gf.Vec2f(0.0, (y1 - y0) / tile)])
    material = UsdShade.Material.Define(stage, f"{PATH}/Material")
    shader = UsdShade.Shader.Define(stage, f"{PATH}/Material/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, f"{PATH}/Material/UVReader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture = UsdShade.Shader.Define(stage, f"{PATH}/Material/Diffuse")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(diffuse))
    # The quad tiles the texture, and outside 0..1 a UsdUVTexture that leaves the wrap mode to
    # the file's metadata comes back black: half the table then renders unlit.
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        texture.ConnectableAPI(), "rgb")
    if rough.is_file():
        roughness = UsdShade.Shader.Define(stage, f"{PATH}/Material/Roughness")
        roughness.CreateIdAttr("UsdUVTexture")
        roughness.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(rough))
        roughness.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        roughness.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        roughness.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
            roughness.ConnectableAPI(), "r")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return str(diffuse)
