"""Versioned, continuous island geometry with non-radial coastal layouts.

All randomness is sampled into a grid-independent descriptor. Evaluating that
descriptor at a finer grid reveals real structure rather than interpolating a
64-node terrain. The known zero water plane labels sea and closed lake basins;
this generator does not claim hydraulic erosion or multi-level lake physics.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

GEOMETRY_RECIPE = "islands_v2"
LAYOUTS = ("asymmetric", "deep_bay", "peninsula", "fjord", "double_bay", "isthmus")
RELIEF_FAMILIES = ("island", "lake_cliffs", "ridges", "canyon", "plateau")


def _sigmoid(x):
    return 1. / (1. + np.exp(-np.clip(x, -50., 50.)))


def _ellipse(x, z, cx, cz, rx, rz):
    """Positive approximate signed distance inside an ellipse."""
    return (1. - np.sqrt(((x-cx)/rx)**2 + ((z-cz)/rz)**2)) * min(rx, rz)


def _capsule(x, z, a, b, radius):
    dx, dz = b[0]-a[0], b[1]-a[1]
    t = np.clip(((x-a[0])*dx + (z-a[1])*dz)/(dx*dx+dz*dz), 0., 1.)
    return radius - np.hypot(x-a[0]-t*dx, z-a[1]-t*dz)


def _waves(x, z, waves):
    # Fixed coefficients, no grid-dependent min/max/std normalization.
    value = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(z)), dtype=np.float64)
    for frequency, angle, phase, amplitude in waves:
        coordinate = x * math.cos(angle) + z * math.sin(angle)
        value += amplitude * np.sin(math.pi * frequency * coordinate + phase)
    return value


def _local_coordinates(descriptor, x, z):
    angle = descriptor["rotation_rad"]
    xx, zz = x-descriptor["offset"][0], z-descriptor["offset"][1]
    return (xx*math.cos(angle)+zz*math.sin(angle),
            -xx*math.sin(angle)+zz*math.cos(angle))


def coast_signed_distance(descriptor, x, z):
    """Continuous coastline before inland basins; positive values denote land."""
    u, v = _local_coordinates(descriptor, np.asarray(x), np.asarray(z))
    layout = descriptor["layout"]
    if layout == "asymmetric":
        coast = np.maximum(_ellipse(u, v, -.19, .09, .43, .65),
                           _ellipse(u, v, .23, -.02, .43, .43))
        coast = np.minimum(coast, -_ellipse(u, v, .43, .30, .24, .24))
    elif layout == "deep_bay":
        coast = _ellipse(u, v, -.04, .05, .70, .72)
        # The notch extends beyond the southern shoreline, remaining an open
        # bay instead of accidentally generating an enclosed inland lake.
        coast = np.minimum(coast, -_ellipse(u, v, .21, -.43, .34, .55))
    elif layout == "peninsula":
        coast = _ellipse(u, v, -.18, .13, .49, .56)
        coast = np.maximum(coast, _capsule(u, v, (.10, .23), (.43, -.13), .115))
        coast = np.maximum(coast, _capsule(u, v, (.43, -.13), (.49, -.65), .085))
    elif layout == "fjord":
        coast = _ellipse(u, v, -.02, .05, .70, .72)
        channel = _capsule(u, v, (.23, -.90), (.08, -.36), .125)
        channel = np.maximum(channel, _capsule(u, v, (.08, -.36), (-.08, .02), .10))
        channel = np.maximum(channel, _capsule(u, v, (-.08, .02), (.03, .25), .085))
        coast = np.minimum(coast, -channel)
    elif layout == "double_bay":
        coast = _ellipse(u, v, 0., .04, .72, .70)
        coast = np.minimum(coast, -_ellipse(u, v, .56, -.30, .35, .34))
        coast = np.minimum(coast, -_ellipse(u, v, -.53, .29, .32, .35))
    elif layout == "isthmus":
        coast = np.maximum(_ellipse(u, v, -.24, .28, .40, .41),
                           _ellipse(u, v, .25, -.30, .36, .40))
        coast = np.maximum(coast, _capsule(u, v, (-.22, .24), (.23, -.26), .095))
    else:
        raise ValueError(f"Unknown coastline layout: {layout!r}")
    coast += _waves(u, v, descriptor["coast_waves"])
    # All land remains inside the map even after rotating an elongated shape.
    return np.minimum(coast, .94 - np.maximum(np.abs(x), np.abs(z)))


def island_descriptor(*, seed=42, family="island", layout=None):
    """Return serializable world-shape parameters independent of output size."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if family not in RELIEF_FAMILIES:
        raise ValueError(f"family must be one of {RELIEF_FAMILIES}")
    layout = LAYOUTS[seed % len(LAYOUTS)] if layout is None else layout
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    rng = np.random.default_rng(seed)

    def waves(frequencies, amplitudes):
        return [[float(f), float(rng.uniform(-math.pi, math.pi)),
                 float(rng.uniform(-math.pi, math.pi)), float(a)]
                for f, a in zip(frequencies, amplitudes)]

    descriptor = {
        "recipe": GEOMETRY_RECIPE, "seed": seed, "family": family, "layout": layout,
        "rotation_rad": float(rng.uniform(-math.pi, math.pi)),
        "offset": rng.uniform(-.055, .055, 2).tolist(),
        "coast_waves": waves((3., 7., 13.), (.020, .010, .005)),
        "relief_waves": waves((2., 4., 9., 18., 37., 61.),
                               (.020, .012, .006, .003, .0015, .0007)),
        "hills": [[float(rng.uniform(-.45, .45)), float(rng.uniform(-.42, .45)),
                   float(rng.uniform(.10, .27)), float(rng.uniform(.025, .10))]
                  for _ in range(5)],
        "relief_scale": float(rng.uniform(.80, 1.20)),
        "ridge_angle": float(rng.uniform(-math.pi, math.pi)),
        "plateau_center": rng.uniform(-.22, .22, 2).tolist(),
        "plateau_radius": float(rng.uniform(.30, .48)),
        "canyon_phase": float(rng.uniform(-math.pi, math.pi)),
        "canyon_width": float(rng.uniform(.035, .070)),
    }
    # Pick a lake centre on a fixed planning grid, never the requested output
    # grid. This preserves all descriptors across 64/128/256 evaluations.
    x, z = np.meshgrid(np.linspace(-1., 1., 65), np.linspace(1., -1., 65))
    signed = coast_signed_distance(descriptor, x, z)
    candidates = np.argwhere(signed > .17)
    if not len(candidates):
        candidates = np.array([np.unravel_index(np.argmax(signed), signed.shape)])
    row, col = candidates[int(rng.integers(len(candidates)))]
    descriptor["lake_center"] = [float(x[row, col]), float(z[row, col])]
    descriptor["lake_radius"] = float(min(rng.uniform(.085, .145), signed[row, col] * .68))
    descriptor["lake_aspect"] = float(rng.uniform(.78, 1.2))
    return descriptor


def descriptor_sha256(descriptor):
    return hashlib.sha256(json.dumps(descriptor, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def height_from_descriptor(descriptor, size=256, *, extent_m=1024.):
    """Sample metre heights on a node-centred grid; row zero is north."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 8:
        raise ValueError("size must be an integer >=8")
    if not np.isfinite(extent_m) or extent_m <= 0:
        raise ValueError("extent_m must be positive")
    if descriptor.get("recipe") != GEOMETRY_RECIPE:
        raise ValueError("Unknown continuous island recipe")
    x, z = np.meshgrid(np.linspace(-1., 1., size), np.linspace(1., -1., size))
    u, v = _local_coordinates(descriptor, x, z)
    coast = coast_signed_distance(descriptor, x, z)
    detail = _waves(u, v, descriptor["relief_waves"])
    base = np.full_like(x, .028)
    for cx, cz, radius, amplitude in descriptor["hills"]:
        base += amplitude * np.exp(-((u-cx)**2+(v-cz)**2)/(2*radius**2))
    family = descriptor["family"]
    angle = descriptor["ridge_angle"]
    across, along = u*math.cos(angle)+v*math.sin(angle), -u*math.sin(angle)+v*math.cos(angle)
    if family == "ridges":
        ridge = across-.07*np.sin(7*along+descriptor["canyon_phase"])
        base += .095*np.exp(-(ridge/.12)**2) * (.65+.35*np.cos(12*along)**2)
        base += .055*np.exp(-((ridge+.28)/.09)**2)
        base += detail
    elif family == "plateau":
        cx, cz = descriptor["plateau_center"]
        plateau = _sigmoid((descriptor["plateau_radius"]-np.hypot(u-cx, v-cz))/.018)
        base = .028 + .125*plateau + detail*(1-plateau) + .025*detail*plateau
    elif family == "canyon":
        channel = across - .09*np.sin(6*along+descriptor["canyon_phase"])
        valley = np.exp(-(channel/descriptor["canyon_width"])**4)
        base = .105 + .025*np.cos(3*along) - .095*valley + .40*detail
    else:
        base += detail
    base = np.maximum(base * descriptor["relief_scale"], .006)
    inland = np.tanh(np.maximum(coast, 0.)/.065)
    height = np.where(coast > 0., base * inland, .04*np.tanh(coast/.11))
    if family == "lake_cliffs":
        cx, cz = descriptor["lake_center"]
        radius = descriptor["lake_radius"]
        aspect = descriptor["lake_aspect"]
        lake_r = np.hypot((x-cx)/aspect, (z-cz)*aspect)/radius
        basin = _sigmoid((1.-lake_r)/.055)
        ring = _sigmoid((lake_r-1.08)/.10)*_sigmoid((1.85-lake_r)/.12)
        # An open approach and steep opposite rim; their orientation varies
        # with the island's descriptor instead of always facing world north.
        wall_side = _sigmoid(((z-cz)*math.cos(angle)+(x-cx)*math.sin(angle)+.025)/.035)
        height += .105*ring*wall_side*inland
        height = height*(1-basin)-.010*basin
    return np.ascontiguousarray(height*float(extent_m), dtype=np.float32)


def island_heightmap(size=256, *, seed=42, extent_m=1024., family="island", layout=None):
    return height_from_descriptor(island_descriptor(seed=seed, family=family, layout=layout),
                                  size, extent_m=extent_m)


def plot_island_gallery(*, size=128, seed=42, extent_m=1024., output_path=None):
    """Cheap geometry-only preview before the more expensive RGB rendering."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    values = []
    for index, (layout, ax) in enumerate(zip(LAYOUTS, axes.flat)):
        family = RELIEF_FAMILIES[index % len(RELIEF_FAMILIES)]
        height = island_heightmap(size, seed=seed+index, extent_m=extent_m,
                                  family=family, layout=layout)
        values.append(height)
        ax.set_title(f"{layout} / {family}", fontsize=10)
        ax.set_xlabel("X, м")
        ax.set_ylabel("Z, м")
    minimum, maximum = min(float(h.min()) for h in values), max(float(h.max()) for h in values)
    for ax, height in zip(axes.flat, values):
        im = ax.imshow(height, cmap="terrain", vmin=minimum, vmax=maximum,
                       extent=(-extent_m/2, extent_m/2, -extent_m/2, extent_m/2))
        ax.contour(np.linspace(-extent_m/2, extent_m/2, size),
                   np.linspace(extent_m/2, -extent_m/2, size), height,
                   levels=[0.], colors="#183b56", linewidths=.65)
    fig.colorbar(im, ax=axes, label="Высота, м", shrink=.8)
    fig.suptitle("islands_v2: геометрия до рендера обучающих изображений")
    if output_path is not None:
        fig.savefig(output_path, dpi=140)
    return fig
