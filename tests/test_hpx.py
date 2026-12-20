"""HEALPix level-8 nested index of a position (used to keep F1 grid centres out of
held-out cells)."""
import numpy as np
import pytest

from lastlightout import hpx

SHIFT = 2**43
NS = 256


def test_constants():
    assert hpx.N_PIX_L8 == 786432
    assert hpx.CELL_AREA_DEG2_L8 == pytest.approx(0.0524558, rel=1e-5)


def test_pole_corners():
    # nested scheme: in each base face, pixel 0 is the south corner and nside^2-1 the
    # north corner; faces 0-3 touch the north pole, 8-11 the south pole
    for face, ra in enumerate([45.0, 135.0, 225.0, 315.0]):
        assert hpx.ang2pix_nest_numpy(NS, ra, 89.999)[0] == face * NS * NS + NS * NS - 1
        assert hpx.ang2pix_nest_numpy(NS, ra, -89.999)[0] == (face + 8) * NS * NS
    assert hpx.ang2pix_nest_numpy(1, [45, 0.1, 45], [60, 0.1, -60]).tolist() == [0, 4, 8]


def test_round_trip_all_level8_pixels():
    pix = np.arange(hpx.N_PIX_L8)
    ra, dec = hpx.pix2ang_nest_numpy(NS, pix)
    assert np.array_equal(hpx.ang2pix_nest_numpy(NS, ra, dec), pix)


def _sep_deg(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def test_random_points_lie_near_their_pixel_centre():
    rng = np.random.default_rng(3)
    ra = rng.uniform(0, 360, 200_000)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, 200_000)))
    p = hpx.ang2pix_nest_numpy(NS, ra, dec)
    cr, cd = hpx.pix2ang_nest_numpy(NS, p)
    assert _sep_deg(ra, dec, cr, cd).max() < 0.25          # level-8 pixels: ~0.23 deg wide
    # equal-area pixels: counts per base face close to 1/12
    share = np.bincount(p // (NS * NS), minlength=12) / p.size
    assert np.abs(share - 1 / 12).max() < 0.004


@pytest.mark.parametrize("sid, ra, dec", [
    # Gaia DR3 source_id and position (epoch 2016.0) of two high-proper-motion stars
    (4472832130942575872, 269.44850, 4.73942),     # Barnard's star
    (5853498713190525696, 217.39232, -62.67618),   # Proxima Centauri
])
def test_matches_gaia_source_id(sid, ra, dec):
    assert hpx.ang2pix_nest_numpy(NS, ra, dec)[0] == sid // SHIFT


def test_matches_astropy_healpix_when_installed():
    ahp = pytest.importorskip("astropy_healpix", reason="astropy_healpix not installed")
    import astropy.units as u
    rng = np.random.default_rng(4)
    ra = rng.uniform(0, 360, 50_000)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, 50_000)))
    ref = ahp.lonlat_to_healpix(ra * u.deg, dec * u.deg, NS, order="nested")
    assert np.array_equal(hpx.ang2pix_nest_numpy(NS, ra, dec), np.asarray(ref))


def _unit(lon_deg, lat_deg):
    lo, la = np.radians(lon_deg), np.radians(lat_deg)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def test_points_just_inside_pixel_corners():
    # Known geometry from astropy_healpix: the four corners of each pixel. A point moved
    # from a corner 0.1 % of the way toward the pixel centre lies inside that pixel, so
    # both the numpy port and cell8_of_radec must return the pixel itself. Pixels: all
    # 12 base-face corners at level 8 plus a random sample, including polar caps.
    ahp = pytest.importorskip("astropy_healpix", reason="astropy_healpix not installed")
    import astropy.units as u
    rng = np.random.default_rng(5)
    faces = np.arange(12) * NS * NS
    pix = np.unique(np.r_[faces, faces + NS * NS - 1, faces + _nest(NS - 1, 0), faces + _nest(0, NS - 1),
                          rng.integers(0, hpx.N_PIX_L8, 3000)])
    blon, blat = ahp.boundaries_lonlat(pix, 1, NS, order="nested")       # (n, 4) corners
    clon, clat = ahp.healpix_to_lonlat(pix, NS, order="nested")          # centres
    corner = _unit(blon.to_value(u.deg), blat.to_value(u.deg))
    centre = _unit(clon.to_value(u.deg), clat.to_value(u.deg))[:, None, :]
    p = corner + 1e-3 * (centre - corner)
    p /= np.linalg.norm(p, axis=-1, keepdims=True)
    ra = np.degrees(np.arctan2(p[..., 1], p[..., 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(p[..., 2], -1, 1)))
    want = np.repeat(pix[:, None], 4, axis=1)
    assert np.array_equal(hpx.ang2pix_nest_numpy(NS, ra.ravel(), dec.ravel()).reshape(want.shape), want)
    assert np.array_equal(hpx.cell8_of_radec(ra.ravel(), dec.ravel()).reshape(want.shape), want)


def _nest(ix, iy):
    """Nested index within a face: bits of ix at even, bits of iy at odd positions."""
    out = 0
    for i in range(16):
        out |= ((ix >> i) & 1) << (2 * i) | ((iy >> i) & 1) << (2 * i + 1)
    return out


def test_known_level8_values():
    # Hand-derived (nside 256, nested), for both the numpy port and cell8_of_radec:
    # the north pole is the north corner of faces 0-3 (ix = iy = nside-1, index
    # nside^2 - 1); the south pole the south corner of faces 8-11 (index 0).
    # (ra 0, dec 0) is the centre of face 4, where ix = iy = nside/2 meet; a point just
    # north-east of it has ix = iy = nside/2.
    cases = [(45.0, 89.99, 0 * NS * NS + NS * NS - 1), (135.0, 89.99, 1 * NS * NS + NS * NS - 1),
             (225.0, -89.99, 10 * NS * NS), (315.0, -89.99, 11 * NS * NS),
             (0.01, 0.01, 4 * NS * NS + _nest(NS // 2, NS // 2))]
    for ra, dec, want in cases:
        assert hpx.ang2pix_nest_numpy(NS, ra, dec)[0] == want
        assert hpx.cell8_of_radec(ra, dec) == want


def test_cell8_of_radec_scalar_and_array():
    assert isinstance(hpx.cell8_of_radec(10.0, 20.0), int)
    a = hpx.cell8_of_radec(np.array([10.0, 200.0]), np.array([20.0, -45.0]))
    assert a.tolist() == hpx.ang2pix_nest_numpy(NS, [10.0, 200.0], [20.0, -45.0]).tolist()
    with pytest.raises(ValueError):
        hpx.ang2pix_nest_numpy(NS, 0.0, 91.0)
