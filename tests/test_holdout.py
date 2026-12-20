import hashlib

import numpy as np
import pytest

from lastlightout.holdout import SALT, cell8, cell_is_held_out, is_held_out

# Digests computed outside Python (Git-Bash: printf '<SALT>:<cell>' | sha256sum).
DIGESTS = {
    0: "de7ea5e5109ca6678687071f82c4f15051a9975e29782e9c29a59dc120733eb7",
    1: "c1a0a53d2bc7b98cca89ca7e50c310cdbf2c3403cb42f76dbd86f949732e1f33",
    2: "384f4f7645c0d6394ad6d8bc266de8b0db442222c4483bf4408cd37808d4137d",
    3: "f980042ea0e4f700eddee0be50d3b736c8f7b262628eed18630b6e15f3b388c8",
    4: "7057c0f1ade9585923657a62f89bd7be7617ad91711bb1135946c7527e956362",
    5: "f88f6fd6622da9140c3900298e2ee39f219df833407e2179fe04e74c55e1cd2f",
    6: "67d8aea8121a7d9a214a8c31242cec283d5f0f3c80a002872cb06e26765c9c82",
    7: "9913ee7a6a04d2a186eaf7169beca196706049079c5ebcd5dd753842ac193b53",
    8: "d06f7a2a45f60a40fa793c1bbecd6b3651acbdc22b501d3d199998721c18c300",
    9: "ec785814927607e3b0fe944cc4413d6751d325bc5f1fb5a356568d0d277d3794",
    10: "64966936f861b18ee6ee199373a240e750f5eb05e0d0b654ecdbff1eeb6d9243",
    12345: "e55e3facddebf97cfbad25cc6801cca6e08601cad916640e06336ccb88c29ed2",
    786431: "dd974ab776da6d373885e27e6607e723289684c95a2873e6d330d2797c11a49c",
}
# Residues mod 5 computed by hand as the hex digit sum mod 5 (16 = 1 mod 5).
HAND_RESIDUE = {0: 3, 1: 2, 2: 1, 3: 1, 4: 1, 5: 2, 6: 1, 7: 0, 8: 1, 9: 1, 10: 0,
                12345: 2, 786431: 4}
SHIFT = 2**43


def test_salt_is_plan_value():
    assert SALT == "a3f4d71c83d99db44562e86752711e9e"


@pytest.mark.parametrize("cell", sorted(DIGESTS))
def test_digest_and_residue(cell):
    assert hashlib.sha256(f"{SALT}:{cell}".encode()).hexdigest() == DIGESTS[cell]
    digit_sum = sum(int(c, 16) for c in DIGESTS[cell]) % 5
    assert digit_sum == HAND_RESIDUE[cell]
    assert cell_is_held_out(cell) == (HAND_RESIDUE[cell] == 0)


def test_cell8_and_source_ids():
    assert cell8(0) == 0
    assert cell8(SHIFT - 1) == 0
    assert cell8(SHIFT) == 1
    assert cell8(7 * SHIFT) == 7
    # held-out cells among the hand cases: 7 and 10
    assert is_held_out(7 * SHIFT) and is_held_out(8 * SHIFT - 1) and is_held_out(10 * SHIFT + 12345)
    assert not is_held_out(8 * SHIFT) and not is_held_out(0) and not is_held_out(6 * SHIFT + 5)
    assert not is_held_out(786431 * SHIFT + (SHIFT - 1))


def test_vectorised_matches_scalar():
    ids = np.array([0, 7 * SHIFT, 8 * SHIFT - 1, 8 * SHIFT, 10 * SHIFT, 12345 * SHIFT + 99], dtype=np.int64)
    v = is_held_out(ids)
    assert v.dtype == bool
    assert v.tolist() == [is_held_out(int(i)) for i in ids] == [False, True, True, False, True, False]
    assert is_held_out(np.array([], dtype=np.int64)).shape == (0,)
    assert np.array_equal(cell8(ids), ids // SHIFT)


def test_share_about_20_percent_on_random_ids():
    rng = np.random.default_rng(1)
    ids = rng.integers(0, 786432 * SHIFT, size=200_000, dtype=np.int64)
    share = is_held_out(ids).mean()
    # cells drawn: ~159k distinct, binomial sd ~0.001
    assert abs(share - 0.20) < 0.006


def test_share_over_all_cells():
    flags = np.array([cell_is_held_out(c) for c in range(0, 786432, 7)])
    assert abs(flags.mean() - 0.20) < 0.005


def test_invalid_ids_rejected():
    with pytest.raises(ValueError):
        cell8(-1)
    with pytest.raises(ValueError):
        is_held_out(786432 * SHIFT)
    with pytest.raises(TypeError):
        is_held_out(np.array([1.5]))
