"""Tests for the network-detail levels (230 kV backbone, 138 kV, 69 kV).  Run:  python tests/test_detail_levels.py
No optimisation here (a 138 kV study takes about 5 minutes); these check what makes the finer cases trustworthy:
same demand, generators and ties at every level, the backbone nodes all still present, new large loads on the same buses at every
level, bundled weather attached to every node, and the website's selector wired to the right cases."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "web"))
import numpy as np

import case_loader as CL
import demand as D
import weather_data as WD

LEVELS = {"230": "serc_reduced_case.json.gz", "138": "serc_138_case.json.gz", "69": "serc_69_case.json.gz"}
CASES = {k: CL.load_case(os.path.join(ROOT, "data", f)) for k, f in LEVELS.items()}


def test_more_detail_means_more_nodes_and_lines_and_the_same_system():
    n = {k: len(c["nodes"]) for k, c in CASES.items()}
    assert n["230"] < n["138"] < n["69"] and n["230"] == 2044
    assert all(len(CASES[a]["lines"]) < len(CASES[b]["lines"]) for a, b in (("230", "138"), ("138", "69")))
    base = [c["load_mw"].sum() for c in CASES.values()]
    assert max(base) - min(base) < 1.0                                        # demand is folded in, never lost
    assert len({len(c["ties"]) for c in CASES.values()}) == 1                 # the same 181 interconnection ports
    assert len({round(float(c["ties"].rating_mw.sum())) for c in CASES.values()}) == 1
    gen = [c["gens"].pmax.sum() for c in CASES.values()]
    assert max(gen) - min(gen) < 1.0


def test_every_backbone_bus_is_still_a_node_at_finer_detail():
    bb = set(CASES["230"]["nodes"].bus)
    for k in ("138", "69"):
        assert bb <= set(CASES[k]["nodes"].bus)
        assert CASES[k]["nodes"].has_coord.mean() > 0.99                      # real coordinates for (nearly) every bus


def test_new_large_loads_land_on_the_same_buses_in_the_same_amounts_at_every_level():
    placed = {}
    for k, c in CASES.items():
        big = D.build_load_scenario(c, 2035).large_mw.to_numpy()
        placed[k] = {int(b): round(float(m), 6) for b, m in zip(c["nodes"].bus.to_numpy()[big > 0], big[big > 0])}
    assert placed["230"] == placed["138"] == placed["69"] and len(placed["230"]) == 120
    assert abs(sum(placed["230"].values()) - 34500.0) < 1.0


def test_bundled_weather_attaches_to_every_node_at_every_level():
    for k, c in CASES.items():
        src = WD.BundleSource("serc", c)
        assert len(src.cells["cell"]) == len(c["nodes"]) and src.cells["cell"].min() >= 0
        if k == "230":
            assert src.nearest_cell_nodes == 0                                # backbone: unchanged, every node has its own cell
        else:
            assert 0 < src.nearest_cell_nodes < 0.05 * len(c["nodes"])        # a few percent borrow the nearest bundled cell


def test_website_selector_is_wired_to_the_right_cases():
    import server as SV
    m = SV.meta("serc")
    assert [c["name"] for c in m["cases"]] == ["memphis", "serc"]            # the variants are not separate entries in the Case list
    assert [d["name"] for d in m["detail_levels"]] == ["serc", "serc_138", "serc_69"] and not m["fast_only"] and not m["view_only"]
    m138, m69 = SV.meta("serc_138"), SV.meta("serc_69")
    assert m138["family"] == m69["family"] == "serc" and m138["fast_only"] and not m138["view_only"] and m69["view_only"]
    assert len(m138["nodes"]) == 11664 and len(m69["nodes"]) == 26631 and m138["weather"]["available"] and m69["weather"]["available"]
    assert SV.meta("memphis")["detail_levels"] == []
    try:
        SV.run({"case": "serc_69", "year": 2035})
    except SV.RunRefused as exc:
        assert "69 kV" in str(exc)
    else:
        raise AssertionError("a 69 kV run should be refused unless ALLOW_FULL_DETAIL_RUNS=1")


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("PASS", k)
