"""Topologia e sicurezza delle fasi, verificate sul file di rete generato da SUMO."""

import xml.etree.ElementTree as ET

import pytest
import sumolib

from env.config import ROOT, load_config
from env.network import PHASE_NAMES, GridTopology, build_network, green_state, yellow_state


@pytest.mark.parametrize("rows,cols", [(1, 1), (2, 2), (4, 4)])
def test_routes_connect_every_boundary_pair(rows, cols):
    topology = GridTopology(rows, cols)
    n = len(topology.boundary_nodes)
    assert n == 2 * (rows + cols)
    assert len(topology.routes) == n * (n - 1)
    for (origin, destination), paths in topology.routes.items():
        for path in paths:
            assert path[0].startswith(f"{origin}_") and path[-1].endswith(f"_{destination}")
            assert all(
                a.split("_")[1] == b.split("_")[0] for a, b in zip(path, path[1:], strict=False)
            )


@pytest.mark.parametrize("config_name", ["env_1x1.yaml", "env_2x2.yaml", "env_4x4.yaml"])
def test_green_phases_have_no_conflicts_and_serve_every_link(config_name):
    config = load_config(ROOT / "configs" / config_name).network
    path = build_network(config)
    root = ET.parse(path).getroot()
    net = sumolib.net.readNet(str(path), withPrograms=True)
    topology = GridTopology(config.rows, config.cols)
    for node in topology.intersections:
        junction = root.find(f"junction[@id='{node}']")
        foes = {int(r.get("index")): r.get("foes")[::-1] for r in junction.iter("request")}
        links = {index: lane for lane, _, index in net.getTLS(node).getConnections()}
        lanes = [links[i].getID() for i in range(len(links))]
        assert len(lanes) == len(foes) == 12
        served = set()
        for phase in range(len(PHASE_NAMES)):
            state = green_state(lanes, topology.incoming_lanes(node), phase)
            green = [i for i, s in enumerate(state) if s == "G"]
            served |= set(green)
            assert all(foes[a][b] == "0" for a in green for b in green if a != b)
        assert served == set(foes)


def test_yellow_only_where_green_is_lost():
    assert yellow_state("GGrr", "rGGr") == "yGrr"
